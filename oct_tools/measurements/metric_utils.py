import os
import re
from typing import List, Optional, Tuple

import imageio.v3 as imageio
import networkx as nx
import numpy as np
import pandas as pd

from skimage.measure import regionprops
from skimage.morphology import skeletonize

from oct_tools.data.data_reader import SEGMENTATION_KEYS, read_bscan

# Voxel size (z, y, x) in um from the header of one VOL file (see oct_tools.data.heyex_vol.read_vol_header).
# This has to be double checked!
VOXEL_SIZE = (121.41720950603485, 3.87166976, 5.8814)


def _compute_thickness_per_column(
    mask: np.ndarray,
    spacing: Tuple[float, float],
) -> List[float]:
    """Compute the thickness in each column of a binary mask.

    Args:
        mask: Binary mask.
        spacing: Pixel size (axial, lateral) in um.

    Returns:
        Thickness of each column in um. A column without mask has the thickness 0.
    """
    height, width = mask.shape
    thicknesses = []
    for idx in [1]:
        for x in range(width):
            col = mask[:, x]
            seg_mask = (col == idx)
            thicknesses.append(sum(seg_mask) * spacing[0])

    return thicknesses


def _thickness_at_reference(
    mask: np.ndarray,
    reference_position: float,
    spacing: Tuple[float, float],
) -> float:
    """Calculate the thickness of a binary mask at the reference point.

    Args:
        mask: Binary mask.
        reference_position: x position (column) of the reference point.
        spacing: Pixel size (axial, lateral) in um.

    Returns:
        Thickness in um.
    """
    col = mask[:, round(reference_position)]
    seg_mask = (col == 1)
    return sum(seg_mask) * spacing[0]


def _span_at_reference(
    segmentation: np.ndarray,
    reference_position: float,
    spacing: Tuple[float, float],
) -> float:
    """Calculate the distance from the topmost to the bottommost labeled pixel in one column.

    This is the clinical definition of the central foveal thickness: from the upper boundary of
    the RNFL to the lower boundary of the RPE. Unlike the sum of the thicknesses of the single
    retinal layers, it includes unlabeled gaps between the layers.

    Args:
        segmentation: Segmentation with all retinal layers.
        reference_position: x position (column) of the reference point.
        spacing: Pixel size (axial, lateral) in um.

    Returns:
        Thickness in um.
    """
    rows = np.flatnonzero(segmentation[:, round(reference_position)])
    if rows.size == 0:
        return 0.0
    return float(rows[-1] - rows[0] + 1) * spacing[0]


def _check_point_inside(point: Tuple[float, float], segmentation: np.ndarray, name: str):
    """Raise if a point lies outside the segmentation.

    Args:
        point: Point as (row, column). Only the column is used for measuring.
        segmentation: Segmentation the point refers to.
        name: Name of the point, for the error message.

    Raises:
        ValueError: If the point lies outside the segmentation.
    """
    if not all(0 <= p < size for p, size in zip(point, segmentation.shape)):
        raise ValueError(f"{name} {point} does not lie within segmentation boundary.")


def _get_etdrs_grid_single(
    mask: np.ndarray,
    reference_position: float,
    spacing: Tuple[float, float],
    min_dist: int = 0,
    max_dist: int = 1,
) -> Tuple[float, np.ndarray]:
    """Calculate the area of one ETDRS-like area of a binary mask.

    The area is the part of the mask in the columns between the minimum and maximum distance
    from the fovea point.

    Args:
        mask: Binary mask.
        reference_position: x position (column) of the fovea point.
        spacing: Pixel size (axial, lateral) in um.
        min_dist: Distance of the inner limit from the fovea point, in um.
        max_dist: Distance of the outer limit from the fovea point, in um.

    Returns:
        Tuple of the area in um^2 and the mask of the columns in the area.
    """
    central_y = round(reference_position)
    lower_limit = 0
    upper_limit = mask.shape[1] - 1

    start_o = max([central_y - round(max_dist / spacing[1]), lower_limit])
    end_o = min([central_y + round(max_dist / spacing[1]), upper_limit])

    if min_dist != 0:
        start_i = max([central_y - round(min_dist / spacing[1]), lower_limit])
        end_i = min([central_y + round(min_dist / spacing[1]), upper_limit])
        col = [o for o in range(start_o, end_o + 1) if o not in [i for i in range(start_i, end_i + 1)]]

    else:
        col = [o for o in range(start_o, end_o + 1)]

    num_cols = mask.shape[1]
    col_mask = np.zeros(num_cols, dtype=bool)

    # Set the specified column indices to True, if they are within bounds
    for idx in col:
        if 0 <= idx < num_cols:
            col_mask[idx] = True

    # Broadcast the 1D boolean mask to 2D
    bool_mask = col_mask[np.newaxis, :] * np.ones_like(mask, dtype=bool)

    # Apply the boolean mask to the original binary mask
    filtered_mask = mask * bool_mask
    return np.count_nonzero(filtered_mask) * spacing[0] * spacing[1], filtered_mask


def _get_etdrs_grid_all(mask, reference_point, spacing):
    """Get the areas and masks of the central, inner and outer ETDRS-like area of a binary mask.
    """
    # central: 0-0.5 mm
    area_c, mask_c = _get_etdrs_grid_single(mask, reference_point[1], spacing, 0, 500)

    # inner ring: 0.5-1.5 mm
    area_i, mask_i = _get_etdrs_grid_single(mask, reference_point[1], spacing, 500, 1500)

    # outer ring: 1.5-3 mm
    area_o, mask_o = _get_etdrs_grid_single(mask, reference_point[1], spacing, 1500, 3000)
    return area_c, area_i, area_o, mask_c, mask_i, mask_o


def _skel_coords(skel: np.ndarray) -> np.ndarray:
    """Return (row, col) coordinates of foreground skeleton pixels."""
    return np.column_stack(np.nonzero(skel))


def _build_skeleton_graph(coords: np.ndarray, pixel_spacing):
    """
    Build an 8-neighborhood graph on skeleton pixels with edge weights in um.
    """
    sy, sx = pixel_spacing
    index_of = {tuple(p): i for i, p in enumerate(map(tuple, coords))}
    G = nx.Graph()

    for i, (r, c) in enumerate(coords):
        G.add_node(i, pos=(int(r), int(c)))
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nbr = (r + dr, c + dc)
                j = index_of.get(nbr)
                if j is None:
                    continue
                # Undirected; let NetworkX handle duplicate edge attempts
                w = float(np.hypot(dr * sy, dc * sx))
                G.add_edge(i, j, weight=w)
    return G


def _longest_geodesic_path(G: nx.Graph):
    """
    Among all endpoint pairs (degree == 1), return the weighted-longest
    shortest path. If no endpoints exist (e.g., small loop), use a double sweep.
    """
    if len(G) == 0:
        return [], 0.0

    degrees = dict(G.degree)
    endpoints = [n for n, d in degrees.items() if d == 1]

    def _path_len(path_nodes):
        return sum(G[a][b]["weight"] for a, b in zip(path_nodes[:-1], path_nodes[1:]))

    best_nodes, best_len = [], 0.0

    if len(endpoints) >= 2:
        # Try all endpoint pairs; for long thin objects this is typically tiny.
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                s, t = endpoints[i], endpoints[j]
                try:
                    nodes = nx.shortest_path(G, s, t, weight="weight")
                except nx.NetworkXNoPath:
                    continue
                L = _path_len(nodes)
                if L > best_len:
                    best_nodes, best_len = nodes, L
    else:
        # Fallback: double sweep on the largest connected component
        comp = max(nx.connected_components(G), key=len)
        sub = G.subgraph(comp).copy()
        n0 = next(iter(sub.nodes))
        far1 = max(
            nx.single_source_dijkstra_path_length(sub, n0, weight="weight").items(),
            key=lambda x: x[1],
        )[0]
        far2 = max(
            nx.single_source_dijkstra_path_length(sub, far1, weight="weight").items(),
            key=lambda x: x[1],
        )[0]
        best_nodes = nx.shortest_path(sub, far1, far2, weight="weight")
        best_len = _path_len(best_nodes)

    return best_nodes, best_len


def _compute_length(mask, pixel_spacing=(1.0, 1.0)):
    skel = skeletonize(mask.astype(bool))
    coords = _skel_coords(skel)
    if coords.size == 0:
        return np.empty((0, 2), dtype=int), 0.0

    G = _build_skeleton_graph(coords, pixel_spacing)
    nodes, length = _longest_geodesic_path(G)
    if not nodes:
        length = 0
    # polyline = np.array([G.nodes[n]["pos"] for n in nodes], dtype=int)
    return float(length)


def get_etdrs_mask(
    segmentation: np.ndarray,
    spacing: Optional[Tuple[float, float]] = None,
    fovea_point: Optional[Tuple[float, float]] = None,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Obtain a mask of the ETDRS-like areas around the fovea point.

    ETDRS is the Early Treatment Diabetic Retinopathy Study.

    Args:
        segmentation: Segmentation of one B-scan.
        spacing: Pixel size (axial, lateral) in um. Default: VOXEL_SIZE[1:].
        fovea_point: Fovea point (y, x). Only x is used.

    Returns:
        Mask with the values 1 (central area), 2 (inner ring) and 3 (outer ring).
        Notification with the central foveal thickness.
        Both are None if there is no fovea point.
    """
    if fovea_point is None:
        return None, None

    if spacing is None:
        spacing = VOXEL_SIZE[1:]  # Pixel size (axial, lateral) in um.

    unit = "µm"
    # Calculate the overlay of the ETDRS-like areas
    mask = (segmentation != 0)
    area_c, area_i, area_o, mask_c, mask_i, mask_o = _get_etdrs_grid_all(mask, fovea_point, spacing)
    etdrs_mask = mask_c + 2 * mask_i + 3 * mask_o

    central_foveal_thickness = _span_at_reference(segmentation, fovea_point[1], spacing)
    notification_str = f"The central foveal thickness is {round(central_foveal_thickness, 2)} {unit}."
    return etdrs_mask, notification_str


def run_measurement(
    segmentation: np.ndarray,
    spacing: Optional[Tuple[float, float]] = None,
    extra_information: bool = False,
    extra_columns: Optional[pd.DataFrame] = None,
    fovea_point: Optional[Tuple[float, float]] = None,
    reference_point: Optional[Tuple[float, float]] = None,
) -> pd.DataFrame:
    """Measure the retinal layers of one segmented B-scan.

    Args:
        segmentation: Segmentation of one B-scan.
        spacing: Pixel size (axial, lateral) in um. Default: VOXEL_SIZE[1:].
        extra_information: Add the length and the maximum, minimum, mean and standard deviation of the thickness.
        extra_columns: Additional columns. They are merged on the column label_id.
        fovea_point: Fovea point (y, x) for the central foveal thickness and the ETDRS-like areas.
        reference_point: Reference point (y, x) for the thickness of every retinal layer.

    Returns:
        One row for each label ID as a dataframe.
    """
    if spacing is None:
        spacing = VOXEL_SIZE[1:]  # Pixel size (axial, lateral) in um.

    unit = "µm"
    unit_area = "mm"
    factor_area = 1 / 1000000
    props = regionprops(segmentation, spacing=spacing)
    measurement = {
        "label_id": [],
        f"area[{unit_area}²]": [],
    }

    if extra_information:
        measurement[f"length[{unit}]"] = []
        measurement[f"max_thickness[{unit}]"] = []
        measurement[f"min_thickness[{unit}]"] = []
        measurement[f"mean_thickness[{unit}]"] = []
        measurement[f"stdev_thickness[{unit}]"] = []

    if reference_point is not None:
        _check_point_inside(reference_point, segmentation, "Reference point")
        measurement[f"thickness@{reference_point[1]}px[{unit}]"] = []

    if fovea_point is not None:
        _check_point_inside(fovea_point, segmentation, "Fovea point")
        measurement[f"CFT@{fovea_point[1]}px[{unit}]"] = []
        measurement[f"CFT_total@{fovea_point[1]}px[{unit}]"] = []
        measurement[f"central_area[{unit_area}²]"] = []
        measurement[f"inner_ring[{unit_area}²]"] = []
        measurement[f"outer_ring[{unit_area}²]"] = []

    # The span across all retinal layers does not depend on the label ID, so compute it once.
    total_central_thickness = None if fovea_point is None else _span_at_reference(
        segmentation, fovea_point[1], spacing
    )

    for prop in props:
        measurement["label_id"].append(prop.label)
        measurement[f"area[{unit_area}²]"].append(prop.area * factor_area)
        bb = tuple(slice(start, stop) for start, stop in zip(prop.bbox[:2], prop.bbox[2:]))
        mask = (segmentation[bb] == prop.label)
        mask_all = (segmentation == prop.label)

        if extra_information:
            # Compute the centerline to measure the length.
            length = _compute_length(mask, spacing)
            measurement[f"length[{unit}]"].append(length)

            # Compute the thickness of each column as the number of labeled pixels times the axial pixel size.
            thickness = _compute_thickness_per_column(mask_all, spacing)
            measurement[f"max_thickness[{unit}]"].append(max(thickness))
            measurement[f"min_thickness[{unit}]"].append(min(thickness))
            measurement[f"mean_thickness[{unit}]"].append(np.mean(thickness))
            measurement[f"stdev_thickness[{unit}]"].append(np.std(thickness))

        if fovea_point is not None:
            central_thickness = _thickness_at_reference(mask_all, fovea_point[1], spacing)
            measurement[f"CFT@{fovea_point[1]}px[{unit}]"].append(central_thickness)
            measurement[f"CFT_total@{fovea_point[1]}px[{unit}]"].append(total_central_thickness)

            area_c, area_i, area_o, _, _, _ = _get_etdrs_grid_all(mask_all, fovea_point, spacing)
            measurement[f"central_area[{unit_area}²]"].append(area_c * factor_area)
            measurement[f"inner_ring[{unit_area}²]"].append(area_i * factor_area)
            measurement[f"outer_ring[{unit_area}²]"].append(area_o * factor_area)

        if reference_point is not None:
            thickness_at_ref = _thickness_at_reference(mask_all, reference_point[1], spacing)
            measurement[f"thickness@{reference_point[1]}px[{unit}]"].append(thickness_at_ref)

    measurement = pd.DataFrame(measurement)
    if extra_columns is not None:
        measurement = pd.merge(measurement, extra_columns, on="label_id", how="outer")
    return measurement


def calculate_metrics(
    input_path: str,
    output_path: Optional[str],
    voxel_size: List[float],
    fovea_position: Optional[float] = None,
    reference_position: Optional[float] = None,
    etdrs_grid: Optional[str] = None,
    slice_index: Optional[int] = None,
):
    """Measure a segmentation without napari.

    Args:
        input_path: Segmentation file in TIF or H5 format.
        output_path: TSV or XLSX file for the table. The extension sets the format.
            If it is None, the function prints the table.
        voxel_size: Pixel size (axial, lateral) in um. A single value is used for both axes.
        fovea_position: x position (column) of the fovea point.
        reference_position: x position (column) of the reference point.
        etdrs_grid: TIF file for the mask of the ETDRS-like areas. It needs a fovea point.
        slice_index: Index of the B-scan in a stack. A file with a single B-scan ignores it.
    """
    seg = read_bscan(input_path, slice_index, SEGMENTATION_KEYS)

    if len(voxel_size) == 1:
        voxel_size = voxel_size * 2
    # The order is (axial, lateral), matching VOXEL_SIZE[1:] and the spacing that
    # run_measurement expects. Do not reverse it: spacing[0] scales the layer thickness.
    voxel_size = np.array(voxel_size)

    fovea_point = None
    if fovea_position is not None:
        fovea_point = [0, fovea_position]

    reference_point = None
    if reference_position is not None:
        reference_point = [0, reference_position]

    tab = run_measurement(
        seg, spacing=voxel_size, extra_information=True,
        reference_point=reference_point,
        fovea_point=fovea_point,
    )
    if etdrs_grid is not None:
        if fovea_point is None:
            raise ValueError("Give the fovea point (--fovea) to export the ETDRS-like grid.")
        etdrs_mask, notification_str = get_etdrs_mask(seg, spacing=voxel_size, fovea_point=fovea_point)
        print(notification_str)
        imageio.imwrite(etdrs_grid, etdrs_mask)

    if output_path is None:
        print(tab)
    else:
        if ".tsv" in output_path:
            tab.to_csv(output_path, sep="\t", index=False)
        elif ".xlsx" in output_path:
            tab.to_excel(output_path, index=False)


def binary_thickness(segmentation: np.ndarray, axial_size: float = VOXEL_SIZE[1]) -> dict:
    """Calculate the thickness statistics of a binary segmentation of the retinal band.

    The thickness of a column is its number of retina pixels times the axial pixel size.
    Columns without retina lie outside the retina and are not used.

    Args:
        segmentation: Segmentation of one B-scan. Every label ID above 0 is retina.
        axial_size: Axial pixel size in um.

    Returns:
        Mean, standard deviation, median, minimum and maximum retinal thickness in um.
        An empty dictionary if the segmentation has no retina.
    """
    thickness = np.count_nonzero(segmentation, axis=0) * axial_size
    thickness = thickness[thickness > 0]
    if thickness.size == 0:
        return {}
    return {
        "mean_thickness[µm]": thickness.mean(),
        "stdev_thickness[µm]": thickness.std(),
        "median_thickness[µm]": np.median(thickness),
        "min_thickness[µm]": thickness.min(),
        "max_thickness[µm]": thickness.max(),
    }


def _pair_files(image_path: str, label_path: str) -> List[Tuple[str, str]]:
    if os.path.isfile(image_path) and os.path.isfile(label_path):
        return [(image_path, label_path)]
    if not (os.path.isdir(image_path) and os.path.isdir(label_path)):
        raise ValueError(
            f"Give a B-scan file and a label file, or a B-scan folder and a label folder: "
            f"{image_path}, {label_path}"
        )

    def tif_files(folder):
        return {
            os.path.splitext(f)[0]: os.path.join(folder, f)
            for f in os.listdir(folder) if f.lower().endswith((".tif", ".tiff"))
        }

    images, labels = tif_files(image_path), tif_files(label_path)
    orphans = labels.keys() - images.keys()
    stacks = sorted(name for name in orphans if re.sub(r"_z\d+$", "", name) in images)
    if stacks:
        raise ValueError(f"Only 2D B-scans are supported. These labels belong to stacks in {image_path}: {stacks}")
    if orphans:
        raise ValueError(f"Labels without an image in {image_path}: {sorted(orphans)}")
    if not labels:
        raise ValueError(f"No TIF labels in {label_path}.")
    unlabeled = images.keys() - labels.keys()
    if unlabeled:
        print(f"Skipping {len(unlabeled)} B-scans without a label: {sorted(unlabeled)}")
    return [(images[name], labels[name]) for name in sorted(labels)]


def measure_binary_thickness(
    image_path: str,
    label_path: str,
    output_path: str,
    axial_size: float = VOXEL_SIZE[1],
):
    """Measure the retinal thickness of 2D B-scans and write one row for each B-scan to an XLSX file.

    An existing XLSX file is updated: the row of a measured B-scan replaces the row with the same
    file name. All other rows and columns stay.

    Args:
        image_path: TIF file with a B-scan, or a folder of these files.
        label_path: Binary label TIF file, or a folder of label TIF files with the file names of the B-scans.
        output_path: XLSX file.
        axial_size: Axial pixel size in um.
    """
    if not output_path.endswith(".xlsx"):
        raise ValueError(f"The output must be an .xlsx file: {output_path}")

    rows = []
    for image_file, label_file in _pair_files(image_path, label_path):
        label = imageio.imread(label_file)
        image_shape = imageio.imread(image_file).shape
        # An RGB or RGBA B-scan has the shape (height, width, 3) or (height, width, 4).
        if label.ndim != 2 or image_shape[:2] != label.shape:
            raise ValueError(
                f"Only 2D B-scans are supported. {label_file} has the shape {label.shape}, "
                f"{image_file} has the shape {image_shape}."
            )
        thickness = binary_thickness(label, axial_size)
        if not thickness:
            print(f"Warning: {label_file} has no retina.")
        rows.append({"file": os.path.basename(image_file), **thickness})

    table = pd.DataFrame(rows)
    if os.path.exists(output_path):
        old_table = pd.read_excel(output_path)
        updated = sorted(set(old_table["file"]) & set(table["file"]))
        if updated:
            print(f"Note: Replacing {len(updated)} rows in {output_path}: {updated}")
        table = pd.concat([old_table, table]).drop_duplicates("file", keep="last")
    table.sort_values("file").to_excel(output_path, index=False)
    print(f"Measurements of {len(rows)} B-scans saved to {output_path}")
