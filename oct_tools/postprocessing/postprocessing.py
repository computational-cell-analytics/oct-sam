from typing import List, Optional, Tuple

import numpy as np
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

from oct_tools.data.refine_annotations import assign_layer_id as _assign_layer_id

# Default post-processing chain. "assign_layer_id" must stay last: it derives the label IDs from
# the spatial order of the segments, so merging and filtering have to run first.
DEFAULT_POSTPROCESS = ["merge_horizontal", "filter_thin", "filter_fragments", "assign_layer_id"]

# Pieces of one retinal layer never share a column. A label ID that shares more than this fraction of its
# columns with a merge group belongs to another layer. The tolerance allows staggered ends at a layer break.
_MAX_MERGE_OVERLAP = 0.1


def get_instance_stats(
    mask: np.ndarray,
) -> dict:
    """Measure every label ID of a segmentation.

    The names x and y follow the array axes: x is the row index and y is the column index.

    Args:
        mask: Segmentation of one B-scan.

    Returns:
        Dictionary for every label ID:
            label ID -> {
                'xmin', 'xmax', 'ymin', 'ymax', 'xc', 'yc', 'coords', 'area'
            }
    """
    props = regionprops(mask)
    stats = {}

    for p in props:
        stats[p.label] = {
            'xmin': p.bbox[0],
            'ymin': p.bbox[1],
            'xmax': p.bbox[2] - 1,
            'ymax': p.bbox[3] - 1,
            'xc': (p.bbox[0] + p.bbox[2] - 1) / 2,
            'yc': (p.bbox[1] + p.bbox[3] - 1) / 2,
            'coords': p.coords,
            'area': p.area,
        }

    return stats


def find_anchor_segments(
    stats: dict,
    width: int,
    tolerance: float = 0.05,
) -> List[int]:
    """Find the label IDs that span the whole width of the B-scan.
    These are the "anchor segments". They are references for other label IDs
    that may be broken and could be merged.

    Args:
        stats: Measurements for each label ID, from `get_instance_stats`.
        width: Width of the segmentation in pixels.
        tolerance: Fraction of the width that an anchor segment may miss at each end.

    Returns:
        Label IDs of the anchor segments, from top to bottom.
            They are references for the order of the layers in axial direction.
    """
    anchors = []
    full_ymax = width - 1
    margin = tolerance * width
    for sid, s in stats.items():
        if s['ymin'] <= margin and s['ymax'] >= full_ymax - margin:
            anchors.append(sid)

    # Sort the anchor segments from top to bottom
    if len(anchors) != 0:
        anchors_xc = [stats[sid]["xc"] for sid in anchors]
        anchors_xc, anchors = zip(*sorted(zip(anchors_xc, anchors)))

    return anchors


def most_frequent_index(lst: List[int]) -> int:
    """Return the most frequent value in a list.

    Args:
        lst: List of integers.

    Returns:
        Most frequent value, or None for an empty list.
    """
    counts = {}
    for num in lst:
        counts[num] = counts.get(num, 0) + 1
    if not counts:
        return None
    return max(counts, key=counts.get)


def order_ids_for_offset(
    ids: List[int],
    offset_dic: dict,
) -> dict:
    """Group label IDs by their offset to an anchor segment.

    Args:
        ids: Label IDs of one group.
        offset_dic: Dictionary from label ID to offset in relation to the anchor segment.

    Returns:
        Dictionary from offset to the list of label IDs with this offset.
    """
    order_dic = {}
    for idx in ids:
        offset = offset_dic[idx]
        if offset in list(order_dic.keys()):
            order_dic[offset].append(idx)
        else:
            order_dic[offset] = [idx]
    return order_dic


def group_ids_into_layers(
    seg: np.ndarray,
    anchors: List[int],
) -> dict:
    """Group label IDs into retinal layers.
    The grouping uses the axial position of each label ID relative to the anchor segments.
    1) Create a dictionary with the offset of other label IDs in relation to the anchor segments.
    2) Take the most frequent offset.
    3) Order the label IDs from top to bottom into layers.
    4) Re-assign the keys and remove empty layers.
    5) Group label IDs with the same offset into nested lists.

    Args:
        seg: Segmentation of one B-scan.
        anchors: Label IDs of the anchor segments, which span the whole width of the B-scan.

    Returns:
        Dictionary from layer order, top to bottom, to the label IDs of the layer.
    """
    height, width = seg.shape
    id_relations = {}
    for a in anchors:
        id_relations[a] = {}

    # 1) Assign the offset of other label IDs in relation to the anchor segments.
    for x in range(width):
        col = seg[:, x]
        col = list(dict.fromkeys(list(col)))
        col_ids = [c for c in col if c != 0]
        for idx in col_ids:
            if idx in anchors:
                pass
            else:
                for a in anchors:
                    if a in col_ids:
                        offset = col_ids.index(idx) - col_ids.index(a)
                        if idx in list(id_relations[a].keys()):
                            id_relations[a][idx].append(offset)
                        else:
                            id_relations[a][idx] = [offset]

    # 2) Set the most frequent offset as value.
    for a in anchors:
        for key in id_relations[a].keys():
            id_relations[a][key] = most_frequent_index(id_relations[a][key])

    # 3) Order the label IDs into layers.
    id_segments = {}
    for i in range(2 * len(anchors) + 1):
        id_segments[i] = []
        # anchor segment
        if i % 2 == 1:
            id_segments[i] = [anchors[i // 2]]

        # before the first anchor segment
        elif i == 0:
            id_segments[0] = [k for k in id_relations[anchors[0]].keys() if id_relations[anchors[0]][k] < 0]

        # after the last anchor segment
        elif i == 2 * len(anchors):
            id_segments[i] = [k for k in id_relations[anchors[-1]].keys() if id_relations[anchors[-1]][k] > 0]

        # between two anchor segments
        else:
            anchor_above = anchors[(i - 1) // 2]
            anchor_below = anchors[(i + 1) // 2]
            ids_below_upper = [k for k in id_relations[anchor_above].keys() if id_relations[anchor_above][k] > 0]
            ids_above_lower = [k for k in id_relations[anchor_below].keys() if id_relations[anchor_below][k] < 0]
            id_segments[i] = list(set(ids_above_lower).intersection(set(ids_below_upper)))

    # 4) Re-assign the keys and remove empty layers.
    filtered_layers = {}
    count = 0
    for stage, ids in id_segments.items():
        if len(ids) != 0:
            filtered_layers[count] = ids
            count += 1

    # 5) Group label IDs with the same offset into nested lists.
    for (key, ids) in filtered_layers.items():
        if len(ids) > 1:
            order_dic = order_ids_for_offset(ids, id_relations[anchors[0]])
            ordered_list = [order_dic[k] for k in order_dic.keys()]
            filtered_layers[key] = ordered_list

    return filtered_layers


def flatten_layer_dic(layer_dic: dict) -> List[List[int]]:
    """Flatten the layer dictionary into groups of label IDs.
    Each nested list becomes one group.

    Args:
        layer_dic: Dictionary from layer order to label IDs, from `group_ids_into_layers`.

    Returns:
        List of groups. A group is a list of label IDs.
    """
    group_ids = []
    for key, seg_group in layer_dic.items():
        if len(seg_group) == 1:
            if isinstance(seg_group[0], list):
                group_ids.extend(seg_group)
            else:
                group_ids.append(seg_group)
        else:
            for group in seg_group:
                group_ids.append(group)
    return group_ids


def next_horizontal(
    check_id: int,
    ids_sorted: List[int],
    stats: dict,
    margin: int = 10,
) -> Optional[int]:
    """Find the label ID of the next segment along the lateral axis.
    The next segment starts where the segment of `check_id` ends.

    Args:
        check_id: Label ID to be matched.
        ids_sorted: Label IDs sorted by their central column.
        stats: Measurements for each label ID.
        margin: Margin in pixels for overlap.

    Returns:
        Label ID of the next segment, or None.
    """
    if len(ids_sorted) == 1:
        return None
    for sid in ids_sorted:
        if check_id == sid:
            continue
        if (stats[check_id]["ymax"] + margin > stats[sid]["ymin"] and
                stats[check_id]["ymax"] < margin + stats[sid]["ymin"]):
            return sid
    return None


def match_layers_horizontally(
    layer_dic: dict,
    stats: dict,
) -> List[List[int]]:
    """Match the label IDs of a layer by their lateral position.

    Args:
        layer_dic: Dictionary with label IDs. The keys are the order from top to bottom.
        stats: Measurements for each label ID.

    Returns:
        Nested list of grouped label IDs. The label IDs of one nested list are combined.
    """
    group_ids = []
    for key, seg_group in layer_dic.items():
        if len(seg_group) == 1 and not isinstance(seg_group[0], list):
            group_ids.append(seg_group)
        elif len(seg_group) != 0:
            seg_ids = [x for xs in seg_group for x in xs]
            yc = [stats[sid]["yc"] for sid in seg_ids]
            yc, ids_sorted = zip(*sorted(zip(yc, seg_ids)))
            ids_sorted = list(ids_sorted)
            ids_unmatched = ids_sorted.copy()
            for idx in ids_sorted:
                chain = []
                start_id = idx
                while start_id is not None:
                    chain.append(start_id)
                    next_id = next_horizontal(start_id, ids_unmatched, stats)
                    if next_id is not None:
                        ids_unmatched.remove(start_id)
                    elif len(chain) > 1:
                        print("connected", chain)
                        group_ids.append(chain)
                        ids_unmatched.remove(start_id)
                    start_id = next_id

            for idx in ids_sorted:
                if not any(idx in gr for gr in group_ids):
                    group_ids.append([idx])

    return group_ids


def combine_grouped_ids(
    seg: np.ndarray,
    group_ids: List[List[int]],
    stats: dict,
) -> Tuple[np.ndarray, List[List[int]]]:
    """Combine the label IDs of each group into one label ID.
    The label ID of the largest component is kept.
    Label IDs that share columns are different layers and stay separate.

    Args:
        seg: Segmentation of one B-scan.
        group_ids: Groups of label IDs.
        stats: Measurements for each label ID.

    Returns:
        Segmentation with combined label IDs.
        Groups of label IDs after the merge.
    """
    for num, gr in enumerate(group_ids):
        if len(gr) > 1:
            bins = []
            for sid in sorted(gr, key=lambda sid: stats[sid]["area"], reverse=True):
                cols = set(stats[sid]["coords"][:, 1].tolist())
                for ids, bin_cols in bins:
                    if len(cols & bin_cols) <= _MAX_MERGE_OVERLAP * len(cols):
                        ids.append(sid)
                        bin_cols |= cols
                        break
                else:
                    bins.append(([sid], cols))
            for ids, _ in bins:
                for idx in ids[1:]:
                    seg[seg == idx] = ids[0]
            group_ids[num] = [ids[0] for ids, _ in bins]
    return seg, group_ids


def merge_segmentation_horizontally(
    seg: np.ndarray,
    anchor_tolerance: float = 0.05,
    matching_method: str = "offset",
) -> np.ndarray:
    """Merge the disconnected pieces of one retinal layer.
    The function combines the label IDs that lie in the same layer.

    Args:
        seg: Input segmentation.
        anchor_tolerance: Fraction of the width that an anchor segment may miss at each end.
        matching_method: Method for matching disconnected label IDs. Either "offset" or "y_position".

    Returns:
        Segmentation with combined label IDs.
    """
    h, w = seg.shape

    stats = get_instance_stats(seg)
    ids = np.unique(seg)
    ids = ids[ids != 0]  # remove background
    anchors = []
    anchors = find_anchor_segments(stats, w, tolerance=anchor_tolerance)
    if len(anchors) == 0:
        print("Could not find any anchor segment. Skipping the merge.")
        return seg

    layer_dic = group_ids_into_layers(seg, anchors)

    if matching_method == "y_position":
        group_ids = match_layers_horizontally(layer_dic, stats)
    elif matching_method == "offset":
        group_ids = flatten_layer_dic(layer_dic)
    else:
        raise ValueError("Choose either 'offset' or 'y_position' as matching_method.")

    seg, group_ids = combine_grouped_ids(seg, group_ids, stats)
    return seg


def assign_layer_ids(seg: np.ndarray) -> np.ndarray:
    """Reassign the label IDs to match the canonical LAYER_MAPPING.

    The function uses the order of the segments from top to bottom and the number of
    detected layers. It maps the arbitrary label IDs to the fixed label IDs in
    ``oct_tools.layer_information.LAYER_MAPPING`` (RNFL=1 ... RPE=7).
    If it cannot find the layer order, it returns the segmentation unchanged and prints a warning.

    Args:
        seg: Integer segmentation of one B-scan.

    Returns:
        Segmentation with the new label IDs.
    """
    result = _assign_layer_id(seg.copy())
    if result is None:
        print("Warning: could not determine the layer order. The label IDs stay unchanged.")
        return seg
    return result


def postprocess_segmentation(
    seg: np.ndarray,
    img: np.ndarray,
    postprocess_functions: List[str] = DEFAULT_POSTPROCESS,
    min_thickness: int = 5,
    min_fragment_fraction: float = 0.1,
    matching_method: str = "offset",
    verbose: bool = True,
) -> np.ndarray:
    """Post-process a segmentation with a chain of functions.
    The parameter "postprocess_functions" sets the selection and the order of the functions.
    "merge_horizontal": Merge the disconnected pieces of one retinal layer.
    "filter_thin": Remove label IDs that are thinner than the minimum thickness.
    "filter_fragments": Remove connected components that are much smaller than the largest one with the same label ID.
    "fill_gaps": Fill gaps that do not connect to the upper or lower background, with a watershed.
    "assign_layer_id": Map the label IDs to the label IDs 1-7 of the retinal layers.

    Args:
        seg: Segmentation of one B-scan.
        img: The B-scan.
        postprocess_functions: Names of the functions. The chain runs in the given order.
        min_thickness: Minimum thickness in pixels for "filter_thin".
        min_fragment_fraction: Minimum relative component size for "filter_fragments".
        matching_method: Method for matching disconnected label IDs for "merge_horizontal".
            Either "offset" or "y_position".
        verbose: Print the name of each function that runs.

    Returns:
        Post-processed segmentation.
    """
    # Map each post-processing method to its function and parameters
    method_map = {
        "merge_horizontal": {
            "func": merge_segmentation_horizontally,
            "requires_img": False,
            "params": {"matching_method": matching_method}
        },
        "filter_thin": {
            "func": filter_min_thickness,
            "requires_img": False,
            "params": {"min_thickness": min_thickness}
        },
        "filter_fragments": {
            "func": filter_fragments,
            "requires_img": False,
            "params": {"min_fraction": min_fragment_fraction}
        },
        "fill_gaps": {
            "func": fill_gaps_watershed,
            "requires_img": True,
            "params": {}
        },
        "assign_layer_id": {
            "func": assign_layer_ids,
            "requires_img": False,
            "params": {}
        },
    }

    if any(element in ["no", "No", "none", "None"] for element in postprocess_functions):
        print("No post-processing.")
        return seg

    for method in postprocess_functions:
        if method in method_map:
            method_config = method_map[method]
            func = method_config["func"]
            requires_img = method_config["requires_img"]
            params = method_config["params"]

            # Log the method
            if verbose:
                print(f"Applying post-processing method: {method}")

            # Call the function. Only some functions need the B-scan.
            if requires_img:
                seg = func(seg, img, **params)
            else:
                seg = func(seg, **params)
        else:
            print(f"Warning: Unknown post-processing method '{method}'.")

    return seg


def filter_min_thickness(
    seg: np.ndarray,
    min_thickness: int = 5,
) -> np.ndarray:
    """Remove the label IDs that are thinner than the minimum thickness.
    The thickness of a label ID is its maximum thickness in any column.

    Args:
        seg: Integer segmentation of one B-scan.
        min_thickness: Minimum thickness in pixels.

    Returns:
        Filtered segmentation.
    """
    ids = np.unique(seg)
    ids = ids[ids != 0]  # remove background
    height, width = seg.shape
    max_thickness = {}
    for idx in ids:
        max_thickness[idx] = 0
        for x in range(width):
            col = seg[:, x]
            seg_mask = (col == idx)
            max_thickness[idx] = max([max_thickness[idx], sum(seg_mask)])
    for (idx, thickness) in max_thickness.items():
        if thickness < min_thickness:
            print(f"Removed label {idx} because it is too thin with a thickness of {thickness}.")
            seg[seg == idx] = 0
    return seg


def filter_fragments(
    seg: np.ndarray,
    min_fraction: float = 0.1,
) -> np.ndarray:
    """Remove connected components that are much smaller than the largest one with the same label ID.

    A layer that fades out laterally, like the EZ in RP, leaves scattered fragments beyond its
    two lateral end points. They inflate the area and dilute the thickness statistics of that
    layer. The function keeps only components of at least min_fraction of the largest component.

    Args:
        seg: Integer segmentation of one B-scan.
        min_fraction: Minimum size of a component relative to the largest component with the
            same label ID.

    Returns:
        Filtered segmentation.
    """
    ids = np.unique(seg)
    ids = ids[ids != 0]  # remove background
    for idx in ids:
        components = label(seg == idx)
        component_ids, sizes = np.unique(components, return_counts=True)
        sizes = sizes[component_ids != 0]
        component_ids = component_ids[component_ids != 0]
        if len(component_ids) < 2:
            continue
        too_small = component_ids[sizes < min_fraction * sizes.max()]
        if len(too_small) > 0:
            print(f"Removed {len(too_small)} fragment(s) of label {idx}.")
            seg[np.isin(components, too_small)] = 0
    return seg


def fill_gaps_watershed(
    seg: np.ndarray,
    img: np.ndarray,
    max_label_size: int = 10000,
) -> np.ndarray:
    """Use morphological watershed to fill gaps between label IDs.

    Args:
        seg: Integer segmentation of one B-scan.
        img: The B-scan, used as topography.
        max_label_size: Maximum size of a gap in pixels. A larger gap, such as the background above or
            below the retina, stays unlabeled.

    Returns:
        Segmentation with the filled gaps.
    """
    # Mask of unlabeled pixels
    gaps = seg == 0
    if not gaps.any():
        return seg

    # Remove the upper and lower gaps between the segmentation and the B-scan borders
    gaps_label = label(gaps)
    seg_ids, sizes = np.unique(gaps_label, return_counts=True)
    sizes, seg_ids = zip(*sorted(zip(sizes, seg_ids), reverse=True))
    border_ids = [s for num, s in enumerate(seg_ids) if sizes[num] > max_label_size and s != 0]
    for border_id in border_ids:
        gaps[gaps_label == border_id] = 0

    # Use the label IDs as markers
    markers = seg.copy()
    markers = markers.astype(int)

    # Watershed requires positive topography; invert if needed
    # lower intensity = deeper basin
    topography = img.max() - img

    filled = watershed(
        image=topography,
        markers=markers,
        mask=(seg > 0) | gaps
    )

    return filled
