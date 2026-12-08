import os
from functools import partial
from typing import List, Optional

import imageio.v3 as imageio
import napari
import numpy as np

from micro_sam.sam_annotator import image_series_annotator
from micro_sam.instance_segmentation import get_predictor_and_decoder
from micro_sam.util import precompute_image_embeddings
from torch_em.util.segmentation import watershed_from_center_and_boundary_distances
from tqdm import tqdm

try:
    from micro_sam.instance_segmentation import get_amg
except ImportError:
    from micro_sam.instance_segmentation import get_instance_segmentation_generator as get_amg

from oct_tools.data.data_reader import read_volume
from oct_tools.layer_information import get_layer_colormap
from oct_tools.napari_widgets.colormap_widget import ColormapWidget
from oct_tools.postprocessing.postprocessing import postprocess_segmentation, DEFAULT_POSTPROCESS
from oct_tools.segmentation.precompute_segmentation import _derive_prompts_sam, _segment_from_prompts
from oct_tools.napari_widgets.table_widget import MeasurementTableWidget
from oct_tools.napari_widgets.linelength_widget import LineLengthTableWidget
from oct_tools.napari_widgets.utils import _measure, append_measurements


def _precompute_segmentation(images, names, sam_model_path, output_folder,
                             postprocess_functions=DEFAULT_POSTPROCESS,
                             use_prompts=True):
    """Precompute the segmentation of each B-scan with OCT-SAM and write it as TIF.
    """
    predictor, decoder = get_predictor_and_decoder(model_type="vit_b", checkpoint_path=sam_model_path)

    # Create the segmenter.
    segmenter = get_amg(predictor, is_tiled=False, decoder=decoder)
    os.makedirs(output_folder, exist_ok=True)

    # Precompute the embeddings.
    embedding_folder = os.path.join(output_folder, "embeddings")
    for image, name in tqdm(zip(images, names), desc="Precompute segmentation", total=len(images)):
        output_path = os.path.join(output_folder, f"{name}.tif")
        if os.path.exists(output_path):
            continue

        # Initialize the segmenter for this B-scan.
        embedding_path = os.path.join(embedding_folder, f"{name}.zarr")
        image_embeddings = precompute_image_embeddings(predictor, image, embedding_path, verbose=False)
        segmenter.initialize(image, verbose=False, image_embeddings=image_embeddings)

        foreground = segmenter._foreground
        boundary_distances = segmenter._boundary_distances
        center_distances = segmenter._center_distances

        if use_prompts:
            prompts = _derive_prompts_sam(foreground, boundary_distances)
            seg = _segment_from_prompts(predictor, image, prompts, min_size=150, embedding_path=embedding_path)
        else:
            seg = watershed_from_center_and_boundary_distances(center_distances, boundary_distances, foreground)

        seg = postprocess_segmentation(seg, image, verbose=False, postprocess_functions=postprocess_functions)

        imageio.imwrite(output_path, seg)

    return embedding_folder


def run_annotator(
    input_path: str,
    output_folder: str,
    slices: List[int],
    checkpoint_path: str,
    use_prompts: bool = True,
    precompute_segmentation: bool = True,
    postprocess_functions: List[str] = DEFAULT_POSTPROCESS,
    ref_position: Optional[int] = None,
    more_info: bool = False,
    color_style: str = "default",
):
    """Open B-scans in the napari annotator with OCT-SAM, and measure them.
    A pre-computed segmentation can be the starting point of the correction.

    Args:
        input_path: TIF, H5 or VOL file with the B-scans.
        output_folder: Output folder for the segmentations, the B-scans, the embeddings and the measurements.
        slices: Indices of the B-scans to open. A file with a single B-scan ignores them.
        checkpoint_path: Path to the OCT-SAM checkpoint.
        use_prompts: Use the two-phase segmentation with prompts derived from the first phase.
        precompute_segmentation: Pre-compute the segmentation with OCT-SAM.
        postprocess_functions: Names of the post-processing functions. They run in the given order.
        ref_position: x position (column) of the initial reference point for the layer thickness, in pixels.
        more_info: Add the length and the maximum, minimum and mean thickness of each layer.
        color_style: Color style of the label colors in napari.
    """
    basename = os.path.splitext(os.path.basename(input_path))[0]
    image_vol = read_volume(input_path)
    image_slices = [0] if len(image_vol) == 1 else list(slices)
    images = [image_vol[z] for z in image_slices]

    # micro_sam names the saved segmentation and the embedding after the input file. A B-scan given as an
    # array gets only its list position, so every B-scan is written to its own file.
    names = [f"{basename}_{z}" for z in image_slices]
    bscan_folder = os.path.join(output_folder, "bscans")
    os.makedirs(bscan_folder, exist_ok=True)
    image_paths = [os.path.join(bscan_folder, f"{name}.tif") for name in names]
    for image, image_path in zip(images, image_paths):
        imageio.imwrite(image_path, image)

    if precompute_segmentation:
        embedding_path = _precompute_segmentation(
            images, names, checkpoint_path, output_folder,
            postprocess_functions=postprocess_functions, use_prompts=use_prompts,
        )
    else:
        embedding_path = None

    # TODO use option for loading precomputed segmentations from another folder once this is in micro_sam master.
    viewer = image_series_annotator(
        image_paths, output_folder, model_type="vit_b", checkpoint_path=checkpoint_path,
        skip_segmented=False, return_viewer=True, embedding_path=embedding_path,
    )
    colormap = get_layer_colormap(color_style)
    if colormap is not None:
        viewer.layers["committed_objects"].colormap = colormap
        # Add a new Labels layer for committed objects
        new_arr = np.zeros(images[0].shape, dtype=np.uint8)
        viewer.add_labels(new_arr, visible=True, name="new_committed_objects")
        viewer.layers["new_committed_objects"].colormap = colormap

    # Record the B-scan index with every measurement. micro_sam owns the position in the series
    # and keeps it in a closure, so read it back from the image it put into the viewer.
    def current_slice():
        data = viewer.layers["image"].data
        for i, image in enumerate(images):
            if image is data or np.array_equal(image, data):
                return image_slices[i]
        return image_slices[0]

    # Widget for line lengths
    viewer.add_shapes(
        name="Lines",
        shape_type="line",
        edge_color="red",
        edge_width=2,
    )
    widget = LineLengthTableWidget(viewer)
    viewer.window.add_dock_widget(widget, name="Line Length Measurer", area="right")

    # Widget for the central foveal thickness, the ETDRS-like areas and the layer thicknesses at the reference point
    central_point = (images[0].shape[0] // 2, images[0].shape[1] // 2)
    if ref_position is None:
        ref_point = (images[0].shape[0] // 2, images[0].shape[1] // 3)
    else:
        if ref_position >= images[0].shape[1] or ref_position < 0:
            ref_position = max([ref_position, 0])
            print(f"Position {ref_position} is outside the B-scan and is adjusted.")
            ref_position = min([images[0].shape[1] - 1, ref_position])
        ref_point = (images[0].shape[0] // 2, ref_position)
    viewer.add_points(central_point, visible=True, name="fovea reference point", face_color="white")
    viewer.add_points(ref_point, visible=True, name="thickness reference point", face_color="blue")
    # The "Measure" button is the only thing that writes a measurement.
    measurement_save_fn = partial(
        append_measurements,
        output_folder=output_folder,
        source_name=basename,
        slice_index=current_slice,
    )
    measurement_widget = MeasurementTableWidget(viewer, _measure, more_info, save_fn=measurement_save_fn)
    viewer.window.add_dock_widget(measurement_widget, name="Measurement Table", area="right")

    colormap_widget = ColormapWidget(viewer)
    viewer.window.add_dock_widget(colormap_widget, name="Label Color Map", area="right")

    napari.run()
