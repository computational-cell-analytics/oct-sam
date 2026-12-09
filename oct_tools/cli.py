"""private
"""
import argparse

import napari
import numpy as np

from oct_tools.data.data_reader import SEGMENTATION_KEYS, read_bscan
from oct_tools.segmentation.interactive_segmentation import run_annotator
from oct_tools.layer_information import get_layer_colormap
from oct_tools.measurements.metric_utils import VOXEL_SIZE, calculate_metrics, measure_binary_thickness
from oct_tools.segmentation.apply_oct_sam import apply_model_sam_2d
from oct_tools.segmentation.apply_nnunet import apply_model_nnunet
from oct_tools.training.retrain_nnunet import retrain_model_nnunet
from oct_tools.analysis.eval_segmentation import eval_segmentation_2d
from oct_tools.data.export_overlay import export_overlay
from oct_tools.data.heyex_vol import convert_vol_to_tif
from oct_tools.measurements.measure_segmentation import run_measurement_only
from oct_tools.napari_widgets.colormap_widget import ColormapWidget
from oct_tools.postprocessing.postprocessing import DEFAULT_POSTPROCESS


def interactive():
    parser = argparse.ArgumentParser(
        description="Segment a B-scan with OCT-SAM, correct it and measure it in napari."
    )
    parser.add_argument("-i", "--input", required=True, help="Input TIF, H5 or VOL file.")
    parser.add_argument("-o", "--output", required=True, help="Output folder.")
    parser.add_argument("-z", "--slices", nargs="+", type=int, default=[0],
                        help="B-scans to open in a stack. Default: the first B-scan.")
    parser.add_argument("--model", required=True, help="Path to the OCT-SAM checkpoint.")
    parser.add_argument("--precompute_segmentation", action="store_true",
                        help="Pre-compute the segmentation with prompts derived from the automatic SAM segmentation.")
    parser.add_argument("--postprocess_functions", nargs="+", type=str,
                        default=list(DEFAULT_POSTPROCESS),
                        help="Select and order post-processing functions: 'merge_horizontal', 'filter_thin',"
                        " 'filter_fragments', 'fill_gaps', 'assign_layer_id'."
                        " Use 'no' or 'none' for no post-processing.")
    parser.add_argument("--no_prompts", action="store_true",
                        help="Do not use the two-phase segmentation with prompts. Use a single phase.")
    parser.add_argument("--ref_position", type=int, default=None,
                        help="Initial x position (column) of the reference point for the layer thickness, in pixels.")
    parser.add_argument(
        "--more_info", action="store_true",
        help="Display additional information (length, max_thickness, min_thickness, etc.) in the measurement table.",
    )
    parser.add_argument(
        "--color_style", type=str, default="custom", choices=["default", "custom", "random", "check"],
        help="Label color scheme for napari: 'default', 'custom', 'random' or 'check'.",
    )

    args = parser.parse_args()
    run_annotator(
        args.input, args.output,
        slices=args.slices,
        checkpoint_path=args.model,
        use_prompts=not args.no_prompts,
        precompute_segmentation=args.precompute_segmentation,
        postprocess_functions=args.postprocess_functions,
        ref_position=args.ref_position,
        more_info=args.more_info,
        color_style=args.color_style,
    )


def metrics():
    parser = argparse.ArgumentParser(
        description="Measure a segmentation without napari. Write a TSV or XLSX file. "
        "The thickness at a reference point and the ETDRS-like areas around a fovea point are optional."
    )
    parser.add_argument("-i", "--input", type=str, required=True, help="Input segmentation in TIF or H5 format.")
    parser.add_argument("-z", "--slice", type=int, default=None,
                        help="B-scan to measure in a stack. A file with a single B-scan needs no index.")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output file. The extension, tsv or xlsx, sets the format.")
    parser.add_argument("-v", "--voxel_size", type=float, nargs="+",
                        default=[3.87166976, 5.8814],
                        help="Pixel size in um, as: axial lateral. "
                        "Axial is across the retinal layers, lateral is along them. "
                        "A single value is used for both axes.")
    parser.add_argument("--ref_position", type=float, default=None,
                        help="Initial x position (column) of the reference point for the layer thickness, in pixels.")
    parser.add_argument("--fovea", type=float, default=None,
                        help="x position (column) of the fovea point for the ETDRS-like areas, in pixels.")
    parser.add_argument("--etdrs_grid", type=str, default=None,
                        help="Output TIF file for the ETDRS-like grid.")

    args = parser.parse_args()

    calculate_metrics(
        args.input, args.output, args.voxel_size,
        fovea_position=args.fovea,
        reference_position=args.ref_position,
        etdrs_grid=args.etdrs_grid,
        slice_index=args.slice,
    )


def apply_sam():
    parser = argparse.ArgumentParser(
        description="Segment TIF, H5 or VOL files with OCT-SAM without napari."
    )
    parser.add_argument("-i", "--input", type=str, required=True,
                        help="TIF, H5 or VOL file, or a folder of these files.")
    parser.add_argument("-z", "--slices", nargs="+", type=int, default=None,
                        help="B-scans to segment in a stack. Default: all B-scans.")
    parser.add_argument("-m", "--model", type=str, required=True,
                        help="Path to the OCT-SAM checkpoint.")
    parser.add_argument("-o", "--output", type=str, required=True,
                        help="Output folder.")
    parser.add_argument("--output_extension", type=str, default="tif", choices=["tif", "h5"],
                        help="File extension of the segmentations: 'tif' or 'h5'. Default: tif")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite existing output.")
    parser.add_argument("--no_prompts", action="store_true",
                        help="Do not use the two-phase segmentation with prompts. Use a single phase.")
    parser.add_argument("--postprocess_functions", nargs="+", type=str,
                        default=list(DEFAULT_POSTPROCESS),
                        help="Select and order post-processing functions: 'merge_horizontal', 'filter_thin',"
                        " 'filter_fragments', 'fill_gaps', 'assign_layer_id'."
                        " Use 'no' or 'none' for no post-processing.")

    args = parser.parse_args()

    apply_model_sam_2d(
        input_path=args.input,
        checkpoint_path=args.model,
        save_folder=args.output,
        output_extension=args.output_extension,
        force_overwrite=args.force,
        use_prompts=not args.no_prompts,
        postprocess_functions=args.postprocess_functions,
        slices=args.slices,
    )


def apply_nnunet():
    parser = argparse.ArgumentParser(
        description="Segment a TIF, H5 or VOL file, or a folder of these files, with nnU-Net. "
        "The segmentations are TIF files."
    )
    parser.add_argument("-i", "--input", type=str, required=True,
                        help="TIF, H5 or VOL file, or a folder of these files.")
    parser.add_argument("-o", "--output", type=str, required=True,
                        help="Segmentation TIF file for a file input. Output folder for a folder input.")
    parser.add_argument("-m", "--env_manager", type=str, default="micromamba",
                        help="Environment manager, e.g. micromamba or conda. Default: micromamba")
    parser.add_argument("-n", "--env_nnunet", type=str, default="nnunet",
                        help="Environment name with nnU-Net installed. Default: nnunet")
    parser.add_argument("-d", "--dataset_id", type=str, default="001",
                        help="nnU-Net dataset ID, zero-padded. Default: 001")
    parser.add_argument("-c", "--configuration", type=str, default="2d",
                        help="nnU-Net configuration (e.g. '2d', '3d_fullres'). Default: 2d")
    parser.add_argument("-f", "--fold", type=int, default=0,
                        help="Fold index for nnU-Net prediction. Default: 0")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "mps"],
                        help="Compute device for nnU-Net. Default: cpu")
    parser.add_argument("-tr", "--trainer", type=str, default="nnUNetTrainer",
                        help="nnU-Net trainer class of the model, e.g. nnUNetTrainer_250epochs. "
                        "Default: nnUNetTrainer")

    args = parser.parse_args()
    apply_model_nnunet(
        input_path=args.input,
        output_path=args.output,
        env_manager=args.env_manager,
        env_nnunet=args.env_nnunet,
        dataset_id=args.dataset_id,
        configuration=args.configuration,
        fold=args.fold,
        device=args.device,
        trainer=args.trainer,
    )


def retrain_nnunet():
    parser = argparse.ArgumentParser(
        description="Fine-tune an nnU-Net model on corrected labels. "
        "The new model has the label IDs of the pretrained model."
    )
    parser.add_argument("-i", "--input", type=str, required=True,
                        help="Folder with the TIF, H5 or VOL files.")
    parser.add_argument("-l", "--labels", type=str, required=True,
                        help="Folder with the corrected labels in TIF or H5 format. The label IDs must be "
                        "label IDs of the pretrained model. For a binary model, every label ID above 0 is foreground.")
    parser.add_argument("-p", "--pretrained_id", type=str, required=True,
                        help="nnU-Net dataset ID of the pretrained model, e.g. 013.")
    parser.add_argument("-d", "--dataset_id", type=str, required=True,
                        help="nnU-Net dataset ID of the new model. The ID must not exist.")
    parser.add_argument("-m", "--env_manager", type=str, default="micromamba",
                        help="Environment manager, e.g. micromamba or conda. Default: micromamba")
    parser.add_argument("-n", "--env_nnunet", type=str, default="nnunet",
                        help="Environment name with nnU-Net installed. Default: nnunet")
    parser.add_argument("-c", "--configuration", type=str, default="2d",
                        help="nnU-Net configuration. Default: 2d")
    parser.add_argument("-f", "--fold", type=int, default=0,
                        help="Fold of the pretrained model and of the new model. Default: 0")
    parser.add_argument("--device", type=str, default="cuda", choices=["cpu", "cuda", "mps"],
                        help="Compute device for nnU-Net. Default: cuda")
    parser.add_argument("-tr", "--trainer", type=str, default="nnUNetTrainer",
                        help="nnU-Net trainer class, e.g. nnUNetTrainer_250epochs for 250 instead of 1000 epochs. "
                        "Default: nnUNetTrainer")
    parser.add_argument("--label_key", type=str, default="edit_v3",
                        help="Key of the label under 'labels/' in H5 files. Default: edit_v3")

    args = parser.parse_args()
    retrain_model_nnunet(
        input_dir=args.input,
        label_dir=args.labels,
        pretrained_id=args.pretrained_id,
        dataset_id=args.dataset_id,
        env_manager=args.env_manager,
        env_nnunet=args.env_nnunet,
        configuration=args.configuration,
        fold=args.fold,
        device=args.device,
        trainer=args.trainer,
        label_key=args.label_key,
    )


def eval_segmentation():
    parser = argparse.ArgumentParser(
        description="Compare segmentations with labels: precision, recall, F1 score, symmetric best Dice score. "
        "The folder with the labels has H5 files. The folder with the segmentations has TIF files."
    )
    parser.add_argument("-d", "--data_dir", type=str, required=True,
                        help="Folder with the B-scans and labels in H5 files.")
    parser.add_argument("-s", "--seg_dir", type=str, required=True,
                        help="Folder with the segmentations in TIF files.")
    parser.add_argument("--nnunet", action="store_true",
                        help="Expect the file names of the nnU-Net segmentations.")
    parser.add_argument("--label_key", type=str, default="original",
                        help="Key of the label under 'labels/' in H5 files. Default: original")
    parser.add_argument("--json", type=str, default=None,
                        help="Output JSON file for the scores.")

    args = parser.parse_args()

    eval_segmentation_2d(
        args.data_dir,
        args.seg_dir,
        check_nnunet=args.nnunet,
        label_key=args.label_key,
        json_file=args.json,
    )


def export_annotations():
    parser = argparse.ArgumentParser(
        description="Export a B-scan and its segmentation as an ImageJ TIF or an RGB overlay. "
        "Others can review the result without napari."
    )
    parser.add_argument("-i", "--img", required=True, help="TIF, H5 or VOL file with the B-scans.")
    parser.add_argument("-s", "--seg", required=True, help="Segmentation file in TIF or H5 format.")
    parser.add_argument("-o", "--output", required=True,
                        help="Output file. A TIF holds a whole stack, a PNG only a single B-scan.")
    parser.add_argument("-z", "--slices", nargs="+", type=int, default=None,
                        help="B-scans to export in a stack. Default: all B-scans.")
    parser.add_argument("--mode", type=str, default="composite", choices=["composite", "rgb"],
                        help="'composite' writes a two-channel ImageJ TIF in which the segmentation can be "
                        "switched off. 'rgb' writes a flat overlay for any image viewer.")
    parser.add_argument(
        "--color_style", type=str, default="custom", choices=["default", "custom"],
        help="Label color scheme for the 'rgb' mode: 'default' or 'custom'.",
    )

    args = parser.parse_args()

    export_overlay(
        image_path=args.img,
        segmentation_path=args.seg,
        output_path=args.output,
        mode=args.mode,
        color_style=args.color_style,
        slices=args.slices,
    )


def measure():
    parser = argparse.ArgumentParser(
        description="Measure a B-scan and its segmentation in napari."
    )
    parser.add_argument("-i", "--img", required=True, help="TIF, H5 or VOL file with the B-scan.")
    parser.add_argument("-s", "--seg", required=True, help="Segmentation file in TIF or H5 format.")
    parser.add_argument("-o", "--output", required=True, help="Output folder.")
    parser.add_argument("-z", "--slice", type=int, default=0,
                        help="B-scan to measure in a stack. Default: the first B-scan.")
    parser.add_argument("--ref_position", type=int, default=None,
                        help="Initial x position (column) of the reference point for the layer thickness, in pixels.")
    parser.add_argument(
        "--more_info", action="store_true",
        help="Display additional information (length, max_thickness, min_thickness, etc.) in the measurement table.",
    )
    parser.add_argument(
        "--color_style", type=str, default="custom", choices=["default", "custom", "random", "check"],
        help="Label color scheme for napari: 'default', 'custom', 'random' or 'check'.",
    )

    args = parser.parse_args()

    run_measurement_only(
        image_path=args.img,
        segmentation_path=args.seg,
        output_folder=args.output,
        ref_position=args.ref_position,
        more_info=args.more_info,
        slice_index=args.slice,
        color_style=args.color_style,
    )


def measure_binary():
    parser = argparse.ArgumentParser(
        description="Measure the retinal thickness of binary segmentations. Write an XLSX file. "
        "The file has one row for each B-scan, with the mean, standard deviation, median, "
        "minimum and maximum thickness."
    )
    parser.add_argument("-i", "--img", required=True,
                        help="TIF file with a B-scan, or a folder of these files.")
    parser.add_argument("-s", "--seg", required=True,
                        help="Segmentation TIF file, or a folder of segmentation TIF files with the file names "
                        "of the B-scans. Every label ID above 0 is retina.")
    parser.add_argument("-o", "--output", required=True,
                        help="Output XLSX file. If the file exists, the rows of the measured B-scans are "
                        "replaced and all other rows stay.")
    parser.add_argument("-a", "--axial_size", type=float, default=VOXEL_SIZE[1],
                        help=f"Axial pixel size in um, across the retina. Default: {VOXEL_SIZE[1]}")

    args = parser.parse_args()

    measure_binary_thickness(
        image_path=args.img,
        label_path=args.seg,
        output_path=args.output,
        axial_size=args.axial_size,
    )


def open_labels():
    parser = argparse.ArgumentParser(
        description="Show segmentations in napari with the layer colors."
    )
    parser.add_argument(
        "files", nargs="+",
        help="Segmentation files in TIF or H5 format.",
    )
    parser.add_argument(
        "-i", "--image", type=str, default=None,
        help="TIF, H5 or VOL file with the B-scan, shown under the segmentations.",
    )
    parser.add_argument(
        "--color_style", type=str, default="custom", choices=["default", "custom", "random", "check"],
        help="Initial label color scheme: 'default', 'custom', 'random' or 'check'.",
    )
    parser.add_argument(
        "--slice", type=int, default=0,
        help="B-scan to show in a stack. Default: 0.",
    )

    args = parser.parse_args()
    colormap = get_layer_colormap(args.color_style)

    viewer = napari.Viewer()

    if args.image is not None:
        viewer.add_image(read_bscan(args.image, args.slice), name=args.image)

    for filepath in args.files:
        data = read_bscan(filepath, args.slice, SEGMENTATION_KEYS)
        if not np.issubdtype(data.dtype, np.integer):
            data = data.astype(np.uint32)

        layer = viewer.add_labels(data, name=filepath)
        if colormap is not None:
            layer.colormap = colormap

    widget = ColormapWidget(viewer)
    viewer.window.add_dock_widget(widget, name="Label Color Map", area="right")

    napari.run()


def convert_vol():
    parser = argparse.ArgumentParser(
        description="Convert Heidelberg Heyex VOL files into TIF stacks (z, y, x)."
    )
    parser.add_argument("-i", "--input", required=True, help="VOL file, or a folder of VOL files.")
    parser.add_argument("-o", "--output", required=True,
                        help="Output TIF file (.tif or .tiff) for a VOL file. Any other path is an output folder.")

    args = parser.parse_args()

    convert_vol_to_tif(input_path=args.input, output_path=args.output)
