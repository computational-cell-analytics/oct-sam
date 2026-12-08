import argparse
import os
from typing import List

from elf.evaluation import matching
from elf.evaluation.dice import symmetric_best_dice_score
from oct_tools.segmentation.apply_oct_sam import apply_model_sam_2d, calc_accuracy
from oct_tools.data.data_reader import read_bscan


def eval_model_sam(
    input_path: str,
    checkpoint_path: str,
    save_folder: str,
    output_extension: str = "tif",
    force_overwrite: bool = False,
    view: bool = False,
    use_prompts: bool = True,
    postprocess: bool = False,
    postprocess_functions: List[str] = ["merge_horizontal", "filter_thin"],
    label_key: str = "original",
):
    """Evaluate OCT-SAM on B-scans.
    1) Segment the B-scans with OCT-SAM.
    2) Compare the segmentations with the labels. This needs H5 input files.
    3) Optional: Show the results in napari.
    """
    # 1 - Segment the B-scans with OCT-SAM
    apply_model_sam_2d(input_path, checkpoint_path=checkpoint_path, save_folder=save_folder,
                       output_extension=output_extension,
                       postprocess_functions=postprocess_functions if postprocess else ["none"],
                       force_overwrite=force_overwrite,
                       use_prompts=use_prompts)

    # Gather the segmentations
    if os.path.isdir(input_path):
        h5_paths = sorted(entry.path for entry in os.scandir(input_path) if entry.name.lower().endswith(".h5"))
    elif input_path.lower().endswith(".h5"):
        h5_paths = [input_path]
    else:
        h5_paths = []
    if not h5_paths:
        print("Evaluation needs labels from H5 input files. No H5 input found.")
        return

    names = [os.path.splitext(os.path.basename(h5_path))[0] for h5_path in h5_paths]
    seg_paths = [os.path.join(save_folder, f"{name}.{output_extension}") for name in names]
    segmentations = [read_bscan(seg_path, keys=("segmentation",)) for seg_path in seg_paths]

    # 2 - Compare the segmentations with the labels
    images = [read_bscan(p) for p in h5_paths]
    labels = [read_bscan(p, keys=(f"labels/{label_key}",)) for p in h5_paths]
    calc_accuracy(labels, segmentations, names)

    # 3 - Show the results in napari
    if view:
        import napari
        for (image, label, seg, name) in zip(images, labels, segmentations, names):
            v = napari.Viewer()
            metrics = matching(seg, label)
            symm_dice = symmetric_best_dice_score(seg, label)

            msg = f"B-scan {name}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}"
            msg += f", DICE={symm_dice:.3f}"
            v.title = msg
            v.add_image(image)
            v.add_labels(label)
            v.add_labels(seg)
            napari.run()


def main():
    parser = argparse.ArgumentParser(
        description="Segment B-scans with OCT-SAM and compare the segmentations with the labels of the H5 files."
    )
    parser.add_argument("-i", "--input", type=str, required=True,
                        help="H5, TIF or VOL file, or a folder of these files. The comparison needs H5 files.")
    parser.add_argument("-m", "--model", type=str, required=True, help="Path to the OCT-SAM checkpoint.")

    # Arguments for the output
    parser.add_argument("-o", "--output", type=str, required=True, help="Output folder.")
    parser.add_argument("--output_extension", type=str, default="tif",
                        help="File extension of the segmentations: 'tif' or 'h5'. Default: tif")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite existing segmentations.")

    # Arguments for the post-processing
    parser.add_argument("--no_prompts", action="store_true",
                        help="Do not use the two-phase segmentation with prompts. Use a single phase.")
    parser.add_argument("--postprocess", action="store_true",
                        help="Apply the functions of --postprocess_functions. Without it, no post-processing runs.")
    parser.add_argument("--postprocess_functions", nargs="+", type=str,
                        default=["merge_horizontal", "filter_thin"],
                        help="Select and order post-processing functions: 'merge_horizontal', 'filter_thin', "
                        "'filter_fragments', 'fill_gaps' and 'assign_layer_id'. "
                        "Default: 'merge_horizontal' 'filter_thin'.")

    # Arguments for the evaluation
    parser.add_argument("--label_key", type=str, default="original",
                        help="Key of the label under 'labels/' in H5 files. Default: original")
    parser.add_argument("--view", action="store_true",
                        help="Show the B-scan, the label and the segmentation in napari.")

    args = parser.parse_args()

    eval_model_sam(
        input_path=args.input,
        checkpoint_path=args.model,
        save_folder=args.output,
        output_extension=args.output_extension,
        force_overwrite=args.force,
        view=args.view,
        use_prompts=not args.no_prompts,
        postprocess=args.postprocess,
        postprocess_functions=args.postprocess_functions,
        label_key=args.label_key,
    )


if __name__ == "__main__":
    main()
