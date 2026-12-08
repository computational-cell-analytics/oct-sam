import argparse
import os
from typing import List

from micro_sam.util import get_sam_model
from micro_sam.evaluation.inference import run_inference_with_iterative_prompting
from micro_sam.evaluation.evaluation import run_evaluation_for_iterative_prompting
from oct_tools.analysis.eval_iterative_prompting import create_individual_tif_data


def _run_iterative_prompting(
    output_folder: str,
    predictor,
    start_with_box_prompt: bool,
    image_paths: List[str],
    gt_paths: List[str],
    use_masks: bool = False,
):
    """Run iterative prompting for B-scans and their labels.

    Args:
        output_folder: Output folder for the results and the embeddings.
        predictor: SamPredictor with the loaded checkpoint.
        start_with_box_prompt: Start with a box prompt. Otherwise, start with a point prompt.
        image_paths: Ordered B-scan files.
        gt_paths: Ordered label files.
        use_masks: Use the previous segmentation as a mask prompt.
    """
    prediction_root = os.path.join(
        output_folder, "start_with_box" if start_with_box_prompt else "start_with_point"
    )
    embedding_folder = os.path.join(output_folder, "embeddings")
    run_inference_with_iterative_prompting(
        predictor=predictor,
        image_paths=image_paths,
        gt_paths=gt_paths,
        embedding_dir=embedding_folder,
        prediction_dir=prediction_root,
        start_with_box_prompt=start_with_box_prompt,
        use_masks=use_masks
    )
    return prediction_root


def _evaluate_iterative_prompting(prediction_root, start_with_box_prompt, exp_folder, gt_paths):
    run_evaluation_for_iterative_prompting(
        gt_paths=gt_paths,
        prediction_root=prediction_root,
        experiment_folder=exp_folder,
        start_with_box_prompt=start_with_box_prompt,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate iterative prompting with OCT-SAM for each retinal layer."
    )
    parser.add_argument("-i", "--image_dir", type=str, required=True,
                        help="Folder with the B-scans in TIF format, in one subfolder for each label ID.")
    parser.add_argument("-l", "--label_dir", type=str, required=True,
                        help="Folder with the labels in TIF format, in one subfolder for each label ID.")

    parser.add_argument("-d", "--data_dir", type=str, default=None,
                        help="Folder with H5 files. The keys are 'image' and 'labels/edit_v3'. "
                        "The script writes the TIF files for the B-scan and label folders from them.")

    parser.add_argument("-m", "--model", type=str, default="vit_b", help="SAM model type. Default: vit_b.")
    parser.add_argument("-c", "--checkpoint", type=str, required=True, help="Path to the OCT-SAM checkpoint.")
    parser.add_argument("-o", "--output_folder", type=str, help="Output folder for the results.")
    parser.add_argument("--box", action="store_true", help="Start with a box prompt.")

    args = parser.parse_args()

    if args.data_dir is not None:
        create_individual_tif_data(args.data_dir, args.image_dir, args.label_dir)

    start_with_box_prompt = args.box  # Start with a box prompt instead of a point prompt

    # Get the predictor for the segmentation
    predictor = get_sam_model(model_type=args.model, checkpoint_path=args.checkpoint)
    output_main = args.output_folder

    # Label IDs to evaluate
    label_ids = [i for i in range(1, 8)]

    for label in label_ids:
        image_tmp = os.path.join(args.image_dir, str(label))
        label_tmp = os.path.join(args.label_dir, str(label))
        output_folder = os.path.join(output_main, str(label))

        image_paths = [entry.path for entry in os.scandir(image_tmp) if entry.name.lower().endswith(".tif")]
        gt_paths = [entry.path for entry in os.scandir(label_tmp) if entry.name.lower().endswith(".tif")]
        image_paths.sort()
        gt_paths.sort()

        prediction_root = _run_iterative_prompting(
            output_folder=output_folder,
            predictor=predictor,
            start_with_box_prompt=start_with_box_prompt,
            image_paths=image_paths,
            gt_paths=gt_paths,
        )
        _evaluate_iterative_prompting(prediction_root, start_with_box_prompt, output_folder, gt_paths)


if __name__ == "__main__":
    main()
