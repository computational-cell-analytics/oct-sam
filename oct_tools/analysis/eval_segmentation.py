import json
import os
from typing import Optional

import nibabel as nib
import numpy as np

from elf.evaluation import matching
from elf.evaluation.dice import symmetric_best_dice_score

from oct_tools.data.data_reader import SEGMENTATION_KEYS, read_bscan


def eval_segmentation_2d(
    data_dir: str,
    seg_dir: str,
    output_extension: str = "tif",
    check_nnunet: bool = False,
    label_key: str = "original",
    json_file: Optional[str] = None,
):
    """Compare segmentations with labels.
    For each H5 file in the data folder, the function reads the segmentation with the same name
    from the segmentation folder and compares it with the label of the H5 file.

    Args:
        data_dir: Folder with the B-scans and labels in H5 files.
        seg_dir: Folder with the segmentations in TIF, NIfTI or another format.
        output_extension: File extension of the segmentations.
        check_nnunet: Expect the nnU-Net file names `oct_<name>.nii.gz`. This sets the extension to nii.gz.
        label_key: Key of the label under "labels/" in the H5 files.
        json_file: JSON file for the scores of each B-scan.
    """
    data_paths = [entry.path for entry in os.scandir(data_dir) if entry.name.lower().endswith(".h5")]
    data_paths.sort()
    labels = [read_bscan(p, keys=(f"labels/{label_key}",)) for p in data_paths]
    data_names = [os.path.splitext(os.path.basename(data_path))[0] for data_path in data_paths]

    segmentations = []
    # Find the matching segmentations
    if check_nnunet:
        output_extension = "nii.gz"
        for basename in data_names:
            # nnU-Net file name
            seg_path = os.path.join(seg_dir, f"oct_{basename}.{output_extension}")
            nib_data = nib.load(seg_path)
            seg = nib_data.get_fdata()
            seg = np.array(seg).astype("int64")
            segmentations.append(seg)

    else:
        for basename in data_names:
            seg_path = os.path.join(seg_dir, f"{basename}.{output_extension}")
            seg = read_bscan(seg_path, keys=SEGMENTATION_KEYS)
            segmentations.append(seg)

    precisions = []
    recalls = []
    f1s = []
    symm_dice_scores = []
    dict_list = []

    for (label, seg, basename) in zip(labels, segmentations, data_names):
        single_dict = {}
        single_dict["name"] = basename
        metrics = matching(seg, label)
        symm_dice = symmetric_best_dice_score(seg, label)

        msg = f"{basename}: P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}"
        msg += f", DICE={symm_dice:.3f}"

        single_dict["precision"] = metrics['precision']
        single_dict["recall"] = metrics['recall']
        single_dict["f1"] = metrics['f1']

        print(msg)
        precisions.append(metrics["precision"])
        recalls.append(metrics["recall"])
        f1s.append(metrics["f1"])
        symm_dice_scores.append(symm_dice)
        dict_list.append(single_dict)

    precision = np.round(np.mean(precisions), 3)
    recall = np.round(np.mean(recalls), 3)
    f1 = np.round(np.mean(f1s), 3)
    symm_dice_score = np.round(np.mean(symm_dice_scores), 3)

    print("Overall precision:", precision)
    print("Overall recall:", recall)
    print("Overall f1-score:", f1)
    print("Overall symm-dice:", symm_dice_score)

    if json_file is not None:
        with open(json_file, "w") as f:
            json.dump(dict_list, f, indent='\t', separators=(',', ': '))
