import json
import os
import shutil
import subprocess
import tempfile
from glob import glob
from typing import Union

import torch

from oct_tools.segmentation.apply_nnunet import convert_to_nnunet_format


def _create_dataset(image_dir: str, label_dir: str, dataset_dir: str, pretrained_json: dict, label_key: str) -> int:
    images_tr = os.path.join(dataset_dir, "imagesTr")
    labels_tr = os.path.join(dataset_dir, "labelsTr")
    convert_to_nnunet_format(image_dir, images_tr)
    convert_to_nnunet_format(
        label_dir, labels_tr,
        keys=(f"labels/{label_key}",),
        label_ids=sorted(pretrained_json["labels"].values()),
    )

    cases = {f[:-len(".nii.gz")] for f in os.listdir(labels_tr)}
    images = {f[:-len("_0000.nii.gz")]: f for f in os.listdir(images_tr)}
    orphans = cases - images.keys()
    if orphans:
        raise ValueError(f"Labels without an image in {image_dir}: {sorted(orphans)}")
    # The annotation can stop at any B-scan. Only the B-scans with a corrected label are training data.
    for case in images.keys() - cases:
        os.remove(os.path.join(images_tr, images[case]))

    dataset_json = {
        "channel_names": pretrained_json["channel_names"],
        "labels": pretrained_json["labels"],
        "numTraining": len(cases),
        "file_ending": ".nii.gz",
    }
    with open(os.path.join(dataset_dir, "dataset.json"), "w") as f:
        json.dump(dataset_json, f, indent="\t")
    return len(cases)


def retrain_model_nnunet(
    input_dir: str,
    label_dir: str,
    pretrained_id: str,
    dataset_id: str,
    env_manager: str = "micromamba",
    env_nnunet: str = "nnunet",
    configuration: str = "2d",
    fold: Union[int, str] = 0,
    device: str = "cuda",
    trainer: str = "nnUNetTrainer",
    label_key: str = "edit_v3",
) -> None:
    """Fine-tune an nnU-Net model on corrected labels.

    The function creates the nnU-Net dataset `dataset_id` in nnUNet_raw from all B-scans that have a label.
    It preprocesses the dataset with the plans of the pretrained model, and runs nnUNetv2_train with the
    pretrained weights. The new model has the label IDs of the pretrained model. nnU-Net reads and
    writes the folders in the environment variables nnUNet_raw, nnUNet_preprocessed and nnUNet_results.
    If a folder of `dataset_id` exists, the function raises a ValueError that lists the folders. It writes no data.

    Args:
        input_dir: Folder with the TIF, H5 or VOL files.
        label_dir: Folder with the corrected labels in TIF or H5 format. The label IDs must be label IDs of
            the pretrained model. For a binary model, every label ID above 0 is foreground.
        pretrained_id: nnU-Net dataset ID of the pretrained model (e.g. "013").
        dataset_id: nnU-Net dataset ID of the new model. It must not exist.
        env_manager: Environment manager, e.g. "micromamba" or "conda".
        env_nnunet: Environment name with nnU-Net installed.
        configuration: nnU-Net configuration (e.g. "2d").
        fold: Fold index of the pretrained model and of the new model.
        device: Compute device ("cpu", "cuda", "mps").
        trainer: nnU-Net trainer class of the new model, e.g. "nnUNetTrainer_250epochs".
        label_key: Key of the label under `labels/` in H5 files.
    """
    env_vars = ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
    missing = [v for v in env_vars if v not in os.environ]
    if missing:
        raise RuntimeError(f"Set the environment variables {', '.join(missing)}. See doc/mouse.md.")
    raw, preprocessed, results = (os.environ[v] for v in env_vars)

    prefix = f"Dataset{int(dataset_id):03d}_"
    existing = [path for root in (raw, preprocessed, results) for path in glob(os.path.join(root, prefix + "*"))]
    if existing:
        raise ValueError(
            f"The dataset ID {dataset_id} is in use, or a previous run with this ID was interrupted.\n"
            "Choose another ID, or delete these folders to use the ID again. "
            "A folder in nnUNet_results can contain a trained model.\n  " + "\n  ".join(existing)
        )

    # The trainer of the pretrained model can differ from the new trainer.
    pretrained = glob(os.path.join(
        results, f"Dataset{int(pretrained_id):03d}_*", f"*__nnUNetPlans__{configuration}"
    ))
    if len(pretrained) != 1:
        raise FileNotFoundError(
            f"Expected one '{configuration}' model of dataset {pretrained_id} in {results}, found {pretrained}."
        )
    checkpoint = os.path.join(pretrained[0], f"fold_{fold}", "checkpoint_final.pth")
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"Missing pretrained weights: {checkpoint}")
    # nnU-Net loads pretrained weights without map_location. A CUDA checkpoint then fails on the CPU or MPS.
    weights = torch.load(checkpoint, map_location="cpu", weights_only=False)["network_weights"]
    with open(os.path.join(pretrained[0], "dataset.json")) as f:
        pretrained_json = json.load(f)

    dataset_name = f"{prefix}OCT-2d-retrain-{int(pretrained_id):03d}"
    with tempfile.TemporaryDirectory() as workdir:
        dataset_dir = os.path.join(workdir, dataset_name)
        n_cases = _create_dataset(input_dir, label_dir, dataset_dir, pretrained_json, label_key)
        if n_cases < 5:
            raise ValueError(f"nnU-Net needs at least 5 labels for its 5-fold split, found {n_cases} in {label_dir}.")
        shutil.copytree(dataset_dir, os.path.join(raw, dataset_name))

    def run_nnunet(*args):
        subprocess.run([env_manager, "run", "-n", env_nnunet, *args], check=True)

    run_nnunet("nnUNetv2_plan_and_preprocess", "-d", dataset_id, "--verify_dataset_integrity", "--no_pp")

    # Pretrained weights load only into the same network architecture, so the new dataset uses the pretrained plans.
    with open(os.path.join(pretrained[0], "plans.json")) as f:
        plans = json.load(f)
    plans["dataset_name"] = dataset_name
    with open(os.path.join(preprocessed, dataset_name, "nnUNetPlans.json"), "w") as f:
        json.dump(plans, f, indent="\t")

    run_nnunet("nnUNetv2_preprocess", "-d", dataset_id, "-c", configuration)
    pretrained_weights = os.path.join(preprocessed, dataset_name, "pretrained_weights.pth")
    torch.save({"network_weights": weights}, pretrained_weights)

    run_nnunet(
        "nnUNetv2_train", dataset_id, configuration, str(fold),
        "-tr", trainer,
        "-pretrained_weights", pretrained_weights,
        "-device", device,
    )
    print("Model folder:", os.path.join(results, dataset_name, f"{trainer}__nnUNetPlans__{configuration}"))
