import argparse
import os
from glob import glob

import torch_em
from micro_sam.training import train_sam_for_configuration

from oct_tools.training.train_utils import raw_trafo, export_model


def _get_loaders(train_dir, val_dir, patch_shape, batch_size):
    image_key = "image"
    label_key = "labels/edit_v3"

    train_paths = sorted(glob(os.path.join(train_dir, "*.h5")))
    val_paths = sorted(glob(os.path.join(val_dir, "*.h5")))

    print("Initialize data loaders with:")
    print(len(train_paths), "training B-scans.")
    print(len(val_paths), "validation B-scans.")

    label_transform = torch_em.transform.label.PerObjectDistanceTransform(
        distances=True,
        boundary_distances=True,
        directed_distances=False,
        foreground=True,
        instances=True,
        min_size=25,
    )

    train_loader = torch_em.default_segmentation_loader(
        train_paths, image_key, train_paths, label_key,
        batch_size=batch_size, patch_shape=patch_shape,
        label_transform=label_transform, is_seg_dataset=True,
        n_samples=100 * batch_size, raw_transform=raw_trafo,
    )
    val_loader = torch_em.default_segmentation_loader(
        val_paths, image_key, val_paths, label_key,
        batch_size=batch_size, patch_shape=patch_shape,
        label_transform=label_transform, is_seg_dataset=True,
        n_samples=2 * batch_size, raw_transform=raw_trafo,
    )
    return train_loader, val_loader


def finetune_oct_sam(
    train_dir,
    val_dir,
    model_name,
    checkpoint_path,
):
    patch_shape = (384, 992)
    model_type = "vit_b"
    train_loader, val_loader = _get_loaders(train_dir, val_dir, patch_shape, batch_size=1)

    train_sam_for_configuration(
        name=model_name, train_loader=train_loader, val_loader=val_loader,
        configuration="V100", with_segmentation_decoder=True,
        model_type=model_type, checkpoint_path=checkpoint_path,
        verify_n_labels_in_loader=5, early_stopping=30,
        n_epochs=250,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune OCT-SAM on the UMG-RP dataset."
    )
    parser.add_argument("-t", "--train_dir", type=str, required=True,
                        help="Folder with the H5 files for training.")
    parser.add_argument("-v", "--val_dir", type=str, required=True,
                        help="Folder with the H5 files for validation.")
    parser.add_argument("-m", "--model", type=str, required=True,
                        help="Name of the new fine-tuned model.")
    parser.add_argument("-c", "--checkpoint", type=str, required=True,
                        help="Checkpoint of the pretrained model.")

    args = parser.parse_args()
    finetune_oct_sam(
        args.train_dir,
        args.val_dir,
        model_name=args.model,
        checkpoint_path=args.checkpoint,
    )
    export_model(args.model)


if __name__ == "__main__":
    main()
