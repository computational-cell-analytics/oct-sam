import argparse
import os
from glob import glob

import h5py

from oct_tools.data.data_processing import find_used_patients
from oct_tools.data.data_reader import read_bscan

PATIENT_USAGE = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "doc", "patient_usage.tsv")
)


def main():
    parser = argparse.ArgumentParser(
        description="Convert the annotations of a training cycle or a test set into H5 files with the keys 'image' "
        "and 'labels/original'. Each annotation '<name>_committed_objects.tif' needs the B-scan '<name>.tif'. "
        "The script prints the earlier uses of each patient from doc/patient_usage.tsv."
    )
    parser.add_argument("-i", "--input", required=True, help="Input folder with the B-scans and the annotations.")
    parser.add_argument("-o", "--output", required=True, help="Output folder.")
    parser.add_argument(
        "--test", action="store_true",
        help="The output is test data. Stop before the first write if a B-scan belongs to a patient with the use "
        "'train_val' in doc/patient_usage.tsv."
    )

    args = parser.parse_args()

    label_paths = sorted(glob(os.path.join(args.input, "*_committed_objects.tif")))
    if not label_paths:
        raise ValueError(f"{args.input} has no files '*_committed_objects.tif'.")
    names = [os.path.basename(path)[:-len("_committed_objects.tif")] for path in label_paths]

    used = find_used_patients(names, PATIENT_USAGE)
    for name, uses in used.items():
        print(f"{name}: earlier uses of the patient in doc/patient_usage.tsv: {', '.join(sorted(uses))}")
    leaked = [name for name, uses in used.items() if "train_val" in uses]
    if args.test and leaked:
        raise ValueError(
            f"These B-scans belong to patients of the training or validation data: {', '.join(leaked)}. "
            "Test data from these patients leaks. Remove them or select other patients."
        )
    os.makedirs(args.output, exist_ok=True)

    for label_path, name in zip(label_paths, names):
        image_path = label_path[:-len("_committed_objects.tif")] + ".tif"
        output_path = os.path.join(args.output, f"{name}.h5")
        # Later steps add the edited labels to the same file, so the script does not replace it.
        if os.path.exists(output_path):
            print(f"Skipping {output_path}. The file exists.")
            continue
        with h5py.File(output_path, "w") as f:
            f.create_dataset("image", data=read_bscan(image_path), compression="gzip")
            f.create_dataset("labels/original", data=read_bscan(label_path), compression="gzip")


if __name__ == "__main__":
    main()
