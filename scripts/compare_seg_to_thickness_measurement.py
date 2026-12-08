import argparse

from oct_tools.analysis.eval_thickness_measurement import eval_thickness_nnunet_multi


def main():
    parser = argparse.ArgumentParser(
        description="Compare nnU-Net segmentations with manual layer thickness measurements."
    )

    parser.add_argument("-m", "--measurement", type=str, required=True,
                        help="JSON file with the manual layer thicknesses.")
    parser.add_argument("-i", "--nnunet_dir", type=str, required=True,
                        help="Folder with the NIfTI segmentations of nnU-Net.")
    parser.add_argument("-o", "--output", type=str, required=True,
                        help="Output JSON file with the errors.")

    args = parser.parse_args()

    eval_thickness_nnunet_multi(
        args.measurement,
        args.nnunet_dir,
        args.output,
    )


if __name__ == "__main__":
    main()
