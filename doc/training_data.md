# Training data

Three datasets were used to train OCT-SAM and nnU-Net.
This page is the reference for the datasets, their layers, their pixel sizes and the train/validation splits.

| Dataset | Subjects | B-scans used | Axial pixel size (µm) | Lateral pixel size (µm) | Access |
|---|---|---|---|---|---|
| HCMS | 35: 14 healthy controls, 21 with multiple sclerosis | 1568 (32 volumes x 49 B-scans) | 3.87 | 5.8 | Public |
| Duke DME | 10 with diabetic macular edema | 110 | 3.87 | 11.33 | Public |
| UMG-RP | 30 with retinitis pigmentosa | 224 | 3.87 | 5.88 | Private |

The data conversion writes these pixel sizes into the NIfTI files for nnU-Net.
The sections below give the slice distance between the B-scans of a volume.

## HCMS: Healthy Control and Multiple Sclerosis

- [Publication](https://doi.org/10.1016/j.dib.2018.12.073), [data](https://medic.rad.jhmi.edu/index.php?title=OCT_Data)
- 35 Heidelberg Spectralis volumes, with 49 B-scans in each volume.
- Each B-scan has 8 annotated layers.
- 3 volumes (MS 14, MS 16, MS 17) are not used, because their control points are missing.
- Pixel size and slice distance (mean and standard deviation):
    - Lateral (between A-scans): 5.8 µm (SD 0.2)
    - Axial (between two pixels in an A-scan): 3.9 µm (SD 0.0)
    - Slice distance (between B-scans): 123.6 µm (SD 3.6)
- Imaging area: approximately 6 x 6 mm²

## Duke DME

- Publication: S. J. Chiu et al., "Kernel regression based segmentation of optical coherence tomography images with diabetic macular edema", Biomedical Optics Express 6(4), 2015, [doi:10.1364/BOE.6.001172](https://doi.org/10.1364/BOE.6.001172)
- [Data](https://people.duke.edu/~sf59/Chiu_BOE_2014_dataset.htm)
- 10 subjects. 11 B-scans of each volume are annotated, so 110 B-scans in total.
- The annotation contains 7 layers and the fluid regions. The conversion uses only the layers of the first manual annotation (`manualLayers1`).
- Pixel size and slice distance:
    - Lateral: 11.07 to 11.59 µm
    - Axial: 3.87 µm
    - Slice distance: 118 to 128 µm

## UMG-RP

- A retrospective cohort of 30 RP patients of the Department of Ophthalmology, University Medical Center Göttingen, from 2019 to 2025.
- 224 B-scans with a manual annotation of the 7 layers.
- The data is private.

Each B-scan is one H5 file with the name `RP<id>_<year>_<eye>_z<slice>.h5`, for example `RP012_2023_OD_z08.h5`.
`doc/name_mapping.tsv` maps the original acquisition names to these names.

The H5 file contains these keys:

| Key | Content |
|---|---|
| `image` | The B-scan |
| `labels/original` | The manual annotation |
| `labels/edit_v1` | The label after clean-up, gap filling, and restriction to the image area |
| `labels/edit_v2` | The `edit_v1` steps, then the common label IDs 1-7 |
| `labels/edit_v3` | The same steps as `edit_v2`. This is the label for training. |

`scripts/process_data/convert_annotations.py` writes `image` and `labels/original` from the TIF files of an annotation cycle.
`scripts/process_data/edit_annotations.py -v <version>` writes the `edit_v*` labels.
`scripts/process_data/check_data.py` shows the images and the labels in napari.

The annotation cycles are in these folders:

| Annotation cycle | Folder |
|---|---|
| `annotations_training_cycle_1` | `20251126` |
| `annotations_training_cycle_2` | `20251215` |
| `annotations_training_cycle_3` | `20260105` |

## UMG-RP patients

`doc/patient_usage.tsv` lists the uses of each UMG-RP patient. It has one row for each patient and use.

| Column | Content |
|---|---|
| `patient` | The patient, for example `RP057` |
| `use` | The use, see the next table |
| `volumes` | The volumes as `<year>_<eye>`. For `longitudinal`, the years of the visits only, because the eye is not known. |
| `b_scans` | The number of B-scans |

| Use | Patients | B-scans | Content |
|---|---|---|---|
| `train_val` | 30 | 226 | Training and validation data of the published models and of all splits in `doc/train_splits` |
| `test_20250717` | 11 | 20 | The test set of 2025-07-17 |
| `clinical_validation` | 6 | 30 | The validation of the thickness measurement against manual measurements |
| `longitudinal` | 3 | 9 | The central B-scan of 3 visits of each patient |

- The 226 `train_val` B-scans are the 224 B-scans of this page and the 2 B-scans in `UMG_RP_EXCLUDED`. Only OCT-SAM V1 used these 2 B-scans.
- The splits are per B-scan, not per patient. Thus a patient can be in the training data, in the validation data or in both. For example, RP037 is only in the validation data of `train_splits_iterative_all.json`. One use `train_val` covers both, because the validation data also selects the model.
- 10 of the 11 `test_20250717` patients are also `train_val` patients. 5 test B-scans are also in the training or validation data: `RP020_2024_OD_z20` and `RP023_2022_OD_z10`, `z24`, `z30`, `z40`.
- The `longitudinal` patients RP001 and RP057 are also `train_val` patients. The 2025 visit of RP057 has the same year as the `train_val` volumes `2025_OD` and `2025_OS`. Their central B-scans `RP057_2025_OD_z24` and `RP057_2025_OS_z24` are `train_val` B-scans. If the visit is the same acquisition, the longitudinal B-scan of 2025 is a `train_val` B-scan.

To prevent data leakage:

- Select new test data only from patients that have no `train_val` row.
- Convert the annotations of a test set with `scripts/process_data/convert_annotations.py --test`. The script stops before it writes a file if a B-scan belongs to a `train_val` patient. Without `--test`, the script only prints the uses of the patients.
- After you create a test set, add its patients with the use `test_<date>`. Do not use these patients for training.
- After an annotation cycle for training, add or update the `train_val` rows.

## Mapping to the 7 layers

The models segment 7 layers. The table shows the annotated layers of each dataset for each label ID.

| ID | Layer | HCMS | Duke DME | UMG-RP |
|---|---|---|---|---|
| 1 | RNFL | RNFL | NFL | RNFL |
| 2 | GCIPL | GCL+IPL | GCL-IPL | GCIPL |
| 3 | INL | INL | INL | INL |
| 4 | OPL | OPL | OPL | OPL |
| 5 | ONL | ONL | ONL-ISM (outer nuclear layer and inner segment myeloid) | ONL |
| 6 | EZ | IS + OS (inner and outer photoreceptor segments) | ISE (inner segment ellipsoid) | EZ |
| 7 | RPE | RPE | OS-RPE (outer segment and retinal pigment epithelium) | RPE |

For HCMS, the conversion combines the inner and outer photoreceptor segments into the ellipsoid zone.
With the option `--keep_is_os`, the conversion keeps the 8 HCMS layers. The pretraining of the published OCT-SAM models used the 8 layers.
With the option `--binary`, the conversion merges all layers into the label ID `1`.

## B-scan names

The data conversion gives each B-scan a standard name with the form `<dataset>_<id>_z<slice>`.
nnU-Net and OCT-SAM use the same names.

| Dataset | Standard name | `<id>` |
|---|---|---|
| HCMS | `hcms_hc_01_z00` | `hc` (healthy control) or `ms` (multiple sclerosis), and the subject number |
| Duke DME | `duke_01_z10` | The subject number |
| UMG-RP | `umgrp_012_2023_OD_z08` | The patient number, the year and the eye |

`<slice>` is the index of the B-scan in the volume, with 2 digits.

With the option `--legacy_names`, the conversion writes the names of the earlier conversions:

| Dataset | Legacy nnU-Net name | Legacy H5 name |
|---|---|---|
| HCMS | `oct_11001_000`, with `11` for `hc` and `12` for `ms` | `hc01_spectralis_macula_v1_s1_R_000` |
| Duke DME | `oct_20001010` | `Subject_01_z000` |
| UMG-RP | `oct_30012_2023_OD_008` | `RP012_2023_OD_z08` |

- The split files `train_splits_nnunet_all.json`, `train_splits_iterative_all.json` and `train_splits_n<N>.json` contain the legacy nnU-Net names.
- The pretraining data of the published OCT-SAM models has the legacy H5 names.
- The legacy H5 name of Duke DME counts only the 11 annotated B-scans of a volume. For example, `Subject_01_z000` is B-scan 10 of the volume, with the standard name `duke_01_z10`.
- The UMG-RP H5 files with the labels keep the names `RP<id>_<year>_<eye>_z<slice>.h5`.

`standard_name` in `oct_tools/data/data_processing.py` converts a legacy name to the standard name.
It cannot convert the legacy H5 names of Duke DME.

Do not mix standard names and legacy names in one folder. Otherwise, the folder holds B-scans twice.
The conversion stops if the output folder holds a B-scan with another name.
It also stops if an output H5 file exists and holds other keys than `image` and `masks`, for example the labels of a UMG-RP file.

## Data conversion

- For nnU-Net, see [Convert the data](nnunet_training.md#convert-the-data).
- For OCT-SAM, see [Prepare the data](oct_sam_training.md#prepare-the-data).

## Train and validation splits

The folder `doc/train_splits` contains the splits as JSON files.
Each file contains a list of folds. Each fold has a `train` and a `val` list of B-scan names.

| File | Content |
|---|---|
| `train_splits_nnunet_all.json` | 5 folds of all 1902 B-scans of the three datasets. Folds 0 and 1: 1521 for training, 381 for validation. Folds 2 to 4: 1522 and 380. |
| `train_splits_iterative_all.json` | The 224 UMG-RP B-scans: 179 for training, 45 for validation |
| `train_splits_n<N>.json` | `<N>` UMG-RP B-scans for training and the same 10 B-scans for validation. Legacy nnU-Net names. |
| `train_splits_sam_n<N>.json` | The same splits as `train_splits_n<N>.json`, with the names of the UMG-RP H5 files |

`<N>` is 001, 005, 010, 025, 050 or 100.
`scripts/process_data/split_data.py` finds a B-scan by its standard name or by its legacy name.
Thus each split file works with data that has standard names or legacy names.
`create_train_val_splits_for_finetuning` in `oct_tools/data/data_processing.py` made the `n<N>` files from `train_splits_iterative_all.json`.
