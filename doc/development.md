# Development

This page is for developers of the `oct_tools` package.
For the installation, see [README.md](../README.md#installation). `pip install -e .` installs the package in editable mode, so a code change has an effect immediately.

## Tests and lint

```bash
python -m unittest discover -s test -v
flake8 .
```

- Use `discover`. The standard library also has a package `test`, so `python -m unittest test.test_x` imports the wrong package.
- The tests make small synthetic B-scans in memory. They do not need data from the cluster, and they run without a display.
- GitHub Actions runs `flake8 .` and the tests on Linux, macOS and Windows for each pull request and each push to `master` (`.github/workflows/test.yaml`).
- For behavior that the tests do not cover, run the command on real data and check the result in napari.

## Package layout

```
oct_tools/
├── cli.py                            # Entry points of all commands
├── layer_information.py              # Layer names, label IDs 1-7, napari color maps
├── version.py
├── analysis/                         # Evaluation
│   ├── eval_segmentation.py          # Precision, recall, F1 score and symmetric best Dice score
│   ├── eval_iterative_prompting.py   # Iterative-prompting experiments
│   └── eval_thickness_measurement.py # Thickness against manual measurements
├── data/                             # Data input, output and training-data preparation
│   ├── data_reader.py                # Reader for all TIF, H5 and VOL input
│   ├── heyex_vol.py                  # Heidelberg Heyex VOL reader, VOL -> TIF (oct_tools.convert_vol)
│   ├── data_processing.py            # Training data: dataset readers, nnU-Net and H5 output, splits
│   ├── refine_annotations.py         # Clean-up of manual annotations, label IDs, binarization
│   └── export_overlay.py             # ImageJ TIF or RGB overlay (oct_tools.export_annotations)
├── segmentation/                     # Inference
│   ├── apply_oct_sam.py              # Batch OCT-SAM inference
│   ├── precompute_segmentation.py    # SAM prompt derivation, batched inference, mask NMS
│   ├── interactive_segmentation.py   # napari µSAM annotator (oct_tools.interactive)
│   └── apply_nnunet.py               # TIF/H5 <-> NIfTI, nnUNetv2_predict subprocess
├── postprocessing/
│   └── postprocessing.py             # Post-processing steps of a segmentation
├── training/
│   ├── train_utils.py                # OCT-SAM training, model export
│   └── retrain_nnunet.py             # nnU-Net fine-tuning, nnUNetv2_train subprocesses
├── measurements/
│   ├── metric_utils.py               # Thickness, length, area and ETDRS-like metrics
│   └── measure_segmentation.py       # napari measurement app (oct_tools.measure)
└── napari_widgets/                   # Widgets of both napari apps
```

The subfolders of `oct_tools/` have no `__init__.py`. Python imports them as namespace packages.
`setup.py` uses `find_namespace_packages`, so a non-editable install includes them.

Each command of `setup.py` has one function in `oct_tools/cli.py`.
The function makes an argparse parser and calls the implementation module.
Register a new command in `setup.py`.

nnU-Net is not a Python dependency. `oct_tools/segmentation/apply_nnunet.py` and `oct_tools/training/retrain_nnunet.py` run the nnU-Net commands in the separate `nnunet` environment with `subprocess`.

## Data flow

1. Heyex VOL file -> `oct_tools.convert_vol` -> TIF.
2. Manual annotation in napari -> `scripts/process_data/convert_annotations.py` -> H5 with `image` and `labels/original`.
3. `scripts/process_data/edit_annotations.py` -> `labels/edit_v1`, `edit_v2`, `edit_v3`. `edit_v3` is the training label.
4. Conversion for each model:
   - nnU-Net: `scripts/process_data/prepare_data.py` -> NIfTI `imagesTr` and `labelsTr`.
   - OCT-SAM: `scripts/process_data/prepare_data.py --format h5` -> H5 with the key `masks`. UMG-RP H5 files need no conversion.
5. Splits: `doc/train_splits/*.json` and `scripts/process_data/split_data.py`.
6. Training: `scripts/training/` for OCT-SAM. `nnUNetv2_plan_and_preprocess` and `nnUNetv2_train` for nnU-Net. `oct_tools.retrain_nnunet` runs both nnU-Net commands for a retraining.
7. Inference: `oct_tools.apply_sam` or `oct_tools.apply_nnunet`.
8. Evaluation: `oct_tools.eval_segmentation`, `scripts/oct-sam/eval_sam.py`, `scripts/oct-sam/eval_iterative_prompting.py`.
9. Clinical measurement: `oct_tools.measure` or `oct_tools.metrics`, then `scripts/compare_seg_to_thickness_measurement.py`.
10. Figures: `results/figures/*.py`.

## Scripts

| Path | Content |
|---|---|
| `scripts/process_data/` | Makes, checks and converts the training data, and copies split subsets. See [training_data.md](training_data.md). |
| `scripts/training/` | Trains OCT-SAM. See [oct_sam_training.md](oct_sam_training.md). |
| `scripts/oct-sam/` | Evaluates OCT-SAM: `eval_sam.py` for a folder of B-scans, `eval_iterative_prompting.py` for prompt-based correction. |
| `scripts/mouse/annotate.py` | Corrects mouse segmentations in napari. See [mouse.md](mouse.md). |
| `scripts/compare_seg_to_thickness_measurement.py` | Compares nnU-Net thicknesses with manual measurements. |

## Results

| Path | Content |
|---|---|
| `results/model_accuracy.xlsx` | Summary of the accuracy of all models |
| `results/model_accuracy_validation/` | Accuracy of each B-scan of the validation dataset `20250717`, one file for each model |
| `results/iterative_prompts/` | Accuracy of OCT-SAM after each correction step |
| `results/clinical_validation/` | Manual and nnU-Net thickness measurements |
| `results/figures/` | Scripts for the figures |

The file names use internal model names. See [oct_sam_training.md](oct_sam_training.md#for-maintainers).

## Conventions

### Terms

Use one term for each concept in docs, docstrings, comments and help texts.

| Concept | Use | Do not use in prose |
|---|---|---|
| One 2D OCT image `(y, x)` | B-scan | slice, frame, scan, image (when it means the B-scan), case |
| File or array with several B-scans `(z, y, x)` | stack | volume, 3D image, tomogram |
| 3D OCT acquisition of one eye (dataset descriptions only) | volume | |
| Heyex input file | VOL file | tomogram |
| 2D physical size `(axial, lateral)` | pixel size | voxel size, resolution, pitch, pixel spacing |
| 3-value `VOXEL_SIZE (z, y, x)` only | voxel size | |
| z distance between B-scans | slice distance | |
| Image axes | axial, lateral | vertical, horizontal, depth |
| A position on the lateral axis | x position (column) | vertical/horizontal position |
| One column of a B-scan | A-scan | image column, A-scan column |
| Output of a model or of post-processing | segmentation | prediction, annotation |
| Ground-truth array for training or evaluation | label | annotation, mask, ground truth |
| The manual drawing work and its raw result | annotation (`labels/original`, annotation cycle) | |
| Integer in a label array or segmentation | label ID | layer ID, segmentation ID, label value, class |
| Model that a user downloads | published model | pre-trained model, trained model |
| Start model of a fine-tuning | pretrained model | pre-trained |
| OCT-SAM stage 1 | pretraining | pre-training |
| Training that starts from a pretrained model | fine-tune | finetune, fine tune |
| Fine-tuning on corrected labels with `oct_tools.retrain_nnunet` | retrain | |
| Trained, saved artifact | model | network (use "network" only for the computation) |
| Named entry in an H5 file | key | dataset |
| Folder | folder | directory, dir |
| Table output | TSV file, XLSX file | Excel file, workbook |
| ETDRS geometry on one B-scan | ETDRS-like grid, ETDRS-like areas | ETDRS grid, ETDRS-grid areas, ETDRS sections |
| Fovea marker / its napari layer `fovea reference point` | fovea point | foveal point, foveal reference point, fovea position |
| Thickness marker / napari layer `thickness reference point` | reference point | |
| CFT | central foveal thickness | central fovea thickness, fovea thickness |
| Binary retina | retinal band, retinal thickness | retina thickness |
| Objects in napari | napari layer; napari's type names `Labels`, `Points`, `Shapes` layer | bare "layer" next to "retinal layer" |
| Anatomy | retinal layer | |
| Scores | F1 score, Dice score, symmetric best Dice score | F1-score, Dice (alone) |
| Tool and package | µSAM (tool), `micro_sam` (package), napari (lower case), ownCloud | micro-sam, Napari, OwnCloud |
| Post-processing | post-processing | postprocessing (prose) |
| Units | µm in Markdown. um in code prose (ASCII). Keep `[µm]`, `[mm²]` in output column literals. | micrometer, microns |

- Characters: use ASCII `-`, `->` and `...` instead of em/en dashes, arrows, ellipses and `≈`. Write number ranges as `0.68-0.93` and label ranges as `1-7`. Keep µ, ², µSAM and Göttingen.
- Placeholders: the walkthroughs use `/path/to/...`. The training docs use `<UPPER_CASE>`.

### Axis order

- A 2D B-scan or segmentation is `(y, x)`: axial (depth) and lateral. Each column is one A-scan.
- A stack is `(z, y, x)`. `z` is the B-scan index.
- napari points use the same order. On the command line, the fovea point and the reference point are x positions (columns).

### Pixel size

`VOXEL_SIZE` in `oct_tools/measurements/metric_utils.py` is in µm, in the order `(z, y, x)`.
2D code uses `VOXEL_SIZE[1:]`, so in a `spacing` argument:
- `spacing[0]` is the axial pixel size. A thickness is the number of pixels times `spacing[0]`.
- `spacing[1]` is the lateral pixel size. The ETDRS ring widths use `spacing[1]`.

`oct_tools.metrics -v` uses the same order. Do not reverse it.

### Labels

- `0` is the background. `1` to `7` are the retinal layers. See [README.md](../README.md#retinal-layers).
- `oct_tools/layer_information.py` is the single source for the label IDs and colors.
- Raw SAM output has arbitrary label IDs. The post-processing step `assign_layer_id` changes them to 1-7.
- Label IDs from `8` to `255` are not valid retinal layers. napari shows them in vivid colors. The color style `check` shows 1-7 in green and all other IDs in red.
- A binary label has `0` for the background and `1` for the retina.
- Label arrays are written as `uint32`.

### Files

| Format | Use |
|---|---|
| TIF | B-scans and segmentations |
| H5 | Training data, labels and segmentations. Keys: `image`, `labels/original`, `labels/edit_v1` to `edit_v3`, `masks`, `segmentation`, `prompts`. |
| NIfTI `.nii.gz` | nnU-Net data |
| Heyex `.vol` | Raw Spectralis stacks |
| TSV, XLSX | Measurement tables |
| JSON | Evaluation results and splits |

- Read every TIF, H5 or VOL input with `oct_tools.data.data_reader`. `read_volume` returns `(z, y, x)`.
- UMG-RP H5 files: `RP<id>_<year>_<eye>_z<slice>.h5`.
- The training data of nnU-Net and OCT-SAM has standard names `<dataset>_<id>_z<slice>`, for example `hcms_hc_01_z00`, `duke_01_z10` and `umgrp_012_2023_OD_z08`. `--legacy_names` writes the earlier names, for example `oct_30012_2023_OD_008`. `data_processing.standard_name` converts them. See [B-scan names](training_data.md#b-scan-names).
- nnU-Net image files end with `_0000.nii.gz`. Label files do not.
- `oct_tools.interactive` names each B-scan `<image name>_<z>`. In the output folder, the segmentation is `<name>.tif`, the B-scan is `bscans/<name>.tif` and the embedding is `embeddings/<name>.zarr`.

### Code style

- Google-style docstrings (`Args:`, `Returns:`) on public functions.
- Type hints on public functions with `typing.List`, `Optional`, `Tuple` and `Union`.
- Commit messages: a short capitalized phrase without a period, with the PR number if there is one. Example: `Retrain nnunet (#32)`.
