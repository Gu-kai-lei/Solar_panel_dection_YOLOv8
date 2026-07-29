# Reproduction Workflow

This document separates the lightweight data tools from the historical MMYOLO training environment. Commands use PowerShell.

## 1. Clone the Project

```powershell
git clone https://github.com/Gu-kai-lei/Solar_panel_detection_YOLOv8.git
Set-Location Solar_panel_detection_YOLOv8
```

## 2. Run Data Conversion and Validation

The data tools do not require PyTorch or CUDA:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Expected private dataset layout:

```text
solar_panel_dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Convert all available splits:

```powershell
python scripts\yolo_to_coco.py `
  --root D:\dataset\solar_panel `
  --splits train valid test `
  --strict
```

If the dataset has no test split, pass only `--splits train valid`.

Validate referential integrity and bounding boxes:

```powershell
python scripts\validate_coco.py `
  D:\dataset\solar_panel\annotations\train_coco.json `
  D:\dataset\solar_panel\annotations\valid_coco.json `
  D:\dataset\solar_panel\annotations\test_coco.json
```

## 3. Prepare Historical MMYOLO Environment

The project was developed against MMYOLO `v0.6.0`. CUDA, PyTorch, MMCV, MMDetection, MMEngine and MMYOLO must be mutually compatible; use the official OpenMIM installation path instead of assuming that one generic `pip install -r requirements.txt` command works on every CUDA version.

```powershell
git clone --branch v0.6.0 https://github.com/open-mmlab/mmyolo.git D:\mmyolo_dji
```

`requirements.txt` is an environment record. Confirm the correct PyTorch wheel for the local CUDA runtime before installing the OpenMMLab stack.

## 4. Copy and Configure MMYOLO Files

The project config inherits `yolov8_s_syncbn_fast_8xb16-500e_coco.py` with a relative path. Copy both project configs into MMYOLO's `configs/yolov8/`:

```powershell
Copy-Item .\configs\dji_yolov8_s_solar_panel_*.py D:\mmyolo_dji\configs\yolov8\
```

Edit these explicit placeholders in the copied files:

```python
data_root = "D:/path/to/solar_panel_dataset/"
load_from = "checkpoints/solar_colleague.pth"
```

Before training, verify the resolved config:

```powershell
Set-Location D:\mmyolo_dji
python tools\misc\print_config.py `
  configs\yolov8\dji_yolov8_s_solar_panel_finetune.py
```

Confirm:

- `num_classes = 1`
- class name is `solar-panel`
- `data_root`, annotation files and image prefixes exist
- `load_from` points to the intended trusted checkpoint
- input scale is `640 × 640`

## 5. Train

```powershell
Set-Location D:\mmyolo_dji
conda run --live-stream -n dji-mmyolo python tools\train.py `
  configs\yolov8\dji_yolov8_s_solar_panel_finetune.py `
  --work-dir work_dirs\dji_yolov8_s_solar_panel_finetune
```

Select the checkpoint from validation logs and the `save_best` event, not simply the final epoch.

## 6. Test and Visualize

```powershell
conda run --live-stream -n dji-mmyolo python tools\test.py `
  configs\yolov8\dji_yolov8_s_solar_panel_test.py `
  checkpoints\solar_colleague.pth `
  --work-dir work_dirs\test_solar_panel `
  --show-dir work_dirs\test_solar_panel\pred_vis `
  --out work_dirs\test_solar_panel\pred_test.pkl
```

Always record the checkpoint SHA-256, config snapshot, dataset version, score threshold and NMS threshold with the result.

## 7. Generate Badcase Review Table

The pickle input must come from a trusted local MMYOLO run:

```powershell
python scripts\make_badcase_notes_from_pkl.py `
  --pkl D:\mmyolo_dji\work_dirs\test_solar_panel\pred_test.pkl `
  --vis-dir D:\mmyolo_dji\work_dirs\test_solar_panel\pred_vis `
  --out reports\badcase_notes.csv `
  --score-thr 0.25 `
  --iou-thr 0.5 `
  --only-badcase
```

## 8. Run Repository Quality Checks

```powershell
python -m compileall -q configs scripts tests
pytest -q
python -m json.tool configs\algorithm_params.json > $null
```

## 9. Prepare DJI Quantization Handoff

Create the private package outside this public repository:

```text
dji_quant_export/
├── model.pth
├── calibration_images/
├── class_names.txt
├── algorithm_params.json
├── configs/
├── file_manifest.csv
└── README.md
```

Hash every artifact and compare FP32 with quantized inference on the same validation images before delivery.
