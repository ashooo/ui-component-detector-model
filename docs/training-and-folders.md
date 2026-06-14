# UI Detector Training Notes

This project contains the local data and outputs used to train a YOLO object detector for webpage/UI sections.

## What We Trained

The current trained model was produced from the webpage section dataset, not from the extracted `webui-7kbal` screenshots.

The active training dataset is:

```text
data/webpage-section-yolo
```

The final trained model is:

```text
runs/detect/train/weights/best.pt
```

Use `best.pt` for inference. `last.pt` is the latest checkpoint and is mainly useful for resuming training. `yolo11n.pt` is only a pretrained starting model, not the final trained model.

## Folder Guide

### `data/raw`

Stores downloaded or extracted source datasets before conversion.

### `data/raw/elements`

Contains the local `webui-7kbal-elements` Parquet shards.

This dataset has embedded screenshots plus element-level labels and boxes. We used it for inspection/rendering experiments, such as checking whether `borderBoxes` line up with screenshots.

Current files are under:

```text
data/raw/elements/data
```

### `data/raw/section`

Contains the webpage section dataset source files.

Important contents:

```text
data/raw/section/Web_GUI_dataset.zip
data/raw/section/extracted
```

The `extracted` folder is the source used by `scripts/xml_to_yolo.py`. It contains images and Pascal VOC-style XML annotations.

### `data/webpage-section-yolo`

Contains the converted YOLO dataset used for training.

Important contents:

```text
data/webpage-section-yolo/images/train
data/webpage-section-yolo/images/val
data/webpage-section-yolo/images/test
data/webpage-section-yolo/labels/train
data/webpage-section-yolo/labels/val
data/webpage-section-yolo/labels/test
data/webpage-section-yolo/dataset.yaml
```

Each image has a matching `.txt` label file. Each label line uses YOLO format:

```text
class_id x_center y_center width height
```

The coordinates are normalized from `0` to `1`.

### `scripts`

Contains utility scripts.

Important scripts:

```text
scripts/download_dataset.py
scripts/test_render.py
scripts/xml_to_yolo.py
```

- `download_dataset.py` downloads WebUI datasets from Hugging Face.
- `test_render.py` renders a random `webui-7kbal-elements` screenshot with all `borderBoxes` drawn on top.
- `xml_to_yolo.py` converts the webpage section XML annotations into YOLO format.

### `runs`

Contains YOLO training outputs.

Important contents:

```text
runs/detect/train
runs/detect/train/weights/best.pt
runs/detect/train/weights/last.pt
```

YOLO also writes metrics, plots, batch previews, validation predictions, and config snapshots here.

### `notebook`

Reserved for notebooks or experimentation. It is not part of the current training pipeline unless a notebook is added later.

### `venv`

Local Python virtual environment. This may be machine-specific and should not be treated as part of the trained model.

## How The Current Dataset Was Prepared

1. The webpage section source dataset was placed under `data/raw/section`.
2. The ZIP was extracted into `data/raw/section/extracted`.
3. `scripts/xml_to_yolo.py` scanned the XML annotation files.
4. The script discovered the class names from the XML labels.
5. It matched each XML file with an image that has the same filename stem.
6. It converted Pascal VOC boxes:

```text
xmin, ymin, xmax, ymax
```

into YOLO boxes:

```text
x_center, y_center, width, height
```

7. It split the dataset into train, validation, and test sets using an 80/10/10 split.
8. It wrote the converted dataset to `data/webpage-section-yolo`.
9. YOLO training used `data/webpage-section-yolo/dataset.yaml`.
10. The best model checkpoint was saved to `runs/detect/train/weights/best.pt`.

## Current Classes

The current YOLO dataset has 17 classes:

```text
article
chat-panel
comments
content-grid
content-list
contentsummary
form
login
media
menu-bar
menu-panel
options-panel
posts
search
side-panel
tab-bar
tool-bar
```

These are defined in:

```text
data/webpage-section-yolo/dataset.yaml
```

## Training Command

The conversion script suggests training with:

```powershell
yolo detect train model=yolo11s.pt data=data/webpage-section-yolo/dataset.yaml epochs=100 imgsz=640 batch=8 device=0
```

If there is no local GPU, train on Colab or Kaggle instead. For CPU-only testing, use a smaller model and fewer epochs only to verify the pipeline.

## Inference

Use `best.pt` for predictions:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")
results = model("path/to/image.png")

for box in results[0].boxes:
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    confidence = float(box.conf[0])
    class_id = int(box.cls[0])
    class_name = results[0].names[class_id]

    print(class_name, confidence, x1, y1, x2, y2)
```

The model input is an image. The output is a list of detections with class name, confidence score, and bounding box coordinates in pixels.

## Notes On `webui-7kbal-elements`

The `webui-7kbal-elements` dataset is useful for future element-level UI detection because each Parquet row contains an embedded screenshot plus labels and boxes.

For that future pipeline:

- Use desktop rows first: `key_name` starting with `default_`.
- Use `borderBoxes` as the training boxes.
- Render sample screenshots with boxes before training.
- Skip mobile/iPad rows until coordinate scaling is confirmed.

This is separate from the current trained webpage-section model.
