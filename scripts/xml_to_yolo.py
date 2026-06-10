import xml.etree.ElementTree as ET
from pathlib import Path
import shutil
import random
import yaml

# Project root = model folder
ROOT_DIR = Path(__file__).resolve().parents[1]

SRC_DIR = ROOT_DIR / "data" / "raw" / "section" / "extracted"
OUT_DIR = ROOT_DIR / "data" / "webpage-section-yolo"
SEED = 42

# ---- Settings ----
IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"]
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Optional: clear old YOLO output before creating new one
CLEAR_OLD_OUTPUT = True


# ---- Helper: find matching image for an XML file ----
def find_matching_image(xml_path):
    stem = xml_path.stem

    for ext in IMAGE_EXTENSIONS:
        candidate = SRC_DIR / f"{stem}{ext}"
        if candidate.exists():
            return candidate

    return None


# ---- Step 0: Check source folder ----
if not SRC_DIR.exists():
    raise FileNotFoundError(f"Source folder not found: {SRC_DIR}")

xml_files = sorted(SRC_DIR.glob("*.xml"))

if not xml_files:
    raise FileNotFoundError(f"No XML files found in: {SRC_DIR}")

print(f"Found {len(xml_files)} XML files.")


# ---- Step 1: Auto-discover all class names from XMLs ----
print("\nScanning class names from annotations...")

all_classes = set()

for xml_file in xml_files:
    tree = ET.parse(xml_file)
    root = tree.getroot()

    for obj in root.findall("object"):
        name_tag = obj.find("name")

        if name_tag is None or name_tag.text is None:
            continue

        name = name_tag.text.strip().lower()
        all_classes.add(name)

CLASSES = sorted(all_classes)

if not CLASSES:
    raise ValueError("No classes found in XML files.")

print(f"Found {len(CLASSES)} classes:")
for i, c in enumerate(CLASSES):
    print(f"  {i}: {c}")


# ---- Step 2: Convert one XML file to YOLO label lines ----
def convert_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")

    if size is None:
        print(f"  WARNING: missing <size> in {xml_path.name}, skipping")
        return []

    width_tag = size.find("width")
    height_tag = size.find("height")

    if width_tag is None or height_tag is None:
        print(f"  WARNING: missing width/height in {xml_path.name}, skipping")
        return []

    img_w = int(float(width_tag.text))
    img_h = int(float(height_tag.text))

    if img_w <= 0 or img_h <= 0:
        print(f"  WARNING: invalid image size in {xml_path.name}, skipping")
        return []

    lines = []

    for obj in root.findall("object"):
        name_tag = obj.find("name")

        if name_tag is None or name_tag.text is None:
            continue

        name = name_tag.text.strip().lower()

        if name not in CLASSES:
            continue

        cls_id = CLASSES.index(name)

        bb = obj.find("bndbox")

        if bb is None:
            continue

        xmin_tag = bb.find("xmin")
        ymin_tag = bb.find("ymin")
        xmax_tag = bb.find("xmax")
        ymax_tag = bb.find("ymax")

        if None in [xmin_tag, ymin_tag, xmax_tag, ymax_tag]:
            continue

        xmin = float(xmin_tag.text)
        ymin = float(ymin_tag.text)
        xmax = float(xmax_tag.text)
        ymax = float(ymax_tag.text)

        # Clamp box to image boundary
        xmin = max(0, min(xmin, img_w))
        xmax = max(0, min(xmax, img_w))
        ymin = max(0, min(ymin, img_h))
        ymax = max(0, min(ymax, img_h))

        # Skip invalid boxes
        if xmax <= xmin or ymax <= ymin:
            continue

        # Convert Pascal VOC format to YOLO format
        x_center = ((xmin + xmax) / 2) / img_w
        y_center = ((ymin + ymax) / 2) / img_h
        box_width = (xmax - xmin) / img_w
        box_height = (ymax - ymin) / img_h

        # Clamp normalized values to 0–1
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        box_width = max(0, min(1, box_width))
        box_height = max(0, min(1, box_height))

        lines.append(
            f"{cls_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}"
        )

    return lines


# ---- Step 3: Pair XML files with matching images ----
print("\nChecking image/XML pairs...")

pairs = []

for xml_path in xml_files:
    img_path = find_matching_image(xml_path)

    if img_path is None:
        print(f"  WARNING: no image found for {xml_path.stem}, skipping")
        continue

    pairs.append((img_path, xml_path))

if not pairs:
    raise ValueError("No valid image/XML pairs found.")

print(f"Found {len(pairs)} valid image/XML pairs.")


# ---- Step 4: Clear old output if enabled ----
if CLEAR_OLD_OUTPUT and OUT_DIR.exists():
    print(f"\nClearing old output folder: {OUT_DIR}")
    shutil.rmtree(OUT_DIR)


# ---- Step 5: Split into train/val/test ----
random.seed(SEED)
random.shuffle(pairs)

n = len(pairs)
train_end = int(n * TRAIN_RATIO)
val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

splits = {
    "train": pairs[:train_end],
    "val": pairs[train_end:val_end],
    "test": pairs[val_end:],
}


# ---- Step 6: Save images and YOLO labels ----
print("\nConverting XML to YOLO format...")

skipped_empty = 0
saved_counts = {
    "train": 0,
    "val": 0,
    "test": 0,
}

for split, file_pairs in splits.items():
    img_out_dir = OUT_DIR / "images" / split
    lbl_out_dir = OUT_DIR / "labels" / split

    img_out_dir.mkdir(parents=True, exist_ok=True)
    lbl_out_dir.mkdir(parents=True, exist_ok=True)

    for img_path, xml_path in file_pairs:
        lines = convert_xml(xml_path)

        if not lines:
            print(f"  WARNING: no valid boxes in {xml_path.stem}, skipping")
            skipped_empty += 1
            continue

        # Copy image
        shutil.copy(img_path, img_out_dir / img_path.name)

        # Write YOLO label file
        label_path = lbl_out_dir / f"{xml_path.stem}.txt"
        label_path.write_text("\n".join(lines), encoding="utf-8")

        saved_counts[split] += 1


# ---- Step 7: Write dataset.yaml ----
yaml_content = {
    "path": str(OUT_DIR.resolve()),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "nc": len(CLASSES),
    "names": {i: c for i, c in enumerate(CLASSES)},
}

yaml_path = OUT_DIR / "dataset.yaml"

with open(yaml_path, "w", encoding="utf-8") as f:
    yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)


# ---- Step 8: Summary ----
print("\nDone converting dataset.")

print("\nSplit sizes:")
for split in ["train", "val", "test"]:
    print(f"  {split}: {saved_counts[split]} images")

print(f"\nSkipped empty/invalid labels: {skipped_empty}")

print(f"\ndataset.yaml written to:")
print(f"  {yaml_path}")

print("\nFinal classes:")
for i, c in enumerate(CLASSES):
    print(f"  {i}: {c}")

print("\nYou can now train using:")
print(f"  yolo detect train model=yolo11s.pt data={yaml_path} epochs=100 imgsz=640 batch=8 device=0")