from pathlib import Path
from huggingface_hub import snapshot_download

# Directories
BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
IMAGES_DIR = BASE_DIR / "images"
ELEMENTS_DIR = BASE_DIR / "elements"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
ELEMENTS_DIR.mkdir(parents=True, exist_ok=True)

# Download images
snapshot_download(
    repo_id="biglab/webui-7kbal",
    repo_type="dataset",
    local_dir=str(IMAGES_DIR),
)
print(f"Images downloaded to: {IMAGES_DIR}")

# Download elements (parquet annotations)
snapshot_download(
    repo_id="biglab/webui-7kbal-elements",
    repo_type="dataset",
    local_dir=str(ELEMENTS_DIR),
    allow_patterns=["*.parquet"],
)
print(f"Elements downloaded to: {ELEMENTS_DIR}")