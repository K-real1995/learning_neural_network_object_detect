"""Download zoo pipeline template if missing."""

from __future__ import annotations

import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
URL = (
    "https://raw.githubusercontent.com/tensorflow/models/master/"
    "research/object_detection/configs/tf2/"
    "ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.config"
)
OUT = REPO_ROOT / "_base_pipeline.config"


def main() -> None:
    if OUT.is_file():
        print(f"Already exists: {OUT}")
        return
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
