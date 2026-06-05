"""Download SSD MobileNet V2 FPNLite 320 COCO17 checkpoint into part pretrained/."""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

URL = (
    "http://download.tensorflow.org/models/object_detection/tf2/"
    "20200711/ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.tar.gz"
)


def download(part_dir: Path) -> Path:
    part_dir = part_dir.resolve()
    dest = part_dir / "pretrained"
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "model.tar.gz"
    ckpt = dest / "checkpoint"
    if not ckpt.is_dir():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, archive)
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(path=dest)
        archive.unlink(missing_ok=True)
        nested = list(dest.glob("*/checkpoint"))
        if nested and not ckpt.is_dir():
            import shutil

            bundle = nested[0].parent
            for item in bundle.iterdir():
                target = dest / item.name
                if target.exists():
                    continue
                shutil.move(str(item), str(target))
            if bundle.is_dir() and not any(bundle.iterdir()):
                bundle.rmdir()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Expected checkpoint dir under {dest}")
    print(f"Pretrained ready: {ckpt}")
    return ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-dir", type=Path, required=True)
    args = parser.parse_args()
    download(args.part_dir)


if __name__ == "__main__":
    main()
