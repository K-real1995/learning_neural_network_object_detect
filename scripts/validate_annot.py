"""Validate annot.csv against images and label_map."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from object_detection.utils import label_map_util
except ImportError:
    label_map_util = None


def validate(part_dir: Path, label_map_name: str = "label_map.pbtxt") -> None:
    part_dir = part_dir.resolve()
    df = pd.read_csv(part_dir / "annot.csv")
    required = {"filename", "width", "height", "class", "xmin", "ymin", "xmax", "ymax"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"annot.csv missing columns: {missing}")
    images_dir = part_dir / "data" / "images"
    valid_classes = set()
    if label_map_util:
        lm = label_map_util.load_labelmap(str(part_dir / label_map_name))
        cats = label_map_util.convert_label_map_to_categories(
            lm, max_num_classes=100, use_display_name=False
        )
        valid_classes = {c["name"] for c in cats}
    errors = []
    for name, group in df.groupby("filename"):
        path = images_dir / name
        if not path.is_file():
            errors.append(f"Missing image: {name}")
            continue
        w, h = int(group["width"].iloc[0]), int(group["height"].iloc[0])
        for _, row in group.iterrows():
            if valid_classes and row["class"] not in valid_classes:
                errors.append(f"Unknown class {row['class']} in {name}")
            if not (0 <= row["xmin"] < row["xmax"] <= w and 0 <= row["ymin"] < row["ymax"] <= h):
                errors.append(f"Invalid bbox in {name}: {row.to_dict()}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"OK: {len(df)} rows, {df['filename'].nunique()} images")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-dir", type=Path, required=True)
    parser.add_argument("--label-map", default="label_map.pbtxt")
    args = parser.parse_args()
    validate(args.part_dir, args.label_map)


if __name__ == "__main__":
    main()
