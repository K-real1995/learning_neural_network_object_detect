"""Build train/val TFRecords from annot.csv (TensorFlow Object Detection API format)."""

from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import pandas as pd
import tensorflow as tf
from PIL import Image

try:
    from object_detection.utils import label_map_util
except ImportError as exc:
    raise SystemExit(
        "object_detection not found. Install TF OD API and set PYTHONPATH to "
        "tensorflow_models/research and tensorflow_models/research/slim."
    ) from exc


def _int64(value):
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def _bytes_feature(value: bytes):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _split_filenames(df: pd.DataFrame, val_ratio: float, seed: int) -> tuple[set[str], set[str]]:
    names = sorted(df["filename"].unique())
    rng = random.Random(seed)
    rng.shuffle(names)
    n_val = max(1, int(len(names) * val_ratio))
    val_set = set(names[:n_val])
    train_set = set(names[n_val:])
    if not train_set:
        train_set = val_set
    return train_set, val_set


def _class_text_to_id(label_map_path: Path) -> dict[str, int]:
    label_map = label_map_util.load_labelmap(str(label_map_path))
    categories = label_map_util.convert_label_map_to_categories(
        label_map, max_num_classes=100, use_display_name=False
    )
    return {c["name"]: c["id"] for c in categories}


def _create_tf_example(
    image_path: Path,
    group: pd.DataFrame,
    class_to_id: dict[str, int],
) -> tf.train.Example:
    with open(image_path, "rb") as f:
        encoded = f.read()
    key = hashlib.sha256(encoded).hexdigest()
    width = int(group["width"].iloc[0])
    height = int(group["height"].iloc[0])
    filename = str(group["filename"].iloc[0]).encode("utf-8")

    xmins, ymins, xmaxs, ymaxs, classes_text, classes = [], [], [], [], [], []
    for _, row in group.iterrows():
        xmins.append(row["xmin"] / width)
        ymins.append(row["ymin"] / height)
        xmaxs.append(row["xmax"] / width)
        ymaxs.append(row["ymax"] / height)
        cls = str(row["class"])
        classes_text.append(cls.encode("utf-8"))
        classes.append(class_to_id[cls])

    feature = {
        "image/height": _int64(height),
        "image/width": _int64(width),
        "image/filename": _bytes_feature(filename),
        "image/source_id": _bytes_feature(filename),
        "image/key/sha256": _bytes_feature(key.encode("utf-8")),
        "image/encoded": _bytes_feature(encoded),
        "image/format": _bytes_feature(b"jpeg"),
        "image/object/bbox/xmin": tf.train.Feature(
            float_list=tf.train.FloatList(value=xmins)
        ),
        "image/object/bbox/xmax": tf.train.Feature(
            float_list=tf.train.FloatList(value=xmaxs)
        ),
        "image/object/bbox/ymin": tf.train.Feature(
            float_list=tf.train.FloatList(value=ymins)
        ),
        "image/object/bbox/ymax": tf.train.Feature(
            float_list=tf.train.FloatList(value=ymaxs)
        ),
        "image/object/class/text": tf.train.Feature(
            bytes_list=tf.train.BytesList(value=classes_text)
        ),
        "image/object/class/label": tf.train.Feature(
            int64_list=tf.train.Int64List(value=classes)
        ),
    }
    return tf.train.Example(features=tf.train.Features(feature=feature))


def _write_records(
    df: pd.DataFrame,
    filenames: set[str],
    images_dir: Path,
    out_path: Path,
    class_to_id: dict[str, int],
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tf.io.TFRecordWriter(str(out_path)) as writer:
        for name in sorted(filenames):
            group = df[df["filename"] == name]
            image_path = images_dir / name
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            example = _create_tf_example(image_path, group, class_to_id)
            writer.write(example.SerializeToString())
            count += 1
    return count


def build_records(
    part_dir: Path,
    label_map_name: str = "label_map.pbtxt",
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[Path, Path]:
    part_dir = part_dir.resolve()
    df = pd.read_csv(part_dir / "annot.csv")
    label_map_path = part_dir / label_map_name
    class_to_id = _class_text_to_id(label_map_path)
    train_names, val_names = _split_filenames(df, val_ratio, seed)
    images_dir = part_dir / "data" / "images"
    records_dir = part_dir / "records"
    train_path = records_dir / "train.record"
    val_path = records_dir / "val.record"
    n_train = _write_records(df, train_names, images_dir, train_path, class_to_id)
    n_val = _write_records(df, val_names, images_dir, val_path, class_to_id)
    test_dir = part_dir / "data" / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    import shutil

    for name in sorted(val_names):
        src = images_dir / name
        dst = test_dir / name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)
    print(f"train.record: {n_train} images -> {train_path}")
    print(f"val.record: {n_val} images -> {val_path}")
    print(f"Copied {len(val_names)} val images to {test_dir} for inference")
    return train_path, val_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-dir", type=Path, required=True)
    parser.add_argument("--label-map", default="label_map.pbtxt")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()
    build_records(args.part_dir, args.label_map, args.val_ratio)


if __name__ == "__main__":
    main()
