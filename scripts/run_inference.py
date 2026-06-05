"""Run detection on test images and save visualizations to outputs/."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

try:
    from object_detection.utils import label_map_util
    from object_detection.utils.config_util import get_configs_from_pipeline_file
    from object_detection.utils.visualization_utils import visualize_boxes_and_labels_on_image_array
    from object_detection.builders import model_builder
except ImportError as exc:
    raise SystemExit(
        "object_detection not found. Install TF OD API and set PYTHONPATH."
    ) from exc


def _latest_checkpoint(checkpoint_dir: Path) -> str:
    ckpt = tf.train.latest_checkpoint(str(checkpoint_dir))
    if not ckpt:
        raise FileNotFoundError(f"No checkpoint in {checkpoint_dir}")
    return ckpt


def _load_model(pipeline_path: Path, checkpoint_dir: Path):
    configs = get_configs_from_pipeline_file(str(pipeline_path))
    model_config = configs["model"]
    detection_model = model_builder.build(model_config=model_config, is_training=False)
    ckpt = tf.train.Checkpoint(model=detection_model)
    ckpt.restore(_latest_checkpoint(checkpoint_dir)).expect_partial()
    return detection_model, configs


def _category_index(label_map_path: Path):
    return label_map_util.create_category_index_from_labelmap(
        str(label_map_path), use_display_name=True
    )


def detect_and_draw(
    pipeline_path: Path,
    checkpoint_dir: Path,
    label_map_path: Path,
    image_path: Path,
    score_threshold: float,
    output_path: Path,
) -> None:
    model, configs = _load_model(pipeline_path, checkpoint_dir)
    category_index = _category_index(label_map_path)
    image_np = np.array(Image.open(image_path).convert("RGB"))
    input_tensor = tf.convert_to_tensor(image_np, dtype=tf.float32)
    input_tensor = input_tensor[tf.newaxis, ...]
    detections = model(input_tensor)
    detections = {k: v.numpy() for k, v in detections.items()}
    detections["num_detections"] = int(detections["num_detections"][0])
    detections["detection_classes"] = detections["detection_classes"][0].astype(np.int64)
    for key in ("detection_boxes", "detection_scores"):
        detections[key] = detections[key][0]
    label_id_offset = 1
    viz = visualize_boxes_and_labels_on_image_array(
        image_np,
        detections["detection_boxes"],
        detections["detection_classes"] + label_id_offset,
        detections["detection_scores"],
        category_index,
        use_normalized_coordinates=True,
        line_thickness=2,
        min_score_thresh=score_threshold,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 8))
    plt.imshow(viz)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved {output_path}")


def run_part(
    part_dir: Path,
    label_map_name: str = "label_map.pbtxt",
    score_threshold: float = 0.35,
    max_images: int = 5,
) -> None:
    part_dir = part_dir.resolve()
    pipeline = part_dir / "pipeline.config"
    checkpoint_dir = part_dir / "checkpoints"
    label_map = part_dir / label_map_name
    test_dir = part_dir / "data" / "test"
    if not test_dir.is_dir() or not any(test_dir.glob("*")):
        test_dir = part_dir / "data" / "images"
    images = sorted(
        [p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )
    if not images:
        raise FileNotFoundError(f"No images in {test_dir}")
    val_images = images[-max_images:]
    out_dir = part_dir / "outputs"
    for img in val_images:
        out_name = f"pred_{img.stem}.png"
        detect_and_draw(
            pipeline,
            checkpoint_dir,
            label_map,
            img,
            score_threshold,
            out_dir / out_name,
        )


def _setup_path() -> None:
    stub = Path(__file__).resolve().parent / "official_stub"
    models = Path(os.environ.get("TF_MODELS_DIR", Path(__file__).resolve().parents[1].parent / "tensorflow_models"))
    research = models / "research"
    parts = [str(stub), str(research), str(research / "slim")]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        parts.append(existing)
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)


def main() -> None:
    _setup_path()
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-dir", type=Path, required=True)
    parser.add_argument("--label-map", default="label_map.pbtxt")
    parser.add_argument("--score", type=float, default=0.35)
    parser.add_argument("--max-images", type=int, default=5)
    args = parser.parse_args()
    run_part(args.part_dir, args.label_map, args.score, args.max_images)


if __name__ == "__main__":
    main()
