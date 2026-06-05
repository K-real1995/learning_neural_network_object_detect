"""Generate pipeline.config for a part directory from the TF2 zoo template."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

BASE_CONFIG_NAME = "ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.config"
REPO_ROOT = Path(__file__).resolve().parents[1]


def _repo_base_config() -> Path:
    local = REPO_ROOT / "_base_pipeline.config"
    if local.is_file():
        return local
    raise FileNotFoundError(
        "Missing _base_pipeline.config. Run scripts/bootstrap_base_config.py first."
    )


def write_pipeline(
    part_dir: Path,
    num_classes: int,
    label_map_file: str,
    num_steps: int = 8000,
    batch_size: int = 8,
) -> Path:
    part_dir = part_dir.resolve()
    text = _repo_base_config().read_text(encoding="utf-8")
    text = re.sub(r"num_classes:\s*\d+", f"num_classes: {num_classes}", text, count=1)
    text = re.sub(
        r'fine_tune_checkpoint:\s*"[^"]*"',
        'fine_tune_checkpoint: "pretrained/checkpoint/ckpt-0"',
        text,
        count=1,
    )
    text = re.sub(
        r"fine_tune_checkpoint_type:\s*\"classification\"",
        'fine_tune_checkpoint_type: "detection"',
        text,
        count=1,
    )
    text = re.sub(r"batch_size:\s*\d+", f"batch_size: {batch_size}", text, count=1)
    text = re.sub(r"num_steps:\s*\d+", f"num_steps: {num_steps}", text, count=1)
    text = re.sub(r"total_steps:\s*\d+", f"total_steps: {num_steps}", text, count=1)
    text = re.sub(r"sync_replicas:\s*true", "sync_replicas: false", text, count=1)
    text = re.sub(r"replicas_to_aggregate:\s*\d+", "replicas_to_aggregate: 1", text, count=1)
    text = text.replace(
        'label_map_path: "PATH_TO_BE_CONFIGURED/label_map.txt"',
        f'label_map_path: "{label_map_file}"',
    )
    text = text.replace(
        'input_path: "PATH_TO_BE_CONFIGURED/train2017-?????-of-00256.tfrecord"',
        'input_path: "records/train.record"',
    )
    text = text.replace(
        'input_path: "PATH_TO_BE_CONFIGURED/val2017-?????-of-00032.tfrecord"',
        'input_path: "records/val.record"',
    )
    out = part_dir / "pipeline.config"
    out.write_text(text, encoding="utf-8")
    print(f"Wrote {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-dir", type=Path, required=True)
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--label-map", default="label_map.pbtxt")
    parser.add_argument("--num-steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    write_pipeline(
        args.part_dir,
        args.num_classes,
        args.label_map,
        args.num_steps,
        args.batch_size,
    )


if __name__ == "__main__":
    main()
