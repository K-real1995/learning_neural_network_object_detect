"""Run model_main_tf2.py for a part directory."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _models_dir() -> Path:
    env = os.environ.get("TF_MODELS_DIR")
    if env:
        return Path(env)
    default = Path(__file__).resolve().parents[1].parent / "tensorflow_models"
    return default


def _pythonpath_env(models: Path) -> dict[str, str]:
    research = models / "research"
    stub = Path(__file__).resolve().parent / "official_stub"
    paths = [str(stub), str(research), str(research / "slim")]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        paths.append(existing)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["TF_MODELS_DIR"] = str(models)
    return env


def train(part_dir: Path, num_steps: int | None = None) -> None:
    part_dir = part_dir.resolve()
    models = _models_dir()
    od_dir = models / "research" / "object_detection"
    script = od_dir / "model_main_tf2.py"
    if not script.is_file():
        raise FileNotFoundError(
            f"{script} not found. Clone tensorflow/models to {models} and install OD API."
        )
    pipeline = part_dir / "pipeline.config"
    model_dir = part_dir / "checkpoints"
    model_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(script),
        f"--pipeline_config_path={pipeline}",
        f"--model_dir={model_dir}",
        "--alsologtostderr",
    ]
    if num_steps is not None:
        cmd.append(f"--num_train_steps={num_steps}")
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(part_dir), check=True, env=_pythonpath_env(models))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=None)
    args = parser.parse_args()
    train(args.part_dir, args.num_steps)


if __name__ == "__main__":
    main()
