"""Patch tf_slim TFExample decoder for TensorFlow 2.15 (tf.case instead of control_flow_ops.case)."""

from __future__ import annotations

import sys
from pathlib import Path


def patch() -> None:
    import tf_slim

    path = Path(tf_slim.__file__).parent / "data" / "tfexample_decoder.py"
    text = path.read_text(encoding="utf-8")
    if "import tensorflow as tf" not in text:
        text = text.replace(
            "from tensorflow.python.ops import sparse_ops\n",
            "from tensorflow.python.ops import sparse_ops\nimport tensorflow as tf\n",
        )
    text = text.replace("control_flow_ops.case", "tf.case")
    text = text.replace("control_flow_ops.cond", "tf.cond")
    if "control_flow_ops.case" not in text and "control_flow_ops.cond" not in text:
        print(f"Already patched: {path}")
        return
    path.write_text(text, encoding="utf-8")
    print(f"Patched {path}")


if __name__ == "__main__":
    patch()
