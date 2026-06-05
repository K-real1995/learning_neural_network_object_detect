"""Generate synthetic images and annot.csv for OD API training demos."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw


def _random_bg(size: tuple[int, int]) -> Image.Image:
    w, h = size
    base = (
        random.randint(40, 220),
        random.randint(40, 220),
        random.randint(40, 220),
    )
    img = Image.new("RGB", (w, h), base)
    draw = ImageDraw.Draw(img)
    for _ in range(random.randint(8, 25)):
        x0, y0 = random.randint(0, w - 1), random.randint(0, h - 1)
        x1, y1 = min(w, x0 + random.randint(10, 80)), min(h, y0 + random.randint(10, 80))
        draw.rectangle(
            [x0, y0, x1, y1],
            fill=(
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255),
            ),
        )
    return img


def _draw_mug(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    xmin, ymin, xmax, ymax = box
    draw.rectangle(box, outline=(200, 60, 40), width=3)
    draw.ellipse([xmin, ymin, xmax, ymax], fill=(180, 50, 30), outline=(120, 30, 20))
    handle_w = max(8, (xmax - xmin) // 5)
    draw.arc(
        [xmax, ymin + (ymax - ymin) // 4, xmax + handle_w, ymax - (ymax - ymin) // 4],
        start=270,
        end=90,
        fill=(120, 30, 20),
        width=3,
    )


def _draw_cube(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rectangle(box, fill=(60, 120, 220), outline=(20, 40, 100), width=2)
    xmin, ymin, xmax, ymax = box
    off = max(6, (xmax - xmin) // 6)
    draw.polygon(
        [
            (xmax, ymin),
            (xmax + off, ymin - off),
            (xmax + off, ymax - off),
            (xmax, ymax),
        ],
        fill=(40, 90, 180),
        outline=(20, 40, 100),
    )


def _draw_ball(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.ellipse(box, fill=(220, 180, 40), outline=(140, 100, 10), width=2)


def _random_box(w: int, h: int, min_frac: float = 0.2, max_frac: float = 0.55) -> tuple[int, int, int, int]:
    bw = random.randint(int(w * min_frac), int(w * max_frac))
    bh = random.randint(int(h * min_frac), int(h * max_frac))
    xmin = random.randint(0, max(0, w - bw - 1))
    ymin = random.randint(0, max(0, h - bh - 1))
    return xmin, ymin, xmin + bw, ymin + bh


def generate_part1(out_dir: Path, count: int = 70, seed: int = 42) -> Path:
    random.seed(seed)
    images_dir = out_dir / "data" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        w, h = random.choice([(640, 480), (480, 640), (512, 512)])
        img = _random_bg((w, h))
        box = _random_box(w, h)
        draw = ImageDraw.Draw(img)
        _draw_mug(draw, box)
        name = f"mug_{i:04d}.jpg"
        img.save(images_dir / name, quality=92)
        xmin, ymin, xmax, ymax = box
        rows.append(
            {
                "filename": name,
                "width": w,
                "height": h,
                "class": "mug",
                "xmin": xmin,
                "ymin": ymin,
                "xmax": xmax,
                "ymax": ymax,
            }
        )
    csv_path = out_dir / "annot.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def generate_part2(out_dir: Path, count: int = 80, seed: int = 43) -> Path:
    random.seed(seed)
    images_dir = out_dir / "data" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(count):
        w, h = random.choice([(640, 480), (480, 640), (512, 512)])
        img = _random_bg((w, h))
        draw = ImageDraw.Draw(img)
        n_objects = random.randint(2, 4)
        classes = []
        for _ in range(n_objects):
            cls = random.choice(["cube", "ball"])
            classes.append(cls)
            box = _random_box(w, h, 0.12, 0.35)
            if cls == "cube":
                _draw_cube(draw, box)
            else:
                _draw_ball(draw, box)
            xmin, ymin, xmax, ymax = box
            rows.append(
                {
                    "filename": f"scene_{i:04d}.jpg",
                    "width": w,
                    "height": h,
                    "class": cls,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                }
            )
        name = f"scene_{i:04d}.jpg"
        img.save(images_dir / name, quality=92)
    csv_path = out_dir / "annot.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["1", "2"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=None)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.part == "1":
        n = args.count or 70
        path = generate_part1(root, count=n)
    else:
        n = args.count or 80
        path = generate_part2(root, count=n)
    print(f"Wrote {path} and images under {root / 'data' / 'images'}")


if __name__ == "__main__":
    main()
