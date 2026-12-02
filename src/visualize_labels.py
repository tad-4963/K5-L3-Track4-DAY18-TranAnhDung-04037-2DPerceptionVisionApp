"""Vẽ nhãn YOLO lên ảnh để kiểm tra định dạng và rà lỗi nhãn nhanh.

Cách chạy từ gốc repo:
    python src/visualize_labels.py --split test --limit 40
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
OUT_DIR = ROOT / "runs" / "label-preview"

CLASS_NAMES = {0: "o_ga", 1: "vet_nut"}
CLASS_COLORS = {0: (0, 60, 235), 1: (0, 180, 255)}  # BGR: đỏ cho ổ gà, cam vàng cho vết nứt


def draw_yolo_labels(img_path: Path, lbl_path: Path, out_path: Path) -> int:
    img = cv2.imread(str(img_path))
    if img is None:
        return 0
    h, w = img.shape[:2]
    count = 0
    if lbl_path.exists():
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])
            x1 = max(0, int((cx - bw / 2) * w))
            y1 = max(0, int((cy - bh / 2) * h))
            x2 = min(w - 1, int((cx + bw / 2) * w))
            y2 = min(h - 1, int((cy + bh / 2) * h))
            color = CLASS_COLORS.get(cls_id, (255, 255, 0))
            name = CLASS_NAMES.get(cls_id, str(cls_id))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                img,
                name,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )
            count += 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Vẽ nhãn YOLO lên ảnh để soát.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    img_dir = DS_DIR / "images" / args.split
    lbl_dir = DS_DIR / "labels" / args.split
    out_split = OUT_DIR / args.split
    out_split.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob("*.jpg"))[: args.limit]
    total_boxes = 0
    for img_path in images:
        lbl_path = lbl_dir / img_path.with_suffix(".txt").name
        total_boxes += draw_yolo_labels(img_path, lbl_path, out_split / img_path.name)

    print(f"Đã vẽ {len(images)} ảnh ({total_boxes} box) của tập '{args.split}' vào {out_split}")


if __name__ == "__main__":
    main()
