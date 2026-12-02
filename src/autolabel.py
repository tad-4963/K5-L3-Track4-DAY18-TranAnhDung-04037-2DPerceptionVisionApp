"""Tạo nhãn nháp định dạng YOLO bằng mô hình open-vocabulary YOLO-World (yolov8s-worldv2.pt).

Lưu ý quy định Lab 18:
- Nhãn sinh ra từ script này chỉ là NHÃN NHÁP.
- Với tập val và test, bắt buộc kiểm tra và sửa tay từng ảnh trước khi đo cuối cùng.

Cách chạy từ gốc repo:
    python src/autolabel.py --conf 0.18 --iou 0.45
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from ultralytics import YOLOWorld

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
META_CSV = DS_DIR / "metadata.csv"

PROMPTS = [
    "pothole",
    "hole in asphalt road",
    "road crack",
    "asphalt crack",
    "cracked pavement",
]
PROMPT_TO_CLS = {
    0: 0,  # o_ga
    1: 0,  # o_ga
    2: 1,  # vet_nut
    3: 1,  # vet_nut
    4: 1,  # vet_nut
}


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def nms_per_class(boxes: list[tuple[int, float, np.ndarray]], iou_thr: float = 0.45) -> list[tuple[int, float, np.ndarray]]:
    kept: list[tuple[int, float, np.ndarray]] = []
    for cls_id in (0, 1):
        cls_boxes = [b for b in boxes if b[0] == cls_id]
        cls_boxes.sort(key=lambda x: x[1], reverse=True)
        selected: list[tuple[int, float, np.ndarray]] = []
        for cand in cls_boxes:
            if all(box_iou(cand[2], prev[2]) < iou_thr for prev in selected):
                selected.append(cand)
        kept.extend(selected)
    return kept


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo nhãn nháp bằng YOLO-World.")
    parser.add_argument("--weights", default="yolov8s-worldv2.pt")
    parser.add_argument("--conf", type=float, default=0.18)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default="0")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = parser.parse_args()

    if not META_CSV.exists():
        raise FileNotFoundError(f"Không thấy {META_CSV}. Hãy chạy src/clean_and_split.py trước.")

    query_group_by_file: dict[str, str] = {}
    with META_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            query_group_by_file[row["filename"]] = row["query_group"]

    model = YOLOWorld(args.weights)
    model.set_classes(PROMPTS)

    for split in args.splits:
        img_dir = DS_DIR / "images" / split
        lbl_dir = DS_DIR / "labels" / split
        lbl_dir.mkdir(parents=True, exist_ok=True)
        images = sorted(img_dir.glob("*.jpg"))

        cls_counts = {0: 0, 1: 0}
        empty_count = 0

        for img_path in images:
            lbl_path = lbl_dir / img_path.with_suffix(".txt").name
            qgroup = query_group_by_file.get(img_path.name, "")
            # Ảnh hard negative (đường tốt / nắp cống / vũng nước) giữ nhãn rỗng làm mẫu âm
            if qgroup == "negative":
                lbl_path.write_text("", encoding="utf-8")
                empty_count += 1
                continue

            res = model.predict(
                str(img_path),
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                verbose=False,
            )[0]

            h, w = res.orig_shape
            raw_boxes: list[tuple[int, float, np.ndarray]] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, conf, p_cls in zip(xyxy, confs, clss):
                    mapped = PROMPT_TO_CLS.get(int(p_cls))
                    if mapped is None:
                        continue
                    # Bỏ box quá lớn gần phủ kín cả ảnh (> 88% diện tích) vì thường là nhận nhầm cả mặt đường
                    area_ratio = ((box[2] - box[0]) * (box[3] - box[1])) / max(w * h, 1)
                    if area_ratio > 0.88 or area_ratio < 0.002:
                        continue
                    raw_boxes.append((mapped, float(conf), box))

            final_boxes = nms_per_class(raw_boxes, iou_thr=args.iou)
            lines: list[str] = []
            for cls_id, _conf, box in final_boxes:
                x1, y1, x2, y2 = box
                cx = np.clip(((x1 + x2) / 2.0) / w, 0.0, 1.0)
                cy = np.clip(((y1 + y2) / 2.0) / h, 0.0, 1.0)
                bw = np.clip((x2 - x1) / w, 0.0, 1.0)
                bh = np.clip((y2 - y1) / h, 0.0, 1.0)
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                cls_counts[cls_id] += 1

            lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            if not lines:
                empty_count += 1

        print(
            f"[{split:5s}] {len(images):3d} ảnh | o_ga: {cls_counts[0]:3d} box | "
            f"vet_nut: {cls_counts[1]:3d} box | ảnh rỗng (negative/không phát hiện): {empty_count}"
        )


if __name__ == "__main__":
    main()
