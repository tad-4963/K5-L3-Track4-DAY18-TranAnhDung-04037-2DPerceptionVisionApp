"""Quét ngưỡng confidence trên tập VAL để chọn ngưỡng tối ưu theo bài toán an toàn.

Lưu ý: KHÔNG bao giờ chạy script này trên tập test.
Kết quả ngưỡng chọn được lưu vào models/conf.txt.

Cách chạy từ gốc repo:
    python src/tune_threshold.py --weights models/final.pt --save-conf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
CONF_FILE = ROOT / "models" / "conf.txt"

CLASS_NAMES = {0: "o_ga", 1: "vet_nut"}


def load_gt_boxes(lbl_path: Path, img_w: int, img_h: int) -> list[tuple[int, np.ndarray]]:
    boxes: list[tuple[int, np.ndarray]] = []
    if not lbl_path.exists():
        return boxes
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = (cx - bw / 2.0) * img_w
        y1 = (cy - bh / 2.0) * img_h
        x2 = (cx + bw / 2.0) * img_w
        y2 = (cy + bh / 2.0) * img_h
        boxes.append((cls_id, np.array([x1, y1, x2, y2], dtype=np.float32)))
    return boxes


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def eval_at_conf(
    preds_by_img: dict[str, list[tuple[int, float, np.ndarray]]],
    gts_by_img: dict[str, list[tuple[int, np.ndarray]]],
    conf_thr: float,
    iou_thr: float = 0.5,
) -> dict[str, dict[str, float]]:
    stats = {c: {"tp": 0, "fp": 0, "fn": 0} for c in (0, 1)}
    for name, gts in gts_by_img.items():
        preds = [p for p in preds_by_img.get(name, []) if p[1] >= conf_thr]
        for cls_id in (0, 1):
            gt_c = [g[1] for g in gts if g[0] == cls_id]
            pr_c = sorted([p for p in preds if p[0] == cls_id], key=lambda x: x[1], reverse=True)
            matched = set()
            for _, _, pbox in pr_c:
                best_i, best_iou = -1, 0.0
                for idx, gbox in enumerate(gt_c):
                    if idx in matched:
                        continue
                    iou = box_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_i = idx
                if best_iou >= iou_thr and best_i >= 0:
                    stats[cls_id]["tp"] += 1
                    matched.add(best_i)
                else:
                    stats[cls_id]["fp"] += 1
            stats[cls_id]["fn"] += len(gt_c) - len(matched)

    out: dict[str, dict[str, float]] = {}
    tot_tp = sum(stats[c]["tp"] for c in (0, 1))
    tot_fp = sum(stats[c]["fp"] for c in (0, 1))
    tot_fn = sum(stats[c]["fn"] for c in (0, 1))
    for key, s in [("o_ga", stats[0]), ("vet_nut", stats[1]), ("all", {"tp": tot_tp, "fp": tot_fp, "fn": tot_fn})]:
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        f2 = 5 * p * r / max(4 * p + r, 1e-9)  # F2 ưu tiên Recall cho bài toán an toàn
        out[key] = {"tp": tp, "fp": fp, "fn": fn, "P": p, "R": r, "F1": f1, "F2": f2}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Quét ngưỡng confidence trên tập val.")
    parser.add_argument("--weights", default="models/final.pt")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-conf", action="store_true")
    args = parser.parse_args()

    img_dir = DS_DIR / "images" / "val"
    lbl_dir = DS_DIR / "labels" / "val"
    images = sorted(img_dir.glob("*.jpg"))
    model = YOLO(args.weights)

    preds_by_img: dict[str, list[tuple[int, float, np.ndarray]]] = {}
    gts_by_img: dict[str, list[tuple[int, np.ndarray]]] = {}

    for img_path in images:
        res = model.predict(
            str(img_path),
            conf=0.05,
            iou=0.45,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        h, w = res.orig_shape
        gts_by_img[img_path.name] = load_gt_boxes(lbl_dir / img_path.with_suffix(".txt").name, w, h)
        plist: list[tuple[int, float, np.ndarray]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf, cls_id in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
            ):
                plist.append((int(cls_id), float(conf), box))
        preds_by_img[img_path.name] = plist

    print(f"=== Quét ngưỡng trên tập VAL ({len(images)} ảnh) ===")
    print(f"{'conf':>6s} | {'All P':>6s} {'All R':>6s} {'All F1':>6s} | {'o_ga P':>6s} {'o_ga R':>6s} {'o_ga F2':>7s} | {'nut P':>6s} {'nut R':>6s}")
    print("-" * 82)

    best_conf = 0.25
    best_score = -1.0
    for conf in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        m = eval_at_conf(preds_by_img, gts_by_img, conf, iou_thr=args.iou)
        # Ưu tiên F2 của o_ga (an toàn) kết hợp F1 tổng thể
        score = 0.65 * m["o_ga"]["F2"] + 0.35 * m["all"]["F1"]
        print(
            f"{conf:6.2f} | {m['all']['P']:6.3f} {m['all']['R']:6.3f} {m['all']['F1']:6.3f} | "
            f"{m['o_ga']['P']:6.3f} {m['o_ga']['R']:6.3f} {m['o_ga']['F2']:7.3f} | "
            f"{m['vet_nut']['P']:6.3f} {m['vet_nut']['R']:6.3f}"
        )
        if score > best_score:
            best_score = score
            best_conf = conf

    print(f"\n-> Đề xuất ngưỡng tối ưu trên VAL: conf = {best_conf:.2f} (ưu tiên Recall o_ga + cân bằng F1)")
    if args.save_conf:
        CONF_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONF_FILE.write_text(f"{best_conf:.2f}\n", encoding="utf-8")
        print(f"Đã lưu ngưỡng chốt vào {CONF_FILE}")


if __name__ == "__main__":
    main()
