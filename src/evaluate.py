"""Đo trung thực trên tập TEST sau khi đã chốt mô hình và ngưỡng trên VAL.

Xuất:
- docs/test-metrics.txt: báo cáo đầy đủ mAP50, mAP50-95, Precision, Recall, F1 và so sánh baseline zero-shot.
- docs/errors/: các ảnh test có lỗi dự đoán (vẽ GT màu xanh lá, Pred màu đỏ/cam) để phân tích mục 4.

Cách chạy từ gốc repo:
    python src/evaluate.py --weights models/final.pt --conf-file models/conf.txt --include-zeroshot
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld

from autolabel import PROMPTS, PROMPT_TO_CLS, nms_per_class
from tune_threshold import box_iou, eval_at_conf, load_gt_boxes

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
DATA_YAML = DS_DIR / "data.yaml"
DOCS_DIR = ROOT / "docs"
ERRORS_DIR = DOCS_DIR / "errors"
METRICS_TXT = DOCS_DIR / "test-metrics.txt"

CLASS_NAMES = {0: "o_ga", 1: "vet_nut"}


def draw_error_comparison(
    img_path: Path,
    gts: list[tuple[int, np.ndarray]],
    preds: list[tuple[int, float, np.ndarray]],
    fp: int,
    fn: int,
    out_path: Path,
) -> None:
    img = cv2.imread(str(img_path))
    if img is None:
        return
    # Vẽ Ground Truth màu xanh lá nét liền
    for cls_id, box in gts:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 200, 40), 2)
        cv2.putText(
            img,
            f"GT:{CLASS_NAMES[cls_id]}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 220, 40),
            2,
            cv2.LINE_AA,
        )
    # Vẽ Prediction màu đỏ/cam
    for cls_id, conf, box in preds:
        x1, y1, x2, y2 = map(int, box)
        color = (30, 30, 240) if cls_id == 0 else (0, 145, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            f"P:{CLASS_NAMES[cls_id]} {conf:.2f}",
            (x1, min(img.shape[0] - 6, y2 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (25, 25, 25), -1)
    cv2.putText(
        img,
        f"{img_path.name} | GT={len(gts)} Pred={len(preds)} | FP={fp} FN={fn} (Xanh=GT, Do/Cam=Pred)",
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def count_img_errors(
    gts: list[tuple[int, np.ndarray]],
    preds: list[tuple[int, float, np.ndarray]],
    iou_thr: float = 0.5,
) -> tuple[int, int, int]:
    tp = fp = fn = 0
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
                tp += 1
                matched.add(best_i)
            else:
                fp += 1
        fn += len(gt_c) - len(matched)
    return tp, fp, fn


def run_zeroshot_eval(split: str, conf_thr: float, device: str) -> dict[str, dict[str, float]]:
    img_dir = DS_DIR / "images" / split
    lbl_dir = DS_DIR / "labels" / split
    images = sorted(img_dir.glob("*.jpg"))

    model = YOLOWorld("yolov8s-worldv2.pt")
    model.set_classes(PROMPTS)
    preds_by_img: dict[str, list[tuple[int, float, np.ndarray]]] = {}
    gts_by_img: dict[str, list[tuple[int, np.ndarray]]] = {}

    for img_path in images:
        res = model.predict(str(img_path), conf=conf_thr, iou=0.45, device=device, verbose=False)[0]
        h, w = res.orig_shape
        gts_by_img[img_path.name] = load_gt_boxes(lbl_dir / img_path.with_suffix(".txt").name, w, h)
        raw: list[tuple[int, float, np.ndarray]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf, p_cls in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy().astype(int),
            ):
                mapped = PROMPT_TO_CLS.get(int(p_cls))
                if mapped is not None:
                    raw.append((mapped, float(conf), box))
        preds_by_img[img_path.name] = nms_per_class(raw, iou_thr=0.45)

    return eval_at_conf(preds_by_img, gts_by_img, conf_thr=conf_thr, iou_thr=0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo trung thực trên tập test.")
    parser.add_argument("--weights", default="models/final.pt")
    parser.add_argument("--conf-file", default="models/conf.txt")
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--include-zeroshot", action="store_true")
    parser.add_argument("--zeroshot-conf", type=float, default=0.25)
    parser.add_argument("--max-errors", type=int, default=8)
    args = parser.parse_args()

    conf_path = ROOT / args.conf_file
    conf_thr = float(conf_path.read_text(encoding="utf-8").strip())
    weights_path = ROOT / args.weights

    model = YOLO(str(weights_path))

    # 1. Ultralytics mAP trên test
    val_res = model.val(
        data=str(DATA_YAML.resolve()),
        split="test",
        imgsz=args.imgsz,
        device=args.device,
        workers=0,
        verbose=False,
    )
    map50 = float(val_res.box.map50)
    map50_95 = float(val_res.box.map)

    # 2. Precision / Recall / F1 tại đúng ngưỡng chốt models/conf.txt + xuất ảnh lỗi
    img_dir = DS_DIR / "images" / "test"
    lbl_dir = DS_DIR / "labels" / "test"
    images = sorted(img_dir.glob("*.jpg"))

    preds_by_img: dict[str, list[tuple[int, float, np.ndarray]]] = {}
    gts_by_img: dict[str, list[tuple[int, np.ndarray]]] = {}
    t0 = time.perf_counter()

    for img_path in images:
        res = model.predict(
            str(img_path),
            conf=conf_thr,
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

    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(images), 1)
    metrics = eval_at_conf(preds_by_img, gts_by_img, conf_thr=conf_thr, iou_thr=0.5)

    # Xuất ảnh lỗi thật trên test
    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    for old in ERRORS_DIR.glob("*.jpg"):
        old.unlink()

    error_cases: list[tuple[int, int, int, Path]] = []
    for img_path in images:
        gts = gts_by_img[img_path.name]
        preds = preds_by_img[img_path.name]
        tp, fp, fn = count_img_errors(gts, preds, iou_thr=0.5)
        if fp + fn > 0:
            error_cases.append((fp + fn, fp, fn, img_path))

    error_cases.sort(key=lambda x: x[0], reverse=True)
    saved_errors: list[str] = []
    for idx, (_tot, fp, fn, img_path) in enumerate(error_cases[: args.max_errors], start=1):
        out_name = f"error_{idx:02d}_{img_path.stem}.jpg"
        draw_error_comparison(
            img_path,
            gts_by_img[img_path.name],
            preds_by_img[img_path.name],
            fp,
            fn,
            ERRORS_DIR / out_name,
        )
        saved_errors.append(f"{out_name} (FP={fp}, FN={fn})")

    total_gt_pothole = sum(1 for gts in gts_by_img.values() for g in gts if g[0] == 0)
    total_gt_crack = sum(1 for gts in gts_by_img.values() for g in gts if g[0] == 1)

    lines = [
        "=== RoadGuard · Kết quả đo trung thực trên tập TEST ===",
        f"Weights       : {args.weights}",
        f"Ngưỡng conf   : {conf_thr:.2f} (chốt trên val từ {args.conf_file})",
        f"Kích thước    : imgsz={args.imgsz}, IoU>=0.5, device={args.device}",
        f"Tập test      : {len(images)} ảnh | GT o_ga={total_gt_pothole}, GT vet_nut={total_gt_crack}",
        f"Tốc độ suy luận: {elapsed_ms:.1f} ms/ảnh",
        "",
        f"Kết quả test: mAP50 = {map50:.4f}, mAP50-95 = {map50_95:.4f}",
        f"  - Tổng thể (conf={conf_thr:.2f}): Precision = {metrics['all']['P']:.4f}, Recall = {metrics['all']['R']:.4f}, F1 = {metrics['all']['F1']:.4f} (TP={metrics['all']['tp']}, FP={metrics['all']['fp']}, FN={metrics['all']['fn']})",
        f"  - Lớp o_ga (conf={conf_thr:.2f}): Precision = {metrics['o_ga']['P']:.4f}, Recall = {metrics['o_ga']['R']:.4f}, F1 = {metrics['o_ga']['F1']:.4f} (TP={metrics['o_ga']['tp']}, FP={metrics['o_ga']['fp']}, FN={metrics['o_ga']['fn']})",
        f"  - Lớp vet_nut (conf={conf_thr:.2f}): Precision = {metrics['vet_nut']['P']:.4f}, Recall = {metrics['vet_nut']['R']:.4f}, F1 = {metrics['vet_nut']['F1']:.4f} (TP={metrics['vet_nut']['tp']}, FP={metrics['vet_nut']['fp']}, FN={metrics['vet_nut']['fn']})",
        "",
        f"Số ảnh test có lỗi (FP+FN > 0): {len(error_cases)} / {len(images)}",
        "Các ảnh lỗi đã lưu tại docs/errors/:",
    ]
    lines.extend(f"  - {e}" for e in saved_errors)

    if args.include_zeroshot:
        zs = run_zeroshot_eval("test", conf_thr=args.zeroshot_conf, device=args.device)
        lines.extend(
            [
                "",
                f"=== Baseline Zero-shot (YOLO-World yolov8s-worldv2, conf={args.zeroshot_conf:.2f}) trên cùng tập TEST ===",
                f"  - Tổng thể: Precision = {zs['all']['P']:.4f}, Recall = {zs['all']['R']:.4f}, F1 = {zs['all']['F1']:.4f}",
                f"  - Lớp o_ga: Precision = {zs['o_ga']['P']:.4f}, Recall = {zs['o_ga']['R']:.4f}, F1 = {zs['o_ga']['F1']:.4f}",
                f"  - Lớp vet_nut: Precision = {zs['vet_nut']['P']:.4f}, Recall = {zs['vet_nut']['R']:.4f}, F1 = {zs['vet_nut']['F1']:.4f}",
            ]
        )

    report = "\n".join(lines) + "\n"
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_TXT.write_text(report, encoding="utf-8")
    print(report)
    print(f"Đã lưu log đo test tại: {METRICS_TXT}")


if __name__ == "__main__":
    main()
