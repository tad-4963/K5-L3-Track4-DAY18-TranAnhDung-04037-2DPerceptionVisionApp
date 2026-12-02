"""Huấn luyện (fine-tune) YOLO cho RoadGuard trên dataset/data.yaml.

Tự động chép log (results.csv -> docs/train-log.csv) và trọng số tốt nhất
(best.pt -> models/final.pt) ra khỏi thư mục runs/ (bị Git bỏ qua).

Cách chạy từ gốc repo:
    python src/train.py --model yolo11n.pt --epochs 35 --imgsz 512 --batch 8 --tag base
    python src/train.py --model yolo11n.pt --epochs 35 --imgsz 512 --batch 8 --tag aug --aug-strong
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.engine.trainer import BaseTrainer

# Fallback đọc results.csv bằng pandas nếu môi trường không cài polars
try:
    import polars  # noqa: F401
except ImportError:
    def _read_results_csv_pandas(self):
        try:
            df = pd.read_csv(self.csv)
            df.columns = [c.strip() for c in df.columns]
            return df.to_dict(orient="list")
        except Exception:
            return {}

    BaseTrainer.read_results_csv = _read_results_csv_pandas

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "dataset" / "data.yaml"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO cho RoadGuard.")
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained checkpoint (vd: yolo26n.pt, yolo11n.pt, yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="base", help="Tên lượt thử nghiệm trong runs/train/<tag>")
    parser.add_argument("--aug-strong", action="store_true", help="Bật augmentation mạnh hơn (độ sáng, lật, scale, mosaic)")
    parser.add_argument("--export-final", action="store_true", help="Chép best.pt -> models/final.pt và results.csv -> docs/train-log.csv")
    args = parser.parse_args()

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Không thấy {DATA_YAML}.")

    train_kwargs = dict(
        data=str(DATA_YAML.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=str((ROOT / "runs" / "train").resolve()),
        name=args.tag,
        exist_ok=True,
        patience=15,
        plots=False,
        amp=True if args.device != "cpu" else False,
    )

    if args.aug_strong:
        train_kwargs.update(
            hsv_h=0.02,
            hsv_s=0.6,
            hsv_v=0.45,
            degrees=8.0,
            translate=0.12,
            scale=0.55,
            fliplr=0.5,
            mosaic=1.0,
            mixup=0.1,
            close_mosaic=8,
        )
    else:
        train_kwargs.update(
            hsv_h=0.015,
            hsv_s=0.4,
            hsv_v=0.3,
            degrees=0.0,
            fliplr=0.5,
            mosaic=0.7,
            mixup=0.0,
            close_mosaic=5,
        )

    print(f"=== Train tag='{args.tag}' | model={args.model} | device={args.device} | imgsz={args.imgsz} ===")
    model = YOLO(args.model)
    model.train(**train_kwargs)

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    results_csv = save_dir / "results.csv"
    print(f"Thư mục lưu train: {save_dir}")

    # Đo nhanh trên val để ghi nhận so sánh thí nghiệm
    val_model = YOLO(str(best_pt))
    val_metrics = val_model.val(
        data=str(DATA_YAML.resolve()),
        split="val",
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        verbose=False,
    )
    print(
        f"[VAL · {args.tag}] mAP50 = {val_metrics.box.map50:.4f} | "
        f"mAP50-95 = {val_metrics.box.map:.4f} | "
        f"P = {val_metrics.box.mp:.4f} | R = {val_metrics.box.mr:.4f}"
    )

    if args.export_final:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        if best_pt.exists():
            shutil.copy2(best_pt, MODELS_DIR / "final.pt")
            print(f"Đã chép checkpoint chốt -> {MODELS_DIR / 'final.pt'}")
        if results_csv.exists():
            shutil.copy2(results_csv, DOCS_DIR / "train-log.csv")
            print(f"Đã chép log train -> {DOCS_DIR / 'train-log.csv'}")


if __name__ == "__main__":
    main()
