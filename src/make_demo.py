"""Tạo bộ demo trực quan cho RoadGuard tại docs/demo/ (ảnh ca đúng, ca khó, ca sai + demo.gif).

Cách chạy từ gốc repo sau khi đã chạy evaluate.py:
    python src/make_demo.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from app import load_default_conf, predict_detections
from logic import HysteresisAlert, assess_frame, draw_overlay
from tune_threshold import load_gt_boxes
from evaluate import count_img_errors

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
META_CSV = DS_DIR / "metadata.csv"
DEMO_DIR = ROOT / "docs" / "demo"


def fit_canvas(bgr: np.ndarray, size: tuple[int, int] = (720, 480), caption: str = "") -> Image.Image:
    w_t, h_t = size
    h, w = bgr.shape[:2]
    scale = min(w_t / w, (h_t - 40) / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((h_t, w_t, 3), 24, dtype=np.uint8)
    y0 = 40 + (h_t - 40 - nh) // 2
    x0 = (w_t - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    cv2.rectangle(canvas, (0, 0), (w_t, 40), (18, 22, 32), -1)
    cv2.putText(
        canvas,
        caption,
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 245, 255),
        2,
        cv2.LINE_AA,
    )
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def make_hysteresis_plot(out_path: Path) -> None:
    """Minh họa bộ lọc chống nhấp nháy N=3, M=5 trên chuỗi 50 frame giả lập từ đầu ra detector."""
    raw_seen = [0] * 10 + [1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    hyst = HysteresisAlert(on_frames=3, off_frames=5)
    filtered = [int(hyst.update(bool(x))) for x in raw_seen]

    t = np.arange(len(raw_seen))
    fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=120)
    ax.step(t, raw_seen, where="mid", label="Raw detector (nhấp nháy)", color="#e67e22", alpha=0.8, linewidth=1.8)
    ax.step(t, filtered, where="mid", label="Hysteresis N=3, M=5 (ổn định)", color="#c0392b", linewidth=2.5)
    ax.set_ylim(-0.15, 1.25)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["TAT", "BAT"])
    ax.set_xlabel("Frame")
    ax.set_title("RoadGuard · Bộ lọc chống nhấp nháy cảnh báo video (N=3, M=5)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    conf = load_default_conf()
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    roles: dict[str, str] = {}
    with META_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            roles[row["filename"]] = row.get("role", "")

    test_imgs = sorted((DS_DIR / "images" / "test").glob("*.jpg"))
    lbl_dir = DS_DIR / "labels" / "test"

    correct_case = None
    hard_case = None
    error_case = None

    for img_path in test_imgs:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        dets = predict_detections(bgr, conf=conf)
        gts = load_gt_boxes(lbl_dir / img_path.with_suffix(".txt").name, w, h)
        preds = [(d.cls_id, d.conf, np.array([d.x1, d.y1, d.x2, d.y2], dtype=np.float32)) for d in dets]
        tp, fp, fn = count_img_errors(gts, preds, iou_thr=0.5)
        assessment = assess_frame(dets, w, h)
        vis = draw_overlay(bgr, dets, assessment)

        if correct_case is None and tp >= 1 and fp == 0 and fn == 0 and assessment.pothole_count >= 1:
            correct_case = (img_path.name, vis)
        if hard_case is None and roles.get(img_path.name) == "hard_negative" and fp == 0:
            hard_case = (img_path.name, vis)
        if error_case is None and (fp + fn) >= 1:
            error_case = (img_path.name, vis, fp, fn)

    # Fallback nếu chưa chọn đủ 3 loại
    if correct_case is None and test_imgs:
        bgr = cv2.imread(str(test_imgs[0]))
        dets = predict_detections(bgr, conf=conf)
        correct_case = (test_imgs[0].name, draw_overlay(bgr, dets, assess_frame(dets, bgr.shape[1], bgr.shape[0])))
    if hard_case is None and len(test_imgs) > 1:
        bgr = cv2.imread(str(test_imgs[1]))
        dets = predict_detections(bgr, conf=conf)
        hard_case = (test_imgs[1].name, draw_overlay(bgr, dets, assess_frame(dets, bgr.shape[1], bgr.shape[0])))
    if error_case is None and len(test_imgs) > 2:
        bgr = cv2.imread(str(test_imgs[2]))
        dets = predict_detections(bgr, conf=conf)
        error_case = (test_imgs[2].name, draw_overlay(bgr, dets, assess_frame(dets, bgr.shape[1], bgr.shape[0])), 0, 0)

    frames: list[Image.Image] = []

    # Slide 1: Tiêu đề vấn đề
    title_bgr = np.full((480, 720, 3), 22, dtype=np.uint8)
    cv2.putText(title_bgr, "RoadGuard · Demo", (42, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(title_bgr, "Phat hien o ga & vet nut mat duong -> Canh bao bao tri", (42, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (120, 210, 255), 2, cv2.LINE_AA)
    cv2.putText(title_bgr, f"Model: fine-tuned YOLO | Nguong conf={conf:.2f} (chot tren val)", (42, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (210, 215, 225), 2, cv2.LINE_AA)
    cv2.putText(title_bgr, "Trinh bay: Ca dung -> Ca kho (duong tot/nhieu) -> Ca sai", (42, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (160, 235, 170), 2, cv2.LINE_AA)
    frames.append(Image.fromarray(cv2.cvtColor(title_bgr, cv2.COLOR_BGR2RGB)))

    if correct_case:
        cv2.imwrite(str(DEMO_DIR / "01_ca_dung.jpg"), correct_case[1])
        frames.append(fit_canvas(correct_case[1], caption=f"1. CA DUNG (test): {correct_case[0]}"))
    if hard_case:
        cv2.imwrite(str(DEMO_DIR / "02_ca_kho_negative.jpg"), hard_case[1])
        frames.append(fit_canvas(hard_case[1], caption=f"2. CA KHO / DUONG TOT (test): {hard_case[0]}"))
    if error_case:
        cv2.imwrite(str(DEMO_DIR / "03_ca_sai.jpg"), error_case[1])
        frames.append(fit_canvas(error_case[1], caption=f"3. CA SAI (FP={error_case[2]}, FN={error_case[3]}): {error_case[0]}"))

    hyst_path = DEMO_DIR / "04_chong_nhap_nhay_video.png"
    make_hysteresis_plot(hyst_path)
    hyst_bgr = cv2.imread(str(hyst_path))
    if hyst_bgr is not None:
        frames.append(fit_canvas(hyst_bgr, caption="4. CHONG NHAP NHAY CANH BAO VIDEO (N=3, M=5)"))

    if frames:
        gif_path = DEMO_DIR / "demo.gif"
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=2400,
            loop=0,
            optimize=True,
        )
        print(f"Đã tạo demo GIF ({gif_path.stat().st_size / 1024:.1f} KB) và các ảnh tại {DEMO_DIR}")


if __name__ == "__main__":
    main()
