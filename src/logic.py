"""Lớp luật nghiệp vụ cho RoadGuard: đếm lỗi, tính điểm nghiêm trọng, ra quyết định và chống nhấp nháy video."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

CLASS_NAMES = {0: "o_ga", 1: "vet_nut"}
CLASS_LABELS_VI = {0: "O ga", 1: "Vet nut"}
CLASS_COLORS_BGR = {
    0: (40, 40, 235),   # Đỏ cho ổ gà
    1: (0, 165, 255),   # Cam cho vết nứt
}

LEVEL_COLORS_BGR = {
    "AN TOAN": (60, 170, 60),
    "CAN THEO DOI": (0, 175, 235),
    "NGUY HIEM": (35, 35, 220),
}


@dataclass
class Detection:
    cls_id: int
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class FrameAssessment:
    pothole_count: int
    crack_count: int
    pothole_area_pct: float
    crack_area_pct: float
    total_area_pct: float
    severity_score: float
    level: str
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "pothole_count": self.pothole_count,
            "crack_count": self.crack_count,
            "pothole_area_pct": round(self.pothole_area_pct, 2),
            "crack_area_pct": round(self.crack_area_pct, 2),
            "total_area_pct": round(self.total_area_pct, 2),
            "severity_score": round(self.severity_score, 1),
            "level": self.level,
            "recommendation": self.recommendation,
        }


def assess_frame(detections: list[Detection], img_w: int, img_h: int) -> FrameAssessment:
    """Đánh giá mức độ hư hại mặt đường từ danh sách detection trên một ảnh/frame."""
    img_area = max(float(img_w * img_h), 1.0)
    potholes = [d for d in detections if d.cls_id == 0]
    cracks = [d for d in detections if d.cls_id == 1]

    p_area_pct = min(100.0, sum(d.area for d in potholes) / img_area * 100.0)
    c_area_pct = min(100.0, sum(d.area for d in cracks) / img_area * 100.0)
    tot_area_pct = min(100.0, p_area_pct + c_area_pct)

    # Trọng số ổ gà cao hơn vết nứt vì rủi ro mất an toàn giao thông lớn hơn
    severity = min(
        100.0,
        len(potholes) * 28.0 + p_area_pct * 2.2 + len(cracks) * 10.0 + c_area_pct * 0.8,
    )

    if len(potholes) >= 2 or p_area_pct >= 6.0 or severity >= 55.0:
        level = "NGUY HIEM"
        rec = "Ưu tiên sửa chữa gấp: phát hiện nhiều ổ gà hoặc vùng hư hại lớn."
    elif len(potholes) >= 1 or len(cracks) >= 2 or severity >= 18.0:
        level = "CAN THEO DOI"
        rec = "Lên lịch bảo trì định kỳ: mặt đường có vết nứt hoặc ổ gà nhỏ."
    else:
        level = "AN TOAN"
        rec = "Mặt đường ổn định, chưa cần can thiệp bảo trì."

    return FrameAssessment(
        pothole_count=len(potholes),
        crack_count=len(cracks),
        pothole_area_pct=p_area_pct,
        crack_area_pct=c_area_pct,
        total_area_pct=tot_area_pct,
        severity_score=severity,
        level=level,
        recommendation=rec,
    )


class HysteresisAlert:
    """Bộ lọc chống nhấp nháy cảnh báo trên video (bật sau N frame liền, tắt sau M frame liền)."""

    def __init__(self, on_frames: int = 3, off_frames: int = 5) -> None:
        self.on_frames = max(1, int(on_frames))
        self.off_frames = max(1, int(off_frames))
        self.on_run = 0
        self.off_run = 0
        self.alert = False
        self.transitions = 0

    def update(self, seen_danger: bool) -> bool:
        prev = self.alert
        if seen_danger:
            self.on_run += 1
            self.off_run = 0
        else:
            self.on_run = 0
            self.off_run += 1

        if self.on_run >= self.on_frames:
            self.alert = True
        if self.off_run >= self.off_frames:
            self.alert = False
        if self.alert != prev:
            self.transitions += 1
        return self.alert


def draw_overlay(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    assessment: FrameAssessment,
    video_alert: bool | None = None,
) -> np.ndarray:
    """Vẽ bounding box và thanh trạng thái quyết định lên ảnh."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    for det in detections:
        color = CLASS_COLORS_BGR.get(det.cls_id, (255, 255, 0))
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        label = f"{CLASS_LABELS_VI.get(det.cls_id, det.cls_id)} {det.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        ty1 = max(0, y1 - th - 8)
        cv2.rectangle(vis, (x1, ty1), (x1 + tw + 8, ty1 + th + 8), color, -1)
        cv2.putText(
            vis,
            label,
            (x1 + 4, ty1 + th + 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    banner_h = max(44, int(h * 0.08))
    status_key = "NGUY HIEM" if video_alert is True else assessment.level
    bg = LEVEL_COLORS_BGR.get(status_key, (60, 60, 60))
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), bg, -1)
    cv2.addWeighted(overlay, 0.82, vis, 0.18, 0, vis)

    alert_tag = ""
    if video_alert is not None:
        alert_tag = " | CANH BAO VIDEO: BAT" if video_alert else " | CANH BAO VIDEO: TAT"
    text = (
        f"[{assessment.level}] Diem: {assessment.severity_score:.0f}/100 | "
        f"O ga: {assessment.pothole_count} ({assessment.pothole_area_pct:.1f}%) | "
        f"Vet nut: {assessment.crack_count} ({assessment.crack_area_pct:.1f}%){alert_tag}"
    )
    font_scale = max(0.45, min(0.7, w / 1100.0))
    cv2.putText(
        vis,
        text,
        (12, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return vis
