"""RoadGuard — Ứng dụng Web (FastAPI) & CLI phát hiện ổ gà, vết nứt và cảnh báo bảo trì đường bộ.

Cách chạy Web App từ gốc repo:
    python src/app.py
    (Sau đó mở http://127.0.0.1:7860 trên trình duyệt)

Cách chạy nhanh chế độ CLI (kiểm tra 1 ảnh):
    python src/app.py --cli dataset/images/test/<ten-anh>.jpg
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from ultralytics import YOLO

from logic import Detection, HysteresisAlert, assess_frame, draw_overlay

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "models" / "final.pt"
DEFAULT_CONF_FILE = ROOT / "models" / "conf.txt"

app = FastAPI(title="RoadGuard — 2D Perception Vision App")
_MODEL_CACHE: dict[str, YOLO] = {}


def load_default_conf() -> float:
    if DEFAULT_CONF_FILE.exists():
        try:
            return float(DEFAULT_CONF_FILE.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
    return 0.25


def get_model(weights: Path = DEFAULT_WEIGHTS) -> YOLO:
    key = str(weights.resolve())
    if key not in _MODEL_CACHE:
        if not weights.exists():
            raise FileNotFoundError(f"Không tìm thấy trọng số tại {weights}")
        _MODEL_CACHE[key] = YOLO(key)
    return _MODEL_CACHE[key]


def predict_detections(frame_bgr: np.ndarray, conf: float, imgsz: int = 640) -> list[Detection]:
    model = get_model()
    device = "0" if torch.cuda.is_available() else "cpu"
    res = model.predict(frame_bgr, conf=conf, iou=0.45, imgsz=imgsz, device=device, verbose=False)[0]
    dets: list[Detection] = []
    if res.boxes is not None and len(res.boxes) > 0:
        for box, score, cls_id in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy().astype(int),
        ):
            dets.append(
                Detection(
                    cls_id=int(cls_id),
                    conf=float(score),
                    x1=float(box[0]),
                    y1=float(box[1]),
                    x2=float(box[2]),
                    y2=float(box[3]),
                )
            )
    return dets


def bgr_to_data_url(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>RoadGuard — Phát hiện ổ gà & vết nứt mặt đường</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --ink:#f1f5f9; --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
    * { box-sizing:border-box; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }
    body { margin:0; background:var(--bg); color:var(--ink); padding:24px; }
    .wrap { max-width:1100px; margin:0 auto; }
    h1 { margin:0 0 6px; font-size:26px; }
    .sub { color:var(--muted); margin:0 0 20px; }
    .grid { display:grid; grid-template-columns:360px 1fr; gap:20px; }
    @media (max-width:860px){ .grid{ grid-template-columns:1fr; } }
    .card { background:var(--card); border-radius:14px; padding:18px; border:1px solid #334155; }
    label { display:block; font-size:13px; color:var(--muted); margin:12px 0 6px; }
    input[type=file], input[type=range], input[type=number] { width:100%; }
    button { margin-top:14px; width:100%; padding:11px; border:0; border-radius:10px; background:var(--accent); color:#0b1220; font-weight:700; cursor:pointer; font-size:15px; }
    button:disabled { opacity:.5; cursor:wait; }
    .badge { display:inline-block; padding:6px 12px; border-radius:999px; font-weight:700; font-size:14px; margin-bottom:10px; }
    .badge.ok { background:rgba(34,197,94,.2); color:var(--ok); }
    .badge.warn { background:rgba(245,158,11,.2); color:var(--warn); }
    .badge.bad { background:rgba(239,68,68,.2); color:var(--bad); }
    .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:12px 0; }
    .stat { background:#0f172a; padding:10px; border-radius:10px; text-align:center; }
    .stat b { display:block; font-size:22px; }
    .stat span { font-size:12px; color:var(--muted); }
    img#preview { width:100%; border-radius:10px; display:none; margin-top:10px; border:1px solid #334155; }
    .tabs { display:flex; gap:10px; margin-bottom:16px; }
    .tab { width:auto; margin:0; padding:8px 16px; background:#1e293b; color:var(--ink); border:1px solid #334155; }
    .tab.active { background:var(--accent); color:#0b1220; border-color:var(--accent); }
    .hidden { display:none; }
    pre { background:#0f172a; padding:12px; border-radius:10px; overflow:auto; font-size:12px; color:#cbd5e1; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>RoadGuard · Kiểm tra hư hại mặt đường</h1>
  <p class="sub">Phát hiện <b>ổ gà (o_ga)</b> & <b>vết nứt (vet_nut)</b> → Tính điểm nghiêm trọng & cảnh báo bảo trì (ngưỡng mặc định từ <code>models/conf.txt</code>).</p>

  <div class="tabs">
    <button class="tab active" onclick="switchTab('img', this)">Kiểm tra Ảnh</button>
    <button class="tab" onclick="switchTab('vid', this)">Kiểm tra Video (Chống nhấp nháy N/M frame)</button>
  </div>

  <div id="tab-img" class="grid">
    <div class="card">
      <label>Chọn ảnh mặt đường (.jpg, .png)</label>
      <input type="file" id="imgFile" accept="image/*" />
      <label>Ngưỡng confidence: <b id="confVal">__DEFAULT_CONF__</b></label>
      <input type="range" id="confSlider" min="0.05" max="0.90" step="0.01" value="__DEFAULT_CONF__" oninput="document.getElementById('confVal').textContent=this.value" />
      <button id="btnImg" onclick="runImage()">Phân tích ảnh</button>
      <button id="btnCsv" class="hidden" style="background:#334155;color:#f1f5f9" onclick="downloadCsv()">Tải báo cáo CSV</button>
    </div>
    <div class="card">
      <div id="resArea"><p style="color:var(--muted)">Tải một ảnh mặt đường và bấm <b>Phân tích ảnh</b> để xem kết quả.</p></div>
      <img id="preview" alt="Kết quả phân tích" />
    </div>
  </div>

  <div id="tab-vid" class="grid hidden">
    <div class="card">
      <label>Chọn video ngắn (.mp4, .avi, .mov)</label>
      <input type="file" id="vidFile" accept="video/*" />
      <label>Ngưỡng confidence</label>
      <input type="number" id="vConf" min="0.05" max="0.90" step="0.01" value="__DEFAULT_CONF__" />
      <label>Bật cảnh báo sau N frame liên tiếp</label>
      <input type="number" id="vOn" min="1" max="15" value="3" />
      <label>Tắt cảnh báo sau M frame sạch liên tiếp</label>
      <input type="number" id="vOff" min="1" max="20" value="5" />
      <button id="btnVid" onclick="runVideo()">Phân tích video</button>
    </div>
    <div class="card">
      <div id="vidRes"><p style="color:var(--muted)">Tải video để kiểm tra bộ lọc chống nhấp nháy theo thời gian.</p></div>
    </div>
  </div>
</div>
<script>
let lastCsv = "";
function switchTab(name, el){
  document.getElementById('tab-img').classList.toggle('hidden', name !== 'img');
  document.getElementById('tab-vid').classList.toggle('hidden', name !== 'vid');
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  el.classList.add('active');
}
async function runImage(){
  const f = document.getElementById('imgFile').files[0];
  if(!f){ alert('Hãy chọn một ảnh trước!'); return; }
  const btn = document.getElementById('btnImg');
  btn.disabled = true; btn.textContent = 'Đang phân tích...';
  const fd = new FormData();
  fd.append('file', f);
  fd.append('conf', document.getElementById('confSlider').value);
  try {
    const r = await fetch('/api/analyze-image', { method:'POST', body:fd });
    const d = await r.json();
    const cls = d.assessment.level === 'AN TOAN' ? 'ok' : (d.assessment.level === 'CAN THEO DOI' ? 'warn' : 'bad');
    document.getElementById('resArea').innerHTML = `
      <span class="badge ${cls}">${d.assessment.level} · Điểm ${d.assessment.severity_score}/100</span>
      <p style="margin:4px 0 10px">${d.assessment.recommendation}</p>
      <div class="stats">
        <div class="stat"><b>${d.assessment.pothole_count}</b><span>Ổ gà (${d.assessment.pothole_area_pct}%)</span></div>
        <div class="stat"><b>${d.assessment.crack_count}</b><span>Vết nứt (${d.assessment.crack_area_pct}%)</span></div>
        <div class="stat"><b>${d.assessment.total_area_pct}%</b><span>Tổng diện tích lỗi</span></div>
      </div>`;
    const img = document.getElementById('preview');
    img.src = d.image_data_url; img.style.display = 'block';
    lastCsv = d.csv_text;
    document.getElementById('btnCsv').classList.remove('hidden');
  } finally {
    btn.disabled = false; btn.textContent = 'Phân tích ảnh';
  }
}
function downloadCsv(){
  const blob = new Blob([lastCsv], {type:'text/csv;charset=utf-8;'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'roadguard_report.csv'; a.click();
}
async function runVideo(){
  const f = document.getElementById('vidFile').files[0];
  if(!f){ alert('Hãy chọn một video!'); return; }
  const btn = document.getElementById('btnVid');
  btn.disabled = true; btn.textContent = 'Đang xử lý video...';
  const fd = new FormData();
  fd.append('file', f);
  fd.append('conf', document.getElementById('vConf').value);
  fd.append('on_frames', document.getElementById('vOn').value);
  fd.append('off_frames', document.getElementById('vOff').value);
  try {
    const r = await fetch('/api/analyze-video', { method:'POST', body:fd });
    const d = await r.json();
    document.getElementById('vidRes').innerHTML = `
      <h3>Kết quả phân tích Video (${d.total_frames} frame)</h3>
      <div class="stats">
        <div class="stat"><b>${d.danger_frames}</b><span>Frame có hư hại</span></div>
        <div class="stat"><b>${d.alert_frames}</b><span>Frame bật cảnh báo</span></div>
        <div class="stat"><b>${d.transitions}</b><span>Lần chuyển trạng thái</span></div>
      </div>
      <p style="color:var(--muted)">Bộ lọc chống nhấp nháy: bật sau <b>${d.on_frames}</b> frame, tắt sau <b>${d.off_frames}</b> frame sạch.</p>
      <pre>${d.preview_log}</pre>`;
  } finally {
    btn.disabled = false; btn.textContent = 'Phân tích video';
  }
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE.replace("__DEFAULT_CONF__", f"{load_default_conf():.2f}")


@app.post("/api/analyze-image")
async def api_analyze_image(file: UploadFile = File(...), conf: float = Form(0.25)):
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return JSONResponse({"error": "Không giải mã được ảnh"}, status_code=400)

    h, w = frame_bgr.shape[:2]
    dets = predict_detections(frame_bgr, conf=conf)
    assessment = assess_frame(dets, w, h)
    vis_bgr = draw_overlay(frame_bgr, dets, assessment)

    buf = io.StringIO()
    d = assessment.to_dict()
    writer = csv.DictWriter(buf, fieldnames=list(d.keys()))
    writer.writeheader()
    writer.writerow(d)

    return {
        "assessment": d,
        "image_data_url": bgr_to_data_url(vis_bgr),
        "csv_text": buf.getvalue(),
    }


@app.post("/api/analyze-video")
async def api_analyze_video(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    on_frames: int = Form(3),
    off_frames: int = Form(5),
):
    raw = await file.read()
    tmp_in = Path(tempfile.gettempdir()) / f"roadguard_in_{file.filename or 'video.mp4'}"
    tmp_in.write_bytes(raw)

    cap = cv2.VideoCapture(str(tmp_in))
    hyst = HysteresisAlert(on_frames=on_frames, off_frames=off_frames)
    total_frames = 0
    danger_frames = 0
    alert_frames = 0
    log_lines = ["frame,potholes,cracks,severity,level,alert_on"]

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        total_frames += 1
        h, w = frame_bgr.shape[:2]
        dets = predict_detections(frame_bgr, conf=conf)
        assessment = assess_frame(dets, w, h)
        is_danger = assessment.level == "NGUY HIEM" or assessment.pothole_count >= 1
        if is_danger:
            danger_frames += 1
        alert_on = hyst.update(is_danger)
        if alert_on:
            alert_frames += 1
        if len(log_lines) <= 25:
            log_lines.append(
                f"{total_frames},{assessment.pothole_count},{assessment.crack_count},"
                f"{assessment.severity_score:.1f},{assessment.level},{int(alert_on)}"
            )
    cap.release()
    tmp_in.unlink(missing_ok=True)

    return {
        "total_frames": total_frames,
        "danger_frames": danger_frames,
        "alert_frames": alert_frames,
        "transitions": hyst.transitions,
        "on_frames": on_frames,
        "off_frames": off_frames,
        "preview_log": "\n".join(log_lines),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy RoadGuard Web App (FastAPI) hoặc CLI.")
    parser.add_argument("--cli", type=str, default="", help="Đường dẫn ảnh để chạy nhanh chế độ CLI")
    parser.add_argument("--out", type=str, default="runs/cli_result.jpg", help="Đường dẫn ảnh đầu ra khi dùng --cli")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    conf = args.conf if args.conf is not None else load_default_conf()

    if args.cli:
        img_path = Path(args.cli)
        frame_bgr = cv2.imread(str(img_path))
        if frame_bgr is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")
        h, w = frame_bgr.shape[:2]
        dets = predict_detections(frame_bgr, conf=conf)
        assessment = assess_frame(dets, w, h)
        vis_bgr = draw_overlay(frame_bgr, dets, assessment)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), vis_bgr)
        print(f"[CLI] Ảnh: {img_path.name} | Ngưỡng: {conf:.2f}")
        print(f"      Kết quả: {assessment.to_dict()}")
        print(f"      Đã lưu ảnh overlay tại: {out_path}")
        return

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
