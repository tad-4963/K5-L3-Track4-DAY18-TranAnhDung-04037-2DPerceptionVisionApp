"""Tải, tuyển chọn, hợp nhất và làm sạch bộ dữ liệu 2 lớp (0: o_ga, 1: vet_nut) cho RoadGuard.

Nguồn dữ liệu công khai (ghi rõ trong Data Card — dataset/metadata.csv):
1. Ryukijano/Pothole-detection-Yolov8 (CC BY 4.0, nguồn gốc Roboflow potholes-detection-d4rma)
   -> Ánh xạ lớp 0 -> 0 (o_ga).
2. STAM/genova-road-damage (COCO format, video hành trình đường phố Genova)
   -> Ánh xạ D40 (id 3) -> 0 (o_ga); D00/D10/D20 (id 0, 1, 2) -> 1 (vet_nut);
   -> Tuyển thêm ảnh chỉ có tombino (nắp cống) / mặt đường sạch làm hard negative (nhãn rỗng).

Chống rò rỉ dữ liệu:
- Giữ nguyên phân tách split độc lập (train/val/test) theo nguồn/đoạn video của từng dataset.
- Lọc ảnh trùng/gần trùng bằng perceptual dHash (Hamming <= 4) xuyên suốt cả 3 tập.

Cách chạy từ gốc repo:
    python -u src/prepare_dataset.py
"""
from __future__ import annotations

import csv
import io
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "dataset"
META_CSV = DS_DIR / "metadata.csv"
DATA_YAML = DS_DIR / "data.yaml"

HF_POTHOLE_BASE = "https://huggingface.co/datasets/Ryukijano/Pothole-detection-Yolov8"
HF_GENOVA_BASE = "https://huggingface.co/datasets/STAM/genova-road-damage"

HEADERS = {"User-Agent": "RoadGuardLab18/1.0"}


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming_dist(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def download_bytes(session: requests.Session, url: str) -> bytes | None:
    try:
        r = session.get(url, timeout=25)
        if r.status_code == 200 and len(r.content) > 2000:
            return r.content
    except Exception:
        pass
    return None


def download_text(session: requests.Session, url: str) -> str | None:
    try:
        r = session.get(url, timeout=20)
        if r.status_code == 200:
            return r.text
    except Exception:
        pass
    return None


def gather_pothole_tasks(session: requests.Session, limits: dict[str, int], seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    split_map = {"train": "train", "val": "valid", "test": "test"}

    for sp, hf_sp in split_map.items():
        r = session.get(
            f"https://huggingface.co/api/datasets/Ryukijano/Pothole-detection-Yolov8/tree/main/{hf_sp}/images",
            timeout=20,
        )
        r.raise_for_status()
        files = [f["path"] for f in r.json() if f["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
        rng.shuffle(files)
        for img_rel in files[: limits[sp]]:
            stem = Path(img_rel).stem
            lbl_rel = f"{hf_sp}/labels/{stem}.txt"
            tasks.append(
                {
                    "split": sp,
                    "source_dataset": "Ryukijano/Pothole-detection-Yolov8",
                    "source_id": f"rf_pothole_{hf_sp}",
                    "license": "CC BY 4.0",
                    "role": "pothole",
                    "img_url": f"{HF_POTHOLE_BASE}/resolve/main/{img_rel}",
                    "lbl_url": f"{HF_POTHOLE_BASE}/resolve/main/{lbl_rel}",
                    "out_stem": f"pothole_{sp}_{stem[:32]}",
                }
            )
    return tasks


def gather_genova_tasks(
    session: requests.Session,
    pos_limits: dict[str, int],
    neg_limits: dict[str, int],
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + 1)
    tasks: list[dict[str, Any]] = []
    split_map = {"train": "train", "val": "validation", "test": "test"}

    # RDD mapping: D40(3)->0 (o_ga), D00(0)/D10(1)/D20(2)->1 (vet_nut)
    cat_map = {3: 0, 0: 1, 1: 1, 2: 1}

    for sp, hf_sp in split_map.items():
        url = f"{HF_GENOVA_BASE}/resolve/main/annotations/instances_{hf_sp}.json"
        data = session.get(url, timeout=25).json()

        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in data["annotations"]:
            anns_by_img[ann["image_id"]].append(ann)

        pos_items = []
        neg_items = []
        for img in data["images"]:
            anns = anns_by_img.get(img["id"], [])
            mapped_boxes = []
            has_tombino = False
            w = float(img["width"])
            h = float(img["height"])
            for a in anns:
                cid = a["category_id"]
                if cid == 4:
                    has_tombino = True
                if cid in cat_map:
                    x, y, bw, bh = a["bbox"]
                    cx = np.clip((x + bw / 2.0) / w, 0.0, 1.0)
                    cy = np.clip((y + bh / 2.0) / h, 0.0, 1.0)
                    nw = np.clip(bw / w, 0.0, 1.0)
                    nh = np.clip(bh / h, 0.0, 1.0)
                    if nw > 0.005 and nh > 0.005:
                        mapped_boxes.append(f"{cat_map[cid]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            fname = img["file_name"]
            vid_id = Path(fname).stem.split("_t")[0]
            item = {
                "split": sp,
                "source_dataset": "STAM/genova-road-damage",
                "source_id": f"genova_{hf_sp}_{vid_id}",
                "license": "STAM Genova Road Damage (Research/Educational)",
                "img_url": f"{HF_GENOVA_BASE}/resolve/main/{fname}",
                "yolo_lines": mapped_boxes,
                "out_stem": f"genova_{sp}_{Path(fname).stem}",
            }
            if mapped_boxes:
                item["role"] = "crack_or_pothole"
                pos_items.append(item)
            elif has_tombino:
                item["role"] = "hard_negative"
                neg_items.append(item)

        rng.shuffle(pos_items)
        rng.shuffle(neg_items)
        tasks.extend(pos_items[: pos_limits[sp]])
        tasks.extend(neg_items[: neg_limits[sp]])

    return tasks


def fetch_task(session: requests.Session, task: dict[str, Any]) -> tuple[dict[str, Any], bytes | None, list[str] | None]:
    sp = task["split"]
    existing_img = DS_DIR / "images" / sp / f"{task['out_stem']}.jpg"
    existing_lbl = DS_DIR / "labels" / sp / f"{task['out_stem']}.txt"
    if existing_img.exists() and existing_lbl.exists():
        return task, existing_img.read_bytes(), existing_lbl.read_text(encoding="utf-8").splitlines()

    img_bytes = download_bytes(session, task["img_url"])
    if not img_bytes:
        return task, None, None
    if "yolo_lines" in task:
        return task, img_bytes, task["yolo_lines"]
    txt = download_text(session, task["lbl_url"])
    if txt is None:
        return task, None, None
    lines = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            cx, cy, bw, bh = map(float, parts[1:])
            if 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0:
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return task, img_bytes, lines


def main() -> None:
    session = make_session()
    print("=== Bước 1: Lập danh sách ảnh từ 2 dataset công khai ===", flush=True)
    pothole_tasks = gather_pothole_tasks(session, {"train": 55, "val": 14, "test": 14})
    genova_tasks = gather_genova_tasks(
        session,
        pos_limits={"train": 55, "val": 14, "test": 14},
        neg_limits={"train": 10, "val": 4, "test": 4},
    )
    all_tasks = pothole_tasks + genova_tasks
    wanted_stems = {(t["split"], t["out_stem"]) for t in all_tasks}
    print(f"Tổng ứng viên tải: {len(all_tasks)} ảnh ({len(pothole_tasks)} Pothole + {len(genova_tasks)} Genova).", flush=True)

    for sp in ("train", "val", "test"):
        (DS_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (DS_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)
        # Xóa các file không nằm trong danh sách chọn
        for p in (DS_DIR / "images" / sp).glob("*.jpg"):
            if (sp, p.stem) not in wanted_stems:
                p.unlink(missing_ok=True)
        for p in (DS_DIR / "labels" / sp).glob("*.txt"):
            if (sp, p.stem) not in wanted_stems:
                p.unlink(missing_ok=True)

    seen_hashes: list[tuple[int, str]] = []
    meta_rows: list[dict[str, Any]] = []
    stats_img = defaultdict(int)
    stats_box = {sp: {0: 0, 1: 0} for sp in ("train", "val", "test")}
    dropped_dup = 0
    dropped_fail = 0

    print("=== Bước 2: Tải song song (HTTP keep-alive), chuẩn hóa EXIF & lọc trùng dHash ===", flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(fetch_task, session, t) for t in all_tasks]
        done_n = 0
        for fut in as_completed(futures):
            done_n += 1
            task, img_bytes, lines = fut.result()
            if img_bytes is None or lines is None:
                dropped_fail += 1
                continue
            try:
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    dh = compute_dhash(im)
                    if any(hamming_dist(dh, prev_h) <= 4 for prev_h, _ in seen_hashes):
                        dropped_dup += 1
                        continue
                    seen_hashes.append((dh, task["split"]))
                    if max(im.size) > 960:
                        im.thumbnail((960, 960), Image.Resampling.LANCZOS)
                    w, h = im.size
                    sp = task["split"]
                    fname = f"{task['out_stem']}.jpg"
                    im.save(DS_DIR / "images" / sp / fname, format="JPEG", quality=88)
                    clean_lines = [l.strip() for l in lines if l.strip()]
                    (DS_DIR / "labels" / sp / f"{task['out_stem']}.txt").write_text(
                        "\n".join(clean_lines) + ("\n" if clean_lines else ""),
                        encoding="utf-8",
                    )

                    n_p = sum(1 for l in clean_lines if l.startswith("0 "))
                    n_c = sum(1 for l in clean_lines if l.startswith("1 "))
                    stats_img[sp] += 1
                    stats_box[sp][0] += n_p
                    stats_box[sp][1] += n_c

                    meta_rows.append(
                        {
                            "filename": fname,
                            "split": sp,
                            "role": task["role"],
                            "source_dataset": task["source_dataset"],
                            "source_id": task["source_id"],
                            "license": task["license"],
                            "width": w,
                            "height": h,
                            "n_o_ga": n_p,
                            "n_vet_nut": n_c,
                            "dhash": f"{dh:016x}",
                            "source_url": task["img_url"],
                        }
                    )
            except Exception:
                dropped_fail += 1

            if done_n % 20 == 0 or done_n == len(all_tasks):
                print(
                    f"  Tiến độ: {done_n}/{len(all_tasks)} (giữ {len(meta_rows)}, trùng {dropped_dup}, lỗi {dropped_fail})",
                    flush=True,
                )

    meta_rows.sort(key=lambda r: (r["split"], r["filename"]))
    fieldnames = [
        "filename",
        "split",
        "role",
        "source_dataset",
        "source_id",
        "license",
        "width",
        "height",
        "n_o_ga",
        "n_vet_nut",
        "dhash",
        "source_url",
    ]
    with META_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(meta_rows)

    DATA_YAML.write_text(
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: o_ga\n"
        "  1: vet_nut\n",
        encoding="utf-8",
    )

    print("\n=== TỔNG KẾT DATASET ===", flush=True)
    print(f"Tổng ảnh sạch: {len(meta_rows)} | Loại trùng dHash: {dropped_dup} | Lỗi tải: {dropped_fail}")
    for sp in ("train", "val", "test"):
        print(
            f"  {sp:5s}: {stats_img[sp]:3d} ảnh | "
            f"box o_ga: {stats_box[sp][0]:3d} | box vet_nut: {stats_box[sp][1]:3d}"
        )
    print(f"Đã lưu Data Card: {META_CSV} và {DATA_YAML}", flush=True)


if __name__ == "__main__":
    main()
