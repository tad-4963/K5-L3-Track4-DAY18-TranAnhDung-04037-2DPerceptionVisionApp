# RoadGuard — Phát hiện ổ gà & vết nứt mặt đường, cảnh báo bảo trì

## 1. Ý tưởng
**RoadGuard** giúp nhân viên tuần tra/bảo trì đường bộ và người rà soát video camera hành trình phát hiện nhanh **ổ gà (`o_ga`)** và **vết nứt mặt đường (`vet_nut`)**, từ đó tính điểm nghiêm trọng và phân mức cảnh báo ưu tiên sửa chữa (`AN TOAN` / `CAN THEO DOI` / `NGUY HIEM`).

Vì bỏ sót ổ gà gây rủi ro an toàn giao thông đắt hơn việc kiểm tra một cảnh báo nhầm, chỉ số mục tiêu đánh giá mức "dùng được" là **Recall lớp `o_ga` ≥ 0.75** trên tập test chưa thấy tại ngưỡng confidence chốt trên `val` (kèm theo dõi `mAP50` và `Precision` để kiểm soát báo nhầm). Thực nghiệm cho thấy với tập dữ liệu hiện tại (115 ảnh train), model mới đạt Recall `o_ga` = 0.4545 trên test — chưa đạt ngưỡng mục tiêu 0.75, từ đó chỉ rõ hướng cải tiến dữ liệu ở mục 7.

## 2. Dữ liệu (data card)
Dữ liệu được tuyển chọn, hợp nhất và làm sạch từ **2 bộ dataset công khai** trên Hugging Face (đã được giảng viên cho phép sử dụng nguồn công khai), toàn bộ metadata lưu trong `dataset/metadata.csv`:

| Nguồn công khai | License | Vai trò & Ánh xạ nhãn | Số lượng tuyển chọn (trước lọc trùng) |
|---|---|---|---|
| `Ryukijano/Pothole-detection-Yolov8` (gốc Roboflow `potholes-detection-d4rma`) | CC BY 4.0 | Lớp `0` → `0: o_ga` | 83 ảnh (55 train / 14 val / 14 test) |
| `STAM/genova-road-damage` (COCO, video hành trình đường phố Genova) | Research / Educational | `D40` → `0: o_ga`; `D00/D10/D20` → `1: vet_nut`; ảnh chỉ có `tombino` (nắp cống) làm **hard negative** (nhãn rỗng) | 101 ảnh (65 train / 18 val / 18 test, gồm 18 ảnh hard negative) |

- **Làm sạch & chống rò rỉ (`src/prepare_dataset.py`):** Chuẩn hóa hướng EXIF, thu gọn cạnh dài tối đa 960 px, chạy perceptual **dHash** (`Hamming <= 4`) xuyên suốt cả 3 tập và **loại bỏ 6 ảnh trùng/gần trùng**. Giữ nguyên ranh giới phân chia `train / val / test` độc lập theo nguồn/đoạn video của từng dataset gốc (`source_id` ghi trong `dataset/metadata.csv`), thực hiện trước mọi bước augmentation.
- **Quy mô tập sạch cuối cùng (178 ảnh, 350 box):**
  - `train`: **115 ảnh** (175 box `o_ga`, 65 box `vet_nut`, 10 ảnh hard negative)
  - `val`: **32 ảnh** (43 box `o_ga`, 15 box `vet_nut`, 4 ảnh hard negative)
  - `test`: **31 ảnh** (33 box `o_ga`, 19 box `vet_nut`, 4 ảnh hard negative)
- **Soát nhãn & Riêng tư:** Chạy `src/visualize_labels.py --split test` vẽ toàn bộ 31 ảnh test (52 box) lên ảnh để kiểm tra tọa độ YOLO và nhãn lớp khớp thực tế. Toàn bộ ảnh từ `STAM/genova-road-damage` đã được tác giả làm mờ sẵn khuôn mặt người đi đường và biển số xe.

## 3. Model và train
- **Bài toán & Mô hình:** Object Detection 2 lớp (`o_ga`, `vet_nut`), fine-tune từ trọng số pretrained **`yolo11n.pt`** (2.6M tham số, file checkpoint sau tối ưu chỉ **5.5 MB**, phù hợp chạy thời gian thực trên GPU 4 GB VRAM).
- **Lý do chọn cấu hình chốt (`aug640`):** Độ phân giải `imgsz=640` giúp giữ chi tiết các vết nứt mảnh (`vet_nut`) tốt hơn so với `512`; tăng lên `45 epoch` với `batch=8` (tốn ~1.56 GB VRAM trên GTX 1050) và bật augmentation mạnh hơn (`hsv_v=0.45`, `degrees=8.0`, `scale=0.55`, `mosaic=1.0`, `mixup=0.1`) để tăng khả năng tổng quát hóa với thay đổi ánh sáng và góc chụp mặt đường.
- **Môi trường & Log:** Train trên **NVIDIA GeForce GTX 1050 (4 GB VRAM)**, PyTorch `2.5.1+cu121`, Ultralytics `8.4.225`. Thời gian train lượt chốt: **~20.6 phút** (`0.343 giờ`).
- **Bằng chứng lưu trong repo:**
  - Log huấn luyện: `docs/train-log.csv`
  - Trọng số chốt: `models/final.pt` (5.5 MB)
  - Ngưỡng chốt trên `val`: `models/conf.txt` (`0.15`)

## 4. Đo trung thực
- **Chọn ngưỡng trên `val` (`src/tune_threshold.py`):** Quét ngưỡng `conf` từ `0.15` đến `0.55` trên 32 ảnh `val`. Tại `conf = 0.40`, Precision đạt `0.684` nhưng Recall tụt xuống `0.224` (bỏ sót quá nhiều). Tại **`conf = 0.15`**, Recall tổng đạt `0.379`, F1 đạt đỉnh `0.361` và F2 lớp `o_ga` đạt cao nhất (`0.357`), phù hợp ưu tiên an toàn nên chốt `conf = 0.15` vào `models/conf.txt` trước khi đụng tới tập `test`.
- **Đo một lượt duy nhất trên `test` (`src/evaluate.py`, log đầy đủ tại `docs/test-metrics.txt`):**

Kết quả test: mAP50 = 0.2701

- **Chi tiết trên 31 ảnh test (33 GT `o_ga`, 19 GT `vet_nut`, `imgsz=640`, `IoU >= 0.5`, tốc độ trung bình `58.9 ms/ảnh`):**
  - `mAP50 = 0.2701`, `mAP50-95 = 0.1041` (khớp sát với `val mAP50 = 0.2830`, chứng tỏ không rò rỉ dữ liệu).
  - Tổng thể tại `conf = 0.15`: `Precision = 0.3864`, `Recall = 0.3269`, `F1 = 0.3542` (TP=17, FP=27, FN=35).
  - Lớp `o_ga`: `Precision = 0.4688`, `Recall = 0.4545`, `F1 = 0.4615` (TP=15, FP=17, FN=18).
  - Lớp `vet_nut`: `Precision = 0.1667`, `Recall = 0.1053`, `F1 = 0.1290` (TP=2, FP=10, FN=17).

### Phân tích 4 lỗi thật trên tập test (25/31 ảnh có ít nhất 1 FP hoặc FN)

1. **Báo nhầm nắp cống & tách mảnh ổ gà lớn (FP=5, FN=1):** Model nhận nhầm 2 nắp cống tròn sẫm màu thành `o_ga` (`conf=0.45, 0.40`) do thiếu ảnh hard-negative nắp cống đa góc chụp; đồng thời tách ổ gà lớn ở tiền cảnh thành 3 box nhỏ nên không box nào đạt `IoU >= 0.5` với box GT tổng.
![Lỗi 1: Báo nhầm nắp cống và tách mảnh ổ gà](docs/errors/error_01_pothole_test_0270_jpg.rf.822af468de8fed77e01f.jpg)

2. **Bỏ sót ổ gà nhỏ/xa trên đường đất nhiều hư hại (FP=1, FN=4):** Trên mặt đường đất có 6 ổ gà san sát nhau, model bắt trúng 2 ổ gà nổi bật (`conf=0.54, 0.21`) nhưng bỏ sót 4 ổ gà nhỏ/xa có màu đất tương đồng nền và sinh thêm 1 box lớn (`conf=0.17`) gom cả cụm bên trái.
![Lỗi 2: Bỏ sót ổ gà nhỏ trên đường đất](docs/errors/error_02_pothole_test_047_png_jpg.rf.eea95392d27d21c85.jpg)

3. **Nhầm dải vá nhựa cũ thành vết nứt (FP=3, FN=1):** Model nhận nhầm dải vá nhựa dọc giữa đường (`conf=0.51`) và vết hằn sẫm màu góc trái thành `vet_nut`, trong khi bỏ sót đường nứt chéo mảnh thực sự nằm cạnh đó.
![Lỗi 3: Nhầm dải vá nhựa thành vết nứt](docs/errors/error_03_genova_test_iLphnlCaYfw_t08925.jpg)

4. **Lệch khung định vị (`IoU < 0.5`) & bỏ sót vết nứt rất mảnh (FP=1, FN=3):** Ở góc phải, model phát hiện đúng vùng vết nứt (`conf=0.24`) nhưng box chỉ phủ một phần giao với vạch kẻ trắng nên bị tính trượt `IoU >= 0.5`; hai vết nứt mảnh ở mép trái và gần chân người đi bộ bị bỏ sót do bề rộng chỉ vài pixel.
![Lỗi 4: Lệch IoU và bỏ sót vết nứt mảnh](docs/errors/error_04_genova_test_iLphnlCaYfw_t20225.jpg)

- **Giới hạn của phép đo:** Tập test chỉ có 31 ảnh (đặc biệt lớp `vet_nut` chỉ có 19 box) nên sai số ước lượng còn cao; ngoài ra nguồn `o_ga` chủ yếu là ảnh chụp gần trong khi nguồn `vet_nut` là góc camera hành trình rộng, gây chênh lệch tỷ lệ vật thể giữa hai lớp.

## 5. App
RoadGuard được thiết kế theo kiến trúc 3 lớp **Model → Luật (`src/logic.py`) → Giao diện (`src/app.py`, FastAPI + CLI)**, đọc tự động `models/final.pt` và ngưỡng từ `models/conf.txt`:
- **Lớp Luật (`src/logic.py`):** Không chỉ vẽ bounding box, app đếm số `o_ga` và `vet_nut`, tính phần trăm diện tích hư hại trên khung hình, tính **điểm nghiêm trọng (`severity_score` 0–100, trọng số ổ gà cao hơn vết nứt)** và đưa ra quyết định bảo trì 3 mức: `AN TOAN` (xanh), `CAN THEO DOI` (vàng), `NGUY HIEM` (đỏ) kèm xuất báo cáo CSV.
- **Chống nhấp nháy trên video (`HysteresisAlert`):** Cảnh báo video chỉ bật khi thấy hư hại liên tiếp `N = 3` frame và chỉ tắt sau `M = 5` frame sạch liên tiếp, giúp loại bỏ tình trạng chớp tắt do nhiễu từng frame.
- **Demo:**
  - Demo: docs/demo/demo.gif
  - Bộ ảnh minh họa chi tiết trong `docs/demo/`: ca đúng (`docs/demo/01_ca_dung.jpg`), ca khó đường sạch/nắp cống (`docs/demo/02_ca_kho_negative.jpg`), ca sai (`docs/demo/03_ca_sai.jpg`), và biểu đồ chống nhấp nháy video (`docs/demo/04_chong_nhap_nhay_video.png`).

![Demo RoadGuard](docs/demo/demo.gif)

## 6. Thử nghiệm thêm (tuỳ chọn)
So sánh công bằng 2 cấu hình trên **cùng tập `train` (115 ảnh) và `val` (32 ảnh)** trước khi đo `test`:

| Tag | Thay đổi cấu hình | Val mAP50 | Val mAP50-95 | Val P | Val R | Val `vet_nut` mAP50 | Tốc độ (GTX 1050) | Test mAP50 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | `yolo11n`, 25 ep, `imgsz=512`, aug nhẹ | 0.2817 | 0.1258 | 0.517 | 0.328 | 0.207 | 23.4 ms/ảnh | – |
| `aug640` *(chọn)* | `yolo11n`, 45 ep, `imgsz=640`, `--aug-strong` | **0.2830** | 0.1098 | 0.336 | **0.443** | **0.265** | 31.1 ms/ảnh | **0.2701** |

- **Lý do chọn `aug640`:** Dù Precision giảm ở ngưỡng mặc định của Ultralytics, Recall trên `val` tăng mạnh **+11.5%** (`0.328 → 0.443`) và `mAP50` của lớp khó `vet_nut` tăng từ `0.207 → 0.265`, đồng thời tốc độ suy luận vẫn đạt ~32 FPS (`31.1 ms/ảnh`) trên GTX 1050.

## 7. Hạn chế và bước tiếp
- **Điểm yếu ngoài thực tế:** (1) Dễ báo nhầm nắp cống, vệt vá nhựa cũ hoặc bóng cây sẫm màu thành ổ gà/vết nứt ở ngưỡng thấp `0.15`; (2) Bỏ sót các vết nứt rất mảnh từ góc camera hành trình xa (`vet_nut` Recall test mới đạt 0.1053); (3) Chưa được kiểm thử trên ảnh ban đêm hoặc trời mưa ướt mặt đường.
- **Nếu có thêm 1 tuần:** (1) Mở rộng tập train lên ≥ 800–1.000 ảnh đa miền (thêm nhiều ảnh nắp cống, vệt vá nhựa `rappezzo` làm hard-negative và ảnh góc nhìn dashcam có cả ổ gà lẫn vết nứt); (2) Cắt vùng quan tâm ROI (chỉ nửa dưới khung hình — vùng mặt đường) hoặc dùng SAHI slicing cho ảnh góc rộng để tăng mạnh Recall của vết nứt mảnh; (3) Thử backbone lớn hơn (`yolo11s`) kết hợp benchmark với baseline zero-shot.

## 8. Cách chạy lại
Chạy tất cả các lệnh sau từ **gốc repo** (Python 3.10+, khuyến nghị dùng venv ở đường dẫn ngắn ngoài repo trên Windows):

```powershell
# 1. Cài thư viện
python -m pip install -r requirements.txt

# 2. Tải ảnh dữ liệu (dataset/images/ không đẩy lên Git để repo nhẹ; script dùng seed cố định tái tạo đúng bộ ảnh)
python src/prepare_dataset.py

# 3. Train lại mô hình (lượt chốt aug640, tự xuất models/final.pt và docs/train-log.csv)
python src/train.py --model yolo11n.pt --epochs 45 --imgsz 640 --batch 8 --tag aug640 --aug-strong --export-final

# 4. Quét ngưỡng trên tập val và lưu models/conf.txt
python src/tune_threshold.py --weights models/final.pt --imgsz 640 --save-conf

# 5. Đo trung thực trên tập test (xuất docs/test-metrics.txt và ảnh lỗi vào docs/errors/)
python src/evaluate.py --weights models/final.pt --conf-file models/conf.txt --imgsz 640

# 6. Chạy Web App RoadGuard (mở http://127.0.0.1:7860 trên trình duyệt)
python src/app.py

# Hoặc chạy nhanh chế độ CLI trên 1 ảnh test
python src/app.py --cli dataset/images/test/pothole_test_0162_jpg.rf.ed0e4831f8e4443c7019.jpg

# 7. Kiểm tra định dạng nộp bài
python verify.py
```

- Đường dẫn trọng số chốt: `models/final.pt` (5.5 MB, đã lưu trực tiếp trong Git).
- Đường dẫn ngưỡng chốt: `models/conf.txt`.
- Dữ liệu ảnh (`dataset/images/`) được loại trừ khỏi Git để giữ repo nhẹ; Data Card (`dataset/metadata.csv`), cấu hình (`dataset/data.yaml`) và nhãn (`dataset/labels/`) đã lưu sẵn trong repo. Chạy `python src/prepare_dataset.py` để tự động tải lại ảnh từ 2 nguồn công khai trên Hugging Face vào đúng `dataset/images/{train,val,test}/`.
