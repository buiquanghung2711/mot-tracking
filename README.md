# DỰ ÁN MULTI-OBJECT TRACKING TRÊN TẬP DỮ LIỆU MOT20
**(TensorRT FP16 YOLOv8s + SAHI Sliced Inference + Batched KLT Optical Flow + Two-Stage ByteTrack + Async I/O)**

Hệ thống **Multi-Object Tracking (MOT)** chuyên biệt cho bài toán theo dõi đám đông mật độ siêu cao trên tập dữ liệu **MOT20** (46 – 195 người/khung hình), kết hợp suy luận cắt lát **SAHI + TensorRT FP16**, lập lịch **Keyframe Scheduling ($K=3$)**, luồng thị giác **Batched Pyramidal Lucas-Kanade (Median Shift)**, ghép cặp 2 tầng **ByteTrack (Vectorized IoU + Hungarian)** và kiến trúc nạp/xuất bất đồng bộ (**Async Producer–Consumer I/O**).

---

## 📁 CÂY THƯ MỤC DỰ ÁN (PROJECT STRUCTURE)

```text
mot_tracking/
├── data/
│   └── MOT20/                         # Tập dữ liệu MOT20 (13,410 frames)
│       ├── train/                     # MOT20-01, MOT20-02, MOT20-03, MOT20-05 (kèm gt/gt.txt, seqinfo.ini)
│       └── test/                      # MOT20-04, MOT20-06, MOT20-07, MOT20-08
├── weights/                           # Nơi chứa trọng số mô hình (.pt, .onnx, .engine TensorRT FP16)
├── scripts/
│   └── export_model.py                # Script tải trọng số .pt và biên dịch sang TensorRT .engine (FP16)
├── src/                               # Mã nguồn chính của pipeline
│   ├── main.py                        # Trung tâm điều phối pipeline, lập lịch Keyframe & bấm giờ 4 pha
│   ├── detectors/
│   │   ├── yolo_detector.py           # Bộ phát hiện YOLO toàn khung hình (.engine / .pt)
│   │   └── sahi_detector.py           # Bộ phát hiện cắt lát SAHI 640x640 bọc ngoài TensorRT / YOLO
│   ├── trackers/
│   │   └── opticalflow_opencv.py      # Thuật toán Batched KLT Optical Flow + Two-Stage ByteTrack
│   └── utils/
│       ├── preprocess.py              # Đọc seqinfo.ini & hàng đợi nạp ảnh bất đồng bộ (Async Prefetch)
│       ├── visualizer.py              # Vẽ BBox/ID/Keypoints, ghi file MOT & nén MP4 ở luồng nền
│       └── benchmark.py               # Đo FPS, Latency (Mean/P50/P90) 4 pha & Peak VRAM (pynvml + CUDA)
├── outputs/                           # Toàn bộ kết quả đầu ra
│   ├── pred/
│   │   ├── train/                     # File .txt dự đoán chuẩn MOTChallenge cho tập train
│   │   └── test/                      # File .txt dự đoán chuẩn MOTChallenge cho tập test
│   ├── eval_results/                  # Kết quả chấm điểm từ TrackEval (CSV, TXT, PDF/PNG plots)
│   ├── visualizations/                # Video .mp4 trực quan hoá quá trình tracking
│   └── reports/
│       ├── benchmark_report.txt       # Lịch sử đo hiệu năng (FPS, Latency 4 pha, Peak VRAM)
│       └── report.md                  # Báo cáo kỹ thuật tổng quan & số liệu thực nghiệm toàn dự án
├── notebooks/
│   └── accuracy_evaluation.ipynb      # Jupyter Notebook trích xuất bảng chỉ số & vẽ biểu đồ độ chính xác
├── docs/                              # Tài liệu kỹ thuật mô tả chi tiết từng file code
│   ├── main.md                        # Tài liệu kỹ thuật src/main.py
│   ├── yolo_detector.md               # Tài liệu kỹ thuật src/detectors/yolo_detector.py
│   ├── sahi_detector.md               # Tài liệu kỹ thuật src/detectors/sahi_detector.py
│   ├── opticalflow_opencv.md          # Tài liệu kỹ thuật src/trackers/opticalflow_opencv.py
│   ├── preprocess.md                  # Tài liệu kỹ thuật src/utils/preprocess.py
│   ├── visualizer.md                  # Tài liệu kỹ thuật src/utils/visualizer.py
│   ├── benchmark.md                   # Tài liệu kỹ thuật src/utils/benchmark.py
│   └── evaluate_and_scripts.md        # Tài liệu kỹ thuật evaluate.py & scripts/export_model.py
├── evaluate.py                        # Script tự động chấm điểm HOTA, MOTA, IDF1 bằng TrackEval
├── .gitignore                         # Cấu hình loại trừ dữ liệu nặng, weights, cache khi dùng Git
└── README.md                          # Giới thiệu tổng quan và hướng dẫn sử dụng dự án
```

---

## 🚀 HƯỚNG DẪN CÀI ĐẶT & CHẠY DỰ ÁN

### 1. Cài đặt thư viện cần thiết
Trong môi trường Conda/Python của bạn:
```bash
pip install torch torchvision ultralytics sahi opencv-python numpy scipy trackeval nvidia-ml-py matplotlib
```

### 2. Biên dịch trọng số sang TensorRT FP16 (`.engine`)
Chạy 1 lần trước khi suy luận để biên dịch `weights/yolov8s.pt` sang `weights/yolov8s.engine`:
```bash
python scripts/export_model.py
```

### 3. Chạy Pipeline Tracking & Benchmark
Tuỳ chỉnh cấu hình trực tiếp tại đầu hàm `main()` trong [`src/main.py`](src/main.py) (`sq`, `weights`, `high_conf`, `low_conf`, `detect_interval`, `use_sahi`, `save_video`, `show`, `log_per_frame`), sau đó chạy:
```bash
python src/main.py
```
* Kết quả dự đoán được lưu tự động vào `outputs/pred/train/<seq>.txt` hoặc `outputs/pred/test/<seq>.txt`.
* Báo cáo tốc độ và tài nguyên được ghi vào [`outputs/reports/benchmark_report.txt`](outputs/reports/benchmark_report.txt).

### 4. Đánh giá Độ chính xác (TrackEval) & Xem Biểu đồ Phân tích
```bash
python evaluate.py
```
* Kết quả chấm điểm chuẩn MOTChallenge (`HOTA`, `MOTA`, `MOTP`, `IDF1`, `MT/PT/ML`, `IDSW`, `Frag`) được xuất trực tiếp ra [`outputs/eval_results/`](outputs/eval_results/).
* Mở [`notebooks/accuracy_evaluation.ipynb`](notebooks/accuracy_evaluation.ipynb) và bấm **Run All** để xuất bảng tổng hợp và biểu đồ trực quan.

---



## 📚 TÀI LIỆU KỸ THUẬT CHI TIẾT

* **Báo cáo tổng hợp toàn dự án:** [`outputs/reports/report.md`](outputs/reports/report.md)
* **Tài liệu từng module mã nguồn trong `docs/`:**
  * [`docs/main.md`](docs/main.md) — Điều phối pipeline & Keyframe Scheduling (`src/main.py`)
  * [`docs/yolo_detector.md`](docs/yolo_detector.md) — Bộ phát hiện YOLO tiêu chuẩn (`src/detectors/yolo_detector.py`)
  * [`docs/sahi_detector.md`](docs/sahi_detector.md) — Bộ phát hiện cắt lát SAHI + TensorRT (`src/detectors/sahi_detector.py`)
  * [`docs/opticalflow_opencv.md`](docs/opticalflow_opencv.md) — Giải thuật Batched KLT Optical Flow & Two-Stage ByteTrack (`src/trackers/opticalflow_opencv.py`)
  * [`docs/preprocess.md`](docs/preprocess.md) — Tiền xử lý & nạp ảnh bất đồng bộ (`src/utils/preprocess.py`)
  * [`docs/visualizer.md`](docs/visualizer.md) — Hậu xử lý, vẽ hình & nén video bất đồng bộ (`src/utils/visualizer.py`)
  * [`docs/benchmark.md`](docs/benchmark.md) — Đo kiểm FPS, Latency P50/P90 & Peak VRAM (`src/utils/benchmark.py`)
  * [`docs/evaluate_and_scripts.md`](docs/evaluate_and_scripts.md) — Chấm điểm TrackEval (`evaluate.py`) & xuất TensorRT (`scripts/export_model.py`)
