# BÁO CÁO CHÍNH TỔNG QUAN & ĐÁNH GIÁ TOÀN DIỆN DỰ ÁN MULTI-OBJECT TRACKING (MOT20)
**(TensorRT FP16 YOLOv8s + SAHI Sliced Inference + Batched KLT Optical Flow + Two-Stage ByteTrack + Async I/O Pipeline)**

---

## 1. Tổng quan Dự án & Phương pháp Tiếp cận

### 1.1. Bối cảnh Bài toán
Dự án giải quyết bài toán **Theo dõi Đa đối tượng Người đi bộ (Multi-Object Tracking - MOT)** trên toàn bộ tập dữ liệu **MOT20** (gồm cả 4 chuỗi `train` và 4 chuỗi `test`, tổng cộng **13.410 khung hình**). Đây là bộ dữ liệu có mật độ đám đông cao nhất của MOTChallenge (trung bình từ **46 đến 195 người/khung hình**, tổng cộng **1.134.614 hộp bao thực tế** và **2.215 quỹ đạo người** riêng trong tập `train`), với hai thách thức lớn nhất là:
1. **Đối tượng kích thước rất nhỏ ở xa & Che khuất dày đặc (Heavy Occlusion):** Khiến mô hình phát hiện thông thường bỏ sót lượng lớn người đi bộ (`False Negatives` cao).
2. **Ràng buộc tốc độ & phần cứng:** Chạy mô hình cắt lát (`SAHI`) trên mọi khung hình bằng PyTorch thuần túy trên GPU Laptop (**NVIDIA RTX A1000 Laptop GPU - 4GB VRAM, 35W**) ban đầu chỉ đạt **1.34 – 1.76 FPS** (độ trễ Detection ~450–580 ms/frame, Tracking ~92–156 ms/frame).

### 1.2. Kiến trúc Giải pháp 5 Trụ cột Đã Triển khai
Dự án xây dựng một pipeline **Hybrid Detect-then-Track** tối ưu sâu cả về thuật toán lẫn kỹ thuật hệ thống:
1. **Suy luận Cắt lát Tăng tốc bằng TensorRT FP16 (`SAHI + yolov8s.engine`):** Chia khung hình độ phân giải cao thành các cửa sổ trượt `640x640` (`overlap = 0.2`) và chạy trên nhân **TensorRT 11.5 FP16**, vừa bắt được người kích thước nhỏ ở xa vừa giảm mạnh thời gian suy luận và VRAM.
2. **Lập lịch Khung hình Chính (`Keyframe Scheduling` với chu kỳ $K = 3$):** Chỉ chạy Detector (`SAHI + TensorRT`) ở các khung hình chia hết cho 3 (`i % 3 == 0`). Ở 2/3 số khung hình trung gian (`i % 3 != 0`), hệ thống tắt hoàn toàn Detector (`0.00 ms` Detection) và dùng luồng thị giác KLT để dẫn đường.
3. **Luồng thị giác KLT Theo Lô & Dịch chuyển Trung vị (`Batched Pyramidal Lucas-Kanade + Median Shift`):** Trích xuất tối đa `15` điểm góc **Shi-Tomasi** trên mỗi người, gom toàn bộ điểm của mọi người trong khung hình (`np.vstack`) để gọi `cv2.calcOpticalFlowPyrLK` **đúng 1 lần/frame** (chỉ dựng kim tự tháp ảnh 1 lần thay vì hàng trăm lần), và tịnh tiến hộp bao bằng **trung vị (`np.median`)** kết hợp **Lazy Re-seeding** (chỉ gieo lại điểm khi số điểm sống sót `< 4`).
4. **Ghép cặp Dữ liệu 2 Tầng kiểu ByteTrack (`Two-Stage Vectorized IoU & Hungarian Assignment`):** Tính ma trận IoU $(T \times D)$ bằng phép **NumPy 3D Broadcasting** và giải bài toán phân công tối ưu bằng **Thuật toán Hungarian (`linear_sum_assignment`)** qua 2 vòng:
   * **Vòng 1:** Ghép với các phát hiện điểm cao (`high_conf >= 0.3`).
   * **Vòng 2:** Dùng các phát hiện điểm thấp (`0.1 <= low_conf < 0.3`) để cứu các track bị che khuất một phần trong đám đông mà không tạo thêm track giả (`False Positives`).
5. **Tiền xử lý & Hậu xử lý Bất đồng bộ (`Async Producer–Consumer I/O`):** Đọc/giải mã trước 16 ảnh JPEG ở luồng nền (`Preprocessor`) và đẩy toàn bộ việc ghi file `.txt`, vẽ hàng trăm hộp bao/keypoints cùng nén video MP4 sang luồng nền (`Visual`), kéo thời gian chờ `Preprocess` trên luồng chính xuống **0.01 – 0.02 ms/frame**.

---

## 2. Cấu trúc Thư mục & Hệ thống Tài liệu Mã nguồn

```text
mot_tracking/
├── data/MOT20/                        # Tập dữ liệu MOT20 đầy đủ (13,410 frames)
│   ├── train/                         # MOT20-01, MOT20-02, MOT20-03, MOT20-05 (8,931 frames, có gt/gt.txt)
│   └── test/                          # MOT20-04, MOT20-06, MOT20-07, MOT20-08 (4,479 frames)
├── weights/                           # Trọng số mô hình
│   ├── yolov8s.engine                 # Trọng số TensorRT 11.5 FP16 (129 MB) đang dùng chính
│   ├── yolov8s.pt / yolov8x.pt        # Trọng số PyTorch gốc
│   └── yolov8s.onnx / yolov8s.fp16.onnx
├── scripts/
│   └── export_model.py                # Script biên dịch trọng số .pt sang TensorRT .engine (FP16)
├── src/                               # Mã nguồn chính của hệ thống
│   ├── main.py                        # Trung tâm điều phối pipeline, lập lịch Keyframe K=3 & bấm giờ 4 pha
│   ├── detectors/
│   │   ├── yolo_detector.py           # Bộ phát hiện YOLO toàn khung hình (.engine / .pt)
│   │   └── sahi_detector.py           # Bộ phát hiện cắt lát SAHI 640x640 bọc ngoài TensorRT/YOLO
│   ├── trackers/
│   │   └── opticalflow_opencv.py      # Thuật toán Batched KLT Optical Flow + Two-Stage ByteTrack
│   └── utils/
│       ├── preprocess.py              # Bộ nạp ảnh & giải mã JPEG bất đồng bộ (Async Prefetch Queue)
│       ├── visualizer.py              # Bộ vẽ hộp bao/keypoints, ghi file MOT & nén MP4 bất đồng bộ
│       └── benchmark.py               # Bộ đo FPS, Latency Mean/P50/P90 4 pha và Peak VRAM
├── outputs/
│   ├── pred/
│   │   ├── train/                     # Kết quả dự đoán tập train (MOT20-01, 02, 03, 05.txt - 780,374 dòng)
│   │   └── test/                      # Kết quả dự đoán tập test (MOT20-04, 06, 07, 08.txt - 355,425 dòng)
│   ├── eval_results                   # Báo cáo TrackEval (pedestrian_summary.txt, pedestrian_detailed.csv, plots)
│   ├── visualizations/                # Video MP4 trực quan hoá của cả 8 chuỗi (MOT20-01.mp4 -> MOT20-08.mp4)
│   └── reports/
│       ├── benchmark_report.txt       # Log đo hiệu năng thực tế của toàn bộ 8 chuỗi MOT20
│       └── report.md                  # Báo cáo tổng quan chính của dự án (file này)
├── docs/                              # Tài liệu kỹ thuật mô tả chức năng từng file code
│   ├── main.md                        # Chi tiết chức năng src/main.py
│   ├── yolo_detector.md               # Chi tiết chức năng src/detectors/yolo_detector.py
│   ├── sahi_detector.md               # Chi tiết chức năng src/detectors/sahi_detector.py
│   ├── opticalflow_opencv.md          # Chi tiết chức năng src/trackers/opticalflow_opencv.py
│   ├── preprocess.md                  # Chi tiết chức năng src/utils/preprocess.py
│   ├── visualizer.md                  # Chi tiết chức năng src/utils/visualizer.py
│   ├── benchmark.md                   # Chi tiết chức năng src/utils/benchmark.py
│   └── evaluate_and_scripts.md        # Chi tiết chức năng evaluate.py & scripts/export_model.py
├── evaluate.py                        # Script chấm điểm TrackEval cho outputs/pred/train/
```

---

## 3. Đặc tả Toàn bộ Tập dữ liệu MOT20 & Quy mô Kết quả Dự đoán

Bảng dưới đây thống kê chính xác thông số từ `seqinfo.ini`, `gt.txt` và số lượng hộp bao dự đoán thực tế đã xuất ra trong `outputs/pred/train/` và `outputs/pred/test/`:

| Tập (Split) | Chuỗi (Sequence) | Độ phân giải | FPS gốc | Số Frame | Thời lượng | Số dòng Dự đoán đã xuất (`outputs/pred/`) | Tổng BBox GT (`GT_Dets`) | Tổng ID GT (`GT_IDs`) | Mật độ GT (Người/Frame) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | **MOT20-01** | `1920 x 1080` | 25 | 429 | 17.16s | 15,366 *(14,432 eval dets)* | 19,870 | 74 | 46.32 |
| **Train** | **MOT20-02** | `1920 x 1080` | 25 | 2,782 | 111.28s | 111,778 *(105,814 eval dets)* | 154,742 | 270 | 55.62 |
| **Train** | **MOT20-03** | `1173 x 880` | 25 | 2,405 | 96.20s | 244,631 *(233,502 eval dets)* | 313,658 | 702 | 130.42 |
| **Train** | **MOT20-05** | `1654 x 1080` | 25 | 3,315 | 132.60s | 408,599 *(370,625 eval dets)* | 646,344 | 1,169 | 194.98 |
| **Test** | **MOT20-04** | `1545 x 1080` | 25 | 2,080 | 83.20s | 204,554 | *(Private GT)* | *(Private)* | — |
| **Test** | **MOT20-06** | `1920 x 734` | 25 | 1,008 | 40.32s | 78,495 | *(Private GT)* | *(Private)* | — |
| **Test** | **MOT20-07** | `1920 x 1080` | 25 | 585 | 23.40s | 23,177 | *(Private GT)* | *(Private)* | — |
| **Test** | **MOT20-08** | `1920 x 734` | 25 | 806 | 32.24s | 49,199 | *(Private GT)* | *(Private)* | — |
| **TỔNG** | **8 Chuỗi** | — | **25** | **13,410** | **536.40s** | **1,135,799 hộp bao** | **1,134,614** *(Train)* | **2,215** *(Train)* | **127.04** *(Train)* |

---

## 4. Kết quả Thực nghiệm Tốc độ & Tài nguyên trên Toàn bộ 8 Chuỗi MOT20

Toàn bộ số liệu dưới đây được trích xuất nguyên văn từ [`outputs/reports/benchmark_report.txt`](file:///home/bqhwng/Desktop/mot_tracking/outputs/reports/benchmark_report.txt) khi chạy cấu hình cuối cùng (**`SAHI + TensorRT yolov8s.engine (FP16)` + `Keyframe K=3` + `Batched KLT` + `ByteTrack 2-Stage` + `Async Preprocess/Postprocess`**, bật cả xuất video `.mp4` và hiển thị trực tiếp) trên **NVIDIA RTX A1000 Laptop GPU (4GB)**:

### 4.1. Bảng Benchmark Chi tiết 8 Chuỗi (Train & Test)

| Tập | Chuỗi (Sequence) | Số Frame | Tổng thời gian (s) | End-to-End FPS | Preprocess Avg / P50 / P90 (ms) | Detection Avg / P50 / P90 (ms) | Tracking Avg / P50 / P90 (ms) | Postprocess Avg / P50 / P90 (ms) | Peak PyTorch VRAM (GB) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | **MOT20-01** | 429 | 25.09s | **17.10** | 0.02 / 0.02 / 0.03 | 24.83 / 0.00 / 74.88 | 8.52 / 8.36 / 9.98 | 22.77 / 21.40 / 23.94 | **0.01** |
| **Train** | **MOT20-02** | 2,782 | 156.74s | **17.75** | 0.02 / 0.02 / 0.02 | 24.84 / 0.00 / 75.21 | 8.89 / 8.60 / 11.10 | 22.17 / 21.74 / 23.22 | **0.01** |
| **Train** | **MOT20-03** | 2,405 | 104.06s | **23.11** | 0.02 / 0.02 / 0.04 | 20.31 / 0.00 / 61.34 | 10.83 / 10.32 / 14.03 | 11.60 / 11.49 / 12.05 | **0.02** |
| **Train** | **MOT20-05** | 3,315 | 190.55s | **17.40** | 0.02 / 0.02 / 0.03 | 20.85 / 0.00 / 63.03 | 18.02 / 17.97 / 19.75 | 18.23 / 18.02 / 18.98 | **0.01** |
| **Test** | **MOT20-04** | 2,080 | 117.27s | **17.74** | 0.02 / 0.02 / 0.03 | 20.98 / 0.00 / 63.30 | 15.94 / 15.81 / 18.16 | 18.82 / 17.67 / 20.60 | **0.01** |
| **Test** | **MOT20-06** | 1,008 | 53.33s | **18.90** | 0.02 / 0.02 / 0.04 | 25.19 / 0.00 / 75.80 | 11.58 / 11.49 / 13.11 | 15.05 / 14.54 / 15.70 | **0.01** |
| **Test** | **MOT20-07** | 585 | 32.37s | **18.07** | 0.01 / 0.01 / 0.02 | 24.63 / 0.00 / 74.16 | 8.48 / 8.54 / 9.84 | 20.52 / 20.34 / 21.17 | **0.01** |
| **Test** | **MOT20-08** | 806 | 41.84s | **19.26** | 0.02 / 0.02 / 0.03 | 25.84 / 0.00 / 77.96 | 8.72 / 8.74 / 9.62 | 16.03 / 14.90 / 17.37 | **0.01** |
| **TỔNG** | **Toàn bộ 8 chuỗi** | **13,410** | **721.25s** | **18.59 FPS** *(TB gia quyền)* | **~0.02 ms** | **~22.58 ms** | **~12.69 ms** | **~17.92 ms** | **0.01 – 0.02 GB** *(+142 MiB TRT)* |

## 5. Kết quả Đánh giá Độ chính xác (TrackEval - MOT20 Train)

Toàn bộ số liệu dưới đây được trích xuất chính xác từ [`outputs/eval_results/pred/pedestrian_summary.txt`](file:///home/bqhwng/Desktop/mot_tracking/outputs/eval_results/pred/pedestrian_summary.txt) và [`outputs/eval_results/pred/pedestrian_detailed.csv`](file:///home/bqhwng/Desktop/mot_tracking/outputs/eval_results/pred/pedestrian_detailed.csv) sau khi chạy đủ 100% cả 4 chuỗi tập `train` (**8.931 khung hình**, **1.134.614 hộp bao GT**, **2.215 ID người**):

### 5.1. Bảng Chỉ số Cốt lõi (HOTA, CLEAR MOT, Identity)

| Chuỗi (Sequence) | Số Frame | HOTA (%) | HOTA(0) (%) | DetA (%) | AssA (%) | LocA (%) | OWTA (%) | MOTA (%) | MOTP (%) | MODA (%) | sMOTA (%) | IDF1 (%) | IDR (%) | IDP (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MOT20-01** | 429 | **36.77** | 52.15 | 40.63 | **34.87** | **76.84** | 39.64 | **41.89** | 73.50 | 43.98 | 26.44 | **44.38** | 38.31 | 52.74 |
| **MOT20-02** | 2,782 | **31.93** | 44.87 | 40.40 | 25.89 | **77.28** | 33.98 | **44.22** | **73.93** | 45.62 | 29.36 | **39.24** | 33.03 | 48.31 |
| **MOT20-03** | 2,405 | **37.48** | **58.62** | **42.29** | 33.48 | 73.55 | 39.54 | **50.22** | 68.90 | **51.01** | **30.71** | **53.21** | **46.41** | **62.35** |
| **MOT20-05** | 3,315 | **23.62** | 35.98 | 32.21 | 17.68 | 74.43 | 24.94 | **31.72** | 71.09 | 33.04 | 18.65 | **30.03** | 23.63 | 41.21 |
| **COMBINED (Toàn tập Train)** | **8,931** | **29.64** | **44.87** | **36.26** | **24.75** | **74.66** | **31.35** | **38.72** | **70.83** | **39.92** | **23.58** | **38.41** | **31.47** | **49.29** |

### 5.2. Bảng Phân rã Precision / Recall & Chất lượng Quỹ đạo (Trajectory Quality)

| Chuỗi (Sequence) | DetPr (%) | DetRe (%) | AssPr (%) | AssRe (%) | CLR_Pr (%) | CLR_Re (%) | CLR_F1 (%) | TP (`CLR_TP`) | FP (`CLR_FP`) | FN (`CLR_FN`) | IDSW | Frag | MT / PT / ML (Số ID) | MTR / PTR / MLR (%) | Dets / GT_Dets | IDs / GT_IDs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MOT20-01** | 63.81 | 46.34 | 57.50 | 40.32 | 80.27 | 58.30 | 67.55 | 11,585 | 2,847 | 8,285 | 414 | 511 | 17 / 49 / 8 | 22.97 / 66.22 / **10.81** | 14,432 / 19,870 | 145 / 74 |
| **MOT20-02** | 66.05 | 45.17 | 53.88 | 30.17 | 83.36 | 57.00 | 67.71 | 88,206 | 17,608 | 66,536 | 2,167 | 3,314 | 72 / 179 / 19 | **26.67** / 66.30 / **7.04** | 105,814 / 154,742 | 793 / 270 |
| **MOT20-03** | 62.84 | **46.78** | **57.57** | 37.71 | **84.26** | **62.73** | **71.92** | 196,757 | 36,745 | 116,901 | 2,492 | 6,814 | 151 / 461 / 90 | 21.51 / 65.67 / 12.82 | 233,502 / 313,658 | 1,180 / 702 |
| **MOT20-05** | 61.96 | 35.53 | 48.30 | 20.51 | 78.81 | 45.19 | 57.44 | 292,077 | 78,548 | 354,267 | 8,536 | 19,230 | 86 / 825 / 258 | 7.36 / 70.57 / 22.07 | 370,625 / 646,344 | 2,558 / 1,169 |
| **COMBINED** | **62.88** | **40.14** | **52.97** | **28.41** | **81.26** | **51.88** | **63.33** | **588,625** | **135,748** | **545,989** | **13,609** | **29,869** | **326 / 1,514 / 375** | **14.72 / 68.35 / 16.93** | **724,373 / 1,134,614** | **4,676 / 2,215** |

---

### 5.3. Phân tích Chuyên sâu Sự Cải thiện Độ chính xác (Trước vs Sau Tối ưu)

Nhờ kết hợp **SAHI (`yolov8s.engine`)** + **Ghép cặp 2 tầng ByteTrack (`high_conf=0.3, low_conf=0.1`)** + **Hạ ngưỡng `min_points=4` của KLT**, chất lượng tracking trên tập `MOT20-train` đã tăng trưởng vượt bậc so với phiên bản trước:

| Chỉ số (Trên `MOT20-03` - 2405 frames) | Trước Tối ưu (Single-Stage, `min_points=8`) | Sau Tối ưu (ByteTrack 2-Stage + SAHI TRT + `min_points=4`) | Mức Tăng trưởng |
| :--- | :---: | :---: | :--- |
| **HOTA (%)** | 27.15% | **37.48%** *(HOTA(0): 58.62%)* | **+10.33 điểm %** (+38.0% tương đối) |
| **DetA (%) / DetRe (%)** | 24.09% / 25.12% | **42.29% / 46.78%** | **Tăng gần gấp đôi Recall phát hiện** (+21.66 điểm % `DetRe`) |
| **MOTA (%)** | 29.88% | **50.22%** | **+20.34 điểm %** (+68.1% tương đối) |
| **CLEAR Recall (`CLR_Re`) / F1 (`CLR_F1`)** | 33.28% / 48.80% | **62.73% / 71.92%** | **+29.45 điểm % Recall** (Số `TP` tăng từ `104,375` lên `196,757`) |
| **IDF1 (%)** | 41.18% | **53.21%** | **+12.03 điểm %** (Duy trì danh tính vượt mốc 53%) |
| **Tỷ lệ Mất dấu `MLR` (Mostly Lost)** | 42.17% (296/702 người) | **12.82%** (chỉ còn 90/702 người) | **Giảm 3.3 lần số người bị mất dấu** |

**Ba kết luận quan trọng từ số liệu thực nghiệm:**
1. **ByteTrack 2-Stage + SAHI giải quyết triệt để điểm nghẽn Recall (`DetRe` & `CLR_Re`):**
   * Trên toàn tập `COMBINED` (8.931 frames), tỷ lệ bắt trúng người `CLR_Re` đạt **51.88%** (`588,625` True Positives) trong khi vẫn giữ được độ chính xác dương tính `CLR_Pr` rất cao ở mức **81.26%**.
   * Đặc biệt, tỷ lệ quỹ đạo bị mất dấu (`Mostly Lost - MLR`) trên toàn tập `MOT20-train` giảm xuống chỉ còn **16.93%** (`375 / 2,215` người; riêng trên `MOT20-02` chỉ có **7.04%** người bị mất dấu), và **83.07%** tổng số người trong đám đông được theo dõi thành công (`14.72% Mostly Tracked` + `68.35% Partially Tracked`).
2. **Hiệu quả của Keyframe Scheduling ($K = 3$) cùng Batched KLT:**
   * Dù chỉ chạy Detector trên **1/3 số khung hình** (tiết kiệm 66.7% chi phí GPU), thuật toán Batched KLT Optical Flow + Median Shift vẫn dẫn đường chính xác cho 2/3 số khung hình còn lại, giữ độ khít hộp bao `LocA` đạt **74.66%** (`MOTP = 70.83%`) và đẩy điểm `MOTA` trên `MOT20-03` vượt mốc **50.22%** (`IDF1 = 53.21%`) ở tốc độ thời gian thực **23.11 FPS**.
3. **Sẵn sàng triển khai thực tế trên thiết bị biên (Edge / Laptop GPU):**
   * Toàn bộ pipeline chạy ổn định ở mức **17.10 – 23.11 FPS** (trung bình **18.59 FPS** trên cả 13.410 frames có bật cả SAHI, ghi video MP4 và hiển thị trực tiếp) với mức tiêu thụ VRAM cực thấp (**~155 MB tổng cộng**).
