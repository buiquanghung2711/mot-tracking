# Tài liệu Kỹ thuật: Pipeline Tổng thể Dự án MOT Tracking (MOT20)

Tài liệu mô tả toàn bộ pipeline của dự án từ khâu chuẩn bị dữ liệu/trọng số, vòng lặp tracking 4 pha, đánh giá độ chính xác, đến vị trí lưu trữ dữ liệu và vị trí xử lý phần cứng (**CPU / RAM / GPU-VRAM / NVDEC / OFA / NVENC / Disk**).

---

## 1. Sơ đồ Luồng Tổng quan

```text
[Giai đoạn A: Chuẩn bị]
  weights/yolov8n.pt ──(scripts/export_model.py)──► weights/yolov8n_fp16.engine (TensorRT)
  data/MOT20/{train,test}/<seq>/img1/*.jpg ──(scripts/images_to_video.py)──► data/MOT20/videos/<seq>.mp4

[Giai đoạn B: Pipeline Tracking chính - src/main.py]
  Video MP4
    │
    ▼ (Pha 1: Preprocess - Async Prefetch)
  Preprocessor (NVDEC cudacodec / OpenCV CPU) ──► frame BGR (H x W x 3)
    │
    ▼ (Pha 2: Detection - Keyframe Scheduling, mỗi K=3 frame)
  Keyframe (i % 3 == 0): SahiYOLODetector (cắt lát 640x640, overlap 0.2) hoặc YOLO thường
                         ──► dets [x1, y1, x2, y2, score] (class 0 - person, conf >= 0.1)
  Non-keyframe (i % 3 != 0): dets = None (bỏ qua detector)
    │
    ▼ (Pha 3: Tracking - Optical Flow + Two-Stage ByteTrack)
  optical_flow.update(frame, dets):
    • Dự đoán dịch chuyển bbox bằng NVOF 2.0 (GPU) / CUDA KLT / CPU KLT (Median Shift)
    • Trên Keyframe: Ghép cặp 2 tầng ByteTrack (IoU + Hungarian) với high_conf >= 0.3 và low_conf [0.1, 0.3)
    ──► active_tracks (id, bbox, score, points, lost)
    │
    ▼ (Pha 4: Postprocess & Benchmark - Async Worker)
  Visual.post_process_and_draw(...) ──► outputs/pred/{train,test}/<seq>.txt (MOT format)
                                    ──► outputs/visualizations/<seq>.mp4 (NVENC / OpenCV)
  Benchmark                         ──► outputs/reports/benchmark_report.txt + per_frame_<seq>.csv

[Giai đoạn C: Đánh giá & Báo cáo]
  outputs/pred/train/*.txt + data/MOT20/train/*/gt/gt.txt
    ──(evaluate.py / TrackEval)──► outputs/eval_results/* (HOTA, MOTA, IDF1, ...)
    ──(notebooks/accuracy_evaluation.ipynb)──► outputs/reports/accuracy_analysis_charts.png
```

---

## 2. Chi tiết Các bước trong Pipeline

### Giai đoạn A — Chuẩn bị (Chạy trước khi track)
1. **Biên dịch model sang TensorRT** — [`scripts/export_model.py`](file:///home/bqhwng/Desktop/mot_tracking/scripts/export_model.py)
   * Đọc trọng số PyTorch (`weights/yolov8n.pt`) và export sang TensorRT `.engine` (mặc định `FP16`, `imgsz=640`, `batch=12`, `dynamic=True`, `workspace=2.0GB`).
2. **Đóng gói chuỗi ảnh MOT20 thành video MP4** — [`scripts/images_to_video.py`](file:///home/bqhwng/Desktop/mot_tracking/scripts/images_to_video.py)
   * Đọc chuỗi ảnh trong `data/MOT20/{train,test}/<seq>/img1/` và FPS từ `seqinfo.ini`, nén bằng `ffmpeg` (`libx264`, mặc định `crf=18`, `preset=fast`) hoặc fallback `cv2.VideoWriter` (`mp4v`) thành `data/MOT20/videos/<seq>.mp4`.

### Giai đoạn B — Pipeline Tracking chính ([`src/main.py`](file:///home/bqhwng/Desktop/mot_tracking/src/main.py))
Điều phối vòng lặp theo frame và đo latency 4 pha theo cấu hình tại đầu hàm `main()`:

1. **Bước 1 — Tiền xử lý & Nạp frame bất đồng bộ (Preprocess)** — [`src/utils/preprocess.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/preprocess.py)
   * Class `Preprocessor` tạo luồng nền (`prefetch_size=16`) đọc trước video vào `queue.Queue`.
   * Ưu tiên giải mã phần cứng GPU `cv2.cudacodec.createVideoReader` (`NVDEC`), tự động fallback về `cv2.VideoCapture` trên CPU nếu không khả dụng.
   * Trả về từng khung hình `BGR` (`np.ndarray`) qua `get_frame(i)`.

2. **Bước 2 — Phát hiện đối tượng có lập lịch Keyframe (Detection)** — [`src/detectors/sahi_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/sahi_detector.py), [`src/detectors/yolo_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/yolo_detector.py)
   * Áp dụng **Keyframe Scheduling** (`detect_interval = 3`): chỉ chạy detector khi `i % 3 == 0`; các frame trung gian gán `dets = None`.
   * Khi `use_sahi = True`: dùng `SahiYOLODetector` cắt ảnh thành lát `640x640` (`overlap_ratio = 0.2`), suy luận bằng TensorRT YOLO (`weights/yolov8n_fp16.engine`), lọc `classes=0` (người) với ngưỡng `conf = low_conf (0.1)`.
   * Khi `use_sahi = False`: dùng `detector` chạy YOLO toàn khung hình.
   * Đầu ra: mảng `float32` kích thước `(N, 5)` gồm `[x1, y1, x2, y2, score]`.

3. **Bước 3 — Theo dõi đa đối tượng (Tracking)** — [`src/trackers/opticalflow_opencv.py`](file:///home/bqhwng/Desktop/mot_tracking/src/trackers/opticalflow_opencv.py)
   * Class `optical_flow` hỗ trợ 3 backend (tự fallback theo thứ tự ưu tiên): `nvof` (`NvidiaOpticalFlow_2_0`, grid `4x4`) → `cuda_klt` (`SparsePyrLKOpticalFlow` trên GPU) → `cpu` (`cv2.calcOpticalFlowPyrLK`).
   * **Trên frame trung gian (`dets is None`)**: dự đoán vị trí mới của các track hiện có bằng Optical Flow (dịch chuyển bbox theo trung vị vector chuyển động `median(dx, dy)` — với `nvof` lấy 60% vùng trung tâm bbox để giảm nhiễu nền).
   * **Trên Keyframe (`dets is not None`)**:
     * Tách detections thành `high_dets` (`score >= 0.3`) và `low_dets` (`0.1 <= score < 0.3`).
     * Dự đoán vị trí hiện tại của toàn bộ track bằng Optical Flow (tăng `lost`, xoá track nếu `lost > max_lost=30`).
     * **ByteTrack vòng 1**: ghép toàn bộ track với `high_dets` bằng ma trận IoU (`iou_threshold = 0.3`) + thuật toán Hungarian (`linear_sum_assignment`).
     * **ByteTrack vòng 2**: ghép các track còn sót với `low_dets` để cứu đối tượng bị che khuất tạm thời.
     * Khởi tạo track mới (`id` tăng dần) **chỉ từ** `unmatched_high_dets` để tránh tăng False Positive.
     * Với backend KLT: áp dụng *Lazy Re-seeding* (chỉ trích xuất lại đặc trưng `goodFeaturesToTrack` khi số điểm trong bbox `< min_points=4`).

4. **Bước 4 — Hậu xử lý, Xuất file & Đo hiệu năng (Postprocess & Benchmark)** — [`src/utils/visualizer.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/visualizer.py), [`src/utils/benchmark.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/benchmark.py)
   * Class `Visual` lọc các track đang active (`lost == 0`) và đẩy sang luồng nền (`queue_size=16`) để:
     * Ghi file kết quả chuẩn MOTChallenge: `frame,id,x1,y1,w,h,score,-1,-1,-1`.
     * Vẽ bbox, nhãn ID, keypoints (nếu dùng KLT) và nén video MP4 (ưu tiên `cudacodec` NVENC → `ffmpeg h264_nvenc` → OpenCV `mp4v`).
     * Hiển thị cửa sổ `cv2.imshow` trên luồng chính nếu `show = True`.
   * Class `Benchmark` ghi thời gian 4 pha (`preprocess`, `detection`, `tracking`, `postprocess`) và Peak VRAM (`pynvml` + `torch.cuda.mem_get_info`), tính Mean/P50/P90 (bỏ 5 frame warmup) và lưu báo cáo.

### Giai đoạn C — Đánh giá độ chính xác & Trực quan hóa phân tích
1. **Chấm điểm MOTChallenge bằng TrackEval** — [`evaluate.py`](file:///home/bqhwng/Desktop/mot_tracking/evaluate.py)
   * Tự động quét các file `.txt` trong `outputs/pred/train/`, đối chiếu với Ground Truth trong `data/MOT20/train/<seq>/gt/gt.txt`.
   * Tính bộ chỉ số `HOTA`, `CLEAR` (`MOTA`, `MOTP`, `IDSW`, `Frag`, `MT/PT/ML`, `TP/FP/FN`) và `Identity` (`IDF1`, `IDR`, `IDP`).
2. **Tổng hợp bảng & vẽ biểu đồ** — [`notebooks/accuracy_evaluation.ipynb`](file:///home/bqhwng/Desktop/mot_tracking/notebooks/accuracy_evaluation.ipynb)
   * Đọc `outputs/eval_results/pedestrian_detailed.csv`, in 2 bảng chỉ số và xuất biểu đồ phân tích ra `outputs/reports/accuracy_analysis_charts.png`.

---

## 3. Dữ liệu & Vị trí Lưu trữ trong Dự án

| Nhóm | Dữ liệu / Vai trò | Đường dẫn |
| :--- | :--- | :--- |
| **Dữ liệu gốc (MOT20)** | Tập train gồm 4 sequence (`MOT20-01`, `02`, `03`, `05`) chứa `img1/`, `det/`, `gt/gt.txt`, `seqinfo.ini` | [`data/MOT20/train`](file:///home/bqhwng/Desktop/mot_tracking/data/MOT20/train) |
| **Dữ liệu gốc (MOT20)** | Tập test gồm 4 sequence (`MOT20-04`, `06`, `07`, `08`) chứa `img1/`, `det/`, `seqinfo.ini` | [`data/MOT20/test`](file:///home/bqhwng/Desktop/mot_tracking/data/MOT20/test) |
| **Video đầu vào** | Video MP4 tạo từ ảnh MOT20 để đưa vào `src/main.py` | [`data/MOT20/videos`](file:///home/bqhwng/Desktop/mot_tracking/data/MOT20/videos) |
| **Trọng số mô hình** | Model PyTorch gốc & TensorRT FP16 engine đã biên dịch | [`weights/yolov8n.pt`](file:///home/bqhwng/Desktop/mot_tracking/weights/yolov8n.pt), [`weights/yolov8n_fp16.engine`](file:///home/bqhwng/Desktop/mot_tracking/weights/yolov8n_fp16.engine) |
| **Scripts tiền kỳ** | Export TensorRT & tạo video từ ảnh | [`scripts/export_model.py`](file:///home/bqhwng/Desktop/mot_tracking/scripts/export_model.py), [`scripts/images_to_video.py`](file:///home/bqhwng/Desktop/mot_tracking/scripts/images_to_video.py) |
| **Mã nguồn chính** | Điều phối pipeline | [`src/main.py`](file:///home/bqhwng/Desktop/mot_tracking/src/main.py) |
| **Mã nguồn Detectors** | YOLO toàn khung hình & SAHI cắt lát | [`src/detectors/yolo_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/yolo_detector.py), [`src/detectors/sahi_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/sahi_detector.py) |
| **Mã nguồn Tracker** | NVOF / CUDA KLT / CPU KLT + ByteTrack 2 tầng | [`src/trackers/opticalflow_opencv.py`](file:///home/bqhwng/Desktop/mot_tracking/src/trackers/opticalflow_opencv.py) |
| **Mã nguồn Utils** | Decode/prefetch, vẽ & encode async, benchmark | [`src/utils/preprocess.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/preprocess.py), [`src/utils/visualizer.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/visualizer.py), [`src/utils/benchmark.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/benchmark.py) |
| **Đầu ra dự đoán** | File `.txt` định dạng MOTChallenge cho tập train và test | [`outputs/pred/train`](file:///home/bqhwng/Desktop/mot_tracking/outputs/pred/train), [`outputs/pred/test`](file:///home/bqhwng/Desktop/mot_tracking/outputs/pred/test) |
| **Video trực quan** | Video MP4 đã vẽ bbox/ID (`MOT20-01.mp4` → `MOT20-08.mp4`) | [`outputs/visualizations`](file:///home/bqhwng/Desktop/mot_tracking/outputs/visualizations) |
| **Báo cáo hiệu năng** | Log FPS, latency 4 pha (Mean/P50/P90), Peak VRAM, log từng frame CSV & báo cáo tổng hợp | [`outputs/reports/benchmark_report.txt`](file:///home/bqhwng/Desktop/mot_tracking/outputs/reports/benchmark_report.txt), [`outputs/reports/report.md`](file:///home/bqhwng/Desktop/mot_tracking/outputs/reports/report.md) |
| **Đánh giá độ chính xác** | Script TrackEval, kết quả CSV/TXT/plot, notebook & biểu đồ tổng hợp | [`evaluate.py`](file:///home/bqhwng/Desktop/mot_tracking/evaluate.py), [`outputs/eval_results`](file:///home/bqhwng/Desktop/mot_tracking/outputs/eval_results), [`notebooks/accuracy_evaluation.ipynb`](file:///home/bqhwng/Desktop/mot_tracking/notebooks/accuracy_evaluation.ipynb) |

---

## 4. Vị trí Xử lý Phần cứng (CPU / RAM / GPU-VRAM) & Luồng Bộ nhớ

Bảng dưới đây mô tả chi tiết theo cấu hình mặc định trong [`src/main.py`](file:///home/bqhwng/Desktop/mot_tracking/src/main.py) (`use_cuda_decode=True`, `use_sahi=True`, `flow_backend="nvof"`, `use_nvenc=True`):

| Giai đoạn / Bước | Module | Xử lý tính toán | Dữ liệu lưu ở đâu | Truyền dữ liệu (I/O & H2D/D2H) |
| :--- | :--- | :--- | :--- | :--- |
| **A1. Export TensorRT** | [`export_model.py`](file:///home/bqhwng/Desktop/mot_tracking/scripts/export_model.py) | **GPU** (TensorRT builder, `device=0`) + **CPU** (ONNX/graph) | **VRAM** (tối đa `workspace=2GB`) + **RAM** | `Disk (.pt)` → `RAM` → `VRAM` → `Disk (.engine)` |
| **A2. Tạo video MP4** | [`images_to_video.py`](file:///home/bqhwng/Desktop/mot_tracking/scripts/images_to_video.py) | **CPU** (`ffmpeg libx264` hoặc OpenCV `mp4v`) | **RAM** | `Disk (img1/*.jpg)` → `RAM` → `Disk (.mp4)` |
| **B1. Preprocess (Decode + Prefetch)** | [`preprocess.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/preprocess.py) | • Mặc định: **GPU NVDEC** (`cv2.cudacodec`) + **GPU CUDA** (nếu resize)<br>• Fallback: **CPU** (`cv2.VideoCapture`) | `GpuMat` ở **VRAM**, sau đó `queue` 16 frame ở **RAM** (chạy trên thread nền **CPU**) | `Disk (.mp4)` → `RAM` → `VRAM (NVDEC)` **→ D2H (`download()`) →** `RAM (_queue)` |
| **B2. Detection (Keyframe `i % 3 == 0`)** | [`sahi_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/sahi_detector.py)<br>[`yolo_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/yolo_detector.py) | • Cắt lát ảnh SAHI (640×640): **CPU**<br>• Suy luận YOLO FP16 `.engine`: **GPU** (CUDA / Tensor Cores)<br>• Ghép box, NMS của SAHI, lọc `class=0`: **CPU** | • Trọng số `.engine` + tensor suy luận: **VRAM**<br>• Ảnh lát cắt + kết quả `dets (N,5)`: **RAM** | `RAM (tiles)` **→ H2D →** `VRAM (TensorRT)` **→ D2H →** `RAM (dets)` |
| **B3a. Optical Flow (Dự đoán dịch chuyển)** | [`opticalflow_opencv.py`](file:///home/bqhwng/Desktop/mot_tracking/src/trackers/opticalflow_opencv.py) | • `nvof` (mặc định): **GPU CUDA** (`cvtColor` sang xám) + **GPU OFA** (`NvidiaOpticalFlow_2_0`, grid 4×4) + **CPU** (`np.median` cập nhật bbox)<br>• `cuda_klt`: **GPU CUDA** (`cvtColor`, `SparsePyrLKOpticalFlow`) + **CPU** (`goodFeaturesToTrack`, `np.median`)<br>• `cpu`: toàn bộ trên **CPU** | • `_prev_gpu_gray`, `curr_gpu_gray`, flow grid / GPU pts: **VRAM**<br>• `flow` (sau download), `self.track`: **RAM** | • `nvof`: `RAM (frame)` **→ H2D (`upload`) →** `VRAM (OFA)` **→ D2H (`download`) →** `RAM (flow)`<br>• `cuda_klt`: `RAM (frame, all_pts)` **→ H2D →** `VRAM (KLT)` **→ D2H →** `RAM (new_pts)` (+ D2H `curr_gray` khi cần re-seed keypoints) |
| **B3b. ByteTrack Association (Keyframe)** | [`opticalflow_opencv.py`](file:///home/bqhwng/Desktop/mot_tracking/src/trackers/opticalflow_opencv.py) | **CPU** (tách `high_dets`/`low_dets`, tính ma trận IoU NumPy, Hungarian `linear_sum_assignment`, khởi tạo/cập nhật track) | **RAM** (`self.track`, ma trận IoU) | Thuần trong **RAM** (không dùng GPU) |
| **B4a. Postprocess & Visualize** | [`visualizer.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/visualizer.py) | • Snapshot track, ghi `.txt`, vẽ bbox/ID/keypoints (`cv2.rectangle/putText/circle`): **CPU** (thread nền)<br>• Hiển thị `cv2.imshow`: **CPU** (thread chính)<br>• Nén MP4: **GPU NVENC** (`cudacodec` hoặc `ffmpeg h264_nvenc`), fallback **CPU** (`mp4v`) | • Hàng đợi `self._queue` (16 item), `vis_frame`, `_latest_vis`: **RAM**<br>• `_gpu_vis` (nếu dùng `cudacodec_nvenc`): **VRAM** | • `RAM` → `Disk (.txt)`<br>• `cudacodec_nvenc`: `RAM (vis_frame)` **→ H2D (`upload`) →** `VRAM (NVENC)` → `Disk (.mp4)`<br>• `ffmpeg_nvenc`: `RAM` → pipe `stdin` → `ffmpeg` → `GPU NVENC` → `Disk (.mp4)` |
| **B4b. Benchmark** | [`benchmark.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/benchmark.py) | **CPU** (đo `perf_counter`, tính Mean/P50/P90, truy vấn VRAM qua `pynvml` & `torch.cuda.mem_get_info`) | **RAM** (4 list thời gian từng frame) | `RAM` → `Disk (benchmark_report.txt, per_frame_*.csv)` |
| **C. Đánh giá & Vẽ biểu đồ** | [`evaluate.py`](file:///home/bqhwng/Desktop/mot_tracking/evaluate.py)<br>[`accuracy_evaluation.ipynb`](file:///home/bqhwng/Desktop/mot_tracking/notebooks/accuracy_evaluation.ipynb) | **CPU** (TrackEval tính HOTA/MOTA/IDF1, Matplotlib vẽ biểu đồ) | **RAM** | `Disk (pred/*.txt, gt.txt)` → `RAM` → `Disk (eval_results/*, accuracy_analysis_charts.png)` |

### Dòng di chuyển bộ nhớ của 1 frame (Host RAM ↔ GPU VRAM)
Trong cấu hình GPU mặc định (`NVDEC` + `SAHI TensorRT` + `NVOF` + `NVENC`), **RAM đóng vai trò vùng đệm trung gian** giữa các pha:

1. **Preprocess:** `Disk` → `GPU NVDEC (VRAM)` **—[D2H `download`]→** `RAM (_queue)`
2. **Detection** *(chỉ trên Keyframe `i % 3 == 0`)*: `RAM` *(CPU cắt lát SAHI)* **—[H2D]→** `GPU TensorRT (VRAM)` **—[D2H]→** `RAM (dets)`
3. **Tracking:** `RAM (frame)` **—[H2D `upload`]→** `GPU CUDA + OFA (VRAM)` **—[D2H `download`]→** `RAM (flow)` → `CPU` tính `median` + ByteTrack trên `RAM`
4. **Postprocess:** `RAM` *(CPU vẽ bbox)* **—[H2D `upload` / pipe `ffmpeg`]→** `GPU NVENC (VRAM)` → `Disk (.mp4)`

Mỗi frame thường trải qua **2 lần D2H + 2 lần H2D** (khi `save_video=True`), và mỗi keyframe thêm **1 vòng H2D + D2H** cho SAHI + TensorRT.
