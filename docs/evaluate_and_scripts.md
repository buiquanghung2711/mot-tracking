# Tài liệu Kỹ thuật: `evaluate.py` & `scripts/export_model.py` (Chấm điểm TrackEval & Xuất TensorRT)

---

## 1. File `evaluate.py` (Đánh giá Độ chính xác chuẩn MOTChallenge)

* **Đường dẫn file:** [`evaluate.py`](file:///home/bqhwng/Desktop/mot_tracking/evaluate.py)
* **Vai trò:** Tự động chấm điểm độ chính xác của kết quả tracking trong `outputs/pred/train/*.txt` đối chiếu với Ground Truth gốc trong `data/MOT20/train/<seq>/gt/gt.txt` bằng thư viện chuẩn quốc tế **TrackEval**.

### Cơ chế hoạt động của `main()` trong `evaluate.py`:
1. **Quét kết quả dự đoán:** Tự động tìm tất cả các file `.txt` trong thư mục `outputs/pred/train/` (gồm `MOT20-01.txt`, `MOT20-02.txt`, `MOT20-03.txt`, `MOT20-05.txt`) để lập danh sách `seq_info`.
2. **Cấu hình Dataset (`MotChallenge2DBox`):**
   * `GT_FOLDER`: `data/MOT20/train`
   * `TRACKERS_FOLDER`: `outputs`
   * `TRACKERS_TO_EVAL`: `['pred']`
   * `TRACKER_SUB_FOLDER`: `'train'` (đọc đúng đường dẫn `outputs/pred/train/<seq>.txt`).
   * `CLASSES_TO_EVAL`: `['pedestrian']`
3. **Tính toán 3 nhóm chỉ số chuẩn quốc tế:**
   * **`HOTA()`:** Higher Order Tracking Accuracy (`HOTA`, `DetA`, `AssA`, `LocA`, `DetRe`, `DetPr`, `AssRe`, `AssPr`, `OWTA`).
   * **`CLEAR()`:** CLEAR MOT Metrics (`MOTA`, `MOTP`, `MODA`, `sMOTA`, `CLR_Re`, `CLR_Pr`, `CLR_TP`, `CLR_FN`, `CLR_FP`, `IDSW`, `MT`, `PT`, `ML`, `Frag`).
   * **`Identity()`:** Identity Metrics (`IDF1`, `IDR`, `IDP`, `IDTP`, `IDFN`, `IDFP`).
4. **Xuất kết quả:** Lưu báo cáo tổng hợp và chi tiết từng ngưỡng $\alpha$ trực tiếp vào `outputs/eval_results/`:
   * [`outputs/eval_results/pedestrian_summary.txt`](file:///home/bqhwng/Desktop/mot_tracking/outputs/eval_results/pedestrian_summary.txt)
   * [`outputs/eval_results/pedestrian_detailed.csv`](file:///home/bqhwng/Desktop/mot_tracking/outputs/eval_results/pedestrian_detailed.csv)
   * `outputs/eval_results/pedestrian_plot.png` / `.pdf`

---

## 2. File `scripts/export_model.py` (Biên dịch Trọng số sang TensorRT Tối ưu cho Nhúng)

* **Đường dẫn file:** [`scripts/export_model.py`](file:///home/bqhwng/Desktop/mot_tracking/scripts/export_model.py)
* **Vai trò:** Script CLI độc lập dùng để tải trọng số PyTorch (`.pt`) và biên dịch sang **NVIDIA TensorRT Engine (`.engine`)** với API `quantize` mới của Ultralytics 8.4+ / TensorRT 11 (`16` = FP16, `8` = INT8, `32` = FP32), hỗ trợ `dynamic=True` và `batch=12` (chạy được cả đơn ảnh `batch=1` lẫn gộp nhiều lát cắt SAHI).

### Hàm `export_tensorrt(...)` & Tham số CLI
* Mặc định biên dịch `weights/yolov8n.pt` (nhẹ hơn ~3.5x FLOPs so với `yolov8s`) sang `weights/yolov8n_fp16.engine` (`quantize=16`, `imgsz=640`, `batch=12`, `dynamic=True`, `workspace=2.0` GB) và tự động xoá file `.onnx` trung gian (trừ khi truyền `--keep-onnx`).
* Cách chạy:
  ```bash
  # Xuất bản FP16 mặc định (yolov8n_fp16.engine)
  .venv/bin/python scripts/export_model.py

  # Xuất bản INT8 cho thiết bị nhúng (cần calibration data)
  .venv/bin/python scripts/export_model.py --quantize 8 --data coco8.yaml

  # Xuất model khác (VD: yolo11n.pt)
  .venv/bin/python scripts/export_model.py --model weights/yolo11n.pt --quantize 16
  ```
