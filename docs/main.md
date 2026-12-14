# Tài liệu Kỹ thuật: `src/main.py` (Trung tâm Điều phối Pipeline)

* **Đường dẫn file:** [`src/main.py`](file:///home/bqhwng/Desktop/mot_tracking/src/main.py)
* **Vai trò:** Điểm vào (entry point) điều phối toàn bộ luồng thực thi của hệ thống Multi-Object Tracking từ khâu giải mã video đầu vào, lập lịch Keyframe cho Detector, cập nhật Tracker, hậu xử lý bất đồng bộ cho đến xuất báo cáo Benchmark.

---

## 1. Các Tham số Cấu hình Trực tiếp trong `main()`

| Biến cấu hình | Giá trị mặc định | Công dụng & Ý nghĩa |
| :--- | :--- | :--- |
| `video_path` | `"data/MOT20/videos/MOT20-03.mp4"` | Đường dẫn tới file video `.mp4` đầu vào. |
| `weights` | `"weights/yolov8s.engine"` | Đường dẫn trọng số mô hình (`.engine` TensorRT FP16/FP32 hoặc `.pt` PyTorch). |
| `high_conf` | `0.3` | Ngưỡng điểm tin cậy vòng 1 của ByteTrack (dùng để ghép cặp chính và khởi tạo track mới). |
| `low_conf` | `0.1` | Ngưỡng điểm tin cậy vòng 2 của ByteTrack (dùng để thu thập phát hiện từ YOLO/SAHI và cứu các track bị che khuất một phần). |
| `detect_interval` | `3` | Chu kỳ **Keyframe Scheduling** ($K$): chỉ chạy YOLO/SAHI mỗi $K$ frame (`i % K == 0`); $K-1$ frame ở giữa dùng KLT Optical Flow dẫn đường. |
| `use_sahi` | `True` | `True`: dùng [`SahiYOLODetector`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/sahi_detector.py) (cắt lát `640x640`); `False`: dùng [`detector`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/yolo_detector.py) toàn khung hình. |
| `use_cuda_decode` | `True` | Bật/tắt giải mã video bằng GPU (`cv2.cudacodec`, tự động fallback về CPU nếu không khả dụng). |
| `save_video` | `True` | Bật/tắt xuất video trực quan hoá `.mp4` vào `outputs/visualizations/<seq>.mp4`. |
| `show` | `True` | Bật/tắt cửa sổ hiển thị trực tiếp `cv2.imshow` (nhấn phím `'q'` để dừng sớm). |
| `log_per_frame` | `True` | Bật/tắt lưu log thời gian xử lý từng frame ra `outputs/reports/per_frame_<seq>.csv`. |

---

## 2. Luồng Hoạt động Chi tiết trong `main()`

1. **Khởi tạo & Xác định metadata video:**
   * Khởi tạo [`Preprocessor(video_path, use_cuda_decode=use_cuda_decode)`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/preprocess.py) (kích hoạt luồng nền giải mã và đệm trước tối đa 16 khung hình), lấy trực tiếp kích thước `(w, h)` (`preprocessor.width`, `preprocessor.height`) và `fps` (`preprocessor.fps`).
   * Tự động xác định `split` (`train` hoặc `test`) để lưu file dự đoán vào `outputs/pred/train/<seq_name>.txt` hoặc `outputs/pred/test/<seq_name>.txt`.
2. **Vòng lặp xử lý từng Frame (`for i in range(len(preprocessor))`):**
   * **Pha 0 — Preprocess:** Gọi `preprocessor.get_frame(i)` lấy khung hình đã giải mã sẵn từ hàng đợi RAM và ghi nhận thời gian `benchmark.record_preprocess(...)`.
   * **Pha 1 — Detection (có Lập lịch Keyframe):**
     * Nếu `i % detect_interval == 0`: Đồng bộ GPU `torch.cuda.synchronize()`, gọi `det.detect(frame, conf=low_conf, classes=0)` trả về mảng `(N, 5)`, đồng bộ lại GPU và ghi nhận thời gian thực thi.
     * Nếu `i % detect_interval != 0`: Đặt `dets = None` và ghi nhận `0.0 ms` Detection.
   * **Pha 2 — Tracking:** Gọi `tracker.update(frame, dets)` và ghi nhận thời gian `benchmark.record_track(...)`.
   * **Pha 3 — Postprocess (Bất đồng bộ):** Gọi `visualizer.post_process_and_draw(frame, active_tracks, frame_idx=frame_idx, pred_file=pred_file)` để đẩy việc ghi file MOT `.txt`, vẽ hộp bao/keypoints và nén video MP4 sang luồng nền; ghi nhận thời gian `benchmark.record_postprocess(...)`.
3. **Đóng tài nguyên an toàn (`try / finally`):**
   * Đảm bảo `visualizer.close()` xả hết hàng đợi ghi file trước khi khối `with open(pred_path, "w")` đóng `pred_file`, và luôn giải phóng luồng giải mã `preprocessor.close()` cùng cửa sổ OpenCV.
4. **Tổng kết Benchmark:**
   * Gọi `benchmark.summary(processed)` theo đúng số frame thực tế đã xử lý và lưu báo cáo vào [`outputs/reports/benchmark_report.txt`](file:///home/bqhwng/Desktop/mot_tracking/outputs/reports/benchmark_report.txt) (kèm `per_frame_<seq>.csv` nếu `log_per_frame=True`).
