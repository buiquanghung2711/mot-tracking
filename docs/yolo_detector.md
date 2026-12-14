# Tài liệu Kỹ thuật: `src/detectors/yolo_detector.py` (Bộ Phát hiện YOLO Tiêu chuẩn)

* **Đường dẫn file:** [`src/detectors/yolo_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/yolo_detector.py)
* **Vai trò:** Bọc gọn nhẹ mô hình `ultralytics.YOLO` (hỗ trợ cả trọng số TensorRT `.engine` lẫn PyTorch `.pt`) để phát hiện đối tượng người đi bộ trên toàn khung hình.

---

## 1. Cấu trúc Class & Phương thức

### Class `detector`

#### 1. `__init__(self, model_path="weights/yolov8s.engine")`
* **Công dụng:** Nạp mô hình YOLO vào bộ nhớ với `task="detect"`.
* **Tham số:**
  * `model_path` (`str`): Đường dẫn tới file trọng số (ví dụ `"weights/yolov8s.engine"`, `"weights/yolov8s.pt"`, `"weights/yolov8x.pt"`).

#### 2. `detect(self, frame, conf=0.1, classes=0) -> np.ndarray`
* **Công dụng:** Thực hiện suy luận (inference) trên 1 khung hình BGR và trích xuất tọa độ hộp bao kèm điểm tin cậy.
* **Đầu vào:**
  * `frame` (`np.ndarray`): Ảnh màu BGR kích thước `(H, W, 3)`.
  * `conf` (`float`): Ngưỡng độ tin cậy tối thiểu (mặc định `0.1` để thu thập cả các phát hiện điểm thấp phục vụ vòng 2 của ByteTrack).
  * `classes` (`int | list[int]`): ID lớp đối tượng theo chuẩn COCO (`0` là `person`).
* **Đầu ra:**
  * Mảng NumPy kích thước `(N, 5)` kiểu `np.float32`, mỗi hàng có định dạng `[x1, y1, x2, y2, score]`.
  * Nếu không phát hiện được đối tượng nào, trả về mảng rỗng `np.empty((0, 5), dtype=np.float32)`.
* **Đặc điểm kỹ thuật:**
  * Duyệt qua kết quả `self.model(frame, conf=conf, classes=classes, verbose=False)` bằng vòng lặp `for r in ...` để tương thích hoàn toàn với kiểu trả về `list[Results] | Iterator[Results]` của Ultralytics.
