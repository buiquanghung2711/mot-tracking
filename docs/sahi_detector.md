# Tài liệu Kỹ thuật: `src/detectors/sahi_detector.py` (Bộ Phát hiện Cắt lát SAHI)

* **Đường dẫn file:** [`src/detectors/sahi_detector.py`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/sahi_detector.py)
* **Vai trò:** Tích hợp kỹ thuật **SAHI (Slicing Aided Hyper Inference)** bọc ngoài mô hình YOLOv8 (`.engine` TensorRT hoặc `.pt` PyTorch) nhằm phát hiện chính xác các đối tượng người kích thước nhỏ, ở xa trong khung cảnh đám đông độ phân giải cao của MOT20.

---

## 1. Cấu trúc Class & Phương thức

### Class `SahiYOLODetector`

#### 1. `__init__(self, model_path="weights/yolov8s.engine", slice_height=640, slice_width=640, overlap_ratio=0.2, device=None)`
* **Công dụng:** Khởi tạo mô hình YOLO và gắn vào `AutoDetectionModel.from_pretrained(model_type="yolov8", ...)` của thư viện SAHI.
* **Tham số:**
  * `model_path` (`str`): Đường dẫn tới file `.engine` (TensorRT FP16) hoặc `.pt`.
  * `slice_height`, `slice_width` (`int`): Kích thước mỗi lát cắt cửa sổ trượt (mặc định `640 x 640`, khớp với kích thước đầu vào cố định của TensorRT engine).
  * `overlap_ratio` (`float`): Tỷ lệ chồng lấp giữa hai lát cắt liền kề theo cả chiều ngang và chiều dọc (mặc định `0.2`, tức bước trượt $640 \times (1 - 0.2) = 512$ pixels).
  * `device` (`str | None`): Thiết bị thực thi (`"cuda:0"` hoặc `"cpu"`).
* **Xử lý tương thích TensorRT:**
  * Khi nạp file `.engine`, Ultralytics không cho phép gọi phương thức `.to(device)` của PyTorch `nn.Module`. Do thư viện SAHI mặc định gọi `model.to(device)` khi khởi tạo, hàm `__init__` gắn `yolo_model.to = lambda *args, **kwargs: yolo_model` để SAHI chạy mượt mà với TensorRT engine.

#### 2. `detect(self, frame, conf=0.1, classes=0) -> np.ndarray`
* **Công dụng:** Cắt ảnh gốc thành lưới các lát cắt `640x640`, chạy suy luận bằng TensorRT/PyTorch trên từng lát, quy đổi tọa độ hộp bao về hệ tọa độ ảnh gốc và gộp các hộp bao trùng lặp ở biên lát cắt bằng NMS của SAHI (`get_sliced_prediction`).
* **Đầu ra:**
  * Mảng NumPy kích thước `(N, 5)` kiểu `np.float32` gồm `[x1, y1, x2, y2, score]`, đồng nhất 100% về giao diện với [`detector.detect()`](file:///home/bqhwng/Desktop/mot_tracking/src/detectors/yolo_detector.py).
