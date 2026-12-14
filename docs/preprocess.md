# Tài liệu Kỹ thuật: `src/utils/preprocess.py` (Bộ Tiền xử lý & Giải mã Video Bất đồng bộ)

* **Đường dẫn file:** [`src/utils/preprocess.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/preprocess.py)
* **Vai trò:** Đọc thông số metadata của video đầu vào (`fps`, `width`, `height`, `frame_count`) và sử dụng **luồng nền (Background Prefetch Thread)** để giải mã trước các khung hình video (ưu tiên GPU qua `cv2.cudacodec`, tự động fallback về `cv2.VideoCapture` CPU nếu không khả dụng), giúp luồng chính không bị nghẽn chờ giải mã khung hình.

---

## 1. Cấu trúc Class & Phương thức

### Class `Preprocessor`

#### 1. `__init__(self, video_path, target_size=None, prefetch_size=16, use_cuda_decode=True)`
* **Công dụng:**
  * Kiểm tra sự tồn tại của `video_path` và gọi `_probe_metadata()` để lấy `fps`, `frame_count`, `width`, `height` (cập nhật theo `target_size` nếu có).
  * Khởi tạo hàng đợi `queue.Queue(maxsize=16)` và kích hoạt luồng nền `self._worker` chạy `_prefetch_loop()`, đợi luồng nền sẵn sàng qua `_ready_event`.

#### 2. `_probe_metadata(self)`
* **Công dụng:** Mở `cv2.VideoCapture(self.video_path)` một lần lúc khởi tạo để đọc `CAP_PROP_FPS` (mặc định `25.0` nếu không hợp lệ), `CAP_PROP_FRAME_COUNT`, `CAP_PROP_FRAME_WIDTH`, `CAP_PROP_FRAME_HEIGHT`.

#### 3. `_prefetch_loop(self)`, `_decode_with_cudacodec(self)` & `_decode_with_videocapture(self)`
* **Công dụng:**
  * Nếu `use_cuda_decode=True` và OpenCV có hỗ trợ CUDA (`cv2.cudacodec`), giải mã khung hình trực tiếp trên GPU (kèm `cv2.cuda.resize` nếu có `target_size`), tải về RAM rồi đưa vào hàng đợi `self._queue`.
  * Nếu `cudacodec` không khả dụng hoặc gặp lỗi, tự động chuyển sang `cv2.VideoCapture` trên CPU để giải mã và đẩy vào hàng đợi (tối đa 16 frame đệm).
  * Kết thúc bằng tín hiệu `None` vào hàng đợi để báo EOF.

#### 4. `get_frame(self, index) -> np.ndarray | None`
* **Công dụng:** Trả về khung hình BGR tại vị trí `index`.
* **Tối ưu độ trễ:**
  * Khi truy cập tuần tự (`index == self._next_expected`), lấy ngay khung hình đã giải mã sẵn từ `self._queue.get()`.
  * Nếu truy cập ngẫu nhiên ngoài thứ tự tuần tự, fallback về `_load_single(index)` dùng `CAP_PROP_POS_FRAMES`.

#### 5. `close(self)`
* **Công dụng:** Bật cờ `self._stop_event`, xả hàng đợi và đóng luồng nền an toàn khi kết thúc chương trình hoặc khi người dùng nhấn `'q'` dừng sớm.
