# Tài liệu Kỹ thuật: `src/utils/visualizer.py` (Bộ Hậu xử lý & Trực quan hoá Bất đồng bộ)

* **Đường dẫn file:** [`src/utils/visualizer.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/visualizer.py)
* **Vai trò:** Thực hiện toàn bộ khâu hậu xử lý (ghi kết quả tracking chuẩn MOTChallenge ra file `.txt`, vẽ Bounding Box, nhãn ID, các điểm đặc trưng Optical Flow, nén video `.mp4`) trên một **luồng nền (Async Worker Thread)**, đồng thời hiển thị cửa sổ trực tiếp `cv2.imshow` an toàn trên luồng chính.

---

## 1. Cấu trúc Class & Phương thức

### Class `Visual`

#### 1. `__init__(self, save_video=False, output_path=..., fps=25, frame_size=(1920, 1080), show_display=False, queue_size=16)`
* Khởi tạo `cv2.VideoWriter` với codec `mp4v` (`cv2.VideoWriter.fourcc(*"mp4v")`) nếu `save_video=True`.
* Khởi tạo hàng đợi `self._queue = queue.Queue(maxsize=16)` và luồng nền `self._worker` chạy `_worker_loop()`.

#### 2. `_get_color(self, track_id) -> tuple[int, int, int]`
* Sinh màu sắc BGR cố định cho từng `track_id` bằng bộ sinh số ngẫu nhiên cục bộ `np.random.default_rng(int(track_id) * 37)` (đảm bảo mỗi đối tượng giữ nguyên một màu xuyên suốt video mà không làm thay đổi global random seed của NumPy).

#### 3. `post_process_and_draw(self, frame, tracks, fps=None, show_points=True, frame_idx=None, pred_file=None)`
* **Trên luồng chính:**
  1. Tạo bản chụp nhanh (snapshot) nhẹ gồm `(id, bbox, score, points.copy())` của các track đang hiển thị (`lost == 0`) để tách biệt hoàn toàn dữ liệu khỏi `tracker.update()` ở frame kế tiếp.
  2. Đẩy `(frame, snap, fps, frame_idx, pred_file)` vào hàng đợi nền `self._queue`.
  3. Nếu `show_display=True` và đã có khung hình vẽ xong gần nhất (`self._latest_vis`), gọi `cv2.imshow("MOT Tracking", self._latest_vis)` và `cv2.waitKey(1)` ngay trên luồng chính (tránh lỗi xung đột luồng GUI của X11/Qt trên Linux). Nếu người dùng nhấn `'q'`, bật cờ `self.stopped = True`.

#### 4. `_worker_loop(self)` & `_render_and_write(self, ...)`
* **Trên luồng nền:**
  1. Định dạng và ghi hàng loạt các dòng chuẩn MOTChallenge (`<frame>,<id>,<x1>,<y1>,<w>,<h>,<score>,-1,-1,-1`) vào `pred_file`.
  2. Vẽ hộp bao (`cv2.rectangle`), nhãn ID và các điểm xanh lá Optical Flow (`cv2.circle`) lên ảnh.
  3. Mã hoá khung hình vào file video `.mp4` (`self.video_writer.write(vis_frame)`).

#### 5. `close(self)`
* Gửi tín hiệu kết thúc `None` vào hàng đợi, gọi `self._worker.join()` để đảm bảo **100% số frame còn trong hàng đợi được ghi hết xuống file `.txt` và `.mp4`**, sau đó giải phóng `video_writer` và đóng cửa sổ hiển thị.
