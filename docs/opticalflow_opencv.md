# Tài liệu Kỹ thuật: `src/trackers/opticalflow_opencv.py` (Bộ Theo dõi Luồng thị giác & ByteTrack)

* **Đường dẫn file:** [`src/trackers/opticalflow_opencv.py`](file:///home/bqhwng/Desktop/mot_tracking/src/trackers/opticalflow_opencv.py)
* **Vai trò:** Trái tim thuật toán theo dõi đa đối tượng của dự án, kết hợp **Shi-Tomasi Corner Detection**, **Batched Pyramidal Lucas-Kanade Optical Flow (KLT)**, **Median Shift**, **Vectorized IoU + Hungarian Assignment**, và **Ghép cặp 2 tầng kiểu ByteTrack**.

---

## 1. Các Siêu tham số Khởi tạo (`__init__`)

| Tham số | Mặc định | Ý nghĩa kỹ thuật |
| :--- | :---: | :--- |
| `max_lost` | `30` | Số khung hình tối đa giữ một track bị mất dấu trong bộ nhớ ngầm trước khi xoá hẳn (30 frames = 1.2s ở 25 FPS). |
| `min_points` | `4` | Số điểm đặc trưng KLT tối thiểu còn sống sót để ước lượng dịch chuyển hộp bao và quyết định thời điểm cần gieo lại điểm (`Lazy Re-seeding`). |
| `max_points` | `15` | Số điểm góc Shi-Tomasi tối đa trích xuất trên mỗi hộp bao người đi bộ. |
| `iou_threshold` | `0.3` | Ngưỡng IoU tối thiểu để chấp nhận một cặp ghép giữa Track và Detection từ thuật toán Hungarian. |
| `high_conf` | `0.3` | Ngưỡng chia nhóm phát hiện tin cậy cao ($\ge 0.3$) cho Vòng 1 của ByteTrack. |
| `low_conf` | `0.1` | Ngưỡng dưới cho nhóm phát hiện tin cậy thấp ($0.1 \le \text{score} < 0.3$) dùng ở Vòng 2 của ByteTrack. |

---

## 2. Chi tiết Chức năng Từng Phương thức

### 1. `_extract_features(self, gray, bbox) -> np.ndarray`
* Cắt vùng ảnh xám ROI `gray[y1:y2, x1:x2]` của đối tượng và gọi `cv2.goodFeaturesToTrack` (`maxCorners=15, qualityLevel=0.01, minDistance=5`) để tìm các điểm góc Shi-Tomasi.
* Cộng độ lệch `(x1, y1)` để trả về mảng tọa độ điểm `(M, 2)` trên hệ tọa độ toàn khung hình.

### 2. `_init_tracker(self, gray, det)`
* Cấp phát `self.next_id` mới cho đối tượng chưa từng xuất hiện, trích xuất tập keypoints ban đầu bằng `_extract_features` và thêm dictionary track (`id`, `bbox`, `score`, `points`, `lost=0`) vào `self.track`.

### 3. `_predict_flow(self, prev_gray, curr_gray, is_keyframe=True)`
* **Batch hoá KLT 1 lần/frame:** Gom toàn bộ điểm đặc trưng của tất cả các track đang có vào một mảng `all_pts` (`np.vstack`) và gọi `cv2.calcOpticalFlowPyrLK` (`winSize=(15, 15), maxLevel=2`) **đúng 1 lần duy nhất cho cả khung hình** để tránh dựng lại kim tự tháp ảnh $T$ lần.
* **Median Shift:** Cắt lát kết quả trả về cho từng track; nếu số điểm hội tụ thành công (`status == 1`) $\ge \text{min\_points}$ (`4`), tính trung vị độ dịch chuyển $(\Delta x, \Delta y) = \text{median}(\mathbf{p}_{\text{new}} - \mathbf{p}_{\text{old}})$ và tịnh tiến `bbox`.
* **Xử lý theo loại frame:**
  * Nếu là Keyframe (`is_keyframe=True`) hoặc KLT thất bại (`not flow_ok`): tăng `t["lost"] += 1` (các track khớp với YOLO ở bước sau sẽ được reset `lost = 0`).
  * Nếu là Intermediate Frame (`is_keyframe=False`) và `flow_ok=True`: giữ nguyên `t["lost"]` (để các track đang hiển thị `lost == 0` tiếp tục được xuất kết quả) và tự động bổ sung điểm nếu số điểm rơi xuống `< min_points`.

### 4. `_associate(self, tracks, detections, iou_thresh=None)`
* Tính toàn bộ ma trận IoU kích thước $(T \times D)$ bằng phép **NumPy 3D Broadcasting** (`(T, 1, 4)` với `(1, D, 4)`), không dùng vòng lặp Python.
* Giải bài toán phân công tối ưu toàn cục bằng **Thuật toán Hungarian** (`scipy.optimize.linear_sum_assignment(1.0 - iou_matrix)`) và lọc các cặp có $\text{IoU} \ge \text{iou\_thresh}$.

### 5. `_update_matched_track(self, track, det, curr_gray)`
* Cập nhật tọa độ `bbox` và `score` theo YOLO (hiệu chỉnh trôi dạt — **Drift Correction**) và đặt `track["lost"] = 0`.
* **Lazy Re-seeding:** Lọc giữ lại các điểm KLT cũ còn nằm bên trong `bbox` mới; chỉ gọi lại `_extract_features` khi số điểm còn lại `< self.min_points`.

### 6. `update(self, frame, dets=None) -> list[dict]` *(Public API)*
* Chuyển `frame` sang ảnh xám `curr_gray`.
* **Trường hợp `dets is None` (Intermediate Frame của Keyframe Scheduling):** Chỉ gọi `_predict_flow(..., is_keyframe=False)` để trượt hộp bao bằng KLT rồi trả về `self.track`.
* **Trường hợp có `dets` (Keyframe):**
  1. Tách `dets` thành `high_dets` ($\text{score} \ge 0.3$) và `low_dets` ($0.1 \le \text{score} < 0.3$).
  2. Chạy `_predict_flow(..., is_keyframe=True)`.
  3. **Vòng 1 (ByteTrack):** Ghép toàn bộ `self.track` với `high_dets`.
  4. **Vòng 2 (ByteTrack):** Ghép các track còn sót lại sau Vòng 1 với `low_dets` để cứu các đối tượng bị che khuất một phần.
  5. Chỉ khởi tạo track mới từ các `unmatched_high_dets` (không tạo track mới từ `low_dets` để ngăn tăng False Positives).

### 7. `reset(self)`
* Xoá sạch trạng thái (`self.track = []`, `self.next_id = 1`, `self.prev_gray = None`) khi chuyển sang chuỗi video mới.
