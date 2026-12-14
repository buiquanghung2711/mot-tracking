# Tài liệu Kỹ thuật: `src/utils/benchmark.py` (Bộ Đo kiểm Tốc độ & Tài nguyên Phần cứng)

* **Đường dẫn file:** [`src/utils/benchmark.py`](file:///home/bqhwng/Desktop/mot_tracking/src/utils/benchmark.py)
* **Vai trò:** Đo lường chính xác tốc độ khung hình (**End-to-End FPS**), phân rã độ trễ (**Mean / P50 / P90 ms**) của cả 4 giai đoạn (`Preprocess`, `Detection`, `Tracking`, `Postprocess`) và theo dõi mức tiêu thụ bộ nhớ GPU đỉnh (**Peak VRAM**).

---

## 1. Cấu trúc Class & Phương thức

### Class `Benchmark`

#### 1. `__init__(self, name=None)`
* Khởi tạo 4 danh sách lưu thời gian thực thi (tính bằng mili-giây) của từng frame: `preprocess_times`, `det_times`, `track_times`, `postprocess_times`.
* Bấm giờ bắt đầu toàn cục `self.start_total_time = time.perf_counter()`.
* Gọi `torch.cuda.reset_peak_memory_stats()` để đặt lại bộ đếm VRAM đỉnh của PyTorch trước khi chạy chuỗi mới.

#### 2. `record_preprocess(ms)`, `record_det(ms)`, `record_track(ms)`, `record_postprocess(ms)`
* Ghi nhận thời gian thực thi (ms) của từng pha tương ứng trên mỗi khung hình.

#### 3. `_sample_vram(self)` & `get_peak_vram_gb(self) -> float`
* Đo **Peak VRAM thực tế (trung thực 100% cho cả TensorRT `.engine` lẫn PyTorch `.pt`)** bằng cách lấy giá trị cực đại (`max`) của 3 nguồn tại mỗi Keyframe chạy Detection:
  1. **Truy vấn trực tiếp tiến trình qua NVML (`nvidia-ml-py` / `pynvml`):** Gọi `pynvml.nvmlDeviceGetComputeRunningProcesses(handle)` tìm đúng `proc.pid == os.getpid()` để lấy `proc.usedGpuMemory` (bao gồm cả TensorRT Execution Context, CUDA Context và PyTorch tensors).
  2. **Độ chênh lệch `torch.cuda.mem_get_info()`:** Lấy lượng VRAM trống trên GPU trước khi nạp model trừ đi lượng VRAM trống tại thời điểm suy luận đỉnh (`_init_free_bytes - free_now`).
  3. **PyTorch Allocator (`torch.cuda.max_memory_allocated()`):** Lượng bộ nhớ do riêng bộ cấp phát PyTorch quản lý.
* Hàm `reset_timer()` được gọi ngay trước vòng lặp chính trong [`src/main.py`](file:///home/bqhwng/Desktop/mot_tracking/src/main.py#L61) để việc khởi tạo `Benchmark` trước khi nạp model không làm tính thời gian nạp model vào `FPS`.

#### 4. `_calc_stats(times, warmup)` & `summary(self, num_frames, warmup_frames=5) -> dict`
* Tự động cắt bỏ `warmup_frames = 5` khung hình đầu tiên khi tính thống kê độ trễ để loại trừ chi phí khởi tạo bộ nhớ đệm ban đầu.
* Tính đồng thời giá trị trung bình (`Mean`), trung vị (`P50` — phản ánh tốc độ điển hình) và phân vị thứ 90 (`P90` — phản ánh mức độ ổn định khi cảnh đông người nhất) cho cả 4 pha bằng `np.percentile(arr, [50, 90])`.
* Tính `fps = num_frames / total_time` dựa trên số khung hình thực sự đã xử lý.

#### 5. `print_and_save_report(self, summary, output_folder, dataset_name)`
* In báo cáo tổng kết ra màn hình console và ghi nối tiếp (append) vào file [`outputs/reports/benchmark_report.txt`](file:///home/bqhwng/Desktop/mot_tracking/outputs/reports/benchmark_report.txt).
