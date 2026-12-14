# Tài liệu Kỹ thuật: Hệ sinh thái OpenCV CUDA 4.14.0, NVDEC/NVENC, Optical Flow, OpenGL, GStreamer & VPI

Tài liệu này tổng hợp chi tiết cách hoạt động, ranh giới bộ nhớ GPU ↔ CPU, chữ ký API Python đã kiểm chứng thực tế trên máy và các lỗi cần tránh cho bản **OpenCV 4.14.0 CUDA** vừa biên dịch.

---

## 1. Tổng quan Môi trường & Nguyên lý Bộ nhớ GPU (RAM ↔ VRAM & Zero-Copy)

### 1.1. Thông số môi trường đã kiểm chứng trên máy
* **OpenCV cài đặt:** `4.14.0` tại [`/usr/local/lib/python3.12/dist-packages/cv2`](file:///usr/local/lib/python3.12/dist-packages/cv2/__init__.py) (build từ nguồn [`/home/bqhwng/GitHub/opencv-cuda-4.14.0`](file:///home/bqhwng/GitHub/opencv-cuda-4.14.0)).
* **Cấu hình đã kích hoạt:**
  * `NVIDIA CUDA: YES` (`ver 13.2`, `NVIDIA GPU arch: 86` — khớp GPU **NVIDIA RTX A1000 Laptop GPU**, `CUFFT`, `CUBLAS`, `NVCUVID`, `NVCUVENC`).
  * `GUI: QT5` (`5.15.13`), `QT OpenGL support: YES`, `OpenGL support: YES`, `WITH_GTK: OFF`.
  * `Video I/O`: `FFMPEG: YES`, `GStreamer: YES (1.24.2)` (đủ plugin `nvh264dec`, `nvh265dec`, `nvvp9dec`, `cudadownload`, `glimagesink`).
  * `Parallel framework: TBB (2021.11)`.
* **Môi trường Python sử dụng:**
  * System Python `/usr/bin/python3` (`3.12.3`) + NumPy APT `1.26.4` + NVIDIA VPI `4.1.4`.
  * Virtual environment [`/home/bqhwng/Desktop/mot_tracking/.venv`](file:///home/bqhwng/Desktop/mot_tracking/.venv/pyvenv.cfg) được tạo với cờ `--system-site-packages`, do đó **tự động kế thừa** OpenCV `4.14.0` từ `/usr/local` và `vpi 4.1.4` từ `/usr/lib/python3/dist-packages`, dùng chung cùng lúc với `torch`, `ultralytics`, `sahi`, `tensorrt_cu12`.

> [!IMPORTANT]
> **Quy tắc giữ sạch `.venv`:**
> 1. Không cài `opencv-python` hoặc `opencv-python-headless` bằng `pip` vào `.venv`, nếu không wheel CPU sẽ che khuất (`shadow`) bản CUDA ở `/usr/local`. Luôn kiểm tra: `.venv/bin/python -c "import cv2; print(cv2.__file__)"` phải trỏ về `/usr/local/...`.
> 2. Giữ NumPy ở nhánh `1.26.x` (trùng với bản dùng lúc biên dịch OpenCV & VPI) để tránh lỗi ABI.
> 3. Trên laptop Hybrid Graphics (RTX A1000), khi dùng cửa sổ `cv2.WINDOW_OPENGL` hiển thị trực tiếp `GpuMat`, cần chạy kèm:
>    ```bash
>    __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia .venv/bin/python <script.py>
>    ```

### 1.2. Nguyên lý bộ nhớ RAM ↔ VRAM & Zero-Copy
* **PCIe là nút cổ chai:** Một khung hình `1920×1080` chiếm khoảng **6 MiB** (`BGR`) hoặc **8 MiB** (`BGRA`); khung hình `3840×2160` chiếm khoảng **23.7 MiB** (`BGR`) hoặc **31.6 MiB** (`BGRA`). Nếu mỗi khung hình bị copy qua lại RAM ↔ VRAM nhiều lần sẽ tốn hàng trăm MiB/s đến vài GiB/s băng thông PCIe và ép CPU/GPU phải dừng chờ nhau.
* **Zero-copy là gì:** Là việc truyền ảnh giữa hai bước (ví dụ OpenCV `GpuMat` → PyTorch `Tensor`, hoặc `NVDEC` → `OpenGL`) bằng cách **chỉ trao đổi con trỏ và metadata** (địa chỉ VRAM, shape, `step`/stride, dtype) mà **không sao chép pixel**.
* **Nguyên tắc thực hành:** Giữ dữ liệu ảnh lớn (MB) trên VRAM xuyên suốt `NVDEC → Tiền xử lý GPU / Optical Flow / TensorRT → OpenGL / NVENC`; chỉ đưa các dữ liệu nhỏ (KB) như tọa độ bounding box `(M, 5)` hay lưới vector thô về CPU để chạy Hungarian/ByteTrack.

---

## 2. OpenCV CUDA Lõi (`cv2.cuda`): `GpuMat`, `HostMem`, `Stream`, `Event`

### 2.1. `cv2.cuda_GpuMat` (Mảng pixel trên VRAM)
`GpuMat` lưu dữ liệu ảnh trên GPU VRAM. Trên CPU chỉ chứa header nhỏ gồm kích thước, kiểu phần tử, con trỏ VRAM `cudaPtr()` và khoảng cách byte giữa hai hàng `step`.

* **Bộ nhớ có đệm (`step` / Pitched Memory):**
  OpenCV cấp phát `GpuMat` bằng `cudaMallocPitch` để căn chỉnh truy cập bộ nhớ GPU. Mỗi hàng thường có byte đệm thừa ở cuối (`step >= width * channels * elemSize1`), ví dụ một `GpuMat` `4×4` có thể có `step = 512`. Vì vậy `g.isContinuous()` thường trả về `False`.
* **Phương thức & thuộc tính cốt lõi:**
  * `g.upload(np_img[, stream])` — Copy **CPU RAM → VRAM (H2D)**.
  * `np_img = g.download([dst, stream])` — Copy **VRAM → CPU RAM (D2H)**.
  * `g2 = g.clone()` — Cấp phát vùng VRAM mới và sao chép sâu trên GPU; khác với phép gán `g2 = g` (chỉ trỏ chung 1 vùng VRAM).
  * `g.copyTo(dst[, mask, stream])` — Sao chép vào `dst` đã cấp phát sẵn trên GPU.
  * `g.create(rows, cols, type)` / `g.release()` — Cấp phát lại hoặc giải phóng VRAM.
  * `g.size()` *(trả về `(width, height)`)*, `g.channels()`, `g.type()`, `g.depth()`, `g.cudaPtr()`, `g.step`, `g.isContinuous()`, `g.empty()`.
* **Mẫu Double-Buffering & tái sử dụng buffer:**
  Cấp phát VRAM lặp lại trong vòng lặp gây chậm và đồng bộ ngầm. Luôn tạo buffer cố định bên ngoài vòng lặp, truyền `dst=...`, và hoán đổi 2 buffer khi cần giữ frame trước:

```python
import cv2

gray_prev = cv2.cuda_GpuMat()
gray_curr = cv2.cuda_GpuMat()
first = True

for gpu_bgr in gpu_frames:
    cv2.cuda.cvtColor(gpu_bgr, cv2.COLOR_BGR2GRAY, dst=gray_curr)
    if not first:
        # Dùng gray_prev và gray_curr ở đây (tuyệt đối không dùng phép gán gray_prev = gray_curr)
        pass
    gray_prev, gray_curr = gray_curr, gray_prev
    first = False
```

### 2.2. `cv2.cuda_HostMem` (Pinned / Page-locked Host RAM)
* Mảng `np.ndarray` thông thường nằm trên *pageable RAM*, khiến driver CUDA phải copy qua bộ đệm trung gian khi `upload`/`download` và thường chặn CPU.
* `cv2.cuda_HostMem` cấp phát vùng RAM khóa trang (*page-locked / pinned*) để GPU truy cập DMA trực tiếp, hỗ trợ truyền bất đồng bộ thực sự qua `Stream`.

```python
import cv2

# Khóa 1 vùng HostMem tái sử dụng để download/upload nhanh hơn với Stream
pinned = cv2.cuda_HostMem(1080, 1920, cv2.CV_8UC3)
cpu_view = pinned.createMatHeader()  # NumPy view dùng chung vùng RAM của pinned

stream = cv2.cuda_Stream()
gpu_frame.download(pinned, stream)
stream.waitForCompletion()
# Sau waitForCompletion(), cpu_view đã có dữ liệu mới
```

### 2.3. `cv2.cuda_Stream` (Thực thi bất đồng bộ trên GPU)
* Mặc định (không truyền `stream`), các lệnh chạy trên **default stream (`cv2.cuda_Stream.Null()`)** với tính tuần tự cao.
* Tạo stream riêng bằng `stream = cv2.cuda_Stream()` cho phép xếp hàng các kernel GPU và trả quyền ngay cho CPU:
  * `stream.queryIfComplete()` — Kiểm tra không chặn xem stream đã chạy xong chưa.
  * `stream.waitForCompletion()` — Chặn CPU cho đến khi mọi lệnh trên `stream` hoàn tất.
  * `stream.waitEvent(event)` — Cho `stream` đợi một `cv2.cuda_Event` từ stream khác.
* **Lưu ý khi nối với PyTorch:** Nếu OpenCV chạy trên custom stream, **phải gọi `stream.waitForCompletion()`** (hoặc đồng bộ event) trước khi đưa `GpuMat` vào `torch.from_dlpack()`.

### 2.4. `cv2.cuda_Event` (Đo thời gian GPU chính xác)
Không đo tốc độ kernel GPU bằng `time.perf_counter()` thuần túy nếu chưa đồng bộ GPU. Cách chuẩn là dùng `cv2.cuda_Event` (hoặc bọc `waitForCompletion()` / `torch.cuda.synchronize()`):

```python
import cv2

stream = cv2.cuda_Stream()
start = cv2.cuda_Event()
end = cv2.cuda_Event()

start.record(stream)
cv2.cuda.cvtColor(gpu_bgr, cv2.COLOR_BGR2GRAY, dst=gpu_gray, stream=stream)
end.record(stream)
end.waitForCompletion()

gpu_ms = cv2.cuda.Event.elapsedTime(start, end)
```

---

## 3. Xử lý Ảnh trực tiếp trên GPU (`cudaimgproc`, `cudawarping`, `cudaarithm`)

Các phép tiền xử lý ảnh nên xâu chuỗi trên VRAM cùng một `GpuMat` trước khi sang bước khác:

| Module | Các hàm thường dùng | Mục đích |
| :--- | :--- | :--- |
| **`cudaimgproc`** | `cv2.cuda.cvtColor`, `cv2.cuda.createCLAHE`, `cv2.cuda.createCannyEdgeDetector`, `cv2.cuda.bilateralFilter` | Đổi hệ màu (`BGR→GRAY`, `BGRA→BGR`, `BGR→RGB`), tăng tương phản, lọc ảnh trên GPU. |
| **`cudawarping`** | `cv2.cuda.resize`, `cv2.cuda.warpAffine`, `cv2.cuda.warpPerspective`, `cv2.cuda.remap` | Thay đổi kích thước, biến đổi hình học trên GPU. |
| **`cudaarithm`** | `cv2.cuda.split`, `cv2.cuda.merge`, `cv2.cuda.flip`, `cv2.cuda.transpose`, `cv2.cuda.add`, `cv2.cuda.multiply` | Tách/ghép kênh, lật ảnh, tính toán pixel. |

```python
import cv2

gpu_bgr = cv2.cuda_GpuMat()
gpu_gray = cv2.cuda_GpuMat()
gpu_resized = cv2.cuda_GpuMat()

# Nếu frame đến từ cudacodec ở dạng BGRA 4 kênh:
if gpu_frame.channels() == 4:
    cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGRA2BGR, dst=gpu_bgr)
    cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGRA2GRAY, dst=gpu_gray)
else:
    cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2GRAY, dst=gpu_gray)

cv2.cuda.resize(gpu_bgr, (640, 360), dst=gpu_resized, interpolation=cv2.INTER_LINEAR)
```

> [!WARNING]
> **3 giới hạn quan trọng của `cv2.cuda`:**
> 1. **Không có API vẽ đồ họa trên GPU:** `cv2.rectangle`, `cv2.putText`, `cv2.circle` chỉ có trên CPU.
> 2. **Ưu tiên 1 kênh (`GRAY`) hoặc 4 kênh (`BGRA`):** Nhiều kernel CUDA tối ưu hoặc yêu cầu căn chỉnh 32-bit nên hoạt động tốt nhất trên 1 hoặc 4 kênh.
> 3. **Không `upload → 1 phép toán đơn giản → download`:** Nếu chỉ làm 1 phép nhỏ trên ảnh đang nằm ở CPU rồi kéo về ngay, thời gian truyền qua PCIe có thể chậm hơn chạy trực tiếp trên CPU.

---

## 4. Zero-Copy từ `GpuMat` sang PyTorch / TensorRT (`__dlpack__`)

Trên bản OpenCV `4.14.0` này, `cv2.cuda_GpuMat` hỗ trợ sẵn giao thức `__dlpack__`. PyTorch có thể đọc thẳng dữ liệu trong VRAM của `GpuMat` mà **không sao chép qua RAM**:

```python
import cv2
import torch

# gpu_frame là cv2.cuda_GpuMat (shape HxWx3 hoặc HxWx4, uint8)
t = torch.from_dlpack(gpu_frame)  # Zero-copy trên cuda:0
assert t.data_ptr() == gpu_frame.cudaPtr()

# Tiền xử lý cho YOLO/TensorRT hoàn toàn trên GPU:
# 1) Lấy 3 kênh đầu (nếu BGRA -> BGR), đảo sang RGB: [H, W, 3]
# 2) Đưa kênh lên trước: [3, H, W] -> thêm batch: [1, 3, H, W]
# 3) Đưa về float16 trong [0, 1]
img_gpu = t[..., :3].flip(-1).permute(2, 0, 1).contiguous().unsqueeze(0).to(torch.float16) / 255.0
```

> [!CAUTION]
> **An toàn vòng đời bộ nhớ với DLPack:**
> * `t` trỏ trực tiếp vào vùng nhớ của `gpu_frame`. Phải đảm bảo `gpu_frame` không bị ghi đè (ví dụ bởi vòng `nextFrame()` tiếp theo) trong khi `t` đang được đọc.
> * Các phép như `.flip(-1).permute(...)` tạo view hoặc tensor mới; khi gọi `.to(torch.float16)` hoặc cắt lát và `torch.stack(...)` thành batch `[N, 3, 640, 640]`, PyTorch tạo bản tensor độc lập sẵn sàng cho TensorRT `batch=N`.

---

## 5. Giải mã & Mã hóa Video Phần cứng (`cv2.cudacodec` — NVDEC & NVENC)

### 5.1. Giải mã NVDEC (`cv2.cudacodec.createVideoReader`)
`cudacodec` dùng FFmpeg để đọc/tách gói nén trên CPU, sau đó đưa gói nén xuống phần cứng **NVDEC** để giải mã và trả pixel thẳng ra `cv2.cuda_GpuMat`.

* **Chữ ký Python:** `createVideoReader(filename[, sourceParams[, params]]) -> VideoReader`
* **Định dạng màu hỗ trợ (`ColorFormat`):** `BGRA` *(mặc định của nhiều bản OpenCV)*, `BGR`, `RGB`, `RGBA`, `GRAY`, `NV_NV12`, `YUV420`, `YUV444`, `UNCHANGED`.
* **Phương thức quan trọng của `VideoReader`:**
  * `reader.set(colorFormat[, bitDepth[, planar]]) -> bool`: trả `True` nếu hợp lệ (nên luôn kiểm tra giá trị trả về thay vì mặc định tin đã đổi sang `BGR`).
  * `reader.nextFrame([frame[, stream]]) -> (ok, gpu_frame)`: giải mã và lấy frame tiếp theo dạng `GpuMat`.
  * `reader.grab([stream])` + `reader.retrieve([frame])`: tách bước giải mã và lấy ảnh (tiện khi muốn bỏ frame mà không chuyển màu).
  * `reader.format() -> FormatInfo`: đọc thông số stream (`width`, `height`, `fps`, `codec`, ...).

```python
import cv2

reader = cv2.cudacodec.createVideoReader(
    "data/MOT20/videos/MOT20-03.mp4",
    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000],
)
has_bgr = reader.set(cv2.cudacodec.BGR)

try:
    info = reader.format()
    print(f"Stream: {info.width}x{info.height} @ {info.fps:.2f} FPS | BGR={has_bgr}")
    while True:
        ok, gpu_frame = reader.nextFrame()
        if not ok:
            break
        # gpu_frame là cv2.cuda_GpuMat (3 kênh BGR nếu has_bgr=True, ngược lại 4 kênh BGRA)
finally:
    del reader  # Bắt buộc để giải phóng phiên phần cứng NVDEC ngay lập tức
```

### 5.2. Mã hóa NVENC (`cv2.cudacodec.createVideoWriter`)
Ghi trực tiếp `cv2.cuda_GpuMat` sang file video H.264/HEVC bằng chip **NVENC**:

* **Chữ ký Python:** `createVideoWriter(fileName, frameSize[, codec[, fps[, colorFormat[, params[, encoderCallback[, stream]]]]]]) -> VideoWriter`
* **Codec hỗ trợ:** `cv2.cudacodec.H264`, `cv2.cudacodec.HEVC`.
* **Tham số nâng cao (`cv2.cudacodec.EncoderParams`):**
  * `nvPreset`: `ENC_PRESET_P1` (nhanh nhất) đến `ENC_PRESET_P7` (chất lượng cao nhất).
  * `rateControlMode`: `ENC_PARAMS_RC_CONSTQP`, `ENC_PARAMS_RC_VBR`, `ENC_PARAMS_RC_CBR`.
  * `tuningInfo`: `ENC_TUNING_INFO_HIGH_QUALITY`, `ENC_TUNING_INFO_LOW_LATENCY`, `ENC_TUNING_INFO_ULTRA_LOW_LATENCY`.
  * Các trường khác: `averageBitRate`, `maxBitRate`, `gopLength`, `idrPeriod`, `encodingProfile`, `targetQuality`, `constQp`.

```python
import cv2

params = cv2.cudacodec.EncoderParams()
params.nvPreset = cv2.cudacodec.ENC_PRESET_P4
params.tuningInfo = cv2.cudacodec.ENC_TUNING_INFO_HIGH_QUALITY

writer = cv2.cudacodec.createVideoWriter(
    "outputs/visualizations/out_nvenc.mp4",
    (1174, 880),
    cv2.cudacodec.H264,
    25.0,
    cv2.cudacodec.BGR,
    params,
)
try:
    for gpu_frame in gpu_frames:
        writer.write(gpu_frame)
finally:
    writer.release()
```

---

## 6. Luồng thị giác Phần cứng (`cv2.cuda` Optical Flow)

### 6.1. NVIDIA Optical Flow 2.0 (`NvidiaOpticalFlow_2_0` — Nhân OFA chuyên dụng)
Chạy trên khối phần cứng **OFA (Optical Flow Accelerator)** độc lập với nhân CUDA SM.

* **Tên API:** `cv2.cuda.NvidiaOpticalFlow_2_0` (cũng có alias `cv2.cuda_NvidiaOpticalFlow_2_0`).
* **Khởi tạo 1 lần trước vòng lặp:**
  `create(imageSize, perfPreset=..., outputGridSize=..., enableTemporalHints=..., inputStream=..., outputStream=...)`
  * `perfPreset`: mức tốc độ/chất lượng (`5` = SLOW, `10` = MEDIUM, `20` = FAST).
  * `outputGridSize`: kích thước ô lưới trả về vector flow (ví dụ `4` → mỗi ô `4×4` pixel có 1 vector flow, giảm 16× kích thước dữ liệu).
* **Hành vi đã kiểm chứng trên bản OpenCV `4.14.0` của máy bạn:**
  * `vectors, cost = nvof.calc(prev_gray_gpu, curr_gray_gpu, None)` trả về `vectors` là **`cv2.cuda.GpuMat` kiểu `int16` 2 kênh** định dạng fixed-point **S10.5** (tức giá trị pixel thật = `raw / 32.0`).
  * `flow_float_gpu = nvof.convertToFloat(vectors, float_buf_gpu)` đổi sang `float32` đơn vị pixel ngay trên GPU.
  * **Mẹo tối ưu băng thông:** Nếu chỉ cần download về CPU để tính trung vị theo từng bbox, bạn có thể **bỏ qua `convertToFloat`**, chỉ gọi `raw = vectors.download()` (`int16` nhẹ hơn **2×** so với `float32`) rồi chia `32.0` ngay sau bước `np.median`.
* **Quy tắc an toàn:**
  * Luôn gọi `nvof.collectGarbage()` trong `finally`.
  * Nếu độ phân giải video thay đổi giữa chừng, phải giải phóng instance cũ, tạo lại instance mới theo `(w, h)` mới và **reset `prev_gray_gpu = None`** (tránh gọi `calc()` giữa 2 ảnh khác kích thước).

```python
import cv2
import numpy as np

nvof = cv2.cuda.NvidiaOpticalFlow_2_0.create((w, h), perfPreset=20, outputGridSize=4)
grid = nvof.getGridSize()
try:
    vec_gpu, _ = nvof.calc(prev_gray_gpu, curr_gray_gpu, None)
    # Cách nhẹ băng thông: tải int16 S10.5 (~w/4 x h/4 x 2) rồi chia 32.0 sau khi lấy median
    flow_s10_5 = vec_gpu.download()
    dx_dy_px = np.median(flow_s10_5.reshape(-1, 2), axis=0) / 32.0
finally:
    nvof.collectGarbage()
```

### 6.2. CUDA Sparse Pyramidal Lucas-Kanade (`SparsePyrLKOpticalFlow`)
Dùng để bám các điểm góc thưa trên nhân CUDA SM:
* `lk = cv2.cuda.SparsePyrLKOpticalFlow.create(winSize=(15, 15), maxLevel=2, iters=10)`
* Đầu vào điểm phải ở dạng `GpuMat` shape `(1, N, 2)`, kiểu `float32` (ví dụ upload `pts.reshape(1, -1, 2)`).
* `g_next, g_status, _ = lk.calc(prev_gray_gpu, curr_gray_gpu, g_pts, g_next_pts)`: điểm theo dõi thành công khi `status == 1`.

---

## 7. Hiển thị Trực tiếp trên GPU (`HighGUI Qt5 + OpenGL`)

Nhờ biên dịch với `WITH_QT=5`, `WITH_OPENGL=ON` và `WITH_GTK=OFF`, OpenCV có thể nhận thẳng `cv2.cuda_GpuMat` vào `cv2.imshow()` mà **không cần `.download()` về CPU RAM**:

```python
import cv2

win = "GPU OpenGL Preview"
cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_OPENGL)
try:
    if cv2.getWindowProperty(win, cv2.WND_PROP_OPENGL) != 1:
        raise RuntimeError("Cửa sổ OpenGL không khả dụng")

    cv2.imshow(win, gpu_frame)  # Truyền thẳng GpuMat (thường BGRA 4 kênh hoặc BGR)
    cv2.waitKey(1)
finally:
    cv2.destroyWindow(win)
```

> [!WARNING]
> **Xử lý lỗi `registerBuffer` trên Laptop GPU:**
> Nếu chạy lệnh Python bình thường trên máy Hybrid Graphics (iGPU + RTX A1000), `cv2.imshow(win, gpu_frame)` có thể báo lỗi `opengl.cpp:182: unknown error in function 'registerBuffer'` do OpenGL context mặc định mở trên iGPU. Khắc phục bằng cách chạy kèm:
> ```bash
> __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia .venv/bin/python <script.py>
> ```

---

## 8. GStreamer (`cv2.CAP_GSTREAMER` vs `PyGObject`) & NVIDIA VPI

### 8.1. Phân biệt hai cách dùng GStreamer (rất dễ nhầm)
1. **Qua `cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)`:**
   * Hữu ích cho RTSP, HLS, WebM VP9 khi muốn dùng `nvh264dec` / `nvvp9dec` trên GPU.
   * **Nhưng `cap.read()` luôn trả về `np.ndarray` trên CPU RAM**, nên pipeline bắt buộc phải có `cudadownload ! videoconvert ! video/x-raw,format=BGR ! appsink`.

```python
import cv2

pipeline = (
    'filesrc location="data/MOT20/videos/MOT20-03.mp4" ! '
    'qtdemux ! h264parse ! nvh264dec ! video/x-raw(memory:CUDAMemory) ! '
    'cudadownload ! videoconvert ! video/x-raw,format=BGR ! '
    'appsink max-buffers=1 drop=true sync=false'
)
cap = cv2.VideoCapture(
    pipeline,
    cv2.CAP_GSTREAMER,
    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 20000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000],
)
```

2. **Giữ frame hoàn toàn trên GPU (`memory:CUDAMemory` / `memory:GLMemory`):**
   * Dùng `gst-launch-1.0` hoặc PyGObject (`gi.repository.Gst`, có sẵn ở `/usr/bin/python3`) kết hợp `glimagesink` để hiển thị trực tiếp bằng OpenGL GPU mà không gọi `cudadownload`.

### 8.2. NVIDIA VPI `4.1.4` (Sẵn sàng cho CPU / CUDA / Nhúng Jetson)
Hệ thống đã cài sẵn `vpi 4.1.4` (được `.venv` kế thừa tự động). Lưu ý khác biệt với OpenCV: trong `vpi.OpticalFlowPyrLK`, điểm bám **thành công khi `flag == 0`** (OpenCV là `status == 1`).

```python
import numpy as np
import vpi

img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
with vpi.Backend.CUDA:
    v_gray = vpi.asimage(img_bgr, vpi.Format.BGR8).convert(vpi.Format.U8)
    # Có thể gọi vpi.OpticalFlowPyrLK(...) ngay trong block Backend.CUDA
cpu_gray = v_gray.cpu()  # Chỉ kéo về RAM khi thực sự cần
```

---

## 9. Kiểm tra Vị trí Dữ liệu, Profiling & Các Lỗi Kinh Điển

### 9.1. Cách biết dữ liệu đang ở đâu & kiểm tra phần cứng đang chạy
| Công cụ / Cách kiểm tra | Mục đích |
| :--- | :--- |
| **`gpu.cudaPtr()` vs `tensor.data_ptr()`** | Bằng nhau → **Zero-copy 100%** trên VRAM. |
| **`nvidia-smi dmon -s ucm -d 1`** | Xem theo thời gian thực tải của nhân `sm` (CUDA/TensorRT), `dec` (NVDEC), `enc` (NVENC), `fb` (VRAM). Nếu `dec=0` lúc đọc video tức là đang decode bằng CPU. |
| **`nsys profile --trace=cuda,nvtx,osrt --stats=true`** | Đã cài sẵn tại `/usr/local/bin/nsys`. Liệt kê chính xác số lần & dung lượng `[CUDA memcpy HtoD]` / `[CUDA memcpy DtoH]` và khoảng trống GPU chờ CPU. |
| **`gst-launch-1.0 -v ...`** / `gst-inspect-1.0` | Xem `caps` từng khâu (`memory:CUDAMemory`, `memory:GLMemory` hay `video/x-raw` trên CPU). |
| **Tra cứu API offline chính xác bản `4.14.0`** | Chạy `.venv/bin/python -c "import cv2; help(cv2.cudacodec)"` hoặc `help(cv2.cuda.NvidiaOpticalFlow_2_0)`. |

### 9.2. 5 lỗi phổ biến nhất khi dùng OpenCV CUDA
1. **Ghi đè frame trước do dùng phép gán nông (`prev = curr`):** `GpuMat` dùng phép gán tham chiếu; phải dùng 2 buffer hoán đổi hoặc `.clone()`.
2. **Đo thời gian GPU không đồng bộ:** `time.perf_counter()` không có `stream.waitForCompletion()` / `torch.cuda.synchronize()` chỉ đo thời gian xếp hàng lệnh vào GPU.
3. **Vô tình gọi `.download()` / `cv2.imshow` thường trong vòng lặp:** Kéo toàn bộ frame về RAM CPU, phá vỡ zero-copy.
4. **Khởi tạo `NvidiaOpticalFlow_2_0` / `SparsePyrLKOpticalFlow` / `createVideoReader` bên trong vòng lặp frame:** Phải tạo **1 lần duy nhất** trước vòng lặp và giải phóng bằng `collectGarbage()` / `del reader` trong `finally`.
5. **Chạy NVOF với ảnh đổi kích thước hoặc chưa reset `prev_gray_gpu`:** Khi đổi `(width, height)`, bắt buộc tạo lại engine NVOF và reset `prev_gray_gpu = None`.

---

## 10. Tài liệu Tham khảo (Web chính thức & Header gốc trên máy)

* **Tài liệu web OpenCV:**
  * [`cv::cuda` & `GpuMat`](https://docs.opencv.org/4.x/d0/d60/classcv_1_1cuda_1_1GpuMat.html)
  * [`cv::cudacodec` (NVDEC / NVENC)](https://docs.opencv.org/4.x/d0/d61/group__cudacodec.html)
  * [`cv::cudaoptflow` & `NvidiaOpticalFlow_2_0`](https://docs.opencv.org/4.x/dc/d9d/classcv_1_1cuda_1_1NvidiaOpticalFlow__2__0.html)
  * [`cudaimgproc`](https://docs.opencv.org/4.x/d0/d05/group__cudaimgproc.html) | [`cudawarping`](https://docs.opencv.org/4.x/db/d29/group__cudawarping.html) | [HighGUI OpenGL](https://docs.opencv.org/4.x/d2/d3c/group__core__opengl.html)
* **Tài liệu NVIDIA & GStreamer:**
  * [NVIDIA Optical Flow SDK Application Note](https://docs.nvidia.com/video-technologies/optical-flow-sdk/nvofa-application-note/index.html)
  * [NVIDIA VPI Documentation](https://docs.nvidia.com/vpi/index.html) | [GStreamer `nvcodec`](https://gstreamer.freedesktop.org/documentation/nvcodec/) | [PyTorch DLPack](https://pytorch.org/docs/stable/dlpack.html)
* **Header C++ gốc OpenCV `4.14.0` nằm trực tiếp trên máy bạn (có chú thích chi tiết từng tham số):**
  * [`cuda.hpp`](file:///home/bqhwng/GitHub/opencv-cuda-4.14.0/opencv/modules/core/include/opencv2/core/cuda.hpp) (`GpuMat`, `HostMem`, `Stream`, `Event`)
  * [`cudacodec.hpp`](file:///home/bqhwng/GitHub/opencv-cuda-4.14.0/opencv_contrib/modules/cudacodec/include/opencv2/cudacodec.hpp) (`VideoReader`, `VideoWriter`, `EncoderParams`)
  * [`cudaoptflow.hpp`](file:///home/bqhwng/GitHub/opencv-cuda-4.14.0/opencv_contrib/modules/cudaoptflow/include/opencv2/cudaoptflow.hpp) (`NvidiaOpticalFlow_2_0`, `SparsePyrLKOpticalFlow`)
  * [`cudaimgproc.hpp`](file:///home/bqhwng/GitHub/opencv-cuda-4.14.0/opencv_contrib/modules/cudaimgproc/include/opencv2/cudaimgproc.hpp) | [`cudawarping.hpp`](file:///home/bqhwng/GitHub/opencv-cuda-4.14.0/opencv_contrib/modules/cudawarping/include/opencv2/cudawarping.hpp) | [`cudaarithm.hpp`](file:///home/bqhwng/GitHub/opencv-cuda-4.14.0/opencv_contrib/modules/cudaarithm/include/opencv2/cudaarithm.hpp)
