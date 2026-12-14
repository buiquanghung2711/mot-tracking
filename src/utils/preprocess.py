import configparser
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://", "rtp://", "udp://", "pipe:")


def _read_seqinfo_fps(seq_dir: str) -> float | None:
    ini_path = os.path.join(seq_dir, "seqinfo.ini")
    if not os.path.isfile(ini_path):
        return None
    config = configparser.ConfigParser()
    config.read(ini_path)
    fps = config.getfloat("Sequence", "frameRate", fallback=None)
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        return None
    return fps


def _collect_image_paths(directory: str) -> list[str]:
    img1_dir = os.path.join(directory, "img1")
    search_dir = Path(img1_dir if os.path.isdir(img1_dir) else directory)
    paths = [
        p for p in search_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    paths.sort(key=lambda p: (0, int(p.stem), p.name) if p.stem.isdecimal() else (1, 0, p.name))
    return [str(p) for p in paths]


class Preprocessor:
    """Async producer-consumer media decoder supporting video files, image folders, and live streams."""

    def __init__(
        self,
        video_path: str | int,
        target_size: tuple[int, int] | None = None,
        prefetch_size: int = 16,
        use_cuda_decode: bool = True,
        return_gpu: bool = False,
        use_gstreamer: bool = False,
        open_timeout_ms: int = 15000,
        read_timeout_ms: int = 15000,
    ) -> None:
        self.video_path = video_path
        self.target_size = (int(target_size[0]), int(target_size[1])) if target_size is not None else None
        self.use_cuda_decode = use_cuda_decode
        self.return_gpu = return_gpu
        self.use_gstreamer = use_gstreamer
        self._open_timeout_ms = int(open_timeout_ms)
        self._read_timeout_ms = int(read_timeout_ms)

        self.fps: float = 25.0
        self.frame_count: int = 0
        self.width: int = 0
        self.height: int = 0
        self.backend: str = "none"
        self.is_live: bool = False
        self.is_opened: bool = False
        self.last_error: Exception | None = None
        self.decode_times_ms: list[float] = []

        self._queue: queue.Queue[tuple[int, Any] | None] = queue.Queue(maxsize=max(1, int(prefetch_size)))
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._next_expected: int = 0
        self._eof: bool = False
        self._closed: bool = False
        self._worker: threading.Thread | None = None
        self._image_paths: list[str] = []

        self._source_kind = self._detect_source_kind()
        if self._source_kind == "invalid":
            self._ready_event.set()
            return

        if self._source_kind == "images":
            if not self._init_image_sequence():
                self._ready_event.set()
                return
        elif self._source_kind == "file":
            self._probe_metadata()
            if self.frame_count <= 0:
                self.is_live = True
        else:
            self.is_live = True

        self._worker = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._worker.start()
        ready_timeout = min(15.0, self._open_timeout_ms / 1000.0 + 2.0)
        self._ready_event.wait(timeout=ready_timeout)

    @property
    def avg_decode_ms(self) -> float:
        if not self.decode_times_ms:
            return 0.0
        return float(sum(self.decode_times_ms) / len(self.decode_times_ms))

    def _detect_source_kind(self) -> str:
        if isinstance(self.video_path, int):
            return "stream"
        src = str(self.video_path)
        if os.path.isdir(src):
            return "images"
        if os.path.isfile(src):
            return "file"
        if self.use_gstreamer or "!" in src or src.lower().startswith(STREAM_PREFIXES):
            return "stream"
        return "invalid"

    def _init_image_sequence(self) -> bool:
        src = str(self.video_path)
        self._image_paths = _collect_image_paths(src)
        if not self._image_paths:
            return False
        first = cv2.imread(self._image_paths[0], cv2.IMREAD_COLOR)
        if first is None:
            return False
        h, w = first.shape[:2]
        seq_fps = _read_seqinfo_fps(src)
        self.fps = seq_fps if seq_fps is not None else 25.0
        self.frame_count = len(self._image_paths)
        if self.target_size is not None:
            self.width, self.height = self.target_size
        else:
            self.width, self.height = w, h
        self.is_live = False
        self.is_opened = True
        return True

    def _probe_metadata(self) -> None:
        cap = cv2.VideoCapture(
            str(self.video_path),
            cv2.CAP_ANY,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                self._open_timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                self._read_timeout_ms,
            ],
        )
        if not cap.isOpened():
            return
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if math.isnan(fps) or not math.isfinite(fps) or fps <= 0:
                fps = 25.0
            self.fps = fps
            self.frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if self.target_size is not None:
                self.width, self.height = self.target_size
            else:
                self.width, self.height = w, h
        finally:
            cap.release()

    def _can_use_cuda(self) -> bool:
        cuda = getattr(cv2, "cuda", None)
        return bool(cuda is not None and cuda.getCudaEnabledDeviceCount() > 0)

    def _can_use_cudacodec(self) -> bool:
        return bool(
            self.use_cuda_decode
            and not self.use_gstreamer
            and not isinstance(self.video_path, int)
            and getattr(cv2, "cudacodec", None) is not None
            and self._can_use_cuda()
        )

    def _put_item(self, item: tuple[int, Any]) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _decode_image_sequence(self) -> None:
        use_gpu_upload = self.return_gpu and self._can_use_cuda()
        gpu_buf = cv2.cuda_GpuMat() if use_gpu_upload else None
        self.backend = "images"
        self.is_opened = True
        self._ready_event.set()

        for idx, path in enumerate(self._image_paths):
            if self._stop_event.is_set():
                break
            t0 = time.perf_counter()
            frame = cv2.imread(path, cv2.IMREAD_COLOR)
            if frame is None:
                break
            if self.target_size is not None and (frame.shape[1], frame.shape[0]) != self.target_size:
                frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
            if use_gpu_upload and gpu_buf is not None:
                gpu_buf.upload(frame)
                out: Any = gpu_buf.clone()
            else:
                out = frame
            self.decode_times_ms.append((time.perf_counter() - t0) * 1000.0)
            if not self._put_item((idx, out)):
                break

    def _decode_with_cudacodec(self) -> None:
        cudacodec = getattr(cv2, "cudacodec", None)
        cuda = getattr(cv2, "cuda", None)
        if cudacodec is None or cuda is None:
            raise RuntimeError("cv2.cudacodec không khả dụng.")

        reader = cudacodec.createVideoReader(
            str(self.video_path),
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                self._open_timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                self._read_timeout_ms,
            ],
        )
        try:
            has_bgr = bool(reader.set(cudacodec.BGR))
            t0 = time.perf_counter()
            ok, gpu_frame = reader.nextFrame()
            if not ok or gpu_frame is None or gpu_frame.empty():
                raise RuntimeError("cv2.cudacodec không đọc được frame đầu tiên.")

            fmt = reader.format()
            fmt_fps = float(getattr(fmt, "fps", 0.0))
            if self.fps <= 0 or (self._source_kind != "file" and math.isfinite(fmt_fps) and fmt_fps > 0):
                self.fps = fmt_fps if (math.isfinite(fmt_fps) and fmt_fps > 0) else 25.0

            src_w, src_h = gpu_frame.size()
            if self.target_size is not None:
                self.width, self.height = self.target_size
            else:
                self.width, self.height = src_w, src_h

            stream = cv2.cuda_Stream()
            gpu_bgr = cv2.cuda_GpuMat(src_h, src_w, cv2.CV_8UC3)
            gpu_resized = (
                cv2.cuda_GpuMat(self.target_size[1], self.target_size[0], cv2.CV_8UC3)
                if self.target_size is not None
                else None
            )

            self.backend = "cudacodec"
            self.is_opened = True
            self._ready_event.set()

            idx = 0
            while ok and gpu_frame is not None and not self._stop_event.is_set():
                if idx > 0:
                    t0 = time.perf_counter()
                gpu_out = gpu_frame
                if not has_bgr and gpu_out.channels() == 4:
                    gpu_out = cuda.cvtColor(gpu_out, cv2.COLOR_BGRA2BGR, dst=gpu_bgr, stream=stream)
                if self.target_size is not None and gpu_out.size() != self.target_size:
                    gpu_out = cuda.resize(
                        gpu_out,
                        self.target_size,
                        dst=gpu_resized,
                        interpolation=cv2.INTER_LINEAR,
                        stream=stream,
                    )
                stream.waitForCompletion()

                if self.return_gpu:
                    out: Any = gpu_out.clone()
                else:
                    out = gpu_out.download()

                self.decode_times_ms.append((time.perf_counter() - t0) * 1000.0)
                if not self._put_item((idx, out)):
                    break
                idx += 1
                t0 = time.perf_counter()
                ok, gpu_frame = reader.nextFrame()
        finally:
            del reader

    def _open_videocapture(self) -> tuple[cv2.VideoCapture, str]:
        timeout_props = [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
            self._open_timeout_ms,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC,
            self._read_timeout_ms,
        ]
        if self.use_gstreamer and cv2.videoio_registry.hasBackend(cv2.CAP_GSTREAMER) and not isinstance(self.video_path, int):
            src_str = str(self.video_path)
            if "!" in src_str:
                pipeline = src_str
            else:
                loc = json.dumps(os.path.abspath(src_str), ensure_ascii=False)
                pipeline = (
                    f"filesrc location={loc} ! qtdemux ! h264parse ! nvh264dec ! "
                    "video/x-raw(memory:CUDAMemory) ! cudadownload ! videoconvert ! "
                    "video/x-raw,format=BGR ! appsink max-buffers=1 drop=false sync=false"
                )
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER, timeout_props)
            if cap.isOpened():
                return cap, "gstreamer"
            cap.release()

        if isinstance(self.video_path, int):
            cap = cv2.VideoCapture(self.video_path)
        else:
            cap = cv2.VideoCapture(str(self.video_path), cv2.CAP_ANY, timeout_props)
        return cap, "cpu"

    def _decode_with_videocapture(self) -> None:
        cap, backend_name = self._open_videocapture()
        if not cap.isOpened():
            self.backend = "none"
            self.is_opened = False
            self._ready_event.set()
            return

        use_gpu_upload = self.return_gpu and self._can_use_cuda()
        gpu_buf = cv2.cuda_GpuMat() if use_gpu_upload else None

        try:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                self.backend = "none"
                self.is_opened = False
                self._ready_event.set()
                return

            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if math.isfinite(fps) and fps > 0:
                self.fps = fps
            if self.frame_count <= 0:
                cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if cnt > 0:
                    self.frame_count = cnt
                    self.is_live = False
            h, w = frame.shape[:2]
            if self.target_size is not None:
                self.width, self.height = self.target_size
            else:
                self.width, self.height = w, h

            self.backend = backend_name
            self.is_opened = True
            self._ready_event.set()

            idx = 0
            while ok and frame is not None and not self._stop_event.is_set():
                if self.target_size is not None and (frame.shape[1], frame.shape[0]) != self.target_size:
                    frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
                if use_gpu_upload and gpu_buf is not None:
                    gpu_buf.upload(frame)
                    out: Any = gpu_buf.clone()
                else:
                    out = frame
                self.decode_times_ms.append((time.perf_counter() - t0) * 1000.0)
                if not self._put_item((idx, out)):
                    break
                idx += 1
                t0 = time.perf_counter()
                ok, frame = cap.read()
        finally:
            cap.release()

    def _prefetch_loop(self) -> None:
        try:
            if self._source_kind == "images":
                self._decode_image_sequence()
                return
            if self._can_use_cudacodec():
                try:
                    self._decode_with_cudacodec()
                    return
                except Exception as exc:
                    self.last_error = exc
                    print(f"⚠️ cudacodec không khả dụng ({exc}), chuyển sang VideoCapture.")
            self._decode_with_videocapture()
        except Exception as exc:
            self.last_error = exc
            print(f"⚠️ Lỗi ở luồng tiền xử lý Preprocessor: {exc}")
        finally:
            self._ready_event.set()
            while True:
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop_event.is_set():
                        break

    def _load_single(self, index: int) -> Any:
        if self._source_kind == "images":
            if index < 0 or index >= len(self._image_paths):
                return None
            frame = cv2.imread(self._image_paths[index], cv2.IMREAD_COLOR)
            if frame is None:
                return None
        else:
            if not self.is_live and (index < 0 or index >= self.frame_count):
                return None
            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                return None
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok or frame is None:
                    return None
            finally:
                cap.release()

        if self.target_size is not None and (frame.shape[1], frame.shape[0]) != self.target_size:
            frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_LINEAR)
        if self.return_gpu and self._can_use_cuda():
            gpu_mat = cv2.cuda_GpuMat()
            gpu_mat.upload(frame)
            return gpu_mat
        return frame

    def __len__(self) -> int:
        return self.frame_count

    def get_frame(self, index: int) -> Any:
        if not self.is_opened:
            return None
        if not self.is_live and (index < 0 or index >= self.frame_count):
            return None

        if self._worker is not None and index == self._next_expected:
            if self._eof:
                return None
            item = self._queue.get()
            if item is None:
                self._eof = True
                return None
            _, frame = item
            self._next_expected += 1
            return frame

        return self._load_single(index)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._worker is not None and self._worker.is_alive():
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            self._worker.join(timeout=2.0)
        self._worker = None

    def __enter__(self) -> "Preprocessor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __iter__(self):
        idx = 0
        while True:
            frame = self.get_frame(idx)
            if frame is None:
                break
            yield idx + 1, frame
            idx += 1
