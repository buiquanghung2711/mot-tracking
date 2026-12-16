import math
from pathlib import Path
import queue
import threading
import time
from typing import Any

import cv2


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


class Preprocessor:
    """Async GPU-first media preprocessor for image sequences and NVDEC video."""

    def __init__(
        self,
        source: str | Path,
        fps: float = 30.0,
        prefetch_size: int = 8,
        open_timeout_ms: int = 15000,
        read_timeout_ms: int = 15000,
        profiler: Any = None,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"fps must be finite and positive, got {fps}")
        if prefetch_size < 1:
            raise ValueError(f"prefetch_size must be >= 1, got {prefetch_size}")
        if not hasattr(cv2, "cuda") or cv2.cuda.getCudaEnabledDeviceCount() < 1:
            raise RuntimeError("OpenCV CUDA device is required")

        self.source = Path(source)
        self.fps = float(fps)
        self.frame_count = 0
        self.width = 0
        self.height = 0
        self.backend = "none"
        self.error: Exception | None = None

        self._open_timeout_ms = int(open_timeout_ms)
        self._read_timeout_ms = int(read_timeout_ms)
        self._profiler = profiler
        self._queue: queue.Queue[tuple[int, cv2.cuda_GpuMat] | None] = queue.Queue(maxsize=int(prefetch_size))
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._eof = False
        self._closed = False
        self._image_paths: list[Path] = []
        self._worker: threading.Thread | None = None

        if not self.source.exists():
            raise FileNotFoundError(f"Input source not found: {self.source}")

        if self.source.is_dir() or self.source.suffix.lower() in IMAGE_EXTS:
            self._kind = "images"
            self._init_images()
        elif self.source.is_file():
            if not hasattr(getattr(cv2, "cudacodec", None), "createVideoReader"):
                raise RuntimeError("OpenCV build lacks cudacodec.createVideoReader")
            self._kind = "video"
            # shortcut: NVDEC streams until EOF without probing total frames via VideoCapture
            self.frame_count = 0
        else:
            raise ValueError(f"Unsupported input source: {self.source}")

        self._worker = threading.Thread(target=self._prefetch_loop, daemon=True)
        self._worker.start()
        self._ready_event.wait(timeout=min(15.0, self._open_timeout_ms / 1000.0 + 2.0))
        if self.error is not None:
            err = self.error
            self.close()
            raise err

    def _init_images(self) -> None:
        if self.source.is_file():
            paths = [self.source]
        else:
            paths = self._collect_images(self.source)
            if not paths and (self.source / "img1").is_dir():
                paths = self._collect_images(self.source / "img1")
        if not paths:
            raise FileNotFoundError(f"No images found in {self.source}")

        first = cv2.imread(str(paths[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise RuntimeError(f"Cannot read first image: {paths[0]}")

        self.height, self.width = first.shape[:2]
        self.frame_count = len(paths)
        self._image_paths = paths

    @staticmethod
    def _collect_images(directory: Path) -> list[Path]:
        return sorted(
            (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: (0, int(p.stem), p.name) if p.stem.isdecimal() else (1, 0, p.name),
        )

    def _put_item(self, item: tuple[int, cv2.cuda_GpuMat]) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _decode_images(self) -> None:
        stream = cv2.cuda_Stream()
        self.backend = "images"
        self._ready_event.set()

        for idx, path in enumerate(self._image_paths):
            if self._stop_event.is_set():
                break
            t0 = time.perf_counter() if self._profiler is not None else 0.0
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Cannot read image: {path}")
            if (img.shape[1], img.shape[0]) != (self.width, self.height):
                raise ValueError(f"Image size changed at {path}: {img.shape[1]}x{img.shape[0]} != {self.width}x{self.height}")

            gpu_frame = cv2.cuda_GpuMat()
            gpu_frame.upload(img, stream)
            stream.waitForCompletion()
            if self._profiler is not None:
                self._profiler.record("decode_worker", (time.perf_counter() - t0) * 1000.0)

            if not self._put_item((idx, gpu_frame)):
                break

    def _decode_video_nvdec(self) -> None:
        reader = cv2.cudacodec.createVideoReader(
            str(self.source),
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                self._open_timeout_ms,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                self._read_timeout_ms,
            ],
        )
        try:
            has_bgr = bool(reader.set(cv2.cudacodec.BGR))
            t0 = time.perf_counter() if self._profiler is not None else 0.0
            ok, gpu_frame = reader.nextFrame()
            if not ok or gpu_frame is None or gpu_frame.empty():
                raise RuntimeError(f"NVDEC could not decode first frame from {self.source}")

            fmt = reader.format()
            fmt_fps = float(getattr(fmt, "fps", 0.0))
            if math.isfinite(fmt_fps) and fmt_fps > 0:
                self.fps = fmt_fps

            self.width, self.height = gpu_frame.size()
            self.backend = "nvdec"
            self._ready_event.set()

            stream = cv2.cuda_Stream()
            idx = 0
            while ok and gpu_frame is not None and not self._stop_event.is_set():
                if idx > 0 and self._profiler is not None:
                    t0 = time.perf_counter()
                if not has_bgr and gpu_frame.channels() == 4:
                    out = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGRA2BGR, stream=stream)
                    stream.waitForCompletion()
                else:
                    # Clone in VRAM so nextFrame() cannot overwrite queued frames
                    out = gpu_frame.clone()

                if self._profiler is not None:
                    self._profiler.record("decode_worker", (time.perf_counter() - t0) * 1000.0)
                if not self._put_item((idx, out)):
                    break

                idx += 1
                if self._profiler is not None:
                    t0 = time.perf_counter()
                ok, gpu_frame = reader.nextFrame()
        finally:
            del reader

    def _prefetch_loop(self) -> None:
        try:
            if self._kind == "images":
                self._decode_images()
            else:
                self._decode_video_nvdec()
        except Exception as exc:
            self.error = exc
        finally:
            self._ready_event.set()
            while True:
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop_event.is_set():
                        break

    def read(self) -> tuple[int, cv2.cuda_GpuMat] | None:
        if self._closed or self._eof:
            return None

        item = self._queue.get()
        if self.error is not None:
            raise self.error
        if item is None:
            self._eof = True
            return None

        idx, gpu_frame = item
        return idx + 1, gpu_frame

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

    def __len__(self) -> int:
        return self.frame_count

    def __iter__(self):
        while True:
            item = self.read()
            if item is None:
                break
            yield item

    def __enter__(self) -> "Preprocessor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
