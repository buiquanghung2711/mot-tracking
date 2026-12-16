import os
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch


class Visual:
    """Zero-copy GPU postprocessor and visualizer (DLPack drawing, OpenGL display, cudacodec NVENC)."""

    def __init__(
        self,
        save_video: bool = False,
        output_path: str = "outputs/visualizations/output.mp4",
        fps: float = 25.0,
        frame_size: tuple[int, int] = (1920, 1080),
        show_display: bool = False,
        queue_size: int = 4,
        window_name: str = "MOT Tracking",
        profiler: Any = None,
    ) -> None:
        if queue_size < 1:
            raise ValueError(f"queue_size must be >= 1, got {queue_size}")

        self.save_video = bool(save_video)
        self.show_display = bool(show_display)
        self.window_name = window_name
        self.encoder_backend = "cudacodec_nvenc" if self.save_video else "none"
        self.stopped = False
        self.worker_error: Exception | None = None
        self._profiler = profiler

        self.video_writer: Any = None
        self._stream: Any = None
        self._glyphs: dict[str, torch.Tensor] = {}
        self._glyph_h = 0
        self._track_style: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._vis_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed = False
        self._window_created = False
        self._latest_gpu_vis: cv2.cuda_GpuMat | None = None
        self._queue: queue.Queue[tuple[cv2.cuda_GpuMat, list[tuple[int, tuple[float, float, float, float]]]] | None] = (
            queue.Queue(maxsize=int(queue_size))
        )
        self._worker: threading.Thread | None = None

        if not self.save_video and not self.show_display:
            return

        if not hasattr(cv2, "cuda") or cv2.cuda.getCudaEnabledDeviceCount() < 1:
            raise RuntimeError("OpenCV CUDA device is required for Visual")
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is required for zero-copy DLPack drawing")

        self._stream = cv2.cuda_Stream()
        self._init_glyphs()

        if self.save_video:
            self._init_nvenc_writer(output_path, float(fps), int(frame_size[0]), int(frame_size[1]))

        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def _init_nvenc_writer(self, output_path: str, fps: float, width: int, height: int) -> None:
        cudacodec = getattr(cv2, "cudacodec", None)
        if cudacodec is None or not hasattr(cudacodec, "createVideoWriter"):
            raise RuntimeError("OpenCV build lacks cudacodec.createVideoWriter")
        if width <= 0 or height <= 0 or width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"cudacodec NVENC H.264 requires positive even dimensions, got {width}x{height}")

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        params = cudacodec.EncoderParams()
        params.nvPreset = cudacodec.ENC_PRESET_P4
        params.tuningInfo = cudacodec.ENC_TUNING_INFO_HIGH_QUALITY
        self.video_writer = cudacodec.createVideoWriter(
            output_path, (width, height), cudacodec.H264, fps, cudacodec.BGR, params
        )

    def _init_glyphs(self) -> None:
        max_h = 0
        raw_masks: dict[str, np.ndarray] = {}
        for ch in "0123456789ID: -":
            (gw, gh), base = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            canvas = np.zeros((gh + base + 2, max(gw, 4) + 2), dtype=np.uint8)
            cv2.putText(canvas, ch, (1, gh + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1, cv2.LINE_AA)
            mask = canvas > 127
            raw_masks[ch] = mask
            max_h = max(max_h, mask.shape[0])

        self._glyph_h = max_h
        for ch, mask in raw_masks.items():
            if mask.shape[0] < max_h:
                padded = np.zeros((max_h, mask.shape[1]), dtype=bool)
                padded[: mask.shape[0], :] = mask
                mask = padded
            self._glyphs[ch] = torch.from_numpy(mask).to("cuda")

    def _get_track_style(self, track_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        style = self._track_style.get(track_id)
        if style is not None:
            return style

        rng = np.random.default_rng(int(track_id) * 37)
        bgr = rng.integers(60, 255, size=3, dtype=np.uint8)
        color_gpu = torch.from_numpy(bgr).to("cuda")

        label = f"ID: {track_id}"
        pad = 3
        bw = sum(self._glyphs[ch].shape[1] for ch in label) + pad * 2
        bh = self._glyph_h + pad * 2
        badge_gpu = color_gpu.view(1, 1, 3).expand(bh, bw, 3).clone()

        cx = pad
        for ch in label:
            mask = self._glyphs[ch]
            mh, mw = mask.shape
            badge_gpu[pad : pad + mh, cx : cx + mw][mask] = 0
            cx += mw

        style = (color_gpu, badge_gpu)
        self._track_style[track_id] = style
        return style

    def _draw_on_gpu(
        self,
        gpu_vis: cv2.cuda_GpuMat,
        snap: list[tuple[int, tuple[float, float, float, float]]],
    ) -> None:
        if not snap:
            return

        t = torch.from_dlpack(gpu_vis)
        h, w = t.shape[:2]
        thickness = 3 if w >= 2560 else 2

        for tid, (bx1, by1, bx2, by2) in snap:
            x1 = max(0, min(w - 1, int(bx1)))
            y1 = max(0, min(h - 1, int(by1)))
            x2 = max(x1 + 1, min(w, int(bx2)))
            y2 = max(y1 + 1, min(h, int(by2)))

            color_gpu, badge_gpu = self._get_track_style(tid)
            t[y1 : min(h, y1 + thickness), x1:x2, :3] = color_gpu
            t[max(0, y2 - thickness) : y2, x1:x2, :3] = color_gpu
            t[y1:y2, x1 : min(w, x1 + thickness), :3] = color_gpu
            t[y1:y2, max(0, x2 - thickness) : x2, :3] = color_gpu

            bh, bw = badge_gpu.shape[:2]
            ly2 = min(h, max(bh, y1))
            ly1 = max(0, ly2 - bh)
            lx2 = min(w, x1 + bw)
            ch_h, ch_w = ly2 - ly1, lx2 - x1
            if ch_h > 0 and ch_w > 0:
                t[ly1:ly2, x1:lx2, :3] = badge_gpu[:ch_h, :ch_w]

        torch.cuda.synchronize()

    def _process_item(
        self,
        gpu_vis: cv2.cuda_GpuMat,
        snap: list[tuple[int, tuple[float, float, float, float]]],
    ) -> None:
        t0 = time.perf_counter() if self._profiler is not None else 0.0

        if gpu_vis.channels() == 4:
            gpu_vis = cv2.cuda.cvtColor(gpu_vis, cv2.COLOR_BGRA2BGR, stream=self._stream)
            self._stream.waitForCompletion()

        self._draw_on_gpu(gpu_vis, snap)

        if self.save_video and self.video_writer is not None:
            self.video_writer.write(gpu_vis)

        if self.show_display:
            with self._vis_lock:
                self._latest_gpu_vis = gpu_vis

        if self._profiler is not None:
            self._profiler.record("render_worker", (time.perf_counter() - t0) * 1000.0)

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            gpu_vis, snap = item
            try:
                self._process_item(gpu_vis, snap)
            except Exception as exc:
                self.worker_error = exc
                self._stop_event.set()
                print(f"⚠️ Visual worker error: {exc}")
                break
            finally:
                self._queue.task_done()

    def _ensure_opengl_window(self) -> None:
        if self._window_created:
            return
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_OPENGL)
        if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_OPENGL) != 1:
            cv2.destroyWindow(self.window_name)
            raise RuntimeError(
                "OpenGL window unavailable for zero-copy GpuMat display. "
                "On hybrid GPU laptops, run with __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia"
            )
        self._window_created = True

    def post_process_and_draw(
        self,
        gpu_frame: cv2.cuda_GpuMat,
        tracks: list[dict[str, Any]],
    ) -> None:
        if not self.save_video and not self.show_display:
            return
        if self.worker_error is not None:
            raise RuntimeError(f"Visual worker failed: {self.worker_error}") from self.worker_error
        if not isinstance(gpu_frame, cv2.cuda_GpuMat):
            raise TypeError(f"Expected cv2.cuda_GpuMat, got {type(gpu_frame).__name__}")
        if gpu_frame.empty():
            raise ValueError("Received empty cv2.cuda_GpuMat")

        snap = [
            (
                int(trk["id"]),
                (
                    float(trk["bbox"][0]),
                    float(trk["bbox"][1]),
                    float(trk["bbox"][2]),
                    float(trk["bbox"][3]),
                ),
            )
            for trk in tracks
            if trk.get("lost", 0) == 0
        ]

        # Clone in VRAM so subsequent frames cannot mutate queued GPU memory
        gpu_vis = gpu_frame.clone()

        if not self.save_video and self.show_display:
            if not self._stop_event.is_set() and self.worker_error is None:
                try:
                    self._queue.put_nowait((gpu_vis, snap))
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait((gpu_vis, snap))
                    except queue.Full:
                        pass
        else:
            while not self._stop_event.is_set():
                try:
                    self._queue.put((gpu_vis, snap), timeout=0.1)
                    break
                except queue.Full:
                    if self.worker_error is not None:
                        raise RuntimeError(f"Visual worker failed: {self.worker_error}") from self.worker_error
                    continue

        if self.worker_error is not None:
            raise RuntimeError(f"Visual worker failed: {self.worker_error}") from self.worker_error

        if self.show_display:
            with self._vis_lock:
                latest = self._latest_gpu_vis
            if latest is not None:
                self._ensure_opengl_window()
                cv2.imshow(self.window_name, latest)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    self.stopped = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._worker is not None and self._worker.is_alive():
            if self._stop_event.is_set():
                while True:
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except queue.Empty:
                        break
            while True:
                try:
                    self._queue.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self._stop_event.is_set() or not self._worker.is_alive():
                        break
            self._worker.join(timeout=30.0)
        self._worker = None

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        with self._vis_lock:
            self._latest_gpu_vis = None
        self._track_style.clear()
        self._glyphs.clear()

        if self._window_created:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                cv2.destroyAllWindows()
            self._window_created = False

    def __enter__(self) -> "Visual":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
