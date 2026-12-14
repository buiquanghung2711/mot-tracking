import os
import queue
import shutil
import subprocess
import threading
import time
from typing import Any, TextIO

import cv2
import numpy as np


def _stop_process(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


class Visual:
    """Async postprocessor for MOT output writing, OpenCV rendering, display, and NVENC encoding."""

    def __init__(
        self,
        save_video: bool = False,
        output_path: str = "outputs/visualizations/output.mp4",
        fps: float = 25,
        frame_size: tuple[int, int] = (1920, 1080),
        show_display: bool = False,
        queue_size: int = 16,
        use_nvenc: bool = True,
        use_opengl: bool = False,
        window_name: str = "MOT Tracking",
    ) -> None:
        self.save_video = save_video
        self.video_writer: Any = None
        self._ffmpeg_proc: subprocess.Popen[bytes] | None = None
        self._gpu_vis: Any = None
        self._cuda_stream: Any = None
        self.encoder_backend: str = "none"
        self.colors: dict[int, tuple[int, int, int]] = {}
        self._track_style: dict[int, tuple[tuple[int, int, int], str, int, int]] = {}
        self.show_display = show_display
        self.use_opengl = use_opengl
        self.window_name = window_name
        self.stopped: bool = False
        self.worker_error: Exception | None = None
        self.render_times_ms: list[float] = []

        self._vis_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._closed: bool = False
        self._window_created: bool = False
        self._opengl_active: bool = False
        self._latest_vis: np.ndarray | None = None

        if self.save_video:
            self._init_video_encoder(
                output_path, float(fps), int(frame_size[0]), int(frame_size[1]), use_nvenc
            )

        self._queue: queue.Queue[tuple[Any, list[Any], float | None, int | None, TextIO | None] | None] = (
            queue.Queue(maxsize=max(1, int(queue_size)))
        )
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    @property
    def avg_render_ms(self) -> float:
        if not self.render_times_ms:
            return 0.0
        return float(sum(self.render_times_ms) / len(self.render_times_ms))

    def _init_video_encoder(
        self, output_path: str, fps: float, width: int, height: int, use_nvenc: bool
    ) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        cudacodec = getattr(cv2, "cudacodec", None)
        cuda = getattr(cv2, "cuda", None)
        has_cuda = cuda is not None and cuda.getCudaEnabledDeviceCount() > 0

        if (
            use_nvenc
            and has_cuda
            and cudacodec is not None
            and hasattr(cudacodec, "createVideoWriter")
            and width % 2 == 0
            and height % 2 == 0
        ):
            try:
                try:
                    params = cudacodec.EncoderParams()
                    params.nvPreset = cudacodec.ENC_PRESET_P4
                    params.tuningInfo = cudacodec.ENC_TUNING_INFO_HIGH_QUALITY
                    self.video_writer = cudacodec.createVideoWriter(
                        output_path, (width, height), cudacodec.H264, fps, cudacodec.BGR, params
                    )
                except Exception:
                    self.video_writer = cudacodec.createVideoWriter(
                        output_path, (width, height), cudacodec.H264, fps, cudacodec.BGR
                    )
                self._gpu_vis = cv2.cuda_GpuMat(height, width, cv2.CV_8UC3)
                self._cuda_stream = cv2.cuda_Stream()
                self.encoder_backend = "cudacodec_nvenc"
                return
            except Exception as exc:
                print(f"⚠️ cudacodec_nvenc không khả dụng ({exc}), thử ffmpeg_nvenc/cpu.")
                self.video_writer = None
                self._gpu_vis = None
                self._cuda_stream = None

        ffmpeg_bin = shutil.which("ffmpeg") if use_nvenc else None
        if ffmpeg_bin is not None:
            try:
                subprocess.run(
                    [
                        ffmpeg_bin,
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=256x256:d=0.04",
                        "-c:v",
                        "h264_nvenc",
                        "-f",
                        "null",
                        "-",
                    ],
                    check=True,
                    timeout=10,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-vcodec",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    f"{fps:g}",
                    "-i",
                    "-",
                ]
                if width % 2 != 0 or height % 2 != 0:
                    cmd.extend(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
                cmd.extend(
                    [
                        "-c:v",
                        "h264_nvenc",
                        "-preset",
                        "p4",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        output_path,
                    ]
                )
                self._ffmpeg_proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                if self._ffmpeg_proc.poll() is None:
                    self.encoder_backend = "ffmpeg_nvenc"
                    return
                _stop_process(self._ffmpeg_proc)
                self._ffmpeg_proc = None
            except Exception as exc:
                print(f"⚠️ ffmpeg_nvenc không khả dụng ({exc}), chuyển sang CPU mp4v.")
                if self._ffmpeg_proc is not None:
                    _stop_process(self._ffmpeg_proc)
                self._ffmpeg_proc = None

        fourcc = cv2.VideoWriter.fourcc(*"mp4v")
        self.video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        self.encoder_backend = "cpu"

    def _get_color(self, track_id: int) -> tuple[int, int, int]:
        if track_id not in self.colors:
            rng = np.random.default_rng(int(track_id) * 37)
            self.colors[track_id] = tuple(int(c) for c in rng.integers(60, 255, size=3).tolist())
        return self.colors[track_id]

    def _get_track_style(self, track_id: int) -> tuple[tuple[int, int, int], str, int, int]:
        style = self._track_style.get(track_id)
        if style is None:
            color = self._get_color(track_id)
            label = f"ID: {track_id}"
            (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            style = (color, label, text_w, text_h)
            self._track_style[track_id] = style
        return style

    @staticmethod
    def _write_mot_lines(snap: list[Any], frame_idx: int, pred_file: TextIO) -> None:
        lines = [
            f"{frame_idx},{tid},{x1:.2f},{y1:.2f},{max(0.0, x2 - x1):.2f},{max(0.0, y2 - y1):.2f},{score:.2f},-1,-1,-1\n"
            for tid, (x1, y1, x2, y2), score, _ in snap
        ]
        if lines:
            pred_file.writelines(lines)

    def _render_and_write(
        self,
        frame: Any,
        snap: list[Any],
        fps: float | None,
        frame_idx: int | None,
        pred_file: TextIO | None,
    ) -> None:
        t0 = time.perf_counter()

        if pred_file is not None and frame_idx is not None:
            self._write_mot_lines(snap, frame_idx, pred_file)

        if (not self.save_video and not self.show_display) or frame is None:
            self.render_times_ms.append((time.perf_counter() - t0) * 1000.0)
            return

        is_gpu = hasattr(cv2, "cuda") and isinstance(frame, cv2.cuda_GpuMat)
        if is_gpu:
            vis_frame = frame.download()
            if vis_frame.ndim == 3 and vis_frame.shape[2] == 4:
                vis_frame = cv2.cvtColor(vis_frame, cv2.COLOR_BGRA2BGR)
        else:
            vis_frame = frame.copy()

        for tid, (bx1, by1, bx2, by2), _, pts in snap:
            x1, y1, x2, y2 = int(bx1), int(by1), int(bx2), int(by2)
            color, label, text_w, text_h = self._get_track_style(tid)

            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(vis_frame, (x1, max(0, y1 - text_h - 6)), (x1 + text_w + 4, max(0, y1)), color, -1)
            cv2.putText(vis_frame, label, (x1 + 2, max(0, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            if pts is not None:
                for pt in pts.reshape(-1, 2):
                    cv2.circle(vis_frame, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)

        if fps is not None:
            cv2.putText(vis_frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

        if self.save_video:
            if (
                self.encoder_backend == "cudacodec_nvenc"
                and self.video_writer is not None
                and self._gpu_vis is not None
            ):
                if self._cuda_stream is not None:
                    self._gpu_vis.upload(vis_frame, self._cuda_stream)
                    self._cuda_stream.waitForCompletion()
                else:
                    self._gpu_vis.upload(vis_frame)
                self.video_writer.write(self._gpu_vis)
            elif (
                self.encoder_backend == "ffmpeg_nvenc"
                and self._ffmpeg_proc is not None
                and self._ffmpeg_proc.stdin is not None
            ):
                buf = vis_frame if vis_frame.flags["C_CONTIGUOUS"] else np.ascontiguousarray(vis_frame)
                self._ffmpeg_proc.stdin.write(memoryview(buf))
            elif self.video_writer is not None:
                self.video_writer.write(vis_frame)

        if self.show_display:
            with self._vis_lock:
                self._latest_vis = vis_frame

        self.render_times_ms.append((time.perf_counter() - t0) * 1000.0)

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            frame, snap, fps, frame_idx, pred_file = item
            try:
                self._render_and_write(frame, snap, fps, frame_idx, pred_file)
            except Exception as exc:
                self.worker_error = exc
                self._stop_event.set()
                print(f"⚠️ Lỗi ở luồng hậu xử lý Visual: {exc}")
                break
            finally:
                self._queue.task_done()

    def _ensure_window(self) -> None:
        if self._window_created:
            return
        flags = cv2.WINDOW_NORMAL
        if self.use_opengl:
            try:
                cv2.namedWindow(self.window_name, flags | cv2.WINDOW_OPENGL)
                if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_OPENGL) == 1:
                    self._opengl_active = True
                    self._window_created = True
                    return
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
            print("⚠️ OpenGL window không khả dụng, chuyển sang cửa sổ HighGUI thường.")
        cv2.namedWindow(self.window_name, flags)
        self._opengl_active = False
        self._window_created = True

    def post_process_and_draw(
        self,
        frame: Any,
        tracks: list[dict[str, Any]],
        fps: float | None = None,
        show_points: bool = True,
        frame_idx: int | None = None,
        pred_file: TextIO | None = None,
    ) -> None:
        """Đẩy tác vụ ghi file + vẽ + encode MP4 sang luồng nền; giữ imshow trên luồng chính để an toàn GUI."""
        if self.worker_error is not None:
            raise RuntimeError(f"Visual worker failed: {self.worker_error}") from self.worker_error

        snap = [
            (
                int(trk["id"]),
                (
                    float(trk["bbox"][0]),
                    float(trk["bbox"][1]),
                    float(trk["bbox"][2]),
                    float(trk["bbox"][3]),
                ),
                float(trk.get("score", 1.0)),
                trk["points"].copy() if (show_points and trk.get("points") is not None) else None,
            )
            for trk in tracks
            if trk.get("lost", 0) == 0
        ]

        is_gpu = hasattr(cv2, "cuda") and isinstance(frame, cv2.cuda_GpuMat)
        need_pixels = self.save_video or self.show_display
        frame_payload = (frame.clone() if is_gpu else frame) if (need_pixels and frame is not None) else None

        if not self.save_video and self.show_display:
            # Preview-only mode: ghi file MOT trực tiếp để không mất dòng, còn preview drop-oldest khi chậm
            if pred_file is not None and frame_idx is not None:
                self._write_mot_lines(snap, frame_idx, pred_file)
            if not self._stop_event.is_set() and self.worker_error is None:
                item = (frame_payload, snap, fps, None, None)
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except queue.Empty:
                        pass
                    try:
                        self._queue.put_nowait(item)
                    except queue.Full:
                        pass
        else:
            item = (frame_payload, snap, fps, frame_idx, pred_file)
            while not self._stop_event.is_set():
                try:
                    self._queue.put(item, timeout=0.1)
                    break
                except queue.Full:
                    if self.worker_error is not None:
                        raise RuntimeError(f"Visual worker failed: {self.worker_error}") from self.worker_error
                    continue

        if self.worker_error is not None:
            raise RuntimeError(f"Visual worker failed: {self.worker_error}") from self.worker_error

        if self.show_display:
            with self._vis_lock:
                latest = self._latest_vis
            if latest is not None:
                self._ensure_window()
                cv2.imshow(self.window_name, latest)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    self.stopped = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._worker.is_alive():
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

        if self._ffmpeg_proc is not None:
            if self._ffmpeg_proc.stdin is not None:
                try:
                    self._ffmpeg_proc.stdin.close()
                except BrokenPipeError:
                    pass
            try:
                self._ffmpeg_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                _stop_process(self._ffmpeg_proc)
            self._ffmpeg_proc = None

        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        self._gpu_vis = None
        self._cuda_stream = None

        if self._window_created:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                cv2.destroyAllWindows()
            self._window_created = False
