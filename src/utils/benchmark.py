from collections import defaultdict
from contextlib import contextmanager
import os
import resource
import threading
import time
from typing import Any, Iterator

import numpy as np
import pynvml
import torch


class Benchmark:
    """Centralized, thread-safe performance and resource profiler for the MOT pipeline."""

    def __init__(
        self,
        name: str | None = None,
        model_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        warmup_frames: int = 5,
        sample_interval: int = 10,
    ) -> None:
        if warmup_frames < 0:
            raise ValueError(f"warmup_frames must be >= 0, got {warmup_frames}")
        if sample_interval < 1:
            raise ValueError(f"sample_interval must be >= 1, got {sample_interval}")

        self.name = name
        self.model_name = model_name
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}
        self.warmup_frames = int(warmup_frames)
        self.sample_interval = int(sample_interval)

        self._lock = threading.Lock()
        self._stages: dict[str, list[float]] = defaultdict(list)
        self._vram_deltas: dict[str, float] = {}
        self._gpu_utils: list[int] = []
        self._nvdec_utils: list[int] = []

        self._pid = os.getpid()
        self._use_cuda = torch.cuda.is_available()
        self._nvml_handle: Any = None
        self._nvml_initialized = False
        self._closed = False

        self._init_free_bytes = 0
        self.peak_vram_gb = 0.0
        self.peak_ram_mb = 0.0
        self.ram_rss_mb = 0.0

        if self._use_cuda:
            torch.cuda.reset_peak_memory_stats()
            self._init_free_bytes = torch.cuda.mem_get_info()[0]
            try:
                pynvml.nvmlInit()
                self._nvml_initialized = True
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            except Exception:
                self._nvml_handle = None

        self._last_vram_mb = self._current_vram_mb()
        self._frame_counter = 0
        self._start_time = time.perf_counter()
        self._start_steady: float | None = None
        self._end_time: float | None = None

    def set_metadata(self, **kwargs: Any) -> None:
        self.metadata.update({k: v for k, v in kwargs.items() if v is not None})

    def reset_timer(self) -> None:
        """Reset main loop clocks right before frame iteration."""
        self._frame_counter = 0
        self._start_time = time.perf_counter()
        self._start_steady = None
        self._end_time = None
        self.sample_resources()

    def stop_timer(self) -> None:
        """Freeze loop end clock before close() flushes background queues."""
        if self._end_time is None:
            self._end_time = time.perf_counter()
        self.sample_resources()

    def step_frame(self) -> None:
        """Mark one processed frame; start steady clock after warmup and sample resources periodically."""
        self._frame_counter += 1
        if self._start_steady is None and self._frame_counter == self.warmup_frames:
            self._start_steady = time.perf_counter()
        if self._frame_counter == 1 or self._frame_counter % self.sample_interval == 0:
            self.sample_resources()

    def record(self, stage: str, duration_ms: float) -> None:
        """Thread-safe latency recording for both main and background worker threads."""
        with self._lock:
            self._stages[stage].append(float(duration_ms))

    @contextmanager
    def measure(self, stage: str, cuda_sync: bool = False) -> Iterator[None]:
        if cuda_sync and self._use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if cuda_sync and self._use_cuda:
                torch.cuda.synchronize()
            self.record(stage, (time.perf_counter() - t0) * 1000.0)

    def _current_vram_mb(self) -> float:
        if not self._use_cuda:
            return 0.0
        vram_bytes = torch.cuda.memory_allocated()
        if self._nvml_handle is not None:
            try:
                for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(self._nvml_handle):
                    if proc.pid == self._pid and proc.usedGpuMemory:
                        vram_bytes = max(vram_bytes, int(proc.usedGpuMemory))
                        break
            except Exception:
                pass
        free_now = torch.cuda.mem_get_info()[0]
        if self._init_free_bytes > free_now:
            vram_bytes = max(vram_bytes, self._init_free_bytes - free_now)
        return vram_bytes / (1024.0 * 1024.0)

    def mark_vram(self, label: str) -> float:
        """Record VRAM delta (MiB) since the previous mark — call after loading each component."""
        cur_mb = self._current_vram_mb()
        delta_mb = max(0.0, cur_mb - self._last_vram_mb)
        self._vram_deltas[label] = round(delta_mb, 2)
        self._last_vram_mb = cur_mb
        self.peak_vram_gb = max(self.peak_vram_gb, cur_mb / 1024.0)
        return delta_mb

    @staticmethod
    def _read_ram_rss_mb() -> float:
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024.0
        except OSError:
            pass
        return 0.0

    def sample_resources(self) -> None:
        cur_vram_mb = self._current_vram_mb()
        rss_mb = self._read_ram_rss_mb()
        peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

        gpu_pct = None
        dec_pct = None
        if self._nvml_handle is not None:
            try:
                gpu_pct = int(pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu)
                dec_pct = int(pynvml.nvmlDeviceGetDecoderUtilization(self._nvml_handle)[0])
            except Exception:
                pass

        with self._lock:
            self.peak_vram_gb = max(self.peak_vram_gb, cur_vram_mb / 1024.0)
            self.ram_rss_mb = rss_mb
            self.peak_ram_mb = max(self.peak_ram_mb, peak_ram)
            if gpu_pct is not None:
                self._gpu_utils.append(gpu_pct)
            if dec_pct is not None:
                self._nvdec_utils.append(dec_pct)

    @staticmethod
    def _calc_stats(times: list[float], warmup: int) -> dict[str, float | int]:
        arr = np.asarray(times[warmup:] if len(times) > warmup else times, dtype=np.float64)
        if len(arr) == 0:
            return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p90_ms": 0.0}
        p50, p90 = np.percentile(arr, [50, 90])
        return {
            "count": int(len(arr)),
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(p50),
            "p90_ms": float(p90),
        }

    def summary(self, num_frames: int | None = None, warmup_frames: int | None = None) -> dict[str, Any]:
        end_time = self._end_time if self._end_time is not None else time.perf_counter()
        total_time = max(0.0, end_time - self._start_time)
        warmup = self.warmup_frames if warmup_frames is None else int(warmup_frames)

        with self._lock:
            stages_copy = {k: list(v) for k, v in self._stages.items()}
            gpu_utils = list(self._gpu_utils)
            nvdec_utils = list(self._nvdec_utils)

        frames = self._frame_counter if num_frames is None else int(num_frames)
        if frames == 0 and stages_copy:
            frames = max((len(stages_copy.get(s, [])) for s in ("track", "detect", "preprocess_wait")), default=0)

        end_to_end_fps = (frames / total_time) if total_time > 0 else 0.0
        if self._start_steady is not None and frames > warmup and end_time > self._start_steady:
            steady_fps = (frames - warmup) / (end_time - self._start_steady)
        else:
            steady_fps = end_to_end_fps

        stage_stats = {stage: self._calc_stats(vals, warmup) for stage, vals in stages_copy.items()}

        det_vals = stages_copy.get("detect", [])
        det_post = det_vals[warmup:] if len(det_vals) > warmup else det_vals
        det_keyframes = [v for v in det_post if v > 0.0]
        detect_keyframe = self._calc_stats(det_keyframes, 0)
        detect_amortized_ms = float(np.mean(det_post)) if det_post else 0.0

        return {
            "num_frames": frames,
            "total_time_sec": total_time,
            "end_to_end_fps": end_to_end_fps,
            "steady_fps": steady_fps,
            "stages": stage_stats,
            "detect_keyframe": detect_keyframe,
            "detect_amortized_ms": detect_amortized_ms,
            "peak_vram_gb": self.peak_vram_gb,
            "vram_deltas_mb": dict(self._vram_deltas),
            "ram_rss_mb": self.ram_rss_mb,
            "peak_ram_mb": self.peak_ram_mb,
            "avg_gpu_util_pct": float(np.mean(gpu_utils)) if gpu_utils else 0.0,
            "avg_nvdec_util_pct": float(np.mean(nvdec_utils)) if nvdec_utils else 0.0,
            "metadata": dict(self.metadata),
        }

    def format_report(self, summary: dict[str, Any], dataset_name: str | None = None) -> str:
        ds = dataset_name or self.name or "dataset"
        lines = ["=== BENCHMARK REPORT ===", f"Dataset: {ds}"]
        if self.model_name:
            lines.append(f"Model: {self.model_name}")
        for k, v in summary.get("metadata", {}).items():
            lines.append(f"{k}: {v}")

        lines.extend([
            f"Total frames: {summary['num_frames']}",
            f"Total time: {summary['total_time_sec']:.2f}s",
            f"Steady FPS: {summary['steady_fps']:.2f}",
            f"End-to-End FPS: {summary['end_to_end_fps']:.2f}",
        ])

        stages: dict[str, dict[str, float | int]] = summary.get("stages", {})
        for stage in ("preprocess_wait", "track", "postprocess_wait", "decode_worker", "render_worker"):
            if stage in stages and stages[stage]["count"] > 0:
                st = stages[stage]
                lines.append(
                    f"{stage}: Avg {st['mean_ms']:.2f} ms | P50 {st['p50_ms']:.2f} ms | P90 {st['p90_ms']:.2f} ms"
                )

        if "detect" in stages and stages["detect"]["count"] > 0:
            kf = summary["detect_keyframe"]
            lines.append(
                f"detect_keyframe (n={kf['count']}): Avg {kf['mean_ms']:.2f} ms | "
                f"P50 {kf['p50_ms']:.2f} ms | P90 {kf['p90_ms']:.2f} ms "
                f"(amortized {summary['detect_amortized_ms']:.2f} ms/frame)"
            )

        for stage, st in stages.items():
            if stage not in {"preprocess_wait", "detect", "track", "postprocess_wait", "decode_worker", "render_worker"} and st["count"] > 0:
                lines.append(
                    f"{stage}: Avg {st['mean_ms']:.2f} ms | P50 {st['p50_ms']:.2f} ms | P90 {st['p90_ms']:.2f} ms"
                )

        lines.append(f"Peak VRAM: {summary['peak_vram_gb']:.2f} GB")
        if summary.get("vram_deltas_mb"):
            deltas = ", ".join(f"{k}={v:.1f} MB" for k, v in summary["vram_deltas_mb"].items())
            lines.append(f"VRAM delta: {deltas}")
        lines.append(f"RAM (RSS / Peak): {summary['ram_rss_mb']:.1f} / {summary['peak_ram_mb']:.1f} MB")
        lines.append(
            f"Avg GPU / NVDEC util: {summary['avg_gpu_util_pct']:.1f}% / {summary['avg_nvdec_util_pct']:.1f}%"
        )
        lines.append("==========================")
        return "\n".join(lines)

    def print_and_save_report(
        self,
        summary: dict[str, Any],
        output_folder: str,
        dataset_name: str | None = None,
        log_per_frame: bool = False,
    ) -> str:
        os.makedirs(output_folder, exist_ok=True)
        ds = dataset_name or self.name or "dataset"
        report_str = self.format_report(summary, ds)
        print(report_str)

        save_path = os.path.join(output_folder, "benchmark_report.txt")
        with open(save_path, "a", encoding="utf-8") as f:
            f.write(report_str + "\n\n")
        print(f"Report saved to {save_path}")

        if log_per_frame:
            csv_path = os.path.join(output_folder, f"per_frame_{ds}.csv")
            cols = ("preprocess_wait", "detect", "track", "postprocess_wait")
            with self._lock:
                series = [list(self._stages.get(c, [])) for c in cols]
            n = max((len(s) for s in series), default=0)
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("frame,preprocess_wait_ms,detect_ms,track_ms,postprocess_wait_ms,total_ms,fps\n")
                for idx in range(n):
                    vals = [s[idx] if idx < len(s) else 0.0 for s in series]
                    tot = sum(vals)
                    fps_f = 1000.0 / tot if tot > 0 else 0.0
                    f.write(f"{idx + 1},{vals[0]:.3f},{vals[1]:.3f},{vals[2]:.3f},{vals[3]:.3f},{tot:.3f},{fps_f:.2f}\n")
            print(f"Per-frame log saved to {csv_path}")

        return save_path

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False
            self._nvml_handle = None

    def __enter__(self) -> "Benchmark":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
