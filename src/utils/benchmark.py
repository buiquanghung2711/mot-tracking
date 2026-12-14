import os
import time
import numpy as np
import pynvml
import torch


class Benchmark:
    def __init__(self, name=None, use_sahi=False, model_name=None):
        self.name = name
        self.use_sahi = use_sahi
        self.model_name = model_name
        self.preprocess_times = []
        self.det_times = []
        self.track_times = []
        self.postprocess_times = []
        self.start_total_time = time.perf_counter()

        self._pid = os.getpid()
        self.peak_vram_gb = 0.0
        self._init_free_bytes = 0
        self._nvml_handle = None

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self._init_free_bytes = torch.cuda.mem_get_info()[0]
            try:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
            except Exception:
                self._nvml_handle = None

    def reset_timer(self):
        """Đặt lại đồng hồ tổng ngay trước vòng lặp frame (sau khi nạp xong model)."""
        self.start_total_time = time.perf_counter()
        self._sample_vram()

    def _sample_vram(self):
        """Đo VRAM thực tế của tiến trình bằng pynvml (per-process PID) và chênh lệch torch.cuda.mem_get_info()."""
        if not torch.cuda.is_available():
            return

        vram_bytes = torch.cuda.max_memory_allocated()

        # 1. Truy vấn trực tiếp VRAM thực tế của tiến trình hiện tại (PID) qua pynvml
        if self._nvml_handle is not None:
            try:
                for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(self._nvml_handle):
                    if proc.pid == self._pid and proc.usedGpuMemory:
                        vram_bytes = max(vram_bytes, int(proc.usedGpuMemory))
            except Exception:
                pass

        # 2. Độ chênh lệch VRAM trống trên GPU trước và sau khi nạp TensorRT / chạy suy luận
        free_now = torch.cuda.mem_get_info()[0]
        if self._init_free_bytes > free_now:
            vram_bytes = max(vram_bytes, self._init_free_bytes - free_now)

        self.peak_vram_gb = max(self.peak_vram_gb, vram_bytes / (1024 ** 3))

    def record_preprocess(self, duration_ms):
        self.preprocess_times.append(duration_ms)

    def record_det(self, duration_ms):
        self.det_times.append(duration_ms)
        if duration_ms > 0:
            self._sample_vram()

    def record_track(self, duration_ms):
        self.track_times.append(duration_ms)

    def record_postprocess(self, duration_ms):
        self.postprocess_times.append(duration_ms)

    def get_peak_vram_gb(self):
        self._sample_vram()
        return self.peak_vram_gb

    @staticmethod
    def _calc_stats(times, warmup):
        arr = np.asarray(times[warmup:] if len(times) > warmup else times, dtype=np.float64)
        if len(arr) == 0:
            return 0.0, 0.0, 0.0
        p50, p90 = np.percentile(arr, [50, 90])
        return float(np.mean(arr)), float(p50), float(p90)

    def summary(self, num_frames, warmup_frames=5):
        total_time = time.perf_counter() - self.start_total_time
        pre_mean, pre_p50, pre_p90 = self._calc_stats(self.preprocess_times, warmup_frames)
        det_mean, det_p50, det_p90 = self._calc_stats(self.det_times, warmup_frames)
        trk_mean, trk_p50, trk_p90 = self._calc_stats(self.track_times, warmup_frames)
        post_mean, post_p50, post_p90 = self._calc_stats(self.postprocess_times, warmup_frames)

        return {
            "num_frames": num_frames,
            "total_time_sec": total_time,
            "fps": num_frames / total_time if total_time > 0 else 0.0,
            "pre_mean_ms": pre_mean,
            "pre_p50_ms": pre_p50,
            "pre_p90_ms": pre_p90,
            "det_mean_ms": det_mean,
            "det_p50_ms": det_p50,
            "det_p90_ms": det_p90,
            "track_mean_ms": trk_mean,
            "track_p50_ms": trk_p50,
            "track_p90_ms": trk_p90,
            "post_mean_ms": post_mean,
            "post_p50_ms": post_p50,
            "post_p90_ms": post_p90,
            "peak_vram_gb": self.get_peak_vram_gb(),
        }

    def print_and_save_report(self, summary, output_folder, dataset_name, use_sahi=None, log_per_frame=False):
        os.makedirs(output_folder, exist_ok=True)
        sahi_active = self.use_sahi if use_sahi is None else use_sahi
        report_str = "\n".join([
            "=== BENCHMARK REPORT ===",
            f"Dataset: {dataset_name}",
            *([f"Model: {self.model_name}"] if self.model_name else []),
            f"SAHI: {'Enabled' if sahi_active else 'Disabled'}",
            f"Total frames: {summary['num_frames']}",
            f"Total time: {summary['total_time_sec']:.2f}s",
            f"FPS: {summary['fps']:.2f}",
            f"Avg. Preprocess: {summary['pre_mean_ms']:.2f} ms",
            f"P50 Preprocess: {summary['pre_p50_ms']:.2f} ms",
            f"P90 Preprocess: {summary['pre_p90_ms']:.2f} ms",
            f"Avg. Detection: {summary['det_mean_ms']:.2f} ms",
            f"P50 Detection: {summary['det_p50_ms']:.2f} ms",
            f"P90 Detection: {summary['det_p90_ms']:.2f} ms",
            f"Avg. Tracking: {summary['track_mean_ms']:.2f} ms",
            f"P50 Tracking: {summary['track_p50_ms']:.2f} ms",
            f"P90 Tracking: {summary['track_p90_ms']:.2f} ms",
            f"Avg. Postprocess: {summary['post_mean_ms']:.2f} ms",
            f"P50 Postprocess: {summary['post_p50_ms']:.2f} ms",
            f"P90 Postprocess: {summary['post_p90_ms']:.2f} ms",
            f"Peak VRAM: {summary['peak_vram_gb']:.2f} GB",
            "==========================",
        ])
        print(report_str)
        save_path = os.path.join(output_folder, "benchmark_report.txt")
        with open(save_path, "a") as f:
            f.write(report_str + "\n\n")
        print(f"Report saved to {save_path}")

        if log_per_frame:
            csv_path = os.path.join(output_folder, f"per_frame_{dataset_name}.csv")
            with open(csv_path, "w") as f:
                f.write("frame,preprocess_ms,detection_ms,tracking_ms,postprocess_ms,total_ms,fps\n")
                for idx, (pre, det, trk, post) in enumerate(
                    zip(self.preprocess_times, self.det_times, self.track_times, self.postprocess_times), start=1
                ):
                    tot = pre + det + trk + post
                    fps_f = 1000.0 / tot if tot > 0 else 0.0
                    f.write(f"{idx},{pre:.3f},{det:.3f},{trk:.3f},{post:.3f},{tot:.3f},{fps_f:.2f}\n")
            print(f"Per-frame log saved to {csv_path}")

