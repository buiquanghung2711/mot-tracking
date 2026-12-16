import os
from pathlib import Path
from typing import Any

from detectors.sahi_detector import SahiYOLODetector
from detectors.yolo_detector import detector
from trackers.opticalflow_opencv import optical_flow
from utils.benchmark import Benchmark
from utils.preprocess import Preprocessor
from utils.visualizer import Visual

os.environ.setdefault("__NV_PRIME_RENDER_OFFLOAD", "1")
os.environ.setdefault("__GLX_VENDOR_LIBRARY_NAME", "nvidia")


def _build_detector(detector_type: str, weights: str) -> Any:
    if detector_type == "yolo":
        return detector(weights)
    if detector_type == "sahi":
        return SahiYOLODetector(weights, slice_height=640, slice_width=640, overlap_ratio=0.2)
    if detector_type == "gpu_batch_slice":
        try:
            from detectors.gpu_batched_slice import GPUBatchedSliceDetector
        except ImportError as exc:
            raise NotImplementedError("gpu_batched_slice.py chưa được cài đặt GPUBatchedSliceDetector") from exc
        return GPUBatchedSliceDetector(weights, slice_height=640, slice_width=640, overlap_ratio=0.2)
    raise ValueError(f"Unsupported detector_type: {detector_type!r}")


def main() -> None:
    # ======= CẤU HÌNH TRỰC TIẾP =======
    source          = "data/MOT20/videos/tracking_300_frames.mp4"
    fps             = 30.0                      # FPS cố định khi source là tập ảnh
    weights         = "weights/yolov8n_fp16.engine"
    detector_type   = "yolo"                    # "yolo", "sahi", hoặc "gpu_batch_slice"
    high_conf       = 0.3                       # Ngưỡng ByteTrack vòng 1 (High-confidence)
    low_conf        = 0.1                       # Ngưỡng ByteTrack vòng 2 (Low-confidence cứu vật bị khuất)
    classes         = None                      # None = tất cả class; hoặc int / list như [0, 2, 7]
    detect_interval = 3
    save_video      = True
    show            = True
    log_per_frame   = True
    # ====================================

    seq_name = Path(source).stem
    video_out = f"outputs/visualizations/{seq_name}.mp4"

    with Benchmark(seq_name, model_name=os.path.basename(weights)) as benchmark:
        with Preprocessor(source, fps=fps, profiler=benchmark) as preprocessor:
            benchmark.mark_vram("preprocessor")
            w, h = preprocessor.width, preprocessor.height
            total_frames = len(preprocessor)
            frame_label = f"{total_frames} frames" if total_frames > 0 else "eof_stream"

            det = _build_detector(detector_type, weights)
            benchmark.mark_vram("detector")

            with (
                optical_flow(
                    max_lost=30,
                    iou_threshold=0.3,
                    high_conf=high_conf,
                    low_conf=low_conf,
                ) as tracker,
                Visual(
                    save_video=save_video,
                    output_path=video_out,
                    fps=preprocessor.fps,
                    frame_size=(w, h),
                    show_display=show,
                    profiler=benchmark,
                ) as visualizer,
            ):
                benchmark.mark_vram("tracker_init_vis")
                benchmark.set_metadata(
                    Resolution=f"{w}x{h}",
                    Detector=detector_type,
                    Decode=preprocessor.backend,
                    Flow=tracker.backend,
                    Encode=visualizer.encoder_backend,
                    K=detect_interval,
                )

                print(
                    f"🚀 Bắt đầu xử lý: {seq_name} ({frame_label} | {w}x{h} @ {preprocessor.fps:.2f} FPS | "
                    f"det={detector_type} | decode={preprocessor.backend} | flow={tracker.backend} | "
                    f"encode={visualizer.encoder_backend} | K={detect_interval})..."
                )

                processed = 0
                benchmark.reset_timer()
                try:
                    while True:
                        with benchmark.measure("preprocess_wait"):
                            item = preprocessor.read()
                        if item is None:
                            break
                        frame_idx, gpu_frame = item
                        i = frame_idx - 1

                        # Keyframe Scheduling: chỉ chạy Detector mỗi detect_interval frame
                        if i % detect_interval == 0:
                            with benchmark.measure("detect", cuda_sync=True):
                                dets = det.detect(gpu_frame, conf=low_conf, classes=classes)
                        else:
                            dets = None
                            benchmark.record("detect", 0.0)

                        with benchmark.measure("track", cuda_sync=True):
                            active_tracks = tracker.update(gpu_frame, dets)
                        if i == 0:
                            benchmark.mark_vram("tracker_nvof")

                        with benchmark.measure("postprocess_wait"):
                            visualizer.post_process_and_draw(gpu_frame, active_tracks)

                        benchmark.step_frame()
                        processed += 1
                        if visualizer.stopped:
                            print("⏹ Dừng sớm theo phím người dùng.")
                            break
                        if frame_idx % 50 == 0:
                            progress = f"{frame_idx}/{total_frames}" if total_frames > 0 else f"{frame_idx}"
                            print(f" -> {progress} frames...")
                except KeyboardInterrupt:
                    print("⏹ Dừng bằng Ctrl+C.")
                finally:
                    benchmark.stop_timer()

        stats = benchmark.summary(processed)
        benchmark.print_and_save_report(stats, "outputs/reports", seq_name, log_per_frame=log_per_frame)


if __name__ == "__main__":
    main()
