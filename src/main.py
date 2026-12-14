import os
import time
import torch

from detectors.sahi_detector import SahiYOLODetector
from detectors.yolo_detector import detector
from trackers.opticalflow_opencv import optical_flow
from utils.benchmark import Benchmark
from utils.preprocess import Preprocessor
from utils.visualizer import Visual


def main():
    # ======= CẤU HÌNH TRỰC TIẾP =======
    video_path      = "data/MOT20/videos/tracking_300_frames.mp4"
    weights         = "weights/yolov8n_fp16.engine"  
    high_conf       = 0.3                       # Ngưỡng ByteTrack vòng 1 (High-confidence)
    low_conf        = 0.1                   # Ngưỡng ByteTrack vòng 2 (Low-confidence cứu vật bị khuất)
    classes         = None                      # None = tất cả class; hoặc int / list như [0, 2, 7]
    detect_interval = 3                     
    use_sahi        = True
    use_cuda_decode = True
    flow_backend    = "nvof"                    # "nvof" (OFA GPU), "cuda_klt" (KLT GPU), hoặc "cpu"
    use_nvenc       = True
    save_video      = True
    show            = True
    log_per_frame   = True                     
    # ====================================

    seq_name = os.path.splitext(os.path.basename(os.path.normpath(video_path)))[0]
    preprocessor = Preprocessor(video_path, use_cuda_decode=use_cuda_decode)
    if not preprocessor.is_opened or preprocessor.width <= 0 or preprocessor.height <= 0:
        print(f"❌ Không thể mở nguồn video: {video_path}")
        preprocessor.close()
        return

    w, h = preprocessor.width, preprocessor.height
    fps = preprocessor.fps
    total_frames = len(preprocessor)
    frame_label = f"{total_frames} frames" if total_frames > 0 and not preprocessor.is_live else "live"

    det = (
        SahiYOLODetector(weights, slice_height=640, slice_width=640, overlap_ratio=0.2)
        if use_sahi
        else detector(weights)
    )
    tracker = optical_flow(
        max_lost=30,
        min_points=4,
        max_points=15,
        iou_threshold=0.3,
        high_conf=high_conf,
        low_conf=low_conf,
        backend=flow_backend,
    )

    video_out = f"outputs/visualizations/{seq_name}.mp4"
    visualizer = Visual(
        save_video=save_video,
        output_path=video_out,
        fps=fps,
        frame_size=(w, h),
        show_display=show,
        use_nvenc=use_nvenc,
    )
    benchmark = Benchmark(seq_name, use_sahi=use_sahi, model_name=os.path.basename(weights))

    split = "test" if ("test" in os.path.normpath(video_path).split(os.sep) or os.path.isdir(os.path.join("data", "MOT20", "test", seq_name))) else "train"
    pred_dir = os.path.join("outputs", "pred", split)
    os.makedirs(pred_dir, exist_ok=True)
    pred_path = os.path.join(pred_dir, f"{seq_name}.txt")
    use_cuda = torch.cuda.is_available()

    print(
        f"🚀 Bắt đầu xử lý: {seq_name} ({frame_label} | {fps:.2f} FPS | "
        f"decode={preprocessor.backend} | flow={tracker.backend} | encode={visualizer.encoder_backend} | K={detect_interval})..."
    )
    processed = 0
    benchmark.reset_timer()

    try:
        with open(pred_path, "w") as pred_file:
            frame_iter = iter(preprocessor)
            while True:
                t_pre = time.perf_counter()
                item = next(frame_iter, None)
                benchmark.record_preprocess((time.perf_counter() - t_pre) * 1000)
                if item is None:
                    break
                frame_idx, frame = item
                i = frame_idx - 1

                # Keyframe Scheduling: chỉ chạy Detector mỗi detect_interval frame
                if i % detect_interval == 0:
                    if use_cuda:
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    dets = det.detect(frame, conf=low_conf, classes=classes)
                    if use_cuda:
                        torch.cuda.synchronize()
                    benchmark.record_det((time.perf_counter() - t0) * 1000)
                else:
                    dets = None
                    benchmark.record_det(0.0)

                t1 = time.perf_counter()
                active_tracks = tracker.update(frame, dets)
                benchmark.record_track((time.perf_counter() - t1) * 1000)

                t_post = time.perf_counter()
                visualizer.post_process_and_draw(
                    frame,
                    active_tracks,
                    frame_idx=frame_idx,
                    pred_file=pred_file,
                )
                benchmark.record_postprocess((time.perf_counter() - t_post) * 1000)

                processed += 1
                if visualizer.stopped:
                    print("⏹ Nhấn 'q' – dừng sớm.")
                    break

                if frame_idx % 50 == 0:
                    progress = f"{frame_idx}/{total_frames}" if total_frames > 0 and not preprocessor.is_live else f"{frame_idx}"
                    print(f" -> {progress} frames...")
            # Đảm bảo worker ghi hết các frame còn trong hàng đợi vào pred_file trước khi đóng file
            visualizer.close()
    finally:
        tracker.close()
        preprocessor.close()
        visualizer.close()

    stats = benchmark.summary(processed)
    benchmark.print_and_save_report(stats, "outputs/reports", seq_name, log_per_frame=log_per_frame)
    print(
        f"⏱️ Worker thực tế — decode_worker_avg_ms: {preprocessor.avg_decode_ms:.2f} ms | "
        f"postprocess_worker_avg_ms: {visualizer.avg_render_ms:.2f} ms"
    )


if __name__ == "__main__":
    main()
