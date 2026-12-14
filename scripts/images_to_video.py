import argparse
import configparser
import glob
import os
import shutil
import subprocess
import tempfile

import cv2


IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def read_seqinfo_fps(seq_dir):
    ini_path = os.path.join(seq_dir, "seqinfo.ini")
    if not os.path.exists(ini_path):
        return None
    config = configparser.ConfigParser()
    config.read(ini_path)
    return config.getfloat("Sequence", "frameRate", fallback=None)


def collect_images(input_dir):
    img1_dir = os.path.join(input_dir, "img1")
    search_dir = img1_dir if os.path.isdir(img1_dir) else input_dir
    img_paths = []
    for ext in IMAGE_EXTS:
        img_paths.extend(glob.glob(os.path.join(search_dir, ext)))
    return sorted(img_paths), os.path.isdir(img1_dir)


def encode_with_ffmpeg(img_paths, output_path, fps, crf, preset, width, height):
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        return False

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    duration = 1.0 / fps

    fd, list_path = tempfile.mkstemp(prefix="img2vid_", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for p in img_paths:
                abs_p = os.path.abspath(p).replace("'", "'\\''")
                f.write(f"file '{abs_p}'\n")
                f.write(f"duration {duration:.10f}\n")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            list_path,
        ]
        if width % 2 != 0 or height % 2 != 0:
            cmd.extend(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
        cmd.extend(
            [
                "-r",
                f"{fps:g}",
                "-c:v",
                "libx264",
                "-preset",
                preset,
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                output_path,
            ]
        )
        subprocess.run(cmd, check=True)
    finally:
        if os.path.exists(list_path):
            os.remove(list_path)
    return True


def encode_with_opencv(img_paths, output_path, fps, width, height):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Không thể mở VideoWriter để ghi: {output_path}")
    try:
        for idx, p in enumerate(img_paths, start=1):
            frame = cv2.imread(p)
            if frame is None:
                print(f"⚠️ Bỏ qua ảnh lỗi: {p}")
                continue
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
            writer.write(frame)
            if idx % 200 == 0:
                print(f" -> Đã ghi {idx}/{len(img_paths)} frames...")
    finally:
        writer.release()


def main():
    parser = argparse.ArgumentParser(description="Chuyển chuỗi ảnh (MOT hoặc thư mục ảnh) sang file video MP4.")
    parser.add_argument(
        "--input",
        default="data/MOT20/tracking_300_frames",
        help="Thư mục sequence MOT (chứa img1/) hoặc thư mục chứa trực tiếp các file ảnh.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Đường dẫn file video .mp4 đầu ra (mặc định lưu data/MOT20/videos/<ten_seq>.mp4).",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="FPS của video đầu ra (mặc định đọc từ seqinfo.ini hoặc 25).",
    )
    parser.add_argument("--crf", type=int, default=18, help="Chất lượng H.264 CRF khi dùng ffmpeg (mặc định 18).")
    parser.add_argument("--preset", default="fast", help="Preset nén x264 của ffmpeg (mặc định fast).")
    args = parser.parse_args()

    input_dir = os.path.normpath(args.input)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục đầu vào: {input_dir}")

    img_paths, is_mot_seq = collect_images(input_dir)
    if not img_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh nào trong: {input_dir}")

    first = cv2.imread(img_paths[0])
    if first is None:
        raise RuntimeError(f"Không thể đọc ảnh đầu tiên: {img_paths[0]}")
    height, width = first.shape[:2]

    fps = args.fps
    if fps is None:
        fps = read_seqinfo_fps(input_dir) if is_mot_seq else None
    if fps is None or fps <= 0:
        fps = 25.0

    if args.output:
        output_path = args.output
    else:
        seq_name = os.path.basename(input_dir)
        output_path = os.path.join("data", "MOT20", "videos", f"{seq_name}.mp4")

    print(f"🎬 Chuyển {len(img_paths)} ảnh ({width}x{height} @ {fps:g} FPS) -> {output_path}")
    used_ffmpeg = encode_with_ffmpeg(img_paths, output_path, fps, args.crf, args.preset, width, height)
    if not used_ffmpeg:
        print("⚠️ Không tìm thấy ffmpeg, chuyển sang dùng cv2.VideoWriter (mp4v).")
        encode_with_opencv(img_paths, output_path, fps, width, height)

    print(f"✅ Hoàn tất: {output_path}")


if __name__ == "__main__":
    main()
