import argparse
import os
import shutil
from ultralytics import YOLO


def export_tensorrt(
    model_path="weights/yolov8n.pt",
    imgsz=640,
    quantize=16,
    batch=12,
    dynamic=True,
    workspace=2.0,
    data="coco8.yaml",
    nms=False,
    keep_onnx=False,
):
    """Xuất mô hình YOLO sang TensorRT .engine tối ưu cho nhúng (FP16/INT8/FP32, dynamic batch)."""
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    stem = os.path.splitext(model_path)[0]
    precision_tag = {8: "int8", 16: "fp16", 32: "fp32"}[quantize]
    target_engine = f"{stem}_{precision_tag}.engine"

    print(f"🚀 Đang nạp model: {model_path}...")
    model = YOLO(model_path)

    export_kwargs = dict(
        format="engine",
        imgsz=imgsz,
        batch=batch,
        dynamic=dynamic,
        workspace=workspace,
        simplify=True,
        device=0,
        quantize=None if quantize == 32 else quantize,
    )
    if quantize == 8:
        export_kwargs["data"] = data
    if nms:
        export_kwargs["nms"] = True

    print(
        f"⚡ Đang biên dịch TensorRT ({precision_tag.upper()} | imgsz={imgsz} | "
        f"batch={batch} | dynamic={dynamic} | workspace={workspace}GB)..."
    )
    exported_path = str(model.export(**export_kwargs))
    if os.path.abspath(exported_path) != os.path.abspath(target_engine):
        shutil.move(exported_path, target_engine)

    if not keep_onnx:
        for onnx_file in (f"{stem}.onnx", f"{stem}.fp16.onnx", f"{stem}.int8.onnx"):
            if os.path.exists(onnx_file):
                os.remove(onnx_file)

    size_mb = os.path.getsize(target_engine) / (1024 * 1024)
    print(f"✅ Hoàn tất! Đã lưu {target_engine} ({size_mb:.1f} MB)")
    return target_engine


def main():
    parser = argparse.ArgumentParser(description="Export YOLO sang TensorRT .engine tối ưu cho thiết bị nhúng.")
    parser.add_argument("--model", default="weights/yolov8n.pt", help="Đường dẫn/tên model .pt (mặc định: weights/yolov8n.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào (mặc định: 640)")
    parser.add_argument("--quantize", type=int, choices=[8, 16, 32], default=16, help="Độ chính xác: 8 (INT8), 16 (FP16), 32 (FP32)")
    parser.add_argument("--batch", type=int, default=12, help="Batch tối ưu cho dynamic profile (mặc định: 12)")
    parser.add_argument("--static", action="store_true", help="Xuất shape tĩnh thay vì dynamic batch/size")
    parser.add_argument("--workspace", type=float, default=2.0, help="Giới hạn workspace GB cho TensorRT (mặc định: 2.0)")
    parser.add_argument("--data", default="coco8.yaml", help="Dataset calibration khi xuất INT8 (--quantize 8)")
    parser.add_argument("--nms", action="store_true", help="Gộp EfficientNMS vào TensorRT engine")
    parser.add_argument("--keep-onnx", action="store_true", help="Giữ lại file .onnx trung gian sau khi export")
    args = parser.parse_args()

    export_tensorrt(
        model_path=args.model,
        imgsz=args.imgsz,
        quantize=args.quantize,
        batch=args.batch,
        dynamic=not args.static,
        workspace=args.workspace,
        data=args.data,
        nms=args.nms,
        keep_onnx=args.keep_onnx,
    )


if __name__ == "__main__":
    main()
