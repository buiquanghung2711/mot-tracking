import cv2
import numpy as np
import torch
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO


class SahiYOLODetector:
    def __init__(self, model_path="weights/yolov8n_fp16.engine", slice_height=640, slice_width=640, overlap_ratio=0.2, device=None):
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        self.slice_height = slice_height
        self.slice_width = slice_width
        self.overlap_ratio = overlap_ratio
        yolo_model = YOLO(model_path, task="detect")
        if model_path.endswith(".engine"):
            yolo_model.to = lambda *args, **kwargs: yolo_model
        self.model = AutoDetectionModel.from_pretrained(
            model_type="yolov8",
            model=yolo_model,
            confidence_threshold=0.25,
            device=device,
        )

    def detect(self, frame, conf=0.1, classes=None):
        # shortcut: SAHI requires CPU/PIL input; runs on keyframes only
        if hasattr(cv2, "cuda") and isinstance(frame, cv2.cuda_GpuMat):
            frame = frame.download()
        self.model.confidence_threshold = conf
        result = get_sliced_prediction(
            frame,
            self.model,
            slice_height=self.slice_height,
            slice_width=self.slice_width,
            overlap_height_ratio=self.overlap_ratio,
            overlap_width_ratio=self.overlap_ratio,
            perform_standard_pred=False,
            verbose=0,
        )
        allowed = {classes} if isinstance(classes, int) else (set(classes) if classes is not None else None)
        boxes = [
            [*obj.bbox.to_xyxy(), obj.score.value]
            for obj in result.object_prediction_list
            if allowed is None or obj.category.id in allowed
        ]
        return np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 5), dtype=np.float32)
