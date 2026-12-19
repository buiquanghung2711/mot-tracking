import cv2
import numpy as np
from ultralytics import YOLO


class detector:
    def __init__(self, model_path="weights/yolov8n_fp16.engine"):
        self.model = YOLO(model_path, task="detect")

    def detect(self, frame, conf=0.1, classes=None):
        # shortcut: download on keyframe until YOLO accepts GPU tensor directly
        if hasattr(cv2, "cuda") and isinstance(frame, cv2.cuda_GpuMat):
            frame = frame.download()
        for r in self.model(frame, conf=conf, classes=classes, verbose=False):
            boxes = getattr(r, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                scores = boxes.conf.cpu().numpy()[:, None]
                return np.hstack((xyxy, scores)).astype(np.float32)
        return np.empty((0, 5), dtype=np.float32)





