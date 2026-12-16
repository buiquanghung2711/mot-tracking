from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch


class optical_flow:
    """Zero-copy GPU NVIDIA Optical Flow 2.0 + Two-Stage ByteTrack tracker."""

    def __init__(
        self,
        max_lost: int = 30,
        iou_threshold: float = 0.3,
        high_conf: float = 0.3,
        low_conf: float = 0.1,
        perf_preset: int = 20,
        output_grid_size: int = 4,
    ) -> None:
        if max_lost < 0:
            raise ValueError(f"max_lost must be >= 0, got {max_lost}")
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")
        if not 0.0 <= low_conf <= high_conf <= 1.0:
            raise ValueError(f"Invalid confidence thresholds: low={low_conf}, high={high_conf}")

        nvof_api = self._resolve_nvof_api()
        if nvof_api is None or not hasattr(cv2, "cuda") or cv2.cuda.getCudaEnabledDeviceCount() < 1:
            raise RuntimeError(
                "NVOF requires custom-built OpenCV with CUDA, opencv_contrib cudaoptflow, "
                "and NVIDIA Optical Flow SDK support"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA is required for zero-copy DLPack optical flow")

        self.max_lost = int(max_lost)
        self.iou_threshold = float(iou_threshold)
        self.high_conf = float(high_conf)
        self.low_conf = float(low_conf)
        self.backend = "nvof"

        self._perf_preset = int(perf_preset)
        self._output_grid_size = int(output_grid_size)
        self._nvof_api = nvof_api
        self._nvof: Any = None
        self._nvof_size: tuple[int, int] | None = None
        self._nvof_grid = 4
        self._stream = cv2.cuda_Stream()
        self._gray_prev: cv2.cuda_GpuMat | None = None
        self._gray_curr: cv2.cuda_GpuMat | None = None
        self._has_prev = False

        # Sample a 5x5 grid inside the central 60% of each box to reduce background bleed
        rel = torch.linspace(0.2, 0.8, 5, device="cuda", dtype=torch.float32)
        ry, rx = torch.meshgrid(rel, rel, indexing="ij")
        self._rx = rx.reshape(1, -1)
        self._ry = ry.reshape(1, -1)

        self.track: list[dict[str, Any]] = []
        self.next_id = 1

    @staticmethod
    def _resolve_nvof_api() -> Any:
        api = getattr(cv2, "cuda_NvidiaOpticalFlow_2_0", None)
        if api is None and hasattr(cv2, "cuda"):
            api = getattr(cv2.cuda, "NvidiaOpticalFlow_2_0", None)
        return api

    def _to_gpu_gray(self, gpu_frame: cv2.cuda_GpuMat) -> None:
        if not isinstance(gpu_frame, cv2.cuda_GpuMat):
            raise TypeError(f"Expected cv2.cuda_GpuMat from Preprocessor, got {type(gpu_frame).__name__}")
        if gpu_frame.empty():
            raise ValueError("Received empty cv2.cuda_GpuMat")

        w, h = gpu_frame.size()
        if self._nvof is None:
            self._nvof = self._nvof_api.create(
                (w, h), perfPreset=self._perf_preset, outputGridSize=self._output_grid_size
            )
            self._nvof_size = (w, h)
            self._nvof_grid = max(1, int(self._nvof.getGridSize()))
            self._gray_prev = cv2.cuda_GpuMat(h, w, cv2.CV_8UC1)
            self._gray_curr = cv2.cuda_GpuMat(h, w, cv2.CV_8UC1)
        elif (w, h) != self._nvof_size:
            raise ValueError(f"Frame dimensions changed from {self._nvof_size} to {(w, h)}")

        ch = gpu_frame.channels()
        if ch == 3:
            self._gray_curr = cv2.cuda.cvtColor(
                gpu_frame, cv2.COLOR_BGR2GRAY, dst=self._gray_curr, stream=self._stream
            )
        elif ch == 4:
            self._gray_curr = cv2.cuda.cvtColor(
                gpu_frame, cv2.COLOR_BGRA2GRAY, dst=self._gray_curr, stream=self._stream
            )
        elif ch == 1:
            gpu_frame.copyTo(self._gray_curr, self._stream)
        else:
            raise ValueError(f"Unsupported channel count {ch}; expected 1, 3, or 4")

        self._stream.waitForCompletion()

    def _init_tracker(self, det: np.ndarray) -> None:
        bbox = [float(det[0]), float(det[1]), float(det[2]), float(det[3])]
        score = float(det[4]) if len(det) > 4 else 1.0
        self.track.append({
            "id": self.next_id,
            "bbox": bbox,
            "score": score,
            "lost": 0,
        })
        self.next_id += 1

    def _predict_flow_nvof(self, is_keyframe: bool = True) -> None:
        if not self.track:
            return
        assert self._nvof is not None and self._nvof_size is not None

        vec_gpu, _ = self._nvof.calc(self._gray_prev, self._gray_curr, None)
        # Zero-copy view of S10.5 fixed-point vectors in VRAM; only (T, 2) shifts return to CPU
        flow_s10_5 = torch.from_dlpack(vec_gpu)
        gh, gw = flow_s10_5.shape[:2]

        w, h = self._nvof_size
        boxes = np.asarray([t["bbox"][:4] for t in self.track], dtype=np.float32)
        boxes[:, 0] = np.clip(boxes[:, 0], 0.0, float(w))
        boxes[:, 1] = np.clip(boxes[:, 1], 0.0, float(h))
        boxes[:, 2] = np.clip(boxes[:, 2], boxes[:, 0], float(w))
        boxes[:, 3] = np.clip(boxes[:, 3], boxes[:, 1], float(h))

        tb = torch.as_tensor(boxes, device="cuda", dtype=torch.float32)
        xs = ((tb[:, 0:1] + (tb[:, 2:3] - tb[:, 0:1]) * self._rx) / self._nvof_grid).long().clamp_(0, gw - 1)
        ys = ((tb[:, 1:2] + (tb[:, 3:4] - tb[:, 1:2]) * self._ry) / self._nvof_grid).long().clamp_(0, gh - 1)
        shifts = flow_s10_5[ys, xs].median(dim=1).values.float().div_(32.0).cpu().numpy()

        kept = []
        for t, (dx, dy) in zip(self.track, shifts.tolist()):
            flow_ok = bool(np.isfinite(dx) and np.isfinite(dy))
            if flow_ok:
                x1, y1, x2, y2 = t["bbox"]
                t["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]

            if is_keyframe or not flow_ok:
                t["lost"] += 1

            if t["lost"] <= self.max_lost:
                kept.append(t)

        self.track = kept

    def _associate(
        self,
        tracks: list[dict[str, Any]],
        detections: np.ndarray,
        iou_thresh: float | None = None,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(tracks)))

        thresh = self.iou_threshold if iou_thresh is None else iou_thresh
        t_boxes = np.asarray([t["bbox"][:4] for t in tracks], dtype=np.float32)[:, None, :]
        d_boxes = np.asarray(detections, dtype=np.float32)[:, :4][None, :, :]

        inter_wh = np.maximum(
            0.0,
            np.minimum(t_boxes[..., 2:], d_boxes[..., 2:]) - np.maximum(t_boxes[..., :2], d_boxes[..., :2]),
        )
        inter = inter_wh[..., 0] * inter_wh[..., 1]
        area_t = (t_boxes[..., 2] - t_boxes[..., 0]) * (t_boxes[..., 3] - t_boxes[..., 1])
        area_d = (d_boxes[..., 2] - d_boxes[..., 0]) * (d_boxes[..., 3] - d_boxes[..., 1])
        union = area_t + area_d - inter
        iou_matrix = np.where(union > 0, inter / union, 0.0)

        track_ind, det_ind = linear_sum_assignment(1.0 - iou_matrix)

        matched: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        for t_idx, d_idx in zip(track_ind.tolist(), det_ind.tolist()):
            if iou_matrix[t_idx, d_idx] >= thresh:
                matched.append((t_idx, d_idx))
                unmatched_tracks.remove(t_idx)
                unmatched_dets.remove(d_idx)

        return matched, list(unmatched_dets), list(unmatched_tracks)

    @staticmethod
    def _update_matched_track(track: dict[str, Any], det: np.ndarray) -> None:
        track["bbox"] = [float(det[0]), float(det[1]), float(det[2]), float(det[3])]
        if len(det) > 4:
            track["score"] = float(det[4])
        track["lost"] = 0

    def update(self, gpu_frame: cv2.cuda_GpuMat, dets: Any = None) -> list[dict[str, Any]]:
        self._to_gpu_gray(gpu_frame)

        # Intermediate frame (Keyframe Scheduling): slide tracks with NVOF only
        if dets is None:
            if self._has_prev:
                self._predict_flow_nvof(is_keyframe=False)
            self._gray_prev, self._gray_curr = self._gray_curr, self._gray_prev
            self._has_prev = True
            return self.track

        dets_arr = np.asarray(dets, dtype=np.float32)
        if len(dets_arr) > 0 and dets_arr.ndim == 2 and dets_arr.shape[1] >= 5:
            high_dets = dets_arr[dets_arr[:, 4] >= self.high_conf]
            low_dets = dets_arr[(dets_arr[:, 4] >= self.low_conf) & (dets_arr[:, 4] < self.high_conf)]
        else:
            high_dets = dets_arr if len(dets_arr) > 0 else np.empty((0, 5), dtype=np.float32)
            low_dets = np.empty((0, 5), dtype=np.float32)

        if not self._has_prev:
            for det in high_dets:
                self._init_tracker(det)
            self._gray_prev, self._gray_curr = self._gray_curr, self._gray_prev
            self._has_prev = True
            return self.track

        self._predict_flow_nvof(is_keyframe=True)

        # Stage 1 (ByteTrack): match all tracks against high-confidence detections
        matched_1, unmatched_high_dets, unmatched_tracks_1 = self._associate(self.track, high_dets)
        for t_idx, d_idx in matched_1:
            self._update_matched_track(self.track[t_idx], high_dets[d_idx])

        # Stage 2 (ByteTrack): rescue remaining tracks with low-confidence detections
        if len(low_dets) > 0 and unmatched_tracks_1:
            candidate_tracks = [self.track[i] for i in unmatched_tracks_1]
            matched_2, _, _ = self._associate(candidate_tracks, low_dets)
            for cand_idx, d_idx in matched_2:
                self._update_matched_track(self.track[unmatched_tracks_1[cand_idx]], low_dets[d_idx])

        # Initialize new tracks only from unmatched high-confidence detections
        for d_idx in unmatched_high_dets:
            self._init_tracker(high_dets[d_idx])

        self._gray_prev, self._gray_curr = self._gray_curr, self._gray_prev
        return self.track

    def close(self) -> None:
        if self._nvof is not None:
            try:
                self._nvof.collectGarbage()
            except Exception:
                pass
            self._nvof = None
        self._nvof_size = None
        self._gray_prev = None
        self._gray_curr = None
        self._has_prev = False

    def reset(self) -> None:
        self.close()
        self.track = []
        self.next_id = 1

    def __enter__(self) -> "optical_flow":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
