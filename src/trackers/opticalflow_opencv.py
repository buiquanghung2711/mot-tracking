import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


class optical_flow:
    def __init__(
        self,
        max_lost=30,
        min_points=4,
        max_points=15,
        iou_threshold=0.3,
        high_conf=0.3,
        low_conf=0.1,
        backend="nvof",
    ):
        self.max_lost = max_lost
        self.min_points = min_points
        self.max_points = max_points
        self.iou_threshold = iou_threshold
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.track = []
        self.next_id = 1
        self.prev_gray = None
        self.criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)

        self.backend = self._resolve_backend(backend)
        self._nvof = None
        self._nvof_size = None
        self._nvof_grid = 4
        self._cuda_lk = None
        self._gpu_bgr = None
        self._gpu_pts = None
        self._gpu_next_pts = None
        self._prev_gpu_gray = None

        if self.backend in ("nvof", "cuda_klt"):
            self._gpu_bgr = cv2.cuda.GpuMat()
        if self.backend == "cuda_klt":
            self._cuda_lk = cv2.cuda.SparsePyrLKOpticalFlow.create(
                winSize=(15, 15), maxLevel=2, iters=10
            )
            self._gpu_pts = cv2.cuda.GpuMat()
            self._gpu_next_pts = cv2.cuda.GpuMat()

    @staticmethod
    def _has_cuda():
        return (
            hasattr(cv2, "cuda")
            and hasattr(cv2.cuda, "getCudaEnabledDeviceCount")
            and cv2.cuda.getCudaEnabledDeviceCount() > 0
        )

    def _resolve_backend(self, requested):
        has_cuda = self._has_cuda()
        has_nvof = has_cuda and hasattr(cv2.cuda, "NvidiaOpticalFlow_2_0")
        has_cuda_klt = has_cuda and hasattr(cv2.cuda, "SparsePyrLKOpticalFlow")

        if requested == "nvof":
            if has_nvof:
                return "nvof"
            return "cuda_klt" if has_cuda_klt else "cpu"
        if requested == "cuda_klt":
            return "cuda_klt" if has_cuda_klt else "cpu"
        return "cpu"

    def _ensure_nvof(self, width, height):
        if self._nvof is not None and self._nvof_size == (width, height):
            return True
        if self._nvof is not None:
            try:
                self._nvof.collectGarbage()
            except Exception:
                pass
            self._nvof = None

        try:
            # perfPreset=20 (NV_OF_PERF_LEVEL_FAST), outputGridSize=4 (~1.6 ms/frame trên RTX A1000)
            self._nvof = cv2.cuda.NvidiaOpticalFlow_2_0.create(
                (width, height), perfPreset=20, outputGridSize=4
            )
            self._nvof_size = (width, height)
            self._nvof_grid = max(1, self._nvof.getGridSize())
            return True
        except Exception as exc:
            print(f"⚠️ Không thể khởi tạo NVOF 2.0 ({exc}), chuyển sang cuda_klt/cpu.")
            self._nvof = None
            self._nvof_size = None
            if hasattr(cv2.cuda, "SparsePyrLKOpticalFlow"):
                self.backend = "cuda_klt"
                self._cuda_lk = cv2.cuda.SparsePyrLKOpticalFlow.create(
                    winSize=(15, 15), maxLevel=2, iters=10
                )
                self._gpu_pts = cv2.cuda.GpuMat()
                self._gpu_next_pts = cv2.cuda.GpuMat()
            else:
                self.backend = "cpu"
            return False

    def _extract_features(self, gray, bbox):
        h, w = gray.shape[:2]
        x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
        x2, y2 = min(w, int(bbox[2])), min(h, int(bbox[3]))
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 2), dtype=np.float32)

        points = cv2.goodFeaturesToTrack(
            gray[y1:y2, x1:x2],
            maxCorners=self.max_points,
            qualityLevel=0.01,
            minDistance=5,
        )
        if points is None:
            return np.empty((0, 2), dtype=np.float32)

        points = points.reshape(-1, 2).astype(np.float32)
        points[:, 0] += x1
        points[:, 1] += y1
        return points

    def _init_tracker(self, gray, det):
        bbox, score = det[:4], (float(det[4]) if len(det) > 4 else 1.0)
        pts = None if self.backend == "nvof" else self._extract_features(gray, bbox)
        self.track.append({
            "id": self.next_id,
            "bbox": bbox,
            "score": score,
            "points": pts,
            "lost": 0,
        })
        self.next_id += 1

    def _predict_flow_nvof(self, prev_gpu_gray, curr_gpu_gray, is_keyframe=True):
        if not self.track:
            return

        assert self._nvof is not None
        vec, _ = self._nvof.calc(prev_gpu_gray, curr_gpu_gray, None)
        flow_gpu = self._nvof.convertToFloat(vec, None)
        flow = flow_gpu.download()
        gh, gw = flow.shape[:2]
        grid = self._nvof_grid

        kept = []
        for t in self.track:
            x1, y1, x2, y2 = float(t["bbox"][0]), float(t["bbox"][1]), float(t["bbox"][2]), float(t["bbox"][3])
            gx1 = max(0, min(gw - 1, int(x1 // grid)))
            gy1 = max(0, min(gh - 1, int(y1 // grid)))
            gx2 = min(gw, max(gx1 + 1, int(np.ceil(x2 / grid))))
            gy2 = min(gh, max(gy1 + 1, int(np.ceil(y2 / grid))))

            # Ưu tiên vùng trung tâm (~60% bbox) để giảm nhiễu nền ở biên bbox
            if (gx2 - gx1) >= 4 and (gy2 - gy1) >= 4:
                mx = (gx2 - gx1) // 5
                my = (gy2 - gy1) // 5
                patch = flow[gy1 + my : gy2 - my, gx1 + mx : gx2 - mx]
            else:
                patch = flow[gy1:gy2, gx1:gx2]

            vecs = patch.reshape(-1, 2)
            valid = vecs[np.isfinite(vecs).all(axis=1)]
            flow_ok = False
            if len(valid) > 0:
                dx, dy = np.median(valid, axis=0)
                dx_f, dy_f = float(dx), float(dy)
                t["bbox"] = [x1 + dx_f, y1 + dy_f, x2 + dx_f, y2 + dy_f]
                flow_ok = True

            if is_keyframe or not flow_ok:
                t["lost"] += 1

            if t["lost"] <= self.max_lost:
                kept.append(t)

        self.track = kept

    def _predict_flow_klt(self, prev_img, curr_img, curr_gray_cpu, use_cuda=False, is_keyframe=True):
        """Batch hoá KLT Optical Flow trên GPU (cuda_klt) hoặc CPU."""
        if not self.track:
            return

        counts = [len(t["points"]) if t["points"] is not None else 0 for t in self.track]
        total_pts = sum(counts)

        if total_pts > 0:
            all_pts = np.vstack(
                [t["points"] for t in self.track if t["points"] is not None and len(t["points"]) > 0]
            ).astype(np.float32)

            if use_cuda and self._cuda_lk is not None and self._gpu_pts is not None and self._gpu_next_pts is not None:
                self._gpu_pts.upload(all_pts.reshape(1, -1, 2))
                g_next, g_status, _ = self._cuda_lk.calc(prev_img, curr_img, self._gpu_pts, self._gpu_next_pts)
                new_all_pts = g_next.download().reshape(-1, 2)
                status_flat = g_status.download().ravel() == 1
            else:
                new_all_pts, status_all, _ = cv2.calcOpticalFlowPyrLK(
                    prev_img,
                    curr_img,
                    all_pts,
                    np.empty_like(all_pts),
                    winSize=(15, 15),
                    maxLevel=2,
                    criteria=self.criteria,
                )
                status_flat = status_all.ravel() == 1
        else:
            all_pts = new_all_pts = np.empty((0, 2), dtype=np.float32)
            status_flat = np.empty(0, dtype=bool)

        kept = []
        offset = 0
        for t, cnt in zip(self.track, counts):
            flow_ok = False
            if cnt > 0:
                end = offset + cnt
                mask = status_flat[offset:end]
                valid_old = all_pts[offset:end][mask].reshape(-1, 2)
                valid_new = new_all_pts[offset:end][mask].reshape(-1, 2)
                offset = end

                if len(valid_new) >= self.min_points:
                    dx, dy = np.median(valid_new - valid_old, axis=0)
                    x1, y1, x2, y2 = t["bbox"]
                    t["bbox"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
                    t["points"] = valid_new
                    flow_ok = True

            if is_keyframe or not flow_ok:
                t["lost"] += 1
            elif len(t["points"]) < self.min_points:
                t["points"] = self._extract_features(curr_gray_cpu, t["bbox"])

            if t["lost"] <= self.max_lost:
                kept.append(t)

        self.track = kept

    def _associate(self, tracks, detections, iou_thresh=None):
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

        matched = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(detections)))

        for t_idx, d_idx in zip(track_ind.tolist(), det_ind.tolist()):
            if iou_matrix[t_idx, d_idx] >= thresh:
                matched.append((t_idx, d_idx))
                unmatched_tracks.remove(t_idx)
                unmatched_dets.remove(d_idx)

        return matched, list(unmatched_dets), list(unmatched_tracks)

    def _update_matched_track(self, track, det, curr_gray):
        bbox = det[:4]
        track["bbox"] = bbox
        if len(det) > 4:
            track["score"] = float(det[4])
        track["lost"] = 0

        if self.backend == "nvof":
            track["points"] = None
            return

        # Lazy Re-seeding: lọc điểm còn nằm trong bbox mới, chỉ trích xuất lại khi < min_points
        pts = track["points"]
        if pts is not None and len(pts) > 0:
            in_box = (pts[:, 0] >= bbox[0]) & (pts[:, 0] <= bbox[2]) & (pts[:, 1] >= bbox[1]) & (pts[:, 1] <= bbox[3])
            pts = pts[in_box]
        if pts is None or len(pts) < self.min_points:
            pts = self._extract_features(curr_gray, bbox)
        track["points"] = pts

    def update(self, frame, dets=None):
        h, w = frame.shape[:2]
        curr_gpu_gray = None
        curr_gray = None

        if self.backend == "nvof":
            if self._ensure_nvof(w, h) and self._gpu_bgr is not None:
                self._gpu_bgr.upload(frame)
                curr_gpu_gray = cv2.cuda.cvtColor(self._gpu_bgr, cv2.COLOR_BGR2GRAY)

        if self.backend == "cuda_klt" and self._gpu_bgr is not None:
            self._gpu_bgr.upload(frame)
            curr_gpu_gray = cv2.cuda.cvtColor(self._gpu_bgr, cv2.COLOR_BGR2GRAY)
            if dets is not None or any(
                t["points"] is None or len(t["points"]) < self.min_points for t in self.track
            ):
                curr_gray = curr_gpu_gray.download()
        elif self.backend == "cpu":
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Intermediate frame (Keyframe Scheduling): chỉ trượt bằng Optical Flow
        if dets is None:
            if self.backend == "nvof":
                if self._prev_gpu_gray is not None and curr_gpu_gray is not None:
                    self._predict_flow_nvof(self._prev_gpu_gray, curr_gpu_gray, is_keyframe=False)
                self._prev_gpu_gray = curr_gpu_gray
            elif self.backend == "cuda_klt":
                if self._prev_gpu_gray is not None and curr_gpu_gray is not None:
                    self._predict_flow_klt(
                        self._prev_gpu_gray, curr_gpu_gray, curr_gray, use_cuda=True, is_keyframe=False
                    )
                self._prev_gpu_gray = curr_gpu_gray
            else:
                if self.prev_gray is not None:
                    self._predict_flow_klt(
                        self.prev_gray, curr_gray, curr_gray, use_cuda=False, is_keyframe=False
                    )
                self.prev_gray = curr_gray
            return self.track

        dets_arr = np.asarray(dets, dtype=np.float32)
        if len(dets_arr) > 0 and dets_arr.shape[1] >= 5:
            high_dets = dets_arr[dets_arr[:, 4] >= self.high_conf]
            low_dets = dets_arr[(dets_arr[:, 4] >= self.low_conf) & (dets_arr[:, 4] < self.high_conf)]
        else:
            high_dets = dets_arr
            low_dets = np.empty((0, 4), dtype=np.float32)

        first_frame = (self._prev_gpu_gray is None) if self.backend in ("nvof", "cuda_klt") else (self.prev_gray is None)
        if first_frame:
            for det in high_dets:
                self._init_tracker(curr_gray, det)
            self._prev_gpu_gray = curr_gpu_gray
            self.prev_gray = curr_gray
            return self.track

        if self.backend == "nvof" and self._prev_gpu_gray is not None and curr_gpu_gray is not None:
            self._predict_flow_nvof(self._prev_gpu_gray, curr_gpu_gray, is_keyframe=True)
        elif self.backend == "cuda_klt" and self._prev_gpu_gray is not None and curr_gpu_gray is not None:
            self._predict_flow_klt(
                self._prev_gpu_gray, curr_gpu_gray, curr_gray, use_cuda=True, is_keyframe=True
            )
        elif self.prev_gray is not None:
            self._predict_flow_klt(self.prev_gray, curr_gray, curr_gray, use_cuda=False, is_keyframe=True)

        # Stage 1 (ByteTrack): Ghép toàn bộ track với detections điểm tin cậy cao (high_dets)
        matched_1, unmatched_high_dets, unmatched_tracks_1 = self._associate(self.track, high_dets)
        for t_idx, d_idx in matched_1:
            self._update_matched_track(self.track[t_idx], high_dets[d_idx], curr_gray)

        # Stage 2 (ByteTrack): Cứu các track chưa khớp bằng detections điểm thấp (low_dets)
        if len(low_dets) > 0 and unmatched_tracks_1:
            candidate_tracks = [self.track[i] for i in unmatched_tracks_1]
            matched_2, _, _ = self._associate(candidate_tracks, low_dets)
            for cand_idx, d_idx in matched_2:
                real_t_idx = unmatched_tracks_1[cand_idx]
                self._update_matched_track(self.track[real_t_idx], low_dets[d_idx], curr_gray)

        # Chỉ khởi tạo track mới từ unmatched high-confidence detections (tránh tăng FP)
        for d_idx in unmatched_high_dets:
            self._init_tracker(curr_gray, high_dets[d_idx])

        self._prev_gpu_gray = curr_gpu_gray
        self.prev_gray = curr_gray
        return self.track

    def close(self):
        if self._nvof is not None:
            try:
                self._nvof.collectGarbage()
            except Exception:
                pass
            self._nvof = None
        self._nvof_size = None
        self._prev_gpu_gray = None

    def reset(self):
        self.close()
        self.track = []
        self.next_id = 1
        self.prev_gray = None
