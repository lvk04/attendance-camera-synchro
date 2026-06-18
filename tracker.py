import logging
import time
import cv2

# Import torch FIRST so its DLL definitions take priority in memory
import torch
import torchreid
from ultralytics import YOLO
import faiss  
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PersonTracker:
    def __init__(
        self,
        model_path="yolo11s.pt",
        reid_weights="osnet_x1_0_msmt17.pth",
        tracker_config="custom_tracker.yaml",
        sim_threshold=0.65,
        occlusion_iou_threshold=0.35,
        stability_frames=3,
        reid_top_k=3,
        track_ttl=30,
        ema_alpha=0.1,
        unnamed_emb_ttl=900,
        max_slots=100,
    ):
        self.model = YOLO(model_path, task="detect")
        self.tracker_config = tracker_config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # ===== LOAD OSNET =====
        self.reid_model = torchreid.models.build_model(
            name="osnet_x1_0", num_classes=1000, pretrained=False
        )
        torchreid.utils.load_pretrained_weights(self.reid_model, reid_weights)
        self.reid_model.to(self.device)
        self.reid_model.eval()
        self.reid_model = self.reid_model.float()

        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

        # ===== FAISS & REID LOGIC =====
        self.dim = 512
        self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))
        self.embeddings: dict[int, np.ndarray] = {}
        self.next_global_id = 0

        # --- Tunable thresholds (all now constructor params) ---
        self.SIM_THRESHOLD = sim_threshold
        self.OCCLUSION_IOU_THRESHOLD = occlusion_iou_threshold
        self.STABILITY_FRAMES = stability_frames
        self.REID_TOP_K = reid_top_k
        self.EMA_ALPHA = ema_alpha

        self.trackid_to_global: dict[int, int] = {}

        # FIX 4: track_history also records the last frame a track was seen
        # so stale entries can be evicted after track_ttl missed frames.
        self.track_history: dict[int, int] = {}       # track_id -> stable frame count
        self.track_last_seen: dict[int, int] = {}     # track_id -> frame index
        self.track_last_position: dict[int, tuple[int, int]] = {}  # track_id -> last known (x, y)
        self.TRACK_TTL = track_ttl
        self.UNNAMED_EMBEDDING_TTL = unnamed_emb_ttl
        self.global_id_last_frame: dict[int, int] = {}

        # Door polygon — if a tracked person's last known position is inside this
        # area when they go stale, the linked identity is removed (exited via door).
        self.DOOR_POLYGON = np.array([(430, 0), (530, 0), (510, 230), (430, 160)], dtype=np.int32)

        # ROI zone — person must enter this to trigger identity link
        self.ROI = (400, 50, 560, 350)  # (x1, y1, x2, y2)

        # Multi-target tracking state
        # pending_targets: FIFO queue of names from attendance signals, waiting for ROI entry
        # _linked_targets: global_id -> name mapping for people who have entered ROI
        self.pending_targets: list[str] = []
        self._linked_targets: dict[int, str] = {}
        self._name_to_global_id: dict[str, int] = {}
        self.pending_capture: dict[str, int] = {}
        self.last_slot_capture_time: dict[str, float] = {}
        self.SLOT_CAPTURE_INTERVAL = 5.0
        self.roi_entry_frames: dict[int, int] = {}
        self.ROI_ENTRY_STABILITY = 3
        self.next_slot_id = -1
        self.slot_faiss_id_to_name: dict[int, str] = {}
        self.MAX_SLOTS = max_slots

        self.frame_idx = 0

        self.COLOR_PALETTE = np.array([
            (255, 50, 50), (50, 255, 50), (50, 50, 255),
            (255, 255, 50), (50, 255, 255), (255, 50, 255),
            (255, 150, 50), (150, 50, 255), (50, 150, 255), (150, 255, 50),
        ], dtype=np.uint8)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _in_roi(self, point: tuple[int, int]) -> bool:
        x, y = point
        rx1, ry1, rx2, ry2 = self.ROI
        return rx1 <= x <= rx2 and ry1 <= y <= ry2

    def _in_door_area(self, point: tuple[int, int]) -> bool:
        return cv2.pointPolygonTest(self.DOOR_POLYGON, point, False) >= 0

    def get_iou(self, boxA, boxB) -> float:
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0:
            return 0.0
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea)

    def get_embedding(self, frame, box) -> np.ndarray | None:
        x1, y1, x2, y2 = map(int, box)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            # FIX 10: warn instead of silently returning None
            logger.warning("Empty crop for box %s — skipping embedding.", box)
            return None

        img = cv2.resize(crop, (128, 256))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        img = np.transpose(img, (2, 0, 1))
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0).to(self.device)

        with torch.no_grad():
            feat = self.reid_model(img)
        if isinstance(feat, (list, tuple)):
            feat = feat[0]
        feat = feat.view(feat.size(0), -1)
        feat = feat / feat.norm(p=2, dim=1, keepdim=True)
        return feat.cpu().numpy().flatten().astype(np.float32)

    def _evict_stale_tracks(self):
        """Remove track IDs that haven't been seen for TRACK_TTL frames.
        If the track's last known position was inside the door polygon,
        unlink its global_id from _linked_targets (person exited via door)."""
        stale = [
            t_id
            for t_id, last in self.track_last_seen.items()
            if self.frame_idx - last > self.TRACK_TTL
        ]
        for t_id in stale:
            pos = self.track_last_position.pop(t_id, None)
            gid = self.trackid_to_global.pop(t_id, None)
            if gid is not None and pos is not None and self._in_door_area(pos):
                name = self._linked_targets.pop(gid, None)
                if name is not None:
                    self._name_to_global_id.pop(name, None)
                    logger.info("TRACK REMOVED via door: '%s' (global_id=%d) at %s",
                                name, gid, pos)
            self.track_history.pop(t_id, None)
            self.track_last_seen.pop(t_id, None)

        self._evict_unnamed_embeddings()

    def _evict_unnamed_embeddings(self):
        """Remove embeddings for unnamed global_ids unseen for UNNAMED_EMBEDDING_TTL frames."""
        stale = [
            gid
            for gid, last_frame in self.global_id_last_frame.items()
            if gid not in self._linked_targets
            and self.frame_idx - last_frame > self.UNNAMED_EMBEDDING_TTL
        ]
        for gid in stale:
            self.embeddings.pop(gid, None)
            self.index.remove_ids(np.array([gid]))
            self.global_id_last_frame.pop(gid, None)
            dead_tracks = [t for t, g in self.trackid_to_global.items() if g == gid]
            for t in dead_tracks:
                self.trackid_to_global.pop(t, None)
                self.track_history.pop(t, None)
                self.track_last_seen.pop(t, None)
                self.track_last_position.pop(t, None)
            logger.info("UNNAMED EMBEDDING EVICTED: global_id=%d (unseen > UNNAMED_EMBEDDING_TTL frames)",
                        gid)

    def _capture_slot_embedding(self, name: str, emb: np.ndarray) -> bool:
        now = time.time()
        last = self.last_slot_capture_time.get(name, 0.0)
        if now - last < self.SLOT_CAPTURE_INTERVAL:
            logger.debug("SLOT CAPTURE DELAYED: '%s' — %.1fs < %.1fs interval",
                         name, now - last, self.SLOT_CAPTURE_INTERVAL)
            return False

        slot_id = self.next_slot_id
        self.next_slot_id -= 1
        self.slot_faiss_id_to_name[slot_id] = name
        self.index.add_with_ids(emb.reshape(1, -1), np.array([slot_id]))
        self.last_slot_capture_time[name] = now
        logger.info("SLOT CAPTURED: '%s' → slot_id=%d", name, slot_id)
        return True

        while len(self.slot_faiss_id_to_name) > self.MAX_SLOTS:
            oldest_id = max(self.slot_faiss_id_to_name.keys())
            old_name = self.slot_faiss_id_to_name.pop(oldest_id)
            self.index.remove_ids(np.array([oldest_id]))
            logger.info("SLOT EVICTED: slot_id=%d for '%s'", oldest_id, old_name)

    def _update_faiss_embedding(self, global_id: int, new_emb: np.ndarray):
        """EMA-update the stored embedding and replace the FAISS vector in-place."""
        old_emb = self.embeddings[global_id]
        updated = (1 - self.EMA_ALPHA) * old_emb + self.EMA_ALPHA * new_emb
        updated /= np.linalg.norm(updated) + 1e-6
        self.embeddings[global_id] = updated

        self.index.remove_ids(np.array([global_id]))
        self.index.add_with_ids(updated.reshape(1, -1), np.array([global_id]))

    def _match_or_register(self, emb: np.ndarray) -> tuple[int, bool]:
        """
        Search top-k and use majority-vote among matches above threshold.
        Returns (global_id, was_matched) where was_matched=True if found in gallery.
        """
        if self.index.ntotal == 0:
            gid = self.next_global_id
            self.next_global_id += 1
            self.embeddings[gid] = emb.copy()
            self.index.add_with_ids(emb.reshape(1, -1), np.array([gid]))
            return gid, False

        k = min(self.REID_TOP_K, self.index.ntotal)
        D, I = self.index.search(emb.reshape(1, -1), k)

        candidates: dict[int, list[float]] = {}
        for sim, gid in zip(D[0], I[0]):
            if gid != -1 and sim > self.SIM_THRESHOLD:
                candidates.setdefault(int(gid), []).append(sim)

        if candidates:
            best_gid = max(
                candidates,
                key=lambda g: (len(candidates[g]), sum(candidates[g]) / len(candidates[g])),
            )
            if best_gid < 0:
                name = self.slot_faiss_id_to_name.get(best_gid)
                if name is not None:
                    existing_gid = self._name_to_global_id.get(name)
                    if existing_gid is not None:
                        return existing_gid, True
                    new_gid = self.next_global_id
                    self.next_global_id += 1
                    self.embeddings[new_gid] = emb.copy()
                    self.index.add_with_ids(emb.reshape(1, -1), np.array([new_gid]))
                    return new_gid, True
            return best_gid, True

        gid = self.next_global_id
        self.next_global_id += 1
        self.embeddings[gid] = emb.copy()
        self.index.add_with_ids(emb.reshape(1, -1), np.array([gid]))
        return gid, False

    # ------------------------------------------------------------------
    # Main tracking loop
    # ------------------------------------------------------------------

    def track(self, source_url, imgsz=480, conf=0.3):
        results = self.model.track(
            source=source_url,
            conf=conf,
            imgsz=imgsz,
            stream=True,
            tracker=self.tracker_config,
            persist=True,
            classes=[0],
        )

        for r in results:
            self.frame_idx += 1
            frame = r.orig_img
            current_detections = []

            # FIX 4: clean up stale track state
            self._evict_stale_tracks()

            # FIX 3: build a confidence-sorted list so the most confident box
            # wins when two detections collide on the same global ID.
            assigned_in_frame: dict[int, float] = {}  # global_id -> winning score

            if r.boxes is not None and r.boxes.id is not None:
                data = r.boxes.data.cpu().numpy()

                # FIX 1: use explicit indexing instead of fragile unpacking
                all_boxes = data[:, :4]

                # FIX 3: sort by confidence descending so higher-conf box wins
                order = np.argsort(-data[:, 5])
                data = data[order]

                for row in data:
                    # FIX 1: safe explicit indexing
                    x1, y1, x2, y2 = row[:4]
                    track_id = int(row[4])
                    score = float(row[5])
                    box = [int(x1), int(y1), int(x2), int(y2)]

                    self.track_last_seen[track_id] = self.frame_idx
                    self.track_last_position[track_id] = (int((x1 + x2) / 2), int(y2))
                    global_id = None

                    if track_id in self.trackid_to_global:
                        global_id = self.trackid_to_global[track_id]

                        # FIX 8: opportunistically update the gallery embedding
                        emb = self.get_embedding(frame, box)
                        if emb is not None:
                            emb /= np.linalg.norm(emb) + 1e-6
                            self._update_faiss_embedding(global_id, emb)
                            self.global_id_last_frame[global_id] = self.frame_idx
                    else:
                        # Check occlusion with the configurable threshold (FIX 5)
                        is_occluded = any(
                            not np.array_equal(box, other.astype(int))
                            and self.get_iou(box, other) > self.OCCLUSION_IOU_THRESHOLD
                            for other in all_boxes
                        )

                        if not is_occluded:
                            self.track_history[track_id] = (
                                self.track_history.get(track_id, 0) + 1
                            )

                            if self.track_history[track_id] >= self.STABILITY_FRAMES:
                                emb = self.get_embedding(frame, box)
                                if emb is not None:
                                    emb /= np.linalg.norm(emb) + 1e-6
                                    best_gid, was_matched = self._match_or_register(emb)
                                    if was_matched:
                                        self._update_faiss_embedding(best_gid, emb)
                                        self.global_id_last_frame[best_gid] = self.frame_idx
                                    self.trackid_to_global[track_id] = best_gid
                                    self.global_id_last_frame[best_gid] = self.frame_idx
                                    global_id = best_gid

                    # FIX 3: highest-confidence box wins per global_id
                    if global_id is not None:
                        if global_id in assigned_in_frame:
                            if score <= assigned_in_frame[global_id]:
                                continue  # a better box already claimed this ID
                        assigned_in_frame[global_id] = score

                        base_point = (int((x1 + x2) / 2), int(y2))
                        center = (int((x1 + x2) / 2), int((y1 + y2) / 2))

                        # ═══════ ROI LINKING ═══════
                        if global_id not in self._linked_targets:
                            if self._in_roi(center):
                                self.roi_entry_frames[global_id] = self.roi_entry_frames.get(global_id, 0) + 1
                            else:
                                self.roi_entry_frames[global_id] = 0

                            if (self.pending_targets
                                    and self.roi_entry_frames.get(global_id, 0) >= self.ROI_ENTRY_STABILITY):
                                name = self.pending_targets[0]
                                old_gid = self._name_to_global_id.pop(name, None)
                                if old_gid is not None:
                                    del self._linked_targets[old_gid]
                                self.pending_targets.pop(0)
                                self._linked_targets[global_id] = name
                                self._name_to_global_id[name] = global_id
                                self.roi_entry_frames[global_id] = 0
                                logger.info("TRACK LINKED: '%s' → global_id=%d at ROI zone (stable)",
                                            name, global_id)
                                if emb is not None:
                                    self._capture_slot_embedding(name, emb)
                        # ═══════════════════════════

                        # Consume pending captures for already-linked targets
                        if emb is not None and global_id in self._linked_targets:
                            linked_name = self._linked_targets[global_id]
                            count = self.pending_capture.get(linked_name, 0)
                            if count > 0 and self._capture_slot_embedding(linked_name, emb):
                                self.pending_capture[linked_name] = count - 1

                        # Determine the display name (Use linked name if it exists, otherwise fallback to ID)
                        if global_id in self._linked_targets:
                            display_name = self._linked_targets[global_id]
                        else:
                            display_name = f"Unknown (ID {global_id})"
                        
                        # FIX: Now we append and render EVERYONE tracked, not just linked targets
                        current_detections.append({
                            "id": track_id,
                            "global_id": global_id,
                            "bbox": box,
                            "base_point": base_point,
                            "name": display_name
                        })
                        
                        # Choose color dynamically so different IDs have different box colors
                        color_idx = global_id % len(self.COLOR_PALETTE)
                        box_color = tuple(int(c) for c in self.COLOR_PALETTE[color_idx])
                        
                        # Draw the bounding box and text
                        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), box_color, 3)
                        label = f"TRACKING: {display_name}"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                        cv2.rectangle(frame, (box[0], box[1]-th-10), (box[0]+tw, box[1]), box_color, -1)
                        cv2.putText(frame, label, (box[0], box[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # Draw ROI rectangle
            rx1, ry1, rx2, ry2 = self.ROI
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), (255, 255, 0), 2)
            cv2.putText(frame, "TRACK ZONE", (rx1, ry1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

            # Draw door polygon
            cv2.polylines(frame, [self.DOOR_POLYGON], True, (0, 0, 255), 2)
            cx = int(np.mean(self.DOOR_POLYGON[:, 0]))
            cv2.putText(frame, "DOOR ZONE", (cx, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

            yield frame, current_detections
###