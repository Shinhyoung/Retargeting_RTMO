"""BoxMOT BotSort + Re-ID 래퍼."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from boxmot import BotSort

from .pose_detector import DetectionResult


@dataclass
class TrackedPerson:
    """추적된 인원 정보."""
    track_id: int              # 고유 Re-ID 기반 추적 ID
    keypoints: np.ndarray      # (17, 2) 픽셀 좌표
    scores: np.ndarray         # (17,)   관절 신뢰도
    bbox: np.ndarray           # (4,)    x1,y1,x2,y2
    confidence: float          # 감지 전체 신뢰도
    keypoints_3d: np.ndarray | None = None  # (17, 3) 3D 좌표 [X,Y,Z] 미터, 없으면 None


class PersonTracker:
    """BoxMOT BotSort + OSNet Re-ID 추적기."""

    def __init__(
        self,
        reid_model: str = "osnet_x0_25_msmt17",
        device: str = "cuda",
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        track_buffer: int = 60,
    ) -> None:
        reid_weights = Path(reid_model + ".pt")

        # boxmot expects device as "0" for cuda, not "cuda"
        boxmot_device = "0" if device in ("cuda", "cuda:0") else device

        self._tracker = BotSort(
            reid_weights=reid_weights,
            device=boxmot_device,
            half=False,
            track_high_thresh=track_thresh,
            match_thresh=match_thresh,
            track_buffer=track_buffer,
        )
        print(
            f"[Tracker] BotSort + {reid_model} 초기화 완료 "
            f"(device={device}, buffer={track_buffer})"
        )

    def update(
        self,
        detection_result: DetectionResult,
        frame_bgr: np.ndarray,
    ) -> list[TrackedPerson]:
        """감지 결과를 추적기에 전달하고 TrackedPerson 리스트를 반환한다."""
        if detection_result.num_persons == 0:
            # 감지 없이도 tracker state 유지를 위해 빈 배열로 호출
            empty_dets = np.empty((0, 6), dtype=np.float32)
            self._tracker.update(empty_dets, frame_bgr)
            return []

        n = detection_result.num_persons
        bboxes = detection_result.bboxes             # (N, 4)
        confs = detection_result.scores.mean(axis=1)  # (N,)

        # (N, 6) = (x1, y1, x2, y2, conf, cls=0)
        dets = np.zeros((n, 6), dtype=np.float32)
        dets[:, :4] = bboxes
        dets[:, 4] = confs
        dets[:, 5] = 0  # class = person

        # BotSort update → (M, 8) = (x1, y1, x2, y2, track_id, conf, cls, det_ind)
        tracks = self._tracker.update(dets, frame_bgr)

        results: list[TrackedPerson] = []

        if tracks is not None and len(tracks) > 0:
            for track in tracks:
                bbox = track[:4].astype(np.float32)
                track_id = int(track[4])
                conf = float(track[5])
                det_ind = int(track[7]) if len(track) > 7 else -1

                # det_ind로 원본 keypoints/scores 매핑
                if 0 <= det_ind < n:
                    kps = detection_result.keypoints[det_ind]
                    scs = detection_result.scores[det_ind]
                else:
                    # 매핑 실패 시 bbox 중심에서 가장 가까운 감지와 매핑
                    track_cx = (bbox[0] + bbox[2]) / 2
                    track_cy = (bbox[1] + bbox[3]) / 2
                    best_idx = 0
                    best_dist = float("inf")
                    for i in range(n):
                        det_cx = (bboxes[i, 0] + bboxes[i, 2]) / 2
                        det_cy = (bboxes[i, 1] + bboxes[i, 3]) / 2
                        dist = (track_cx - det_cx) ** 2 + (track_cy - det_cy) ** 2
                        if dist < best_dist:
                            best_dist = dist
                            best_idx = i
                    kps = detection_result.keypoints[best_idx]
                    scs = detection_result.scores[best_idx]

                results.append(
                    TrackedPerson(
                        track_id=track_id,
                        keypoints=kps,
                        scores=scs,
                        bbox=bbox,
                        confidence=conf,
                    )
                )

        return results
