"""OpenCV 스켈레톤 시각화."""

from __future__ import annotations

import cv2
import numpy as np

from .pose_detector import SKELETON_CONNECTIONS
from .tracker import TrackedPerson
from .utils import ColorPalette


class SkeletonRenderer:
    """트랙 ID별 고유 색상 스켈레톤 + ID 오버레이 렌더러."""

    def __init__(
        self,
        score_threshold: float = 0.4,
        show_bbox: bool = True,
        show_track_id: bool = True,
        show_confidence: bool = False,
        show_fps: bool = True,
        skeleton_thickness: int = 2,
        keypoint_radius: int = 4,
        max_persons: int = 10,
    ) -> None:
        self._score_threshold = score_threshold
        self._show_bbox = show_bbox
        self._show_track_id = show_track_id
        self._show_confidence = show_confidence
        self._show_fps = show_fps
        self._show_depth = True  # 3D 깊이 정보 표시 여부
        self._skeleton_thickness = skeleton_thickness
        self._keypoint_radius = keypoint_radius
        self._max_persons = max_persons

    def render(
        self,
        frame_bgr: np.ndarray,
        tracked_persons: list[TrackedPerson],
        fps: float,
        smoother_info: tuple[bool, int] | None = None,
    ) -> np.ndarray:
        """프레임에 스켈레톤, bbox, ID, FPS를 오버레이한다.

        Args:
            smoother_info: (enabled, level) 칼만 필터 상태. None이면 표시 안함.
        """
        self._smoother_info = smoother_info
        persons = tracked_persons[: self._max_persons]

        has_3d = any(p.keypoints_3d is not None for p in persons)

        for person in persons:
            color = ColorPalette.get_color(person.track_id)
            self._draw_skeleton(frame_bgr, person, color)
            self._draw_bbox(frame_bgr, person, color)
            self._draw_label(frame_bgr, person, color)
            if has_3d and self._show_depth:
                self._draw_depth_info(frame_bgr, person, color)

        if self._show_fps:
            self._draw_fps(frame_bgr, fps)

        self._draw_info_panel(frame_bgr, len(persons))

        return frame_bgr

    def _draw_skeleton(
        self,
        frame: np.ndarray,
        person: TrackedPerson,
        color: tuple[int, int, int],
    ) -> None:
        kps = person.keypoints
        scs = person.scores
        th = self._score_threshold

        # 스켈레톤 연결선
        for i, j in SKELETON_CONNECTIONS:
            if scs[i] >= th and scs[j] >= th:
                pt1 = tuple(kps[i].astype(int))
                pt2 = tuple(kps[j].astype(int))
                cv2.line(frame, pt1, pt2, color, self._skeleton_thickness)

        # 관절 원 — 유효 관절만 표시
        for idx in range(len(kps)):
            if scs[idx] >= th:
                pt = tuple(kps[idx].astype(int))
                cv2.circle(frame, pt, self._keypoint_radius, color, -1)

    def _draw_bbox(
        self,
        frame: np.ndarray,
        person: TrackedPerson,
        color: tuple[int, int, int],
    ) -> None:
        if not self._show_bbox:
            return
        x1, y1, x2, y2 = person.bbox.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    def _draw_label(
        self,
        frame: np.ndarray,
        person: TrackedPerson,
        color: tuple[int, int, int],
    ) -> None:
        if not self._show_track_id:
            return

        label = f"ID: {person.track_id}"
        if self._show_confidence:
            label += f" ({person.confidence:.2f})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.7
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)

        x1, y1 = person.bbox[:2].astype(int)
        # 텍스트 배경 (반투명 검정)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1 - th - baseline - 4), (x1 + tw + 4, y1), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        # 흰색 텍스트
        cv2.putText(frame, label, (x1 + 2, y1 - baseline - 2), font, scale, (255, 255, 255), thickness)

    def _draw_fps(self, frame: np.ndarray, fps: float) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), font, 1.0, (0, 255, 0), 2)

        # 칼만 필터 상태 표시
        if self._smoother_info is not None:
            enabled, level = self._smoother_info
            if enabled:
                bars = "|" * level + " " * (5 - level)
                label = f"Smooth: [{bars}] Lv.{level}"
                color = (0, 255, 255)
            else:
                label = "Smooth: OFF"
                color = (128, 128, 128)
            cv2.putText(frame, label, (10, 60), font, 0.7, color, 2)

    def _draw_depth_info(
        self,
        frame: np.ndarray,
        person: TrackedPerson,
        color: tuple[int, int, int],
    ) -> None:
        """bbox 하단에 거리(Z) 정보를 표시한다."""
        if person.keypoints_3d is None:
            return

        # 유효한 3D 관절의 평균 깊이 계산
        valid = person.keypoints_3d[:, 2] > 0
        if not valid.any():
            return

        avg_z = person.keypoints_3d[valid, 2].mean()
        label = f"{avg_z:.2f}m"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        thickness = 2
        (tw, th_txt), baseline = cv2.getTextSize(label, font, scale, thickness)

        x1 = int(person.bbox[0])
        y2 = int(person.bbox[3]) + th_txt + baseline + 6

        # 배경
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y2 - th_txt - baseline - 4), (x1 + tw + 4, y2), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        # 텍스트
        cv2.putText(frame, label, (x1 + 2, y2 - baseline - 2), font, scale, (0, 255, 255), thickness)

    def _draw_info_panel(self, frame: np.ndarray, num_persons: int) -> None:
        h, w = frame.shape[:2]
        panel_h = 30
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_h), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        font = cv2.FONT_HERSHEY_SIMPLEX
        text = f"Persons: {num_persons}  [Q]Quit [S]Screenshot [P]Pause [B]Bbox [I]ID [D]Depth"
        cv2.putText(frame, text, (10, h - 8), font, 0.55, (255, 255, 255), 1)

    def toggle_bbox(self) -> None:
        self._show_bbox = not self._show_bbox

    def toggle_track_id(self) -> None:
        self._show_track_id = not self._show_track_id

    def toggle_depth(self) -> None:
        self._show_depth = not self._show_depth
