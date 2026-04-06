"""색상 팔레트, FPS 측정, bbox 유틸리티."""

from __future__ import annotations

import time
from collections import deque
from typing import Optional

import numpy as np


class ColorPalette:
    """track_id별 고유 색상을 제공하는 팔레트 (BGR)."""

    COLORS = [
        (255, 0, 0),       # 파랑
        (0, 0, 255),       # 빨강
        (0, 255, 0),       # 초록
        (0, 255, 255),     # 노랑
        (255, 0, 255),     # 마젠타
        (255, 255, 0),     # 시안
        (0, 165, 255),     # 오렌지
        (128, 0, 128),     # 보라
        (0, 128, 255),     # 다크오렌지
        (203, 192, 255),   # 핑크
        (60, 180, 75),     # 다크그린
        (230, 25, 75),     # 크림슨
        (255, 225, 25),    # 라이트시안
        (0, 130, 200),     # 다크오렌지2
        (145, 30, 180),    # 퍼플
        (70, 240, 240),    # 밝은노랑
        (240, 50, 230),    # 핫핑크
        (210, 245, 60),    # 라임
        (250, 190, 212),   # 라이트핑크
        (128, 128, 0),     # 틸
    ]

    @classmethod
    def get_color(cls, track_id: int) -> tuple[int, int, int]:
        """track_id에 대응하는 BGR 색상을 반환한다."""
        return cls.COLORS[track_id % len(cls.COLORS)]


class FPSCounter:
    """최근 N프레임 기반 평균 FPS를 계산한다."""

    def __init__(self, window: int = 30) -> None:
        self._timestamps: deque[float] = deque(maxlen=window)

    def update(self) -> None:
        self._timestamps.append(time.perf_counter())

    def get_fps(self) -> float:
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


def keypoints_to_bbox(
    keypoints: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.4,
    padding: float = 0.1,
) -> Optional[np.ndarray]:
    """유효 관절로부터 바운딩박스를 계산한다.

    Args:
        keypoints: (17, 2) 픽셀 좌표
        scores: (17,) 관절별 신뢰도
        threshold: 유효 관절 최소 신뢰도
        padding: bbox 확장 비율 (0.1 = 10%)

    Returns:
        (4,) ndarray [x1, y1, x2, y2] 또는 유효 관절이 없으면 None
    """
    valid = scores >= threshold
    if not np.any(valid):
        return None

    pts = keypoints[valid]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)

    w = x2 - x1
    h = y2 - y1
    x1 -= w * padding
    y1 -= h * padding
    x2 += w * padding
    y2 += h * padding

    return np.array([x1, y1, x2, y2], dtype=np.float32)
