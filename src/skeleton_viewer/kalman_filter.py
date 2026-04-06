"""키포인트 칼만 필터 — 떨림 감소 및 가림 예측.

각 인원(track_id)의 17개 관절에 독립적인 칼만 필터를 적용한다.
스무딩 레벨(1~5)로 부드러움을 조절할 수 있다.
"""

from __future__ import annotations

import numpy as np


class _SingleKF:
    """단일 2D 키포인트용 칼만 필터.

    상태: [x, y, vx, vy]
    관측: [x, y]
    """

    def __init__(self, process_noise: float = 1.0, measure_noise: float = 1.0) -> None:
        # 상태 벡터 [x, y, vx, vy]
        self.x = np.zeros(4, dtype=np.float64)
        # 공분산
        self.P = np.eye(4, dtype=np.float64) * 500.0

        # 상태 전이 행렬 (등속 모델, dt=1)
        self.F = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)

        # 관측 행렬
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)

        self._base_process_noise = process_noise
        self._base_measure_noise = measure_noise
        self._update_noise(process_noise, measure_noise)

        self._initialized = False
        self._predict_count = 0  # 연속 예측 횟수 (관측 없이)

    def _update_noise(self, process_noise: float, measure_noise: float) -> None:
        # 프로세스 노이즈 (Q) — 작을수록 부드럽지만 반응 느림
        self.Q = np.diag([
            process_noise,
            process_noise,
            process_noise * 2,
            process_noise * 2,
        ])
        # 측정 노이즈 (R) — 클수록 부드럽지만 반응 느림
        self.R = np.diag([measure_noise, measure_noise])

    def predict(self) -> np.ndarray:
        """상태를 예측한다. 반환: [x, y]"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self._predict_count += 1
        return self.x[:2].copy()

    def update(self, z: np.ndarray) -> np.ndarray:
        """관측값으로 상태를 갱신한다. 반환: [x, y]"""
        if not self._initialized:
            self.x[:2] = z
            self.x[2:] = 0.0
            self._initialized = True
            self._predict_count = 0
            return z.copy()

        # 칼만 이득
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # 갱신
        y = z - self.H @ self.x
        self.x = self.x + K @ y
        I = np.eye(4, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self._predict_count = 0
        return self.x[:2].copy()

    @property
    def is_stale(self) -> bool:
        """오래 예측만 한 경우 (신뢰도 낮음)."""
        return self._predict_count > 30  # 30프레임(~1초) 이상 관측 없음

    def set_noise(self, process_noise: float, measure_noise: float) -> None:
        self._update_noise(process_noise, measure_noise)


class PersonKalmanFilter:
    """한 인원의 17개 관절 칼만 필터."""

    def __init__(self, process_noise: float = 1.0, measure_noise: float = 1.0) -> None:
        self._filters = [
            _SingleKF(process_noise, measure_noise) for _ in range(17)
        ]
        self._process_noise = process_noise
        self._measure_noise = measure_noise

    def apply(
        self,
        keypoints: np.ndarray,
        scores: np.ndarray,
        score_threshold: float = 0.4,
    ) -> np.ndarray:
        """키포인트에 칼만 필터를 적용한다.

        Args:
            keypoints: (17, 2) 원본 키포인트
            scores: (17,) 관절 신뢰도
            score_threshold: 유효 관절 최소 신뢰도

        Returns:
            (17, 2) 필터링된 키포인트
        """
        result = keypoints.copy()

        for i in range(17):
            kf = self._filters[i]

            # 먼저 예측
            predicted = kf.predict()

            if scores[i] >= score_threshold:
                # 유효 관절 → 관측 갱신 (떨림 감소)
                filtered = kf.update(keypoints[i].astype(np.float64))
                result[i] = filtered.astype(np.float32)
            # 가려진 관절은 예측하지 않음 — 원본 그대로 유지

        return result

    def set_noise(self, process_noise: float, measure_noise: float) -> None:
        self._process_noise = process_noise
        self._measure_noise = measure_noise
        for kf in self._filters:
            kf.set_noise(process_noise, measure_noise)


# 스무딩 레벨 프리셋 (1~5)
# (process_noise, measure_noise) — process 작고 measure 클수록 부드러움
SMOOTHING_PRESETS = {
    1: (50.0, 0.1),    # 최소 스무딩 — 거의 원본, 빠른 반응
    2: (10.0, 1.0),    # 약한 스무딩
    3: (2.0, 10.0),    # 중간 스무딩 (기본)
    4: (0.5, 50.0),    # 강한 스무딩
    5: (0.1, 200.0),   # 최대 스무딩 — 매우 부드럽지만 지연 있음
}


class KeypointSmoother:
    """다수 인원의 키포인트 칼만 필터 관리자.

    track_id별로 PersonKalmanFilter를 생성/관리하고,
    스무딩 레벨을 전체적으로 조절한다.
    """

    def __init__(self, level: int = 3) -> None:
        self._level = level
        self._filters: dict[int, PersonKalmanFilter] = {}
        self._process_noise, self._measure_noise = SMOOTHING_PRESETS[level]
        self._enabled = True

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def level(self) -> int:
        return self._level

    def toggle(self) -> None:
        """칼만 필터 on/off 토글."""
        self._enabled = not self._enabled

    def increase_level(self) -> int:
        """스무딩 레벨을 1 올린다. 반환: 새 레벨."""
        if self._level < 5:
            self._level += 1
            self._apply_preset()
        return self._level

    def decrease_level(self) -> int:
        """스무딩 레벨을 1 내린다. 반환: 새 레벨."""
        if self._level > 1:
            self._level -= 1
            self._apply_preset()
        return self._level

    def _apply_preset(self) -> None:
        self._process_noise, self._measure_noise = SMOOTHING_PRESETS[self._level]
        # 레벨 변경 시 필터 리셋 — 수렴된 공분산에 갇히지 않도록
        self._filters.clear()

    def smooth(
        self,
        track_id: int,
        keypoints: np.ndarray,
        scores: np.ndarray,
        score_threshold: float = 0.4,
    ) -> np.ndarray:
        """track_id의 키포인트에 칼만 필터를 적용한다.

        비활성화 상태면 원본을 그대로 반환한다.
        """
        if not self._enabled:
            return keypoints

        if track_id not in self._filters:
            self._filters[track_id] = PersonKalmanFilter(
                self._process_noise, self._measure_noise
            )

        return self._filters[track_id].apply(keypoints, scores, score_threshold)

    def cleanup(self, active_ids: set[int]) -> None:
        """현재 활성 track_id가 아닌 필터를 정리한다."""
        stale = [tid for tid in self._filters if tid not in active_ids]
        for tid in stale:
            del self._filters[tid]
