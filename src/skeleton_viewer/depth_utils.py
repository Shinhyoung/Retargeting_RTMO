"""깊이맵 기반 2D → 3D 좌표 변환 유틸리티."""

from __future__ import annotations

import numpy as np


def deproject_pixel_to_point(
    px: float,
    py: float,
    depth_m: float,
    fx: float,
    fy: float,
    ppx: float,
    ppy: float,
) -> np.ndarray:
    """2D 픽셀 좌표 + 깊이 → 3D 카메라 좌표 (미터).

    RealSense rs2_deproject_pixel_to_point와 동일한 핀홀 모델.

    Args:
        px, py: 픽셀 좌표
        depth_m: 깊이값 (미터)
        fx, fy: 초점거리
        ppx, ppy: 주점 (principal point)

    Returns:
        (3,) ndarray [X, Y, Z] 미터 단위
    """
    x = (px - ppx) / fx * depth_m
    y = (py - ppy) / fy * depth_m
    z = depth_m
    return np.array([x, y, z], dtype=np.float32)


def sample_depth(
    depth_map: np.ndarray,
    px: float,
    py: float,
    depth_scale: float,
    kernel_size: int = 5,
) -> float:
    """깊이맵에서 안정적으로 깊이값을 샘플링한다.

    단일 픽셀은 노이즈가 크므로 주변 커널의 중앙값을 사용한다.
    깊이값이 0(무효)인 픽셀은 제외한다.

    Args:
        depth_map: (H, W) uint16 깊이맵 (원시 단위)
        px, py: 픽셀 좌표
        depth_scale: 원시값 → 미터 변환 스케일
        kernel_size: 샘플링 커널 크기

    Returns:
        깊이값 (미터). 유효하지 않으면 0.0
    """
    h, w = depth_map.shape[:2]
    ix, iy = int(round(px)), int(round(py))

    if ix < 0 or ix >= w or iy < 0 or iy >= h:
        return 0.0

    half = kernel_size // 2
    y1 = max(0, iy - half)
    y2 = min(h, iy + half + 1)
    x1 = max(0, ix - half)
    x2 = min(w, ix + half + 1)

    patch = depth_map[y1:y2, x1:x2].astype(np.float64)
    valid = patch[patch > 0]

    if len(valid) == 0:
        return 0.0

    return float(np.median(valid)) * depth_scale


def keypoints_to_3d(
    keypoints_2d: np.ndarray,
    scores: np.ndarray,
    depth_map: np.ndarray,
    depth_scale: float,
    intrinsics: dict,
    score_threshold: float = 0.4,
    max_depth: float = 6.0,
) -> np.ndarray:
    """2D 키포인트 배열을 3D 좌표로 변환한다.

    Args:
        keypoints_2d: (17, 2) 픽셀 좌표
        scores: (17,) 관절 신뢰도
        depth_map: (H, W) uint16 깊이맵
        depth_scale: 깊이 → 미터 스케일
        intrinsics: {fx, fy, ppx, ppy}
        score_threshold: 유효 관절 최소 신뢰도
        max_depth: 최대 유효 깊이 (미터)

    Returns:
        (17, 3) ndarray [X, Y, Z] 미터 단위. 무효 관절은 [0, 0, 0]
    """
    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    ppx = intrinsics["ppx"]
    ppy = intrinsics["ppy"]

    n_kpts = keypoints_2d.shape[0]
    kps_3d = np.zeros((n_kpts, 3), dtype=np.float32)

    # 1단계: 직접 깊이 샘플링
    depths = np.zeros(n_kpts, dtype=np.float32)
    for i in range(n_kpts):
        if scores[i] < score_threshold:
            continue
        d = sample_depth(depth_map, keypoints_2d[i, 0], keypoints_2d[i, 1], depth_scale)
        if 0 < d < max_depth:
            depths[i] = d

    # 2단계: 깊이 누락 관절 보간 (유효한 이웃 관절의 깊이 평균)
    valid_mask = depths > 0
    if valid_mask.any() and not valid_mask.all():
        mean_depth = depths[valid_mask].mean()
        for i in range(n_kpts):
            if scores[i] >= score_threshold and depths[i] == 0:
                depths[i] = mean_depth

    # 3단계: 3D 좌표 계산
    for i in range(n_kpts):
        if depths[i] > 0:
            kps_3d[i] = deproject_pixel_to_point(
                keypoints_2d[i, 0], keypoints_2d[i, 1],
                depths[i], fx, fy, ppx, ppy,
            )

    return kps_3d
