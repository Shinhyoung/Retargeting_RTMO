"""카메라 입력 통합 래퍼 (RealSense / 웹캠 / 비디오 파일)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import cv2


@dataclass
class FrameData:
    """카메라에서 읽은 프레임 데이터."""
    success: bool
    color: np.ndarray                          # BGR 이미지
    depth: np.ndarray | None = None            # 깊이맵 (mm 단위, uint16), 없으면 None
    depth_scale: float = 0.001                 # 깊이 단위 → 미터 변환 스케일
    intrinsics: dict = field(default_factory=dict)  # {fx, fy, ppx, ppy} 카메라 내부 파라미터


class CameraSource:
    """다양한 카메라 소스를 통합 추상화하는 클래스."""

    def __init__(
        self,
        source: int | str = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self._source = source
        self._width = width
        self._height = height
        self._fps = fps

        self._use_realsense = isinstance(source, str) and source.lower() == "realsense"
        self._pipeline = None  # pyrealsense2 pipeline
        self._align = None     # 깊이-컬러 정렬
        self._depth_scale = 0.001
        self._intrinsics: dict = {}
        self._cap: cv2.VideoCapture | None = None

    @property
    def has_depth(self) -> bool:
        """깊이 데이터 사용 가능 여부."""
        return self._use_realsense

    def start(self) -> None:
        """카메라/파이프라인을 초기화한다."""
        if self._use_realsense:
            import pyrealsense2 as rs

            self._pipeline = rs.pipeline()
            config = rs.config()
            # 컬러 스트림
            config.enable_stream(
                rs.stream.color,
                self._width,
                self._height,
                rs.format.bgr8,
                self._fps,
            )
            # 깊이 스트림
            config.enable_stream(
                rs.stream.depth,
                self._width,
                self._height,
                rs.format.z16,
                self._fps,
            )
            profile = self._pipeline.start(config)

            # 깊이 → 컬러 정렬
            self._align = rs.align(rs.stream.color)

            # 깊이 스케일
            depth_sensor = profile.get_device().first_depth_sensor()
            self._depth_scale = depth_sensor.get_depth_scale()

            # 컬러 카메라 내부 파라미터
            color_profile = profile.get_stream(rs.stream.color)
            intr = color_profile.as_video_stream_profile().get_intrinsics()
            self._intrinsics = {
                "fx": intr.fx,
                "fy": intr.fy,
                "ppx": intr.ppx,
                "ppy": intr.ppy,
                "width": intr.width,
                "height": intr.height,
            }

            print(f"[Camera] RealSense D455 시작 ({self._width}x{self._height} @ {self._fps}fps)")
            print(f"[Camera] 깊이 스트림 활성화 (scale={self._depth_scale:.6f})")
        else:
            src = self._source
            if isinstance(src, str) and src.isdigit():
                src = int(src)
            self._cap = cv2.VideoCapture(src)
            if isinstance(src, int):
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
                self._cap.set(cv2.CAP_PROP_FPS, self._fps)
            if not self._cap.isOpened():
                raise RuntimeError(f"[Camera] 소스를 열 수 없습니다: {self._source}")
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"[Camera] VideoCapture 시작 (source={self._source}, {actual_w}x{actual_h})")

    def read(self) -> FrameData:
        """프레임 한 장을 읽는다."""
        if self._use_realsense:
            import pyrealsense2 as rs

            frames = self._pipeline.wait_for_frames()
            aligned = self._align.process(frames)

            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame:
                return FrameData(success=False, color=np.empty(0))

            color = np.asanyarray(color_frame.get_data())
            depth = np.asanyarray(depth_frame.get_data()) if depth_frame else None

            return FrameData(
                success=True,
                color=color,
                depth=depth,
                depth_scale=self._depth_scale,
                intrinsics=self._intrinsics,
            )
        else:
            ret, frame = self._cap.read()
            return FrameData(success=ret, color=frame if ret else np.empty(0))

    def stop(self) -> None:
        """리소스를 해제한다."""
        if self._use_realsense and self._pipeline is not None:
            self._pipeline.stop()
            print("[Camera] RealSense 파이프라인 중지")
        if self._cap is not None:
            self._cap.release()
            print("[Camera] VideoCapture 해제")
