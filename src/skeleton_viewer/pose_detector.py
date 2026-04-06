"""포즈 감지 모듈 — 1단계(RTMO) / 2단계(YOLOX+RTMPose) 선택 가능.

TensorRT + FP16 가속을 지원한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from rtmlib import RTMO, Body, PoseTracker

from .utils import keypoints_to_bbox

# COCO 17 keypoint 스켈레톤 연결 (18쌍)
SKELETON_CONNECTIONS = [
    (0, 1), (0, 2),           # nose → eyes
    (1, 3), (2, 4),           # eyes → ears
    (0, 5), (0, 6),           # nose → shoulders
    (5, 6),                   # shoulder-shoulder
    (5, 7), (7, 9),           # left arm
    (6, 8), (8, 10),          # right arm
    (5, 11), (6, 12),         # shoulders → hips
    (11, 12),                 # hip-hip
    (11, 13), (13, 15),       # left leg
    (12, 14), (14, 16),       # right leg
]


@dataclass
class DetectionResult:
    """포즈 감지 결과."""
    keypoints: np.ndarray    # (N, 17, 2) 픽셀 좌표
    scores: np.ndarray       # (N, 17)    관절별 신뢰도
    bboxes: np.ndarray       # (N, 4)     x1,y1,x2,y2
    num_persons: int


def _build_trt_providers(device: str = "cuda") -> list:
    """TensorRT + CUDA fallback provider 리스트를 생성한다."""
    device_id = 0
    if ":" in device:
        device_id = int(device.split(":")[-1])

    trt_opts = {
        "device_id": device_id,
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": "./trt_cache",
        "trt_max_workspace_size": 2 * 1024 * 1024 * 1024,  # 2GB
    }

    return [
        ("TensorrtExecutionProvider", trt_opts),
        ("CUDAExecutionProvider", {"device_id": device_id}),
    ]


def _build_cuda_providers(device: str = "cuda") -> list:
    """CUDA provider 리스트를 생성한다."""
    device_id = 0
    if ":" in device:
        device_id = int(device.split(":")[-1])
    return [("CUDAExecutionProvider", {"device_id": device_id})]


def _patch_session(model_obj, providers: list) -> None:
    """rtmlib 모델 객체의 ONNX 세션을 TensorRT provider로 교체한다."""
    old_session = model_obj.session
    model_path = old_session.get_modelmeta().graph_name

    # 원본 세션에서 모델 바이트를 가져올 수 없으므로, 모델 경로를 추출한다
    # onnxruntime InferenceSession은 _model_path를 가지고 있다
    if hasattr(old_session, '_model_path') and old_session._model_path:
        path = old_session._model_path
    else:
        # fallback: 세션의 providers 정보로 경로 추적
        # rtmlib가 이미 로드한 모델을 SerializeToString으로 변환
        path = old_session._model_bytes if hasattr(old_session, '_model_bytes') else None

    if path:
        model_obj.session = ort.InferenceSession(
            path_or_bytes=path,
            providers=providers,
        )
    else:
        # 경로를 알 수 없으면 기존 세션 유지
        print("[Pose] 경고: 모델 경로를 찾을 수 없어 TensorRT 적용 실패, CUDA로 실행")


def _patch_model_with_providers(model_obj, providers: list, model_path: str) -> None:
    """rtmlib 모델의 ONNX 세션을 지정된 providers로 재생성한다."""
    model_obj.session = ort.InferenceSession(
        path_or_bytes=model_path,
        providers=providers,
    )


def _get_cached_model_path(url_or_path: str) -> str:
    """rtmlib의 다운로드/캐시 메커니즘을 사용하여 실제 onnx 파일 경로를 반환한다."""
    import os
    if os.path.exists(url_or_path):
        return url_or_path
    from rtmlib.tools.base import download_checkpoint
    return download_checkpoint(url_or_path)


class PoseDetector:
    """포즈 감지기 — pipeline 옵션으로 1단계/2단계 선택.

    use_tensorrt=True 시 TensorRT + FP16 가속을 적용한다.
    """

    # 1단계: RTMO model name → ONNX URL
    RTMO_URL_MAP = {
        "rtmo-s": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip",
        "rtmo-m": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip",
        "rtmo-l": "https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk/rtmo-l_16xb16-600e_body7-640x640-b37118ce_20231211.zip",
    }

    # 2단계: Body의 performance mode 모델 URL
    TWO_STAGE_MODELS = {
        "det": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip",
        "pose": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip",
    }

    def __init__(
        self,
        model: str = "rtmo-l",
        pipeline: str = "one-stage",
        backend: str = "onnxruntime",
        device: str = "cuda",
        score_threshold: float = 0.4,
        use_tensorrt: bool = False,
    ) -> None:
        self._score_threshold = score_threshold
        self._pipeline = pipeline
        self._use_tensorrt = use_tensorrt

        # TensorRT 사용 가능 여부 확인
        if use_tensorrt and "TensorrtExecutionProvider" not in ort.get_available_providers():
            print("[Pose] 경고: TensorRT를 사용할 수 없습니다. CUDA로 대체합니다.")
            use_tensorrt = False
            self._use_tensorrt = False

        if pipeline == "one-stage":
            onnx_url = self.RTMO_URL_MAP.get(model, self.RTMO_URL_MAP["rtmo-l"])

            # 먼저 기본 CUDA로 모델 로드 (rtmlib 다운로드 처리)
            self._model = RTMO(
                onnx_model=onnx_url,
                model_input_size=(640, 640),
                score_thr=score_threshold,
                backend=backend,
                device=device,
            )

            # TensorRT로 세션 교체
            if use_tensorrt:
                model_path = _get_cached_model_path(onnx_url)
                providers = _build_trt_providers(device)
                _patch_model_with_providers(self._model, providers, model_path)
                print(f"[Pose] 1단계 RTMO ({model}) — TensorRT + FP16 가속 적용")
            else:
                print(f"[Pose] 1단계 RTMO ({model}) 초기화 완료 — CUDA")
        else:
            # 2단계: PoseTracker로 기본 로드
            self._model = PoseTracker(
                Body,
                mode="performance",
                det_frequency=1,
                tracking=False,
                backend=backend,
                device=device,
            )

            # TensorRT로 세션 교체 (YOLOX는 TensorRT 비호환 → CUDA 유지, RTMPose만 TensorRT)
            if use_tensorrt:
                trt_providers = _build_trt_providers(device)
                pose_path = _get_cached_model_path(self.TWO_STAGE_MODELS["pose"])
                _patch_model_with_providers(self._model.pose_model, trt_providers, pose_path)
                print(f"[Pose] 2단계 YOLOX-X(CUDA) + RTMPose-X(TensorRT+FP16) 가속 적용")
            else:
                print(f"[Pose] 2단계 YOLOX-X + RTMPose-X 초기화 완료 — CUDA")

        accel = "TensorRT + FP16" if use_tensorrt else "CUDA"
        print(f"[Pose] backend={backend}, device={device}, accel={accel}")

    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        """프레임에서 포즈를 감지한다."""
        keypoints, scores = self._model(frame_bgr)

        if keypoints is None or len(keypoints) == 0:
            return DetectionResult(
                keypoints=np.empty((0, 17, 2), dtype=np.float32),
                scores=np.empty((0, 17), dtype=np.float32),
                bboxes=np.empty((0, 4), dtype=np.float32),
                num_persons=0,
            )

        keypoints = np.array(keypoints, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)

        if keypoints.ndim == 2:
            keypoints = keypoints[np.newaxis]
            scores = scores[np.newaxis]

        n = keypoints.shape[0]

        bboxes = []
        for i in range(n):
            bbox = keypoints_to_bbox(
                keypoints[i], scores[i],
                threshold=self._score_threshold,
                padding=0.1,
            )
            if bbox is not None:
                bboxes.append(bbox)
            else:
                pts = keypoints[i]
                x1, y1 = pts.min(axis=0)
                x2, y2 = pts.max(axis=0)
                bboxes.append(np.array([x1, y1, x2, y2], dtype=np.float32))

        bboxes = np.array(bboxes, dtype=np.float32)

        return DetectionResult(
            keypoints=keypoints,
            scores=scores,
            bboxes=bboxes,
            num_persons=n,
        )
