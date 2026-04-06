# Multi-Person Skeleton Re-ID Viewer

Intel RealSense D455 (또는 웹캠)으로 다수 인원을 촬영하고, 실시간으로 포즈를 감지하여 고유 색상 스켈레톤으로 시각화하는 프로그램입니다.

## 주요 기능

- **다수 인원 포즈 감지** — RTMO-l (1단계) 또는 YOLOX-X + RTMPose-X (2단계) 선택 가능
- **Re-ID 기반 추적** — BoxMOT BotSort + OSNet으로 인원 ID를 외형 기반으로 안정 유지
- **3D 좌표 변환** — RealSense 깊이맵으로 키포인트 3D 좌표(미터) 생성
- **칼만 필터 스무딩** — 키포인트 떨림 감소, 레벨 1~5 실시간 조절
- **TensorRT + FP16 가속** — GPU 최적화로 최대 3배 속도 향상
- **GUI 설정 창** — 시작 시 파이프라인 및 가속 옵션 선택

## 시스템 아키텍처

```
[카메라 입력] (RealSense D455 / 웹캠 / 비디오 파일)
      |
[포즈 감지] RTMO-l (1단계) 또는 YOLOX-X + RTMPose-X (2단계)
      |
[Re-ID 추적] BoxMOT BotSort + OSNet Re-ID
      |
[칼만 필터] 키포인트 스무딩 (레벨 1~5)
      |
[3D 변환] RealSense 깊이맵 -> 3D 좌표 (선택)
      |
[시각화] OpenCV 스켈레톤 + ID + FPS 오버레이
```

## 기술 스택

| 역할 | 라이브러리 |
|------|-----------|
| 카메라 입력 | `pyrealsense2` / `cv2.VideoCapture` |
| 포즈 감지 | `rtmlib` (RTMO / RTMPose, ONNX Runtime, CUDA) |
| Re-ID 추적 | `boxmot` (BotSort + OSNet Re-ID) |
| GPU 가속 | ONNX Runtime TensorRT EP + FP16 |
| 스무딩 | 칼만 필터 (커스텀 구현) |
| 3D 변환 | RealSense 깊이맵 + 핀홀 카메라 모델 |
| 시각화 | `opencv-python` |

## 프로젝트 구조

```
Retargeting_RTMO/
├── CLAUDE.md                    # 프로젝트 명세
├── README.md
├── requirements.txt
├── pyproject.toml
├── config/
│   └── settings.yaml            # 카메라/포즈/추적/디스플레이 설정
└── src/
    └── skeleton_viewer/
        ├── __init__.py
        ├── __main__.py          # 진입점, GUI 설정 창, 메인 루프
        ├── camera.py            # 카메라 입력 래퍼 (RealSense/웹캠/파일)
        ├── pose_detector.py     # 포즈 감지 (1단계/2단계, TensorRT 지원)
        ├── tracker.py           # BoxMOT BotSort + Re-ID 래퍼
        ├── kalman_filter.py     # 키포인트 칼만 필터 스무딩
        ├── depth_utils.py       # 깊이맵 -> 3D 좌표 변환
        ├── renderer.py          # OpenCV 스켈레톤 시각화
        └── utils.py             # 색상 팔레트, FPS 측정, bbox 유틸
```

## 설치

```bash
# 의존성 설치
pip install -e .

# TensorRT 가속 (선택)
pip install tensorrt
pip install onnxruntime-gpu
```

### 요구 사항

- Python >= 3.9
- NVIDIA GPU (CUDA 지원)
- Intel RealSense D455 (3D 좌표 사용 시)

## 실행

```bash
# GUI 설정 창으로 시작
python -m skeleton_viewer

# 파이프라인 직접 지정
python -m skeleton_viewer --pipeline one-stage      # RTMO-l (빠른 속도)
python -m skeleton_viewer --pipeline two-stage      # YOLOX-X + RTMPose-X (높은 정밀도)

# TensorRT + FP16 가속
python -m skeleton_viewer --pipeline one-stage --tensorrt

# RealSense D455 (3D 좌표)
python -m skeleton_viewer --source realsense

# 비디오 파일
python -m skeleton_viewer --source test_video.mp4

# 결과 영상 저장
python -m skeleton_viewer --save output.mp4
```

## 키보드 단축키

| 키 | 동작 |
|----|------|
| `Q` / `ESC` | 종료 |
| `S` | 스크린샷 저장 |
| `P` | 일시정지 / 재개 |
| `B` | 바운딩박스 표시 토글 |
| `I` | Track ID 표시 토글 |
| `D` | 깊이(거리) 표시 토글 |
| `K` | 칼만 필터 ON/OFF |
| `+` / `=` | 스무딩 레벨 올리기 (더 부드럽게) |
| `-` | 스무딩 레벨 내리기 (더 민감하게) |

## 포즈 감지 파이프라인 비교

| 항목 | 1단계 (RTMO-l) | 2단계 (YOLOX-X + RTMPose-X) |
|------|---------------|---------------------------|
| 방식 | 감지+포즈 통합 (One-stage) | 감지 후 포즈 (Two-stage) |
| 모델 크기 | 156MB | 527MB (351+176) |
| 속도 | 빠름 | 보통 |
| 정밀도 | 높음 | 매우 높음 |
| TensorRT | 전체 모델 적용 | RTMPose만 적용 (YOLOX 비호환) |

## 키포인트 구성 (COCO 17)

```
        nose(0)
       /     \
  L_eye(1)  R_eye(2)
     |         |
  L_ear(3)  R_ear(4)

  L_shoulder(5)---R_shoulder(6)
     |                  |
  L_elbow(7)        R_elbow(8)
     |                  |
  L_wrist(9)        R_wrist(10)

   L_hip(11)------R_hip(12)
      |                |
   L_knee(13)     R_knee(14)
      |                |
   L_ankle(15)    R_ankle(16)
```

## 칼만 필터 스무딩

키포인트 떨림을 감소시키는 칼만 필터를 적용합니다.

| 레벨 | 특성 |
|------|------|
| 1 | 최소 스무딩 — 거의 원본, 빠른 반응 |
| 2 | 약한 스무딩 |
| 3 | 중간 스무딩 (기본값) |
| 4 | 강한 스무딩 |
| 5 | 최대 스무딩 — 매우 부드럽지만 약간의 지연 |

## 3D 좌표 (RealSense)

RealSense D455 사용 시 깊이맵을 결합하여 각 키포인트의 실제 3D 좌표(미터 단위)를 생성합니다.

- 깊이-컬러 프레임 정렬 (align)
- 5x5 커널 중앙값으로 안정적 깊이 샘플링
- 핀홀 카메라 모델로 2D -> 3D 변환
- 깊이 누락 시 주변 관절 평균으로 보간

## 라이선스

MIT License
