# CLAUDE.md — 다수 인원 Re-ID 기반 휴먼 스켈레톤 검출 시각화

## 프로젝트 개요

Intel RealSense D455 (또는 일반 웹캠) 로 다수 인원을 촬영하고,
RTMO-l (rtmlib) 로 포즈를 동시 감지하며,
BoxMOT (BotSort + OSNet Re-ID) 로 인원 ID를 외형 특징 기반으로 안정적으로 유지하고,
OpenCV 창에 각 인원을 고유 색상 스켈레톤 + ID 오버레이로 실시간 시각화하는
로컬 확인용 프로그램.

---

## 시스템 아키텍처
```
[카메라 입력] (RealSense D455 또는 웹캠 또는 비디오 파일)
      ↓ RGB 프레임
[RTMO-l (rtmlib, CUDA)]
      ↓ N명 × (bbox, keypoints(17,2), scores(17,))
[BoxMOT BotSort + OSNet Re-ID]
      ↓ N명 × (track_id, bbox, keypoints)
[SkeletonRenderer]
      ↓ track_id별 고유 색상 스켈레톤 + ID 텍스트 오버레이
[OpenCV imshow 창]
```

---

## 왜 ByteTrack 대신 BotSort + Re-ID 인가

| 항목 | ByteTrack (motion only) | BotSort + OSNet Re-ID |
|------|------------------------|-----------------------|
| 추적 방식 | 바운딩박스 위치/속도만 사용 | 위치 + 외형(appearance) 특징 |
| 가림(occlusion) 복구 | 취약 (재등장 시 ID 변경) | 강함 (얼굴/복장으로 동일인 재매핑) |
| ID Switch | 혼잡 장면에서 빈번 | 대폭 감소 |
| 처리 속도 | 더 빠름 (720 FPS) | 약간 느림 (~13 FPS + 추론) |
| 권장 상황 | 인원 수가 적고 겹침 없음 | 다수 혼잡, 가림 발생 |

→ **다수 인원 + 혼잡 장면** 목적에 **BotSort + OSNet Re-ID 최적**

---

## 기술 스택

| 역할 | 라이브러리 |
|------|-----------|
| 카메라 입력 | `pyrealsense2 >= 2.55` 또는 `cv2.VideoCapture` |
| 포즈 감지 | `rtmlib` (RTMO-l, ONNX, CUDA) |
| Re-ID 추적 | `boxmot >= 11.0` (BotSort + OSNet Re-ID) |
| 시각화 | `opencv-python >= 4.9` |
| 수치 연산 | `numpy >= 1.24`, `scipy >= 1.11` |

### requirements.txt
```
pyrealsense2>=2.55.0
rtmlib>=0.0.5
boxmot>=11.0.0
numpy>=1.24.0
scipy>=1.11.0
opencv-python>=4.9.0
```

---

## 프로젝트 구조
```
skeleton-reid-viewer/
├── CLAUDE.md
├── requirements.txt
├── pyproject.toml
├── config/
│   └── settings.yaml
└── src/
    └── skeleton_viewer/
        ├── __init__.py
        ├── __main__.py          # 진입점, 메인 루프
        ├── camera.py            # 카메라 입력 통합 래퍼 (RealSense / 웹캠 / 파일)
        ├── pose_detector.py     # RTMO-l 포즈 감지 (rtmlib)
        ├── tracker.py           # BoxMOT BotSort + Re-ID 래퍼
        ├── renderer.py          # OpenCV 스켈레톤 시각화
        └── utils.py             # 색상 팔레트, FPS 측정, bbox 유틸
```

---

## config/settings.yaml
```yaml
camera:
  source: 0               # 0=웹캠, 1=외부카메라, "realsense"=D455, "video.mp4"=파일
  width: 1280
  height: 720
  fps: 30

pose:
  model: rtmo-l           # rtmo-s / rtmo-m / rtmo-l
  backend: onnxruntime
  device: cuda
  score_threshold: 0.4    # 이 값 미만 keypoint는 미감지로 처리

tracker:
  type: botsort           # botsort (Re-ID 포함) 권장
  reid_model: osnet_x0_25_msmt17   # OSNet Re-ID 모델 (boxmot 자동 다운로드)
  device: cuda
  track_thresh: 0.5       # 감지 신뢰도 임계값
  match_thresh: 0.8       # 트랙-감지 매칭 임계값
  track_buffer: 60        # ID 소실 후 유지 프레임 수 (30fps 기준 2초)

display:
  window_name: "Multi-Person Skeleton Re-ID"
  show_bbox: true          # 바운딩박스 표시 여부
  show_track_id: true      # Track ID 텍스트 표시 여부
  show_confidence: false   # 관절 신뢰도 표시 여부
  show_fps: true           # FPS 표시 여부
  skeleton_thickness: 2    # 스켈레톤 선 굵기
  keypoint_radius: 4       # 관절 원 반지름
  max_persons: 10          # 시각화할 최대 인원 수
```

---

## 모듈별 구현 명세

### camera.py

- `CameraSource` 클래스: 카메라 소스를 통합 추상화
  - 생성자: `source` (int/str), `width`, `height`, `fps`
  - `source == "realsense"` → `pyrealsense2` 파이프라인 사용
  - `source`가 int 또는 비디오 파일 경로 → `cv2.VideoCapture` 사용
  - `start()`: 카메라/파이프라인 초기화
  - `read()` → `(success: bool, frame_bgr: np.ndarray)`
  - `stop()`: 리소스 해제
  - RealSense 사용 시 컬러 스트림만 활성화 (깊이 불필요)

---

### pose_detector.py

- `PoseDetector` 클래스
  - 생성자: `mode='performance'`, `backend='onnxruntime'`, `device='cuda'`, `score_threshold=0.4`
  - 내부: `rtmlib.PoseTracker(Body, mode=mode, det_frequency=1, backend=backend, device=device)` 생성
  - `detect(frame_bgr)` → `DetectionResult` 반환

- `DetectionResult` 데이터 클래스:
```python
  @dataclass
  class DetectionResult:
      keypoints: np.ndarray    # (N, 17, 2) 픽셀 좌표
      scores:    np.ndarray    # (N, 17)    관절별 신뢰도
      bboxes:    np.ndarray    # (N, 4)     x1,y1,x2,y2 (keypoints에서 자동 계산)
      num_persons: int
```

- `bboxes` 계산 방법: 각 인원의 score >= threshold 관절들의 min/max 좌표로 bbox 생성
  - 여유 패딩: bbox에 상하좌우 10% 추가

- **COCO 17 keypoint 인덱스**:
```
  0:nose,  1:left_eye,  2:right_eye,  3:left_ear,  4:right_ear
  5:left_shoulder,  6:right_shoulder
  7:left_elbow,     8:right_elbow
  9:left_wrist,    10:right_wrist
  11:left_hip,     12:right_hip
  13:left_knee,    14:right_knee
  15:left_ankle,   16:right_ankle
```

- **COCO 스켈레톤 연결 (18쌍)**:
```python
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
```

---

### tracker.py

- `PersonTracker` 클래스 (BoxMOT BotSort 래퍼)
  - 생성자: `reid_model='osnet_x0_25_msmt17'`, `device='cuda'`, `track_thresh=0.5`, `match_thresh=0.8`, `track_buffer=60`
  - 내부: `boxmot.BotSort(reid_weights=Path(reid_model+'.pt'), device=device, half=False)` 생성
    - boxmot이 reid 모델 가중치를 자동 다운로드함
  - `update(detection_result, frame_bgr)` → `list[TrackedPerson]`

- `TrackedPerson` 데이터 클래스:
```python
  @dataclass
  class TrackedPerson:
      track_id:  int             # 고유 Re-ID 기반 추적 ID
      keypoints: np.ndarray      # (17, 2) 픽셀 좌표
      scores:    np.ndarray      # (17,)   관절 신뢰도
      bbox:      np.ndarray      # (4,)    x1,y1,x2,y2
      confidence: float          # 감지 전체 신뢰도
```

- `update()` 내부 처리:
  1. `DetectionResult.bboxes` + `DetectionResult.scores.mean(axis=1)` 를 conf로 사용
  2. `(N, 6) = (x1, y1, x2, y2, conf, cls=0)` 형식으로 dets 배열 구성
  3. `botsort.update(dets, frame_bgr)` 호출
  4. 반환 `(N, 8) = (x1, y1, x2, y2, track_id, conf, cls, det_ind)` 파싱
  5. `det_ind`로 원래 keypoints/scores와 매핑하여 `TrackedPerson` 리스트 구성
  6. track_id가 없는 감지 결과 (신규 등장 중) 는 임시 ID로 표시

---

### renderer.py

- `SkeletonRenderer` 클래스

- **색상 팔레트**: track_id별 고유 색상 자동 할당
  - 미리 정의된 20가지 구분 가능한 BGR 색상 목록 사용
  - `track_id % 20` 으로 색상 순환
  - 색상은 프로그램 실행 중 동일 track_id에 항상 동일 색상 유지

- `render(frame_bgr, tracked_persons, fps)` → 오버레이된 `frame_bgr` 반환
  - 각 인원에 대해 `_draw_skeleton()`, `_draw_bbox()`, `_draw_label()` 순서로 호출

- `_draw_skeleton(frame, person, color)`:
  - `SKELETON_CONNECTIONS`의 각 쌍에 대해:
    - 양쪽 관절의 score가 모두 `score_threshold` 이상일 때만 선 그림
    - `cv2.line(frame, pt1, pt2, color, thickness)`
  - 각 관절 위치에 `cv2.circle(frame, pt, radius, color, -1)` 그림
  - score가 낮은 관절은 반투명하게 표시 (색상에 alpha 적용)

- `_draw_bbox(frame, person, color)`:
  - `show_bbox=True`일 때: `cv2.rectangle(frame, pt1, pt2, color, 2)` 그림

- `_draw_label(frame, person, color)`:
  - `show_track_id=True`일 때: bbox 상단에 `"ID: {track_id}"` 텍스트 표시
  - 텍스트 배경 사각형(반투명 검정) + 흰색 텍스트로 가독성 확보
  - 텍스트 크기: `cv2.FONT_HERSHEY_SIMPLEX, 0.7`

- `_draw_fps(frame, fps)`:
  - `show_fps=True`일 때: 화면 좌상단에 `"FPS: {fps:.1f}"` 표시

- **화면 좌하단 정보 패널** (항상 표시):
  - `"Persons: {n}"` — 현재 감지된 인원 수
  - `"[Q] Quit  [S] Screenshot  [P] Pause"` — 키보드 단축키 안내

---

### utils.py

- `ColorPalette` 클래스:
  - 구분 가능한 20가지 BGR 색상 미리 정의
  - `get_color(track_id)` → `(B, G, R)` 튜플 반환

- `FPSCounter` 클래스:
  - `update()`: 현재 시간 기록
  - `get_fps()` → `float`: 최근 30프레임 평균 FPS 반환

- `keypoints_to_bbox(keypoints, scores, threshold, padding)` → `np.ndarray (4,)`:
  - 유효 관절(score >= threshold)의 min/max 좌표 + 패딩으로 bbox 계산
  - 모든 관절이 threshold 미만이면 `None` 반환

---

### __main__.py

- `argparse` CLI 인자:
  - `--config`: 설정 파일 경로 (기본값: `config/settings.yaml`)
  - `--source`: 카메라 소스 오버라이드 (예: `0`, `realsense`, `video.mp4`)
  - `--model`: RTMO 모델 오버라이드 (`rtmo-s`, `rtmo-m`, `rtmo-l`)
  - `--no-reid`: Re-ID 비활성화하고 ByteTrack만 사용 (비교 테스트용)
  - `--save`: 결과 영상 저장 경로 (예: `output.mp4`)

- **초기화 순서**:
  1. settings.yaml 로드 (CLI 인자로 오버라이드)
  2. `CameraSource` 초기화 및 `start()`
  3. `PoseDetector` 초기화 (RTMO-l, CUDA, rtmlib 모델 자동 다운로드)
  4. `PersonTracker` 초기화 (BotSort, OSNet Re-ID 모델 자동 다운로드)
  5. `SkeletonRenderer` 초기화
  6. `FPSCounter` 초기화
  7. `--save` 지정 시 `cv2.VideoWriter` 초기화

- **메인 루프**:
```
  while True:
      1. camera.read() → (success, frame_bgr)
      2. pose_detector.detect(frame_bgr) → DetectionResult
      3. tracker.update(DetectionResult, frame_bgr) → [TrackedPerson, ...]
      4. fps_counter.update()
      5. renderer.render(frame_bgr, tracked_persons, fps_counter.get_fps())
      6. cv2.imshow(window_name, rendered_frame)
      7. --save 지정 시 VideoWriter.write(rendered_frame)
      8. 키 입력 처리:
           'q' 또는 ESC → 종료
           's' → 현재 프레임 PNG 스크린샷 저장 (screenshot_YYYYMMDD_HHMMSS.png)
           'p' → 일시 정지 (재개 시 다시 'p')
           'b' → bbox 표시 토글
           'i' → ID 텍스트 표시 토글
```

- `KeyboardInterrupt` 및 종료 시: `camera.stop()`, `cv2.destroyAllWindows()`, VideoWriter 해제

---

## 시각화 예시 레이아웃
```
┌────────────────────────────────────────────┐
│ FPS: 48.3                                  │
│                                            │
│   [ID:1 파란색 스켈레톤]  [ID:2 빨간색]     │
│                                            │
│   [ID:3 초록색 스켈레톤]  [ID:7 노란색]     │
│                                            │
│ Persons: 4  [Q]Quit [S]Screenshot [P]Pause │
└────────────────────────────────────────────┘
```

- 각 인원: 고유 색상 바운딩박스 + 스켈레톤 선 + 관절 원 + "ID: N" 텍스트
- 동일 인물이 화면을 벗어났다가 재등장해도 같은 색상 ID 유지 (Re-ID 덕분)

---

## 실행 방법
```bash
# 의존성 설치
pip install -e .

# 웹캠으로 실행 (기본)
python -m skeleton_viewer

# RealSense D455로 실행
python -m skeleton_viewer --source realsense

# 비디오 파일로 테스트
python -m skeleton_viewer --source test_video.mp4

# Re-ID 없이 ByteTrack만 사용 (비교용)
python -m skeleton_viewer --source realsense --no-reid

# 결과 영상 저장
python -m skeleton_viewer --source realsense --save output.mp4

# 가벼운 모델로 빠른 테스트
python -m skeleton_viewer --model rtmo-s
```

---

## 성능 예상 (RTX 5070 12GB)

| 모델 | RTMO 추론 | BotSort+ReID | 전체 FPS |
|------|---------|-------------|---------|
| RTMO-s + OSNet | ~8ms | ~5ms | ~75 FPS |
| RTMO-m + OSNet | ~12ms | ~5ms | ~58 FPS |
| RTMO-l + OSNet | ~18ms | ~5ms | ~43 FPS |

**RTMO-l + Re-ID 기준 약 40~45 FPS** — 충분한 실시간 성능

---

## 트러블슈팅

| 증상 | 원인 | 해결 |
|------|------|------|
| Re-ID 모델 다운로드 실패 | 인터넷 연결 또는 방화벽 | 수동으로 `osnet_x0_25_msmt17.pt` 다운로드 후 `~/.boxmot/` 경로에 배치 |
| RTMO 모델 초기 실행 느림 | ONNX 모델 첫 다운로드 | rtmlib가 자동 다운로드, 이후 캐시 사용 |
| CUDA out of memory | VRAM 부족 | `rtmo-s`로 모델 변경, 또는 입력 해상도 낮추기 |
| ID가 자주 바뀜 | Re-ID 특징 추출 실패 | `track_buffer` 증가 (60→90), 조명 개선 |
| OpenCV 창이 반응 없음 | `cv2.waitKey()` 누락 | 메인 루프에 `cv2.waitKey(1)` 확인 |
| RealSense 연결 실패 | USB 3.0 포트 필요 | USB-C 또는 USB 3.0 포트 사용, librealsense2 드라이버 확인 |