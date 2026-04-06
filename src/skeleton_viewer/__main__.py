"""진입점 — 메인 루프."""

from __future__ import annotations

import argparse
import datetime
import os
import sys
from pathlib import Path

# TensorRT DLL 경로를 PATH에 추가 (onnxruntime TensorRT provider용)
_trt_libs = Path(sys.prefix) / "Lib" / "site-packages" / "tensorrt_libs"
if _trt_libs.exists():
    os.add_dll_directory(str(_trt_libs))
    os.environ["PATH"] = str(_trt_libs) + os.pathsep + os.environ.get("PATH", "")

import cv2
import yaml

from .camera import CameraSource
from .depth_utils import keypoints_to_3d
from .kalman_filter import KeypointSmoother
from .pose_detector import PoseDetector
from .tracker import PersonTracker
from .renderer import SkeletonRenderer
from .utils import FPSCounter


def load_config(config_path: str) -> dict:
    """settings.yaml을 로드한다."""
    path = Path(config_path)
    if not path.exists():
        print(f"[Config] {config_path} 없음, 기본값 사용")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_source(value: str) -> int | str:
    """CLI source 값을 int 또는 str로 변환한다."""
    if value.isdigit():
        return int(value)
    return value


def select_pipeline_gui() -> tuple[str, bool] | None:
    """tkinter GUI 창으로 파이프라인과 TensorRT 옵션을 선택한다.

    Returns:
        (pipeline, use_tensorrt) 튜플, 창을 닫으면 None
    """
    import tkinter as tk

    result = [None]

    root = tk.Tk()
    root.title("Skeleton Re-ID Viewer — 설정")
    root.resizable(False, False)

    # 창 크기 및 화면 중앙 배치
    win_w, win_h = 460, 370
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    x = (screen_w - win_w) // 2
    y = (screen_h - win_h) // 2
    root.geometry(f"{win_w}x{win_h}+{x}+{y}")

    # 제목
    tk.Label(
        root, text="Multi-Person Skeleton Re-ID Viewer",
        font=("Segoe UI", 13, "bold"), pady=12,
    ).pack()

    # --- 파이프라인 선택 ---
    tk.Label(
        root, text="포즈 감지 파이프라인",
        font=("Segoe UI", 10, "bold"), anchor="w",
    ).pack(fill="x", padx=30)

    selected = tk.StringVar(value="one-stage")

    pipe_frame = tk.Frame(root)
    pipe_frame.pack(fill="x", padx=30)

    tk.Radiobutton(
        pipe_frame, text="1단계 — RTMO-l  (빠른 속도, 낮은 메모리)",
        variable=selected, value="one-stage",
        font=("Segoe UI", 10), anchor="w",
    ).pack(fill="x", pady=4)

    tk.Radiobutton(
        pipe_frame, text="2단계 — YOLOX-X + RTMPose-X  (높은 정밀도)",
        variable=selected, value="two-stage",
        font=("Segoe UI", 10), anchor="w",
    ).pack(fill="x", pady=4)

    # --- 가속 옵션 ---
    sep = tk.Frame(root, height=1, bg="#cccccc")
    sep.pack(fill="x", padx=30, pady=8)

    tk.Label(
        root, text="GPU 가속",
        font=("Segoe UI", 10, "bold"), anchor="w",
    ).pack(fill="x", padx=30)

    trt_var = tk.BooleanVar(value=True)
    trt_frame = tk.Frame(root)
    trt_frame.pack(fill="x", padx=30)

    tk.Checkbutton(
        trt_frame, text="TensorRT + FP16  (최대 3배 속도 향상, 첫 실행 시 빌드 소요)",
        variable=trt_var,
        font=("Segoe UI", 10), anchor="w",
    ).pack(fill="x", pady=4)

    # --- 버튼 ---
    btn_frame = tk.Frame(root, pady=14)
    btn_frame.pack()

    def on_start():
        result[0] = (selected.get(), trt_var.get())
        root.destroy()

    def on_cancel():
        root.destroy()

    tk.Button(
        btn_frame, text="시작", command=on_start,
        font=("Segoe UI", 11, "bold"), width=10, height=1,
    ).pack(side="left", padx=10)

    tk.Button(
        btn_frame, text="취소", command=on_cancel,
        font=("Segoe UI", 11), width=10, height=1,
    ).pack(side="left", padx=10)

    root.protocol("WM_DELETE_WINDOW", on_cancel)
    root.mainloop()

    return result[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Person Skeleton Re-ID Viewer")
    parser.add_argument("--config", default="config/settings.yaml", help="설정 파일 경로")
    parser.add_argument("--source", default=None, help="카메라 소스 오버라이드")
    parser.add_argument("--model", default=None, help="RTMO 모델 (rtmo-s/m/l)")
    parser.add_argument("--pipeline", default=None, choices=["one-stage", "two-stage"],
                        help="파이프라인 선택 (one-stage / two-stage)")
    parser.add_argument("--tensorrt", action="store_true", help="TensorRT + FP16 가속 활성화")
    parser.add_argument("--no-reid", action="store_true", help="Re-ID 비활성화 (ByteTrack만)")
    parser.add_argument("--save", default=None, help="결과 영상 저장 경로")
    args = parser.parse_args()

    # 설정 로드
    cfg = load_config(args.config)
    cam_cfg = cfg.get("camera", {})
    pose_cfg = cfg.get("pose", {})
    tracker_cfg = cfg.get("tracker", {})
    display_cfg = cfg.get("display", {})

    # 파이프라인 선택: CLI 인자 > GUI 메뉴
    if args.pipeline:
        pipeline = args.pipeline
        use_tensorrt = args.tensorrt
    else:
        gui_result = select_pipeline_gui()
        if gui_result is None:
            print("[Main] 취소됨")
            return
        pipeline, use_tensorrt = gui_result

    # CLI 오버라이드 적용
    source = parse_source(args.source) if args.source else cam_cfg.get("source", 0)
    model = args.model or pose_cfg.get("model", "rtmo-l")

    # 1. 카메라 초기화
    camera = CameraSource(
        source=source,
        width=cam_cfg.get("width", 1280),
        height=cam_cfg.get("height", 720),
        fps=cam_cfg.get("fps", 30),
    )
    camera.start()

    # 2. 포즈 감지기 초기화
    detector = PoseDetector(
        model=model,
        pipeline=pipeline,
        backend=pose_cfg.get("backend", "onnxruntime"),
        device=pose_cfg.get("device", "cuda"),
        score_threshold=pose_cfg.get("score_threshold", 0.4),
        use_tensorrt=use_tensorrt,
    )

    # 3. 추적기 초기화
    tracker = PersonTracker(
        reid_model=tracker_cfg.get("reid_model", "osnet_x0_25_msmt17"),
        device=tracker_cfg.get("device", "cuda"),
        track_thresh=tracker_cfg.get("track_thresh", 0.5),
        match_thresh=tracker_cfg.get("match_thresh", 0.8),
        track_buffer=tracker_cfg.get("track_buffer", 60),
    )

    # 4. 렌더러 초기화
    score_th = pose_cfg.get("score_threshold", 0.4)
    renderer = SkeletonRenderer(
        score_threshold=score_th,
        show_bbox=display_cfg.get("show_bbox", True),
        show_track_id=display_cfg.get("show_track_id", True),
        show_confidence=display_cfg.get("show_confidence", False),
        show_fps=display_cfg.get("show_fps", True),
        skeleton_thickness=display_cfg.get("skeleton_thickness", 2),
        keypoint_radius=display_cfg.get("keypoint_radius", 4),
        max_persons=display_cfg.get("max_persons", 10),
    )

    # 5. 키포인트 스무더 (칼만 필터)
    smoother = KeypointSmoother(level=3)

    # 6. FPS 카운터
    fps_counter = FPSCounter()

    # 6. VideoWriter (선택)
    writer: cv2.VideoWriter | None = None
    window_name = display_cfg.get("window_name", "Multi-Person Skeleton Re-ID")

    paused = False

    print(f"\n[Main] 시작 — source={source}, model={model}, pipeline={pipeline}")
    depth_mode = "3D" if camera.has_depth else "2D"
    print(f"[Main] 모드: {depth_mode} (깊이 {'활성화' if camera.has_depth else '비활성화'})")
    print(f"[Main] 칼만 필터: 레벨 {smoother.level} (1=최소 ~ 5=최���)")
    print(f"[Main] ��: [Q]종료 [S]스크린샷 [P]일시정지 [B]bbox [I]ID [D]깊이")
    print(f"[Main]     [K]칼만토글 [+/=]스무딩↑ [-]스무딩↓\n")

    try:
        while True:
            if not paused:
                frame_data = camera.read()
                if not frame_data.success:
                    print("[Main] 프레임 읽기 실패, 종료")
                    break
                frame = frame_data.color

                # 포즈 감지
                det = detector.detect(frame)

                # ���적
                tracked = tracker.update(det, frame)

                # ���만 필터 적용 (키포인트 스무딩 + 가림 예측)
                score_th = pose_cfg.get("score_threshold", 0.4)
                active_ids = set()
                for person in tracked:
                    active_ids.add(person.track_id)
                    person.keypoints = smoother.smooth(
                        person.track_id, person.keypoints, person.scores, score_th,
                    )
                smoother.cleanup(active_ids)

                # 3D 좌표 변환 (RealSense 깊이맵이 있을 때)
                if frame_data.depth is not None and frame_data.intrinsics:
                    score_th = pose_cfg.get("score_threshold", 0.4)
                    for person in tracked:
                        person.keypoints_3d = keypoints_to_3d(
                            person.keypoints,
                            person.scores,
                            frame_data.depth,
                            frame_data.depth_scale,
                            frame_data.intrinsics,
                            score_threshold=score_th,
                        )

                # FPS 갱신
                fps_counter.update()
                fps = fps_counter.get_fps()

                # 렌더링
                rendered = renderer.render(
                    frame, tracked, fps,
                    smoother_info=(smoother.enabled, smoother.level),
                )

                # VideoWriter 초기화 (첫 프레임)
                if args.save and writer is None:
                    h, w = rendered.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.save, fourcc, 30, (w, h))
                    print(f"[Main] 영상 저장: {args.save}")

                if writer is not None:
                    writer.write(rendered)
            else:
                # 일시 정지 상태 — 마지막 렌더링 프레임 유지
                pass

            cv2.imshow(window_name, rendered)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:  # q 또는 ESC
                break
            elif key == ord("s"):
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = f"screenshot_{ts}.png"
                cv2.imwrite(fname, rendered)
                print(f"[Main] 스크린샷 저장: {fname}")
            elif key == ord("p"):
                paused = not paused
                print(f"[Main] {'일시정지' if paused else '재개'}")
            elif key == ord("b"):
                renderer.toggle_bbox()
            elif key == ord("i"):
                renderer.toggle_track_id()
            elif key == ord("d"):
                renderer.toggle_depth()
            elif key == ord("k"):
                smoother.toggle()
                state = "ON" if smoother.enabled else "OFF"
                print(f"[Main] 칼만 필터: {state} (레벨 {smoother.level})")
            elif key == ord("=") or key == ord("+"):
                lv = smoother.increase_level()
                print(f"[Main] 스무딩 레벨: {lv}")
            elif key == ord("-"):
                lv = smoother.decrease_level()
                print(f"[Main] 스무딩 레벨: {lv}")

    except KeyboardInterrupt:
        print("\n[Main] Ctrl+C — 종료")
    finally:
        camera.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        print("[Main] 정리 완료")


if __name__ == "__main__":
    main()
