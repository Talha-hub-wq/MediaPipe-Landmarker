#!/usr/bin/env python3
"""
Live webcam using MediaPipe Tasks:

* ``holistic`` — one model: face mesh + body pose + hands (MediaPipe Holistic Landmarker).
* ``full`` — separate pipelines: Face Detection, Face Mesh (478 pts), Pose (33 body
  keypoints, similar role to OpenPose), Hand Landmarker.

**Note:** OpenPose is not part of MediaPipe; body keypoints here come from
``PoseLandmarker`` (33 landmarks). Holistic bundles face + pose + hands for speed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision import drawing_utils as mp_draw

from app.utils.model_asset import ensure_model_file
from app.utils.models_catalog import ensure_task_model
from app.utils.task_drawing import (
    CONNECTION_COLOR,
    LANDMARK_COLOR,
    draw_face_mesh_connections,
    draw_hands_from_result,
    draw_pose,
    draw_single_hand,
)

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def _bgr_to_mp(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


def run_holistic(camera: int) -> None:
    from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions

    path = str(ensure_task_model("holistic_landmarker"))
    options = HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=path),
        running_mode=VisionRunningMode.VIDEO,
        min_face_detection_confidence=0.5,
        output_face_blendshapes=False,
        output_segmentation_mask=False,
    )
    lm = HolisticLandmarker.create_from_options(options)
    cap = cv2.VideoCapture(camera)
    ts = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts += 33
            r = lm.detect_for_video(_bgr_to_mp(frame), ts)
            # Holistic face is ~468 landmarks: use contour mesh (no iris indices).
            if r.face_landmarks:
                draw_face_mesh_connections(
                    frame, r.face_landmarks, use_tesselation=False
                )
            if r.pose_landmarks:
                draw_pose(frame, r.pose_landmarks)
            draw_single_hand(frame, r.left_hand_landmarks)
            draw_single_hand(frame, r.right_hand_landmarks)
            cv2.putText(
                frame,
                "Holistic | face mesh + pose + hands | q=quit",
                (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("MediaPipe Live (holistic)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        lm.close()
        cap.release()
        cv2.destroyAllWindows()


def run_full(camera: int) -> None:
    from mediapipe.tasks.python.vision import (
        FaceDetector,
        FaceDetectorOptions,
        FaceLandmarker,
        FaceLandmarkerOptions,
        HandLandmarker,
        HandLandmarkerOptions,
        PoseLandmarker,
        PoseLandmarkerOptions,
    )

    det_path = str(ensure_task_model("blaze_face_short_range"))
    face_mesh_path = str(ensure_model_file())
    pose_path = str(ensure_task_model("pose_landmarker_lite"))
    hand_path = str(ensure_task_model("hand_landmarker"))

    fdet = FaceDetector.create_from_options(
        FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=det_path),
            running_mode=VisionRunningMode.VIDEO,
        )
    )
    flm = FaceLandmarker.create_from_options(
        FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=face_mesh_path),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=2,
            output_face_blendshapes=False,
        )
    )
    plm = PoseLandmarker.create_from_options(
        PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=pose_path),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=1,
            output_segmentation_masks=False,
        )
    )
    hlm = HandLandmarker.create_from_options(
        HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=hand_path),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=2,
        )
    )

    cap = cv2.VideoCapture(camera)
    ts = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts += 33
            mp_img = _bgr_to_mp(frame)

            dres = fdet.detect_for_video(mp_img, ts)
            for det in dres.detections:
                mp_draw.draw_detection(
                    frame,
                    det,
                    keypoint_drawing_spec=mp_draw.DrawingSpec(
                        color=LANDMARK_COLOR, circle_radius=2, thickness=-1
                    ),
                    bbox_drawing_spec=mp_draw.DrawingSpec(
                        color=CONNECTION_COLOR, thickness=2
                    ),
                )

            fres = flm.detect_for_video(mp_img, ts)
            for face_lm in fres.face_landmarks:
                draw_face_mesh_connections(frame, face_lm, use_tesselation=True)

            pres = plm.detect_for_video(mp_img, ts)
            for pose_lm in pres.pose_landmarks:
                draw_pose(frame, pose_lm)

            hres = hlm.detect_for_video(mp_img, ts)
            draw_hands_from_result(frame, hres)

            cv2.putText(
                frame,
                "Full: face det + mesh + pose + hands | q=quit",
                (8, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("MediaPipe Live (full stack)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        fdet.close()
        flm.close()
        plm.close()
        hlm.close()
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    p = argparse.ArgumentParser(description="MediaPipe live vision (webcam)")
    p.add_argument(
        "--mode",
        choices=("holistic", "full"),
        default="holistic",
        help="holistic: one bundled model. full: face detector + mesh + pose + hands.",
    )
    p.add_argument("--camera", type=int, default=0)
    args = p.parse_args()
    if args.mode == "holistic":
        run_holistic(args.camera)
    else:
        run_full(args.camera)


if __name__ == "__main__":
    main()
