#!/usr/bin/env python3
"""Local OpenCV webcam: face features + optional full body (pose arms/elbows + hands)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2

from app.analysis.facial_states import FacialMotionTracker
from app.analysis.hand_activity import HandActivityTracker
from app.services.body_tracking import HandVideoSession, PoseVideoSession
from app.services.face_service import VideoLandmarkerSession
from app.utils.feature_highlight import draw_feature_highlights, draw_status_bar
from app.utils.task_drawing import draw_hands_from_result, draw_pose


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Webcam: MediaPipe face (+ optional pose/hands for arms & elbows)"
    )
    parser.add_argument(
        "--mode",
        choices=("full", "face"),
        default="full",
        help="full: face + body pose (arms/elbows) + hands. face: face only.",
    )
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument(
        "--width", type=int, default=640, help="Capture width (if supported)"
    )
    parser.add_argument(
        "--height", type=int, default=480, help="Capture height (if supported)"
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    face_session = VideoLandmarkerSession()
    tracker = FacialMotionTracker()
    hand_tracker: HandActivityTracker | None = None
    pose_session: PoseVideoSession | None = None
    hand_session: HandVideoSession | None = None
    if args.mode == "full":
        hand_tracker = HandActivityTracker()
        pose_session = PoseVideoSession(num_poses=1)
        hand_session = HandVideoSession(num_hands=2)

    ts = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis = frame
            ts += 33

            if pose_session is not None:
                pres = pose_session.detect_bgr(frame, ts_ms=ts)
                for plm in pres.pose_landmarks:
                    draw_pose(vis, plm)

            hres = None
            if hand_session is not None:
                hres = hand_session.detect_bgr(frame, ts_ms=ts)
                draw_hands_from_result(vis, hres)

            hand_status = (
                hand_tracker.update(hres)
                if hand_tracker is not None and hres is not None
                else None
            )

            fres = face_session.detect_bgr(frame, ts_ms=ts)
            if fres.face_landmarks:
                for lm_list in fres.face_landmarks:
                    blend = (
                        fres.face_blendshapes[0]
                        if fres.face_blendshapes
                        else None
                    )
                    draw_feature_highlights(vis, lm_list)
                    draw_status_bar(
                        vis,
                        tracker.update(lm_list, blend),
                        hand_status=hand_status,
                    )
            else:
                cv2.putText(
                    vis,
                    "No face",
                    (16, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                if (
                    args.mode == "full"
                    and hand_status
                    and hand_status.get("count", 0) > 0
                ):
                    draw_status_bar(vis, {}, hand_status=hand_status, y0=54)
                elif args.mode == "full":
                    cv2.putText(
                        vis,
                        "Pose & hands still track — light your face for mesh",
                        (16, 54),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (200, 200, 200),
                        1,
                        cv2.LINE_AA,
                    )

            title = (
                "Face + pose (arms/elbows) + hands — q to quit"
                if args.mode == "full"
                else "Face only — q to quit"
            )
            cv2.imshow(title, vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        face_session.close()
        if pose_session is not None:
            pose_session.close()
        if hand_session is not None:
            hand_session.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
