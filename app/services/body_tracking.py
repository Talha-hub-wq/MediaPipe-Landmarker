"""VIDEO-mode Pose and Hand landmarkers (arms, elbows, wrists, fingers)."""

from __future__ import annotations

from typing import Any

import cv2
import mediapipe as mp

from app.utils.models_catalog import ensure_task_model

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions


def _bgr_to_mp_image(bgr) -> mp.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class PoseVideoSession:
    """Body pose: shoulders, elbows, wrists, hips, etc. (33 landmarks)."""

    def __init__(self, *, num_poses: int = 1) -> None:
        path = str(ensure_task_model("pose_landmarker_lite"))
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=VisionRunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._lm = PoseLandmarker.create_from_options(options)
        self._ts_ms = 0

    def detect_bgr(self, bgr, *, ts_ms: int | None = None, delta_ms: int = 33) -> Any:
        if ts_ms is not None:
            self._ts_ms = ts_ms
        else:
            self._ts_ms += int(delta_ms)
        return self._lm.detect_for_video(_bgr_to_mp_image(bgr), self._ts_ms)

    def close(self) -> None:
        self._lm.close()


class HandVideoSession:
    """Up to two hands × 21 landmarks."""

    def __init__(self, *, num_hands: int = 2) -> None:
        path = str(ensure_task_model("hand_landmarker"))
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._lm = HandLandmarker.create_from_options(options)
        self._ts_ms = 0

    def detect_bgr(self, bgr, *, ts_ms: int | None = None, delta_ms: int = 33) -> Any:
        if ts_ms is not None:
            self._ts_ms = ts_ms
        else:
            self._ts_ms += int(delta_ms)
        return self._lm.detect_for_video(_bgr_to_mp_image(bgr), self._ts_ms)

    def close(self) -> None:
        self._lm.close()
