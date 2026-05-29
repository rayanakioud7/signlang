# ══════════════════════════════════════════════════════════════
# app/core/camera.py
# Threaded camera capture with MediaPipe landmark drawing
# ══════════════════════════════════════════════════════════════

import cv2
import numpy as np
import time
from PySide6.QtCore import QThread, Signal

import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_drawing  = mp.solutions.drawing_utils


class CameraThread(QThread):
    """
    Background thread that captures webcam frames,
    runs MediaPipe Holistic, and emits:
      - frame_ready:   BGR frame with landmarks drawn
      - results_ready: raw MediaPipe results for inference
      - fps_updated:   current FPS
    """

    frame_ready   = Signal(np.ndarray)       # BGR frame
    results_ready = Signal(object, float)     # mediapipe results, timestamp
    fps_updated   = Signal(float)            # FPS value

    def __init__(self, camera_index=0, width=640, height=480):
        super().__init__()
        self.camera_index = camera_index
        self.width        = width
        self.height       = height
        self._running     = False

    def run(self):
        """Main capture loop — runs in background thread."""
        self._running = True

        cap = cv2.VideoCapture(self.camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, 30)

        if not cap.isOpened():
            print(f"[Camera] Cannot open camera {self.camera_index}")
            return

        print(f"[Camera] Opened camera {self.camera_index} "
              f"({self.width}x{self.height})")

        fps_counter = 0
        fps_timer   = time.time()

        with mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as holistic:

            while self._running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    cap.grab()
                    time.sleep(0.01)
                    continue

                # Resize if needed
                if frame.shape[1] != self.width or \
                   frame.shape[0] != self.height:
                    frame = cv2.resize(
                        frame, (self.width, self.height))

                # MediaPipe processing
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = holistic.process(rgb)
                rgb.flags.writeable = True

                # Emit results for inference thread
                self.results_ready.emit(results, time.time())

                # Draw landmarks on frame
                display = frame.copy()
                self._draw_landmarks(display, results)

                # Emit frame for display
                self.frame_ready.emit(display)

                # FPS calculation
                fps_counter += 1
                now = time.time()
                if now - fps_timer >= 1.0:
                    fps = fps_counter / (now - fps_timer)
                    self.fps_updated.emit(fps)
                    fps_counter = 0
                    fps_timer   = now

        cap.release()
        print("[Camera] Released")

    def stop(self):
        """Signal the thread to stop."""
        self._running = False
        self.wait(3000)

    def _draw_landmarks(self, frame, results):
        """Draw MediaPipe landmarks on the frame."""

        if results.face_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.face_landmarks,
                mp_holistic.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(60, 60, 60), thickness=1),
            )

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(
                    color=(0, 200, 255), thickness=2),
                mp_drawing.DrawingSpec(
                    color=(0, 200, 255), thickness=2),
            )

        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(
                    color=(0, 255, 100), thickness=2),
                mp_drawing.DrawingSpec(
                    color=(0, 255, 100), thickness=2),
            )

        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(
                    color=(255, 100, 0), thickness=2),
                mp_drawing.DrawingSpec(
                    color=(255, 100, 0), thickness=2),
            )