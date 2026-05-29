# ══════════════════════════════════════════════════════════════
# app/ui/widgets/camera_widget.py
# Live camera display with MediaPipe landmark overlay
# ══════════════════════════════════════════════════════════════

import cv2
import numpy as np
from PySide6.QtWidgets import QLabel
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap

from app.ui.styles.theme import Colors


class CameraWidget(QLabel):
    """
    Displays camera frames with optional landmark overlay.
    Receives frames via set_frame() from the camera thread.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)

        self.setStyleSheet(f"""
            background-color: {Colors.BG_CARD};
            border-radius: 4px;
        """)

        # Placeholder text
        self.setText('Camera starting...')
        self.setStyleSheet(self.styleSheet() + f"""
            color: {Colors.TEXT_DIM};
            font-size: 12px;
            font-family: 'Consolas', monospace;
        """)

    def set_frame(self, frame: np.ndarray):
        """
        Update display with a new BGR frame from OpenCV.

        Args:
            frame: numpy array (H, W, 3) BGR format
        """
        if frame is None:
            return

        h, w, ch = frame.shape

        # Convert BGR → RGB for Qt
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create QImage
        bytes_per_line = ch * w
        q_img = QImage(
            rgb.data, w, h, bytes_per_line,
            QImage.Format.Format_RGB888
        )

        # Scale to widget size maintaining aspect ratio
        pixmap = QPixmap.fromImage(q_img)
        scaled = pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.setPixmap(scaled)