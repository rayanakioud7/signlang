# ══════════════════════════════════════════════════════════════
# app/ui/views/recorder_view.py
# Personal data collection interface
# ══════════════════════════════════════════════════════════════

import time
import numpy as np
from pathlib import Path
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QFrame, QGridLayout,
    QProgressBar,
)
from PySide6.QtCore import Qt, Signal, QTimer

from app.config import CONVERSATIONAL_SUBSET, PERSONAL_RAW, T_MAX, SIGN_MAP_PATH
import json
from app.ui.styles.theme import Colors


class SignChip(QPushButton):
    """Clickable sign button with sample count badge."""

    selected_sign = Signal(str)

    def __init__(self, sign: str, count: int = 0,
                 target: int = 15, parent=None):
        super().__init__(parent)

        self.sign   = sign
        self.count  = count
        self.target = target

        self.setFixedHeight(28)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clicked.connect(lambda: self.selected_sign.emit(self.sign))
        self._update_style()

    def set_count(self, count: int):
        self.count = count
        self._update_style()

    def _update_style(self):
        is_complete = self.count >= self.target

        if is_complete:
            bg    = Colors.GOLD_DIM
            border = Colors.GOLD
            color  = Colors.GOLD
            text   = f'{self.sign.upper()} ({self.count})'
        else:
            bg     = Colors.BG_INPUT
            border = Colors.BORDER
            color  = Colors.TEXT
            text   = f'{self.sign.upper()} ({self.count})'

        self.setText(text)
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 2px;
                color: {color};
                font-size: 10px;
                font-weight: 600;
                padding: 2px 6px;
            }}
            QPushButton:checked {{
                border-color: {Colors.GOLD};
                background-color: {Colors.GOLD_DIM};
                color: {Colors.GOLD};
            }}
            QPushButton:hover {{
                border-color: {Colors.GOLD};
            }}
        """)


class RecorderView(QWidget):
    """
    Data collection view.

    Connects to the camera thread from MainWindow.
    Records 64-frame landmark sequences when the user clicks Record.
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.current_sign   = None
        self.is_recording   = False
        self.record_buffer  = []
        self.target_samples = 15
        self.sign_chips     = {}

        self._build_ui()

    def _build_ui(self):
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # ── Left: Camera + Controls ────────────────────
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)

        # Current sign display — compact bar
        self.sign_display = QLabel('SELECT A SIGN')
        self.sign_display.setAlignment(
            Qt.AlignmentFlag.AlignCenter)
        self.sign_display.setFixedHeight(32)
        self.sign_display.setStyleSheet(f"""
            font-size: 14px;
            font-weight: 700;
            color: {Colors.GOLD};
            font-family: 'Consolas', monospace;
            background-color: {Colors.BG_CARD};
            border: 1px solid {Colors.BORDER};
            border-radius: 4px;
        """)
        left_layout.addWidget(self.sign_display)

        # Camera display (reuses CameraWidget)
        from app.ui.widgets.camera_widget import CameraWidget
        self.camera_display = CameraWidget()
        left_layout.addWidget(self.camera_display, stretch=1)

        # Progress — compact container
        progress_container = QWidget()
        progress_container.setStyleSheet(f"""
            background-color: {Colors.BG_CARD};
            border: 1px solid {Colors.BORDER};
            border-radius: 4px;
            padding: 6px;
        """)
        progress_layout = QVBoxLayout(progress_container)
        progress_layout.setContentsMargins(0, 0, 0, 0)
        progress_layout.setSpacing(4)

        # Status text
        status_row = QHBoxLayout()
        self.status_label = QLabel('Select a sign and press Record')
        self.status_label.setStyleSheet(
            f'font-size: 10px; color: {Colors.TEXT_MUTED};')
        status_row.addWidget(self.status_label)

        self.count_label = QLabel('0 / 15')
        self.count_label.setStyleSheet(
            f'font-size: 10px; color: {Colors.GOLD}; '
            f'font-weight: 600; font-family: Consolas, monospace;')
        status_row.addWidget(self.count_label)
        progress_layout.addLayout(status_row)

        # Recording progress bar
        self.rec_progress = QProgressBar()
        self.rec_progress.setMaximum(T_MAX)
        self.rec_progress.setValue(0)
        self.rec_progress.setTextVisible(False)
        self.rec_progress.setFixedHeight(4)
        progress_layout.addWidget(self.rec_progress)

        # Sample progress bar
        self.sample_progress = QProgressBar()
        self.sample_progress.setMaximum(self.target_samples)
        self.sample_progress.setValue(0)
        self.sample_progress.setTextVisible(False)
        self.sample_progress.setFixedHeight(4)
        progress_layout.addWidget(self.sample_progress)

        # Buttons — compact row
        btn_row = QHBoxLayout()

        self.record_btn = QPushButton('Record (Space)')
        self.record_btn.setProperty('class', 'primary')
        self.record_btn.setEnabled(False)
        self.record_btn.setFixedHeight(30)
        self.record_btn.clicked.connect(self.start_recording)
        btn_row.addWidget(self.record_btn)

        self.skip_btn = QPushButton('Skip')
        self.skip_btn.setFixedHeight(30)
        self.skip_btn.clicked.connect(self.skip_sign)
        btn_row.addWidget(self.skip_btn)

        progress_layout.addLayout(btn_row)
        left_layout.addWidget(progress_container)

        main_layout.addWidget(left, stretch=3)

        # ── Right: Sign grid ──────────────────────────
        right = QWidget()
        right.setStyleSheet(f"""
            background-color: {Colors.BG_CARD};
            border: 1px solid {Colors.BORDER};
            border-radius: 4px;
        """)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(4)

        # Title
        grid_title = QLabel('67 Signs')
        grid_title.setStyleSheet(f"""
            font-size: 9px; font-weight: 700;
            color: {Colors.TEXT_DIM};
            letter-spacing: 2px;
        """)
        right_layout.addWidget(grid_title)

        # Scroll area for chips
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        grid_container = QWidget()
        self.grid_layout = QGridLayout(grid_container)
        self.grid_layout.setSpacing(2)

        # Load all 250 signs from sign map
        with open(str(SIGN_MAP_PATH)) as f:
            all_signs = sorted(json.load(f).keys())

        self.all_signs = all_signs

        # Grid title update
        grid_title.setText(f'{len(all_signs)} SIGNS')

        for i, sign in enumerate(all_signs):
            count = self._count_samples(sign)
            chip  = SignChip(sign, count, self.target_samples)
            chip.selected_sign.connect(self.select_sign)
            self.sign_chips[sign] = chip
            row = i // 5
            col = i % 5
            self.grid_layout.addWidget(chip, row, col)

        scroll.setWidget(grid_container)
        right_layout.addWidget(scroll)

        # Tips — compact, no emoji
        tips = QLabel(
            'Keep hands visible  |  Vary angle  |  '
            'Sign naturally  |  No backlighting'
        )
        tips.setWordWrap(True)
        tips.setStyleSheet(f"""
            font-size: 9px;
            color: {Colors.TEXT_DIM};
            padding: 4px;
        """)
        right_layout.addWidget(tips)

        main_layout.addWidget(right, stretch=1)

    def _count_samples(self, sign: str) -> int:
        sign_dir = PERSONAL_RAW / sign
        if sign_dir.exists():
            return len(list(sign_dir.glob('*.npy')))
        return 0

    def select_sign(self, sign: str):
        if self.is_recording:
            return

        # Uncheck all other chips
        for s, chip in self.sign_chips.items():
            chip.setChecked(s == sign)

        self.current_sign = sign
        self.sign_display.setText(sign.upper())
        self.record_btn.setEnabled(True)

        count = self._count_samples(sign)
        self.count_label.setText(
            f'{count} / {self.target_samples}')
        self.sample_progress.setValue(
            min(count, self.target_samples))
        self.status_label.setText(
            'Press Record or Space when ready')

    def start_recording(self):
        if self.current_sign is None or self.is_recording:
            return

        self.is_recording  = True
        self.record_buffer = []
        self.record_btn.setEnabled(False)
        self.record_btn.setText('Recording...')
        self.status_label.setText('Recording in progress...')
        self.rec_progress.setValue(0)

    def add_frame(self, landmarks: np.ndarray):
        """
        Called by MainWindow with raw (115, 3) landmarks.
        Accumulates frames during recording.
        """
        if not self.is_recording:
            return

        self.record_buffer.append(landmarks.copy())
        self.rec_progress.setValue(len(self.record_buffer))

        if len(self.record_buffer) >= T_MAX:
            self._save_recording()

    def _save_recording(self):
        sign     = self.current_sign
        save_dir = PERSONAL_RAW / sign
        save_dir.mkdir(parents=True, exist_ok=True)

        filename = f'sample_{int(time.time())}.npy'
        arr = np.array(self.record_buffer, dtype=np.float32)
        np.save(save_dir / filename, arr)

        self.is_recording  = False
        self.record_buffer = []
        self.rec_progress.setValue(0)
        self.record_btn.setEnabled(True)
        self.record_btn.setText('Record (Space)')

        # Update count
        count = self._count_samples(sign)
        self.count_label.setText(
            f'{count} / {self.target_samples}')
        self.sample_progress.setValue(
            min(count, self.target_samples))
        self.sign_chips[sign].set_count(count)

        if count >= self.target_samples:
            self.status_label.setText(
                f'{sign.upper()} complete')
            QTimer.singleShot(1500, self.skip_sign)
        else:
            remaining = self.target_samples - count
            self.status_label.setText(
                f'Saved. {remaining} remaining.')

        print(f"[Recorder] Saved {sign}/{filename}")

    def skip_sign(self):
        """Move to next incomplete sign."""
        for sign in self.all_signs:
            count = self._count_samples(sign)
            if count < self.target_samples:
                self.select_sign(sign)
                return

        self.status_label.setText('All signs complete.')
        self.record_btn.setEnabled(False)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            self.start_recording()
        elif event.key() == Qt.Key.Key_Right:
            self.skip_sign()
            
    def set_camera_frame(self, frame: np.ndarray):
        """Receive camera frame from MainWindow."""
        self.camera_display.set_frame(frame)