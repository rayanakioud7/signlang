# ══════════════════════════════════════════════════════════════
# app/ui/main_window.py
# Main window — connects camera, inference, and UI
# ══════════════════════════════════════════════════════════════

import numpy as np
import torch
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTabWidget, QLabel, QLineEdit, QPushButton,
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont

from app.config import STRIDE_FRAMES, CAMERA_INDEX, CAMERA_WIDTH, CAMERA_HEIGHT
from app.ui.styles.theme import Colors
from app.ui.widgets.camera_widget import CameraWidget
from app.ui.widgets.subtitle_widget import SubtitleWidget
from app.ui.widgets.conversation_widget import ConversationWidget
from app.ui.widgets.status_bar import StatusBar

from app.core.camera import CameraThread
from app.core.inference import Preprocessor, WindowInference
from app.core.state_machine import StateMachine
from app.core.translator import GlossAccumulator, translate_glosses


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()

        # ── Core components ────────────────────────────
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[App] Device: {self.device}")

        self.preprocessor  = Preprocessor()
        self.inferencer    = WindowInference(self.device)
        self.state_machine = StateMachine()
        self.accumulator   = GlossAccumulator()
        self.frame_count   = 0

        # ── Build UI ──────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Header — 44px bar
        header = QWidget()
        header.setFixedHeight(44)
        header.setStyleSheet(f"""
            background-color: {Colors.BG_CARD};
            border-bottom: 1px solid {Colors.BORDER};
        """)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 0, 16, 0)

        title = QLabel('ASL Translator')
        title.setFont(QFont('Segoe UI', 16, QFont.Weight.Bold))
        title.setStyleSheet(f'color: {Colors.GOLD};')
        header_layout.addWidget(title)

        header_layout.addStretch()

        badge = QLabel('Exp11  ·  237 signs  ·  87.2%')
        badge.setStyleSheet(f"""
            color: {Colors.TEXT_MUTED};
            font-size: 12px;
            font-family: 'Consolas', monospace;
            background-color: {Colors.BG_INPUT};
            border: 1px solid {Colors.BORDER};
            border-radius: 4px;
            padding: 3px 10px;
        """)
        header_layout.addWidget(badge)
        layout.addWidget(header)

        # Tabs — flat style, text-only labels
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)

        self.tabs.addTab(
            self._build_translation_view(), 'Translate')

        # Tab 2: Recorder
        from app.ui.views.recorder_view import RecorderView
        self.recorder_view = RecorderView()
        self.tabs.addTab(self.recorder_view, 'Recorder')

        # Tab 3: Settings
        from app.ui.views.settings_view import SettingsView
        self.settings_view = SettingsView()
        self.settings_view.confidence_changed.connect(
            self._on_confidence_change)
        self.settings_view.pause_changed.connect(
            self._on_pause_change)
        self.settings_view.cooldown_changed.connect(
            self._on_cooldown_change)
        self.settings_view.stable_changed.connect(
            self._on_stable_change)
        self.tabs.addTab(self.settings_view, 'Settings')

        # Status bar
        self.status_bar = StatusBar()
        self.status_bar.update_model('Exp11 (21M)')
        self.status_bar.update_signs(237)
        layout.addWidget(self.status_bar)

        # ── Start camera thread ────────────────────────
        self.camera_thread = CameraThread(
            camera_index=CAMERA_INDEX,
            width=CAMERA_WIDTH,
            height=CAMERA_HEIGHT,
        )
        self.camera_thread.frame_ready.connect(
            self._on_frame)
        self.camera_thread.results_ready.connect(
            self._on_results)
        self.camera_thread.fps_updated.connect(
            self._on_fps)
        self.camera_thread.start()

        # ── Sentence boundary timer ────────────────────
        self.boundary_timer = QTimer()
        self.boundary_timer.setInterval(500)
        self.boundary_timer.timeout.connect(
            self._check_sentence_boundary)
        self.boundary_timer.start()

    def _build_translation_view(self) -> QWidget:
        view = QWidget()
        main_layout = QHBoxLayout(view)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(6)

        # Left: Camera + Subtitle + Gloss buffer
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(4)

        self.camera_widget = CameraWidget()
        left_layout.addWidget(self.camera_widget, stretch=1)

        self.subtitle_widget = SubtitleWidget()
        left_layout.addWidget(self.subtitle_widget)

        # Gloss buffer — gold chips display
        self.gloss_label = QLabel('')
        self.gloss_label.setAlignment(
            Qt.AlignmentFlag.AlignCenter)
        self.gloss_label.setWordWrap(True)
        self.gloss_label.setTextFormat(
            Qt.TextFormat.RichText)
        self.gloss_label.setMinimumHeight(36)
        self.gloss_label.setStyleSheet(f"""
            font-size: 18px;
            font-weight: 700;
            color: {Colors.GOLD};
            font-family: 'Consolas', monospace;
            padding: 6px 10px;
            background-color: {Colors.BG_CARD};
            border: 1px solid {Colors.BORDER};
            border-radius: 4px;
        """)
        left_layout.addWidget(self.gloss_label)

        main_layout.addWidget(left, stretch=7)

        # Right: Conversation panel (30% width)
        right = QWidget()
        right.setStyleSheet(f"""
            background-color: {Colors.BG_CARD};
            border: 1px solid {Colors.BORDER};
            border-radius: 4px;
        """)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(6)

        self.conversation = ConversationWidget()
        right_layout.addWidget(self.conversation, stretch=1)

        input_container = QWidget()
        input_layout = QHBoxLayout(input_container)
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(4)

        self.input_field = QLineEdit()
        self.input_field.setPlaceholderText(
            'Type response...')
        self.input_field.returnPressed.connect(
            self._on_send_message)
        input_layout.addWidget(self.input_field)

        send_btn = QPushButton('Send')
        send_btn.setProperty('class', 'primary')
        send_btn.setFixedWidth(70)
        send_btn.clicked.connect(self._on_send_message)
        input_layout.addWidget(send_btn)

        right_layout.addWidget(input_container)

        clear_btn = QPushButton('Clear')
        clear_btn.clicked.connect(self._on_clear)
        right_layout.addWidget(clear_btn)

        main_layout.addWidget(right, stretch=3)
        return view

    # ── Slots ──────────────────────────────────────────

    def _on_frame(self, frame: np.ndarray):
        """Update camera display on active tab."""
        self.camera_widget.set_frame(frame)

        # Also feed frame to recorder camera
        if hasattr(self, 'recorder_view'):
            self.recorder_view.set_camera_frame(frame)

    def _on_results(self, results, timestamp: float):
        """Process MediaPipe results."""
        self.preprocessor.update(results)
        self.frame_count += 1

        if self.frame_count % STRIDE_FRAMES != 0:
            return

        # Check hand presence from MediaPipe
        hands_detected = (
            results.left_hand_landmarks is not None
            or results.right_hand_landmarks is not None
        )

        window = self.preprocessor.get_window()
        sign_name, confidence, top_k = \
            self.inferencer.predict(window)

        # Only show sign subtitle when hands are visible
        if hands_detected:
            self.subtitle_widget.set_sign(
                sign_name, confidence)
        else:
            self.subtitle_widget.set_sign(None, 0.0)

        # State machine with hand-presence gating
        emitted = self.state_machine.update(
            sign_name, confidence, hands_detected)

        # Feed raw landmarks to recorder if recording
        if hasattr(self, 'recorder_view'):
            arr = self._extract_raw_landmarks(results)
            self.recorder_view.add_frame(arr)

        if emitted:
            self.accumulator.add(emitted)
            self._update_gloss_display()
            print(f"[Gloss] {emitted} ({confidence*100:.1f}%)")

    def _update_gloss_display(self):
        """Update the gloss buffer label with chip-style formatting."""
        buffer = self.accumulator.get_buffer()
        if not buffer:
            self.gloss_label.setText('')
            return

        # Build display: all signs as gold chips, latest brighter
        parts = []
        for i, g in enumerate(buffer):
            if i == len(buffer) - 1:
                # Latest sign — bright gold
                parts.append(
                    f'<span style="color:{Colors.GOLD_BRIGHT};'
                    f'background-color:rgba(212,168,67,0.18);'
                    f'padding:2px 8px;border-radius:3px;">'
                    f'{g}</span>')
            else:
                # Previous signs — normal gold
                parts.append(
                    f'<span style="color:{Colors.GOLD};'
                    f'padding:2px 4px;">'
                    f'{g}</span>')

        self.gloss_label.setText(
            '&nbsp;&nbsp;·&nbsp;&nbsp;'.join(parts))

    def _on_fps(self, fps: float):
        """Update FPS display."""
        self.status_bar.update_fps(fps)

    def _check_sentence_boundary(self):
        """Check if a sentence boundary was reached."""
        if self.accumulator.is_boundary() or \
           self.accumulator.is_full():
            glosses = self.accumulator.flush()
            if glosses:
                sentence = translate_glosses(glosses)
                self.subtitle_widget.set_translation(sentence)
                self.conversation.add_message('deaf', sentence)
                self.gloss_label.setText('')
                self.state_machine.clear_last()
                print(f"[Sentence] {sentence}")

    def _on_send_message(self):
        text = self.input_field.text().strip()
        if not text:
            return
        self.conversation.add_message('hearing', text)
        self.input_field.clear()

    def _on_clear(self):
        self.conversation.clear()
        self.subtitle_widget.clear()
        self.gloss_label.setText('')
        self.accumulator.clear()
        self.state_machine.reset()

    def closeEvent(self, event):
        """Clean up on window close."""
        self.boundary_timer.stop()
        self.camera_thread.stop()
        # stop() already calls wait(3000) internally
        event.accept()
        
    def _extract_raw_landmarks(self, results) -> np.ndarray:
        """Extract raw (115, 3) landmarks for the recorder."""
        from app.config import FACE_LANDMARKS

        arr = np.full((115, 3), np.nan, dtype=np.float32)

        sources = {
            'face':       results.face_landmarks,
            'pose':       results.pose_landmarks,
            'left_hand':  results.left_hand_landmarks,
            'right_hand': results.right_hand_landmarks,
        }

        spec = []
        for idx in FACE_LANDMARKS:
            spec.append(('face', idx))
        for idx in range(33):
            spec.append(('pose', idx))
        for idx in range(21):
            spec.append(('left_hand', idx))
        for idx in range(21):
            spec.append(('right_hand', idx))

        for i, (lm_type, lm_idx) in enumerate(spec):
            lm_list = sources[lm_type]
            if lm_list is None:
                continue
            lm = lm_list.landmark[lm_idx]
            arr[i] = [lm.x, lm.y, lm.z]

        return arr
    
    def _on_confidence_change(self, value: float):
        """Update confidence threshold from settings."""
        from app.core import state_machine as sm_module
        from app import config
        config.CONFIDENCE_THRESHOLD = value
        print(f"[Settings] Confidence → {value:.0%}")

    def _on_pause_change(self, value: float):
        """Update sentence pause from settings."""
        from app import config
        config.SENTENCE_PAUSE_SEC = value
        print(f"[Settings] Pause → {value:.1f}s")

    def _on_cooldown_change(self, value: int):
        """Update cooldown frames from settings."""
        from app import config
        config.COOLDOWN_FRAMES = value
        print(f"[Settings] Cooldown → {value} frames")

    def _on_stable_change(self, value: int):
        """Update min stable frames from settings."""
        from app import config
        config.MIN_STABLE_FRAMES = value
        print(f"[Settings] Stable → {value} frames")