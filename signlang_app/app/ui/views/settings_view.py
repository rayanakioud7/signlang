# ══════════════════════════════════════════════════════════════
# app/ui/views/settings_view.py
# Configuration panel for camera, model, and inference settings
# ══════════════════════════════════════════════════════════════

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QSlider, QFrame,
    QCheckBox, QSpinBox, QScrollArea,
)
from PySide6.QtCore import Qt, Signal

from app.config import (
    CAMERA_INDEX, CONFIDENCE_THRESHOLD,
    SENTENCE_PAUSE_SEC, COOLDOWN_FRAMES,
    MIN_STABLE_FRAMES, TTS_ENABLED,
)
from app.ui.styles.theme import Colors


def _make_separator():
    """Create a thin horizontal separator line."""
    sep = QFrame()
    sep.setFrameShape(QFrame.Shape.HLine)
    sep.setFixedHeight(1)
    sep.setStyleSheet(f'background-color: {Colors.BORDER};')
    return sep


def _make_row(label_text: str, widget: QWidget) -> QHBoxLayout:
    """Create a single settings row: label left, control right."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(12)

    lbl = QLabel(label_text)
    lbl.setFixedWidth(160)
    lbl.setStyleSheet(f"""
        font-size: 11px;
        color: {Colors.TEXT};
    """)
    row.addWidget(lbl)
    row.addWidget(widget, stretch=1)
    return row


def _make_section_label(text: str) -> QLabel:
    """Create a section header label."""
    lbl = QLabel(text)
    lbl.setStyleSheet(f"""
        font-size: 9px;
        font-weight: 700;
        color: {Colors.TEXT_DIM};
        letter-spacing: 2px;
        padding-top: 8px;
    """)
    return lbl


class SettingsView(QWidget):
    """
    Settings panel for configuring the app.

    Emits signals when settings change so MainWindow
    can update components in real time.
    """

    camera_changed     = Signal(int)
    confidence_changed = Signal(float)
    pause_changed      = Signal(float)
    cooldown_changed   = Signal(int)
    stable_changed     = Signal(int)
    tts_changed        = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet('QScrollArea { border: none; }')
        outer.addWidget(scroll)

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(6)

        # ── Camera ────────────────────────────────────
        layout.addWidget(_make_section_label('CAMERA'))

        self.camera_combo = QComboBox()
        self.camera_combo.addItem('Camera 0 (Default)', 0)
        self.camera_combo.addItem('Camera 1', 1)
        self.camera_combo.addItem('Camera 2', 2)
        self.camera_combo.setCurrentIndex(CAMERA_INDEX)
        self.camera_combo.currentIndexChanged.connect(
            self._on_camera_change)
        layout.addLayout(_make_row('Camera Source', self.camera_combo))

        layout.addWidget(_make_separator())

        # ── Inference ─────────────────────────────────
        layout.addWidget(_make_section_label('INFERENCE'))

        # Confidence threshold
        conf_container = QWidget()
        conf_layout = QHBoxLayout(conf_container)
        conf_layout.setContentsMargins(0, 0, 0, 0)
        conf_layout.setSpacing(6)

        self.confidence_slider = QSlider(
            Qt.Orientation.Horizontal)
        self.confidence_slider.setRange(10, 90)
        self.confidence_slider.setValue(
            int(CONFIDENCE_THRESHOLD * 100))
        self.confidence_slider.setTickInterval(10)
        self.confidence_slider.valueChanged.connect(
            self._on_confidence_change)
        conf_layout.addWidget(self.confidence_slider)

        self.confidence_label = QLabel(
            f'{CONFIDENCE_THRESHOLD:.0%}')
        self.confidence_label.setFixedWidth(40)
        self.confidence_label.setAlignment(
            Qt.AlignmentFlag.AlignRight
            | Qt.AlignmentFlag.AlignVCenter)
        self.confidence_label.setStyleSheet(f"""
            font-family: 'Consolas', monospace;
            font-size: 11px;
            font-weight: 600;
            color: {Colors.GOLD};
        """)
        conf_layout.addWidget(self.confidence_label)

        layout.addLayout(_make_row(
            'Confidence Threshold', conf_container))

        # Sentence pause
        pause_container = QWidget()
        pause_layout = QHBoxLayout(pause_container)
        pause_layout.setContentsMargins(0, 0, 0, 0)
        pause_layout.setSpacing(6)

        self.pause_slider = QSlider(
            Qt.Orientation.Horizontal)
        self.pause_slider.setRange(10, 80)
        self.pause_slider.setValue(
            int(SENTENCE_PAUSE_SEC * 10))
        self.pause_slider.valueChanged.connect(
            self._on_pause_change)
        pause_layout.addWidget(self.pause_slider)

        self.pause_label = QLabel(
            f'{SENTENCE_PAUSE_SEC:.1f}s')
        self.pause_label.setFixedWidth(40)
        self.pause_label.setAlignment(
            Qt.AlignmentFlag.AlignRight
            | Qt.AlignmentFlag.AlignVCenter)
        self.pause_label.setStyleSheet(f"""
            font-family: 'Consolas', monospace;
            font-size: 11px;
            font-weight: 600;
            color: {Colors.GOLD};
        """)
        pause_layout.addWidget(self.pause_label)

        layout.addLayout(_make_row(
            'Sentence Pause', pause_container))

        # Cooldown frames
        self.cooldown_spin = QSpinBox()
        self.cooldown_spin.setRange(5, 60)
        self.cooldown_spin.setValue(COOLDOWN_FRAMES)
        self.cooldown_spin.setSuffix(' frames')
        self.cooldown_spin.valueChanged.connect(
            self._on_cooldown_change)
        layout.addLayout(_make_row(
            'Cooldown', self.cooldown_spin))

        # Min stable frames
        self.stable_spin = QSpinBox()
        self.stable_spin.setRange(1, 10)
        self.stable_spin.setValue(MIN_STABLE_FRAMES)
        self.stable_spin.setSuffix(' frames')
        self.stable_spin.valueChanged.connect(
            self._on_stable_change)
        layout.addLayout(_make_row(
            'Min Stable Frames', self.stable_spin))

        layout.addWidget(_make_separator())

        # ── Audio ─────────────────────────────────────
        layout.addWidget(_make_section_label('AUDIO'))

        self.tts_checkbox = QCheckBox('Enable Text-to-Speech')
        self.tts_checkbox.setChecked(TTS_ENABLED)
        self.tts_checkbox.stateChanged.connect(
            self._on_tts_change)
        layout.addLayout(_make_row(
            'TTS Output', self.tts_checkbox))

        layout.addWidget(_make_separator())

        # ── Model Info ────────────────────────────────
        layout.addWidget(_make_section_label('MODEL'))

        info_items = [
            ('Architecture',   'ASLTransformerV10'),
            ('Parameters',     '~21M'),
            ('d_model',        '512'),
            ('Layers',         '6'),
            ('Heads',          '8'),
            ('Input',          '690 (pos + vel)'),
            ('Classes',        '250'),
            ('Sequence',       '64 frames'),
        ]

        for label, value in info_items:
            val_label = QLabel(value)
            val_label.setStyleSheet(f"""
                font-size: 11px;
                font-weight: 600;
                color: {Colors.TEXT};
                font-family: 'Consolas', monospace;
            """)
            layout.addLayout(_make_row(label, val_label))

        # Spacer
        layout.addStretch()

        scroll.setWidget(content)

    # ── Signal handlers ────────────────────────────────

    def _on_camera_change(self, index):
        camera_id = self.camera_combo.currentData()
        self.camera_changed.emit(camera_id)

    def _on_confidence_change(self, value):
        conf = value / 100.0
        self.confidence_label.setText(f'{conf:.0%}')
        self.confidence_changed.emit(conf)

    def _on_pause_change(self, value):
        pause = value / 10.0
        self.pause_label.setText(f'{pause:.1f}s')
        self.pause_changed.emit(pause)

    def _on_cooldown_change(self, value):
        self.cooldown_changed.emit(value)

    def _on_stable_change(self, value):
        self.stable_changed.emit(value)

    def _on_tts_change(self, state):
        self.tts_changed.emit(state == Qt.CheckState.Checked.value)