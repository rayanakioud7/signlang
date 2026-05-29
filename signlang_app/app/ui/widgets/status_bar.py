# ══════════════════════════════════════════════════════════════
# app/ui/widgets/status_bar.py
# Bottom status bar showing FPS, model, sign count
# ══════════════════════════════════════════════════════════════

from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel
from PySide6.QtCore import Qt

from app.ui.styles.theme import Colors


class StatusBar(QWidget):
    """Status bar at the bottom of the main window."""

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setFixedHeight(28)
        self.setStyleSheet(f"""
            background-color: {Colors.BG_CARD};
            border-top: 1px solid {Colors.BORDER};
        """)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 0, 12, 0)

        mono = f"""
            font-size: 12px;
            font-family: 'Consolas', monospace;
        """

        self.fps_label = QLabel('FPS: —')
        self.fps_label.setStyleSheet(
            mono + f'color: {Colors.TEXT_MUTED};')
        layout.addWidget(self.fps_label)

        sep1 = QLabel('|')
        sep1.setStyleSheet(f'color: {Colors.BORDER_LIGHT}; font-size: 12px;')
        layout.addWidget(sep1)

        self.model_label = QLabel('Model: —')
        self.model_label.setStyleSheet(
            mono + f'color: {Colors.TEXT_MUTED};')
        layout.addWidget(self.model_label)

        sep2 = QLabel('|')
        sep2.setStyleSheet(f'color: {Colors.BORDER_LIGHT}; font-size: 12px;')
        layout.addWidget(sep2)

        self.signs_label = QLabel('Signs: —')
        self.signs_label.setStyleSheet(
            mono + f'color: {Colors.TEXT_MUTED};')
        layout.addWidget(self.signs_label)

        layout.addStretch()

        credit = QLabel('FSTM  PFE 2025-2026')
        credit.setStyleSheet(f"""
            font-size: 11px;
            color: {Colors.TEXT_DIM};
            font-family: 'Consolas', monospace;
        """)
        layout.addWidget(credit)

    def update_fps(self, fps: float):
        self.fps_label.setText(f'FPS: {fps:.1f}')

    def update_model(self, name: str):
        self.model_label.setText(f'Model: {name}')

    def update_signs(self, count: int):
        self.signs_label.setText(f'Signs: {count}')