# ══════════════════════════════════════════════════════════════
# app/ui/widgets/subtitle_widget.py
# Shows current detected sign and translated sentence
# ══════════════════════════════════════════════════════════════

from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel
from PySide6.QtCore import Qt, QTimer, QPropertyAnimation, QEasingCurve
from PySide6.QtGui import QFont

from app.ui.styles.theme import Colors


class SubtitleWidget(QWidget):
    """
    Two-row subtitle display:
      Top row:  Current detected sign + confidence (large, gold)
      Bottom:   Translated sentence (prominent gold text)
    """

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setMinimumHeight(56)
        self.setStyleSheet(f"""
            background-color: {Colors.BG_CARD};
            border: 1px solid {Colors.BORDER};
            border-radius: 4px;
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 6, 12, 6)
        layout.setSpacing(4)

        # ── Top row: sign + confidence ─────────────────
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self.sign_label = QLabel('—')
        self.sign_label.setFont(QFont('Consolas', 28, QFont.Weight.Bold))
        self.sign_label.setStyleSheet(f"""
            color: {Colors.GOLD_BRIGHT};
            background: transparent;
        """)
        top_row.addWidget(self.sign_label)

        self.conf_label = QLabel('')
        self.conf_label.setFont(QFont('Consolas', 14))
        self.conf_label.setStyleSheet(f"""
            color: {Colors.TEXT_MUTED};
            background: transparent;
        """)
        top_row.addWidget(self.conf_label)

        top_row.addStretch()
        layout.addLayout(top_row)

        # ── Bottom: translation ────────────────────────
        self.translation_label = QLabel('')
        self.translation_label.setWordWrap(True)
        self.translation_label.setFont(
            QFont('Segoe UI', 18, QFont.Weight.DemiBold))
        self.translation_label.setStyleSheet(f"""
            color: {Colors.GOLD};
            background: transparent;
            padding: 2px 0px;
        """)
        layout.addWidget(self.translation_label)

        # Flash timer for translation highlight
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._end_flash)

    def set_sign(self, sign: str, confidence: float = 0.0):
        """Update the current sign display."""
        if sign:
            self.sign_label.setText(sign.upper())
            self.conf_label.setText(f'{confidence*100:.0f}%')
        else:
            self.sign_label.setText('—')
            self.conf_label.setText('')

    def set_translation(self, text: str):
        """Update the translated sentence with a flash effect."""
        self.translation_label.setText(text)

        # Flash: briefly brighten to white then back to gold
        self.translation_label.setStyleSheet(f"""
            color: #ffffff;
            background: transparent;
            padding: 2px 0px;
        """)
        self._flash_timer.start(400)

    def _end_flash(self):
        """Restore normal gold color after flash."""
        self.translation_label.setStyleSheet(f"""
            color: {Colors.GOLD};
            background: transparent;
            padding: 2px 0px;
        """)

    def set_translating(self):
        """Show loading state."""
        self.translation_label.setText('Translating...')
        self.translation_label.setStyleSheet(f"""
            color: {Colors.INFO};
            background: transparent;
            padding: 2px 0px;
        """)

    def clear(self):
        """Reset both displays."""
        self.sign_label.setText('—')
        self.conf_label.setText('')
        self.translation_label.setText('')