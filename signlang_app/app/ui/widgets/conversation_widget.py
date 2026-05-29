# ══════════════════════════════════════════════════════════════
# app/ui/widgets/conversation_widget.py
# Chat-style conversation history with bubbles
# ══════════════════════════════════════════════════════════════

from datetime import datetime
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QScrollArea, QFrame, QSizePolicy,
)
from PySide6.QtCore import Qt, QTimer

from app.ui.styles.theme import Colors


class MessageBubble(QFrame):
    """One chat message bubble."""

    def __init__(self, role: str, message: str, parent=None):
        super().__init__(parent)

        is_deaf = (role == 'deaf')

        bg_color = Colors.BUBBLE_DEAF if is_deaf \
            else Colors.BUBBLE_HEARING
        border_color = Colors.GOLD if is_deaf \
            else Colors.INFO
        role_text = 'Deaf' if is_deaf else 'Hearing'

        self.setStyleSheet(f"""
            QFrame {{
                background-color: {bg_color};
                border-left: 3px solid {border_color};
                border-top: none;
                border-right: none;
                border-bottom: none;
                border-radius: 0px;
                padding: 8px 12px;
                margin: 2px 0px;
            }}
        """)

        # Let the bubble expand to fill available width
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        # Role + timestamp on same line
        header = QHBoxLayout()
        role_label = QLabel(role_text)
        role_label.setStyleSheet(f"""
            font-size: 11px;
            font-weight: 700;
            color: {Colors.TEXT_MUTED};
        """)
        header.addWidget(role_label)

        time_label = QLabel(datetime.now().strftime('%H:%M'))
        time_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        time_label.setStyleSheet(f"""
            font-size: 11px;
            color: {Colors.TEXT_DIM};
            font-family: 'Consolas', monospace;
        """)
        header.addWidget(time_label)
        layout.addLayout(header)

        # Message text
        msg_label = QLabel(message)
        msg_label.setWordWrap(True)
        msg_label.setMinimumWidth(100)
        msg_label.setStyleSheet(f"""
            font-size: 15px;
            color: {Colors.TEXT};
        """)
        layout.addWidget(msg_label)


class ConversationWidget(QWidget):
    """Scrollable conversation history."""

    def __init__(self, parent=None):
        super().__init__(parent)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(4)

        # Section title
        title = QLabel('CONVERSATION')
        title.setStyleSheet(f"""
            font-size: 11px;
            font-weight: 700;
            color: {Colors.TEXT_DIM};
            letter-spacing: 2px;
            padding-left: 2px;
        """)
        outer_layout.addWidget(title)

        # Scroll area
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer_layout.addWidget(self.scroll)

        # Inner container
        self.container = QWidget()
        self.messages_layout = QVBoxLayout(self.container)
        self.messages_layout.setContentsMargins(4, 4, 4, 4)
        self.messages_layout.setSpacing(4)
        self.messages_layout.addStretch()

        self.scroll.setWidget(self.container)

    def add_message(self, role: str, message: str):
        """
        Add a message bubble.

        Args:
            role: 'deaf' or 'hearing'
            message: the text to display
        """
        bubble = MessageBubble(role, message)

        # Insert before the stretch — bubble fills full width,
        # gold/blue left border distinguishes deaf vs hearing
        count = self.messages_layout.count()
        self.messages_layout.insertWidget(count - 1, bubble)

        # Auto-scroll to bottom (deferred so layout completes first)
        QTimer.singleShot(50, lambda: self.scroll.verticalScrollBar().setValue(
            self.scroll.verticalScrollBar().maximum()
        ))

    def clear(self):
        """Remove all messages."""
        while self.messages_layout.count() > 1:
            item = self.messages_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()