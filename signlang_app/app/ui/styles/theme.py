# ══════════════════════════════════════════════════════════════
# app/ui/styles/theme.py
# Black and Gold theme for the ASL Translation App
# ══════════════════════════════════════════════════════════════


class Colors:
    """Central color palette — Black and Gold."""

    # Backgrounds
    BG_DARK       = '#0a0a0f'
    BG_CARD       = '#111118'
    BG_INPUT      = '#18181f'
    BG_HOVER      = '#1e1e28'

    # Borders
    BORDER        = '#252530'
    BORDER_LIGHT  = '#35354a'

    # Gold palette
    GOLD          = '#d4a843'
    GOLD_BRIGHT   = '#e8be5a'
    GOLD_DIM      = 'rgba(212, 168, 67, 0.10)'
    GOLD_TEXT     = '#d4a843'

    # Text
    TEXT          = '#d0d0d8'
    TEXT_MUTED    = '#686878'
    TEXT_DIM      = '#404050'

    # Accents
    SUCCESS       = '#4ade80'
    DANGER        = '#ef4444'
    INFO          = '#60a5fa'
    WARNING       = '#f59e0b'

    # Conversation bubbles
    BUBBLE_DEAF   = 'rgba(212, 168, 67, 0.08)'
    BUBBLE_HEARING = 'rgba(96, 165, 250, 0.08)'


MAIN_STYLESHEET = f"""
    /* ── Global ─────────────────────────────────────── */
    QMainWindow {{
        background-color: {Colors.BG_DARK};
    }}

    QWidget {{
        background-color: transparent;
        color: {Colors.TEXT};
        font-family: 'Segoe UI', sans-serif;
        font-size: 13px;
    }}

    /* ── Cards ──────────────────────────────────────── */
    QFrame[class="card"] {{
        background-color: {Colors.BG_CARD};
        border: 1px solid {Colors.BORDER};
        border-radius: 4px;
        padding: 10px;
    }}

    /* ── Labels ─────────────────────────────────────── */
    QLabel {{
        color: {Colors.TEXT};
        background: transparent;
    }}

    QLabel[class="title"] {{
        font-size: 14px;
        font-weight: 600;
        color: {Colors.GOLD};
    }}

    QLabel[class="subtitle"] {{
        font-size: 11px;
        font-weight: 600;
        color: {Colors.TEXT_MUTED};
        text-transform: uppercase;
        letter-spacing: 1px;
    }}

    QLabel[class="sign-display"] {{
        font-size: 40px;
        font-weight: 700;
        color: {Colors.GOLD_BRIGHT};
        padding: 6px 16px;
        background-color: {Colors.GOLD_DIM};
        border-radius: 4px;
    }}

    QLabel[class="translation"] {{
        font-size: 20px;
        font-weight: 600;
        color: {Colors.GOLD};
        padding: 8px 14px;
        background-color: {Colors.BG_CARD};
        border: 1px solid {Colors.BORDER};
        border-radius: 4px;
    }}

    QLabel[class="status"] {{
        font-size: 12px;
        color: {Colors.TEXT_MUTED};
        font-family: 'Consolas', monospace;
    }}

    /* ── Buttons ────────────────────────────────────── */
    QPushButton {{
        background-color: {Colors.BG_INPUT};
        color: {Colors.TEXT};
        border: 1px solid {Colors.BORDER};
        border-radius: 4px;
        padding: 6px 16px;
        font-weight: 600;
        font-size: 14px;
    }}

    QPushButton:hover {{
        background-color: {Colors.BG_HOVER};
        border-color: {Colors.GOLD};
        color: {Colors.GOLD};
    }}

    QPushButton:pressed {{
        background-color: {Colors.GOLD_DIM};
    }}

    QPushButton[class="primary"] {{
        background-color: transparent;
        color: {Colors.GOLD};
        border: 1px solid {Colors.GOLD};
        font-weight: 700;
    }}

    QPushButton[class="primary"]:hover {{
        background-color: {Colors.GOLD_DIM};
        color: {Colors.GOLD_BRIGHT};
    }}

    /* ── Input ──────────────────────────────────────── */
    QLineEdit {{
        background-color: {Colors.BG_INPUT};
        color: {Colors.TEXT};
        border: 1px solid {Colors.BORDER};
        border-radius: 4px;
        padding: 7px 12px;
        font-size: 13px;
        selection-background-color: {Colors.GOLD_DIM};
    }}

    QLineEdit:focus {{
        border-color: {Colors.GOLD};
    }}

    QLineEdit::placeholder {{
        color: {Colors.TEXT_DIM};
    }}

    /* ── Scroll Area ────────────────────────────────── */
    QScrollArea {{
        border: none;
        background: transparent;
    }}

    QScrollBar:vertical {{
        background: transparent;
        width: 4px;
        border: none;
    }}

    QScrollBar::handle:vertical {{
        background: {Colors.BORDER_LIGHT};
        border-radius: 2px;
        min-height: 20px;
    }}

    QScrollBar::handle:vertical:hover {{
        background: {Colors.GOLD};
    }}

    QScrollBar::add-line:vertical,
    QScrollBar::sub-line:vertical {{
        height: 0px;
    }}

    QScrollBar::add-page:vertical,
    QScrollBar::sub-page:vertical {{
        background: transparent;
    }}

    /* ── ComboBox ───────────────────────────────────── */
    QComboBox {{
        background-color: {Colors.BG_INPUT};
        color: {Colors.TEXT};
        border: 1px solid {Colors.BORDER};
        border-radius: 4px;
        padding: 5px 10px;
        font-size: 13px;
    }}

    QComboBox:hover {{
        border-color: {Colors.GOLD};
    }}

    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}

    QComboBox QAbstractItemView {{
        background-color: {Colors.BG_CARD};
        color: {Colors.TEXT};
        border: 1px solid {Colors.BORDER};
        selection-background-color: {Colors.GOLD_DIM};
        selection-color: {Colors.GOLD};
    }}

    /* ── Slider ─────────────────────────────────────── */
    QSlider::groove:horizontal {{
        background: {Colors.BORDER};
        height: 3px;
        border-radius: 1px;
    }}

    QSlider::handle:horizontal {{
        background: {Colors.GOLD};
        width: 12px;
        height: 12px;
        margin: -5px 0;
        border-radius: 6px;
    }}

    QSlider::handle:horizontal:hover {{
        background: {Colors.GOLD_BRIGHT};
    }}

    /* ── Tab Widget ─────────────────────────────────── */
    QTabWidget::pane {{
        border: none;
        border-top: 1px solid {Colors.BORDER};
        background: {Colors.BG_DARK};
    }}

    QTabBar::tab {{
        background: transparent;
        color: {Colors.TEXT_MUTED};
        padding: 12px 24px;
        border: none;
        border-bottom: 2px solid transparent;
        font-weight: 700;
        font-size: 14px;
        min-height: 24px;
    }}

    QTabBar::tab:selected {{
        color: {Colors.GOLD};
        border-bottom: 2px solid {Colors.GOLD};
    }}

    QTabBar::tab:hover {{
        color: {Colors.TEXT};
    }}

    /* ── Progress Bar ───────────────────────────────── */
    QProgressBar {{
        background: {Colors.BORDER};
        border: none;
        border-radius: 2px;
        height: 4px;
        text-align: center;
        font-size: 1px;
    }}

    QProgressBar::chunk {{
        background: {Colors.GOLD};
        border-radius: 2px;
    }}

    /* ── SpinBox ────────────────────────────────────── */
    QSpinBox {{
        padding: 5px 10px;
        font-size: 13px;
        background-color: {Colors.BG_INPUT};
        color: {Colors.TEXT};
        border: 1px solid {Colors.BORDER};
        border-radius: 4px;
    }}

    QSpinBox:focus {{
        border-color: {Colors.GOLD};
    }}

    /* ── CheckBox ───────────────────────────────────── */
    QCheckBox {{
        font-size: 13px;
        color: {Colors.TEXT};
        spacing: 6px;
    }}

    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border: 1px solid {Colors.BORDER};
        border-radius: 2px;
        background-color: {Colors.BG_INPUT};
    }}

    QCheckBox::indicator:checked {{
        background-color: {Colors.GOLD};
        border-color: {Colors.GOLD};
    }}
"""