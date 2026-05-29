# ══════════════════════════════════════════════════════════════
# main.py
# ASL Translation System — Desktop Application
# Entry point
# ══════════════════════════════════════════════════════════════

import sys
import os
from PySide6.QtWidgets import QApplication
from PySide6.QtGui import QFont, QIcon
from PySide6.QtCore import Qt


def main():
    # High DPI support — must be set BEFORE QApplication
    os.environ['QT_ENABLE_HIGHDPI_SCALING'] = '1'

    app = QApplication(sys.argv)

    # Global font
    font = QFont('Segoe UI', 11)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)

    # Apply theme
    from app.ui.styles.theme import MAIN_STYLESHEET
    app.setStyleSheet(MAIN_STYLESHEET)

    # Create and show main window
    from app.ui.main_window import MainWindow
    window = MainWindow()
    window.setWindowTitle('ASL Translator')
    window.resize(1280, 800)
    window.show()

    sys.exit(app.exec())


if __name__ == '__main__':
    main()