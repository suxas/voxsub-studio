from __future__ import annotations

import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication

from app.config.config_manager import ConfigManager
from app.ui.main_window import MainWindow


def main() -> int:
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    # Disable Qt software/ANGLE vsync throttling that caps window drag FPS on some Windows drivers
    os.environ.setdefault("QSG_RENDER_LOOP", "basic")
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName("VoxSub Studio")
    app.setOrganizationName("VoxSub")
    # Disable Qt UI fade/slide animations for crisp, zero-frame-drop responsiveness
    app.setEffectEnabled(Qt.UIEffect.UI_AnimateCombo, False)
    app.setEffectEnabled(Qt.UIEffect.UI_FadeMenu, False)
    app.setEffectEnabled(Qt.UIEffect.UI_AnimateTooltip, False)

    default_font = QFont("Microsoft YaHei UI" if sys.platform.startswith("win") else "PingFang SC", 10)
    app.setFont(default_font)

    config_manager = ConfigManager()
    if config_manager.config.hf_endpoint:
        os.environ.setdefault("HF_ENDPOINT", config_manager.config.hf_endpoint)

    window = MainWindow(config_manager)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
