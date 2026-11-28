from __future__ import annotations

from datetime import datetime

from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    FluentIcon,
    PlainTextEdit,
    PushButton,
    SimpleCardWidget,
    SubtitleLabel,
)


class LogsInterface(QWidget):
    MAX_LOG_LINES = 2000

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("LogsInterface")

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 16)
        root.setSpacing(10)

        top = QHBoxLayout()
        top.addWidget(SubtitleLabel("任务日志", self))
        top.addStretch(1)

        clear_btn = PushButton(FluentIcon.DELETE, "清空", self)
        clear_btn.clicked.connect(self.clear)
        top.addWidget(clear_btn)
        root.addLayout(top)

        card = SimpleCardWidget(self)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)

        self.log_view = PlainTextEdit(card)
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText("暂无日志")
        self.log_view.document().setMaximumBlockCount(self.MAX_LOG_LINES)
        card_layout.addWidget(self.log_view)
        root.addWidget(card, 1)

    def append_log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_view.appendPlainText(f"[{ts}] {message}")

    def clear(self) -> None:
        self.log_view.clear()
