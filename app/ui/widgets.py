from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QSizePolicy, QWidget
from qfluentwidgets import (
    ComboBox,
    CompactDoubleSpinBox,
    CompactSpinBox,
    InfoBar,
    InfoBarPosition,
    ListWidget,
    Slider,
)


def set_combo_by_data(combo: ComboBox, value) -> bool:
    """Select the first combo item matching `value` by itemData."""
    for i in range(combo.count()):
        if combo.itemData(i) == value:
            combo.setCurrentIndex(i)
            return True
    return False


def show_toast(
    parent: QWidget,
    level: str,
    title: str,
    content: str,
    duration: int = 3500,
) -> None:
    """Unified InfoBar notification helper."""
    factory = {
        "success": InfoBar.success,
        "warning": InfoBar.warning,
        "error": InfoBar.error,
        "info": InfoBar.info,
    }.get(level, InfoBar.info)
    target = parent.window() if parent is not None else None
    factory(
        title=title,
        content=content,
        orient=Qt.Orientation.Horizontal,
        isClosable=True,
        position=InfoBarPosition.TOP_RIGHT,
        duration=duration,
        parent=target,
    )


class SteppedSlider(Slider):
    """Horizontal slider snapping to fixed step intervals (e.g., 100 kbps ticks)."""

    def __init__(
        self, step: int = 100, orientation=Qt.Orientation.Horizontal, parent=None
    ) -> None:
        super().__init__(orientation, parent)
        self.step_size = max(1, step)
        self.setSingleStep(self.step_size)
        self.setPageStep(self.step_size)

    def setValue(self, val: int) -> None:
        snapped = int(round(val / self.step_size) * self.step_size)
        snapped = max(self.minimum(), min(self.maximum(), snapped))
        super().setValue(snapped)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        super().mouseMoveEvent(event)
        self.setValue(self.value())

    def mousePressEvent(self, event) -> None:  # noqa: N802
        super().mousePressEvent(event)
        self.setValue(self.value())


class _CompactLineEditFixMixin:
    """Fixes Qt QStyleSheetStyle bug collapsing CompactSpinBox lineEdit width to 1px."""

    def _fix_line_edit_geometry(self) -> None:
        btn = getattr(self, "compactSpinButton", None)
        btn_w = btn.width() if btn is not None and btn.isVisible() else 26
        self.lineEdit().setGeometry(8, 2, max(12, self.width() - btn_w - 12), self.height() - 4)


class VisibleCompactSpinBox(_CompactLineEditFixMixin, CompactSpinBox):
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fix_line_edit_geometry()


class VisibleCompactDoubleSpinBox(_CompactLineEditFixMixin, CompactDoubleSpinBox):
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fix_line_edit_geometry()


class AudioQueueList(ListWidget):
    files_dropped = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(72)
        self.setMaximumHeight(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.toLocalFile()]
            if paths:
                self.files_dropped.emit(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)
