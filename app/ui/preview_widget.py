from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.config.config_manager import AppConfig


class SubtitlePreviewWidget(QWidget):
    """
    Real-time 16:9 / aspect-aware video frame preview:
    - Two-stage cover image scaling: instant FastTransformation during active resize,
      upgraded to SmoothTransformation after 120ms idle for stutter-free 144Hz resizing.
    - Single-pass cached QPainterPath subtitle rendering (bilingual or zh-only).
    """

    _SHADOW_COLOR = QColor(0, 0, 0, 150)
    _FRAME_BG = QColor("#0B0D12")
    _EMPTY_BG = QColor("#161A22")
    _EMPTY_TEXT_COLOR = QColor("#8A93A6")
    _BORDER_PEN = QPen(QColor(255, 255, 255, 38), 1)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 158)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

        self._cover_path_str: str = ""
        self._source_pixmap: QPixmap | None = None
        self._scaled_pixmap: QPixmap | None = None
        self._scaled_target_size: QSize = QSize()
        self._scaled_is_smooth: bool = False

        self._smooth_timer = QTimer(self)
        self._smooth_timer.setSingleShot(True)
        self._smooth_timer.setInterval(120)
        self._smooth_timer.timeout.connect(self._upgrade_smooth_cover)

        self._config: AppConfig = AppConfig()
        self._sample_zh: str = "「今晚的月色真美呢，能再多陪我待一会儿吗？」"
        self._sample_orig: str = "「今夜は月が綺麗ですね、もう少し一緒にいてくれますか？」"

        self._cached_text_key: tuple | None = None
        self._cached_text_paths: list[tuple[QPainterPath, QPainterPath | None, QColor]] = []

    def set_cover_image(self, image_path: str | Path | None) -> None:
        path_str = str(image_path).strip() if image_path else ""
        if path_str == self._cover_path_str:
            return
        self._cover_path_str = path_str

        if path_str and Path(path_str).is_file():
            pm = QPixmap(path_str)
            self._source_pixmap = pm if not pm.isNull() else None
        else:
            self._source_pixmap = None

        self._scaled_pixmap = None
        self._scaled_target_size = QSize()
        self._scaled_is_smooth = False
        self._smooth_timer.stop()
        self.update()

    def set_sample_texts(self, zh_text: str, orig_text: str) -> None:
        new_zh = zh_text.strip() or "「这是一段实时字幕样式预览效果」"
        new_orig = orig_text.strip() or "「これはリアルタイム字幕スタイルのプレビューです」"
        if new_zh == self._sample_zh and new_orig == self._sample_orig:
            return
        self._sample_zh = new_zh
        self._sample_orig = new_orig
        self._cached_text_key = None
        self.update()

    def update_style_config(self, config: AppConfig) -> None:
        self._config = config
        self._cached_text_key = None
        self.update()

    def _target_aspect_ratio(self) -> float:
        preset = self._config.resolution_preset
        if preset == "match_image" and self._source_pixmap and not self._source_pixmap.isNull():
            return self._source_pixmap.width() / max(1, self._source_pixmap.height())
        return 16.0 / 9.0

    def _upgrade_smooth_cover(self) -> None:
        if not self._source_pixmap or self._source_pixmap.isNull() or self._scaled_target_size.isEmpty():
            return
        dpr = self.devicePixelRatioF()
        self._scaled_pixmap = self._source_pixmap.scaled(
            self._scaled_target_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._scaled_pixmap.setDevicePixelRatio(dpr)
        self._scaled_is_smooth = True
        self.update()

    def _get_scaled_cover(self, draw_w: float, draw_h: float, dpr: float) -> QPixmap | None:
        if not self._source_pixmap or self._source_pixmap.isNull():
            return None
        target_sz = QSize(max(1, int(round(draw_w * dpr))), max(1, int(round(draw_h * dpr))))
        if self._scaled_pixmap is None or self._scaled_target_size != target_sz:
            # First paint uses fast scaling for smooth dragging/resizing; smooth upgrade follows shortly
            first_load = self._scaled_pixmap is None
            mode = (
                Qt.TransformationMode.SmoothTransformation
                if first_load
                else Qt.TransformationMode.FastTransformation
            )
            self._scaled_pixmap = self._source_pixmap.scaled(
                target_sz,
                Qt.AspectRatioMode.KeepAspectRatio,
                mode,
            )
            self._scaled_pixmap.setDevicePixelRatio(dpr)
            self._scaled_target_size = target_sz
            self._scaled_is_smooth = first_load
            if not first_load:
                self._smooth_timer.start()
        return self._scaled_pixmap

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().window())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        outer = self.rect().adjusted(2, 2, -2, -2)
        ratio = self._target_aspect_ratio()

        if outer.width() / max(1, outer.height()) > ratio:
            frame_h = float(outer.height())
            frame_w = frame_h * ratio
        else:
            frame_w = float(outer.width())
            frame_h = frame_w / ratio

        frame_x = outer.x() + (outer.width() - frame_w) / 2.0
        frame_y = outer.y() + (outer.height() - frame_h) / 2.0
        frame_rect = QRectF(frame_x, frame_y, frame_w, frame_h)

        clip_path = QPainterPath()
        clip_path.addRoundedRect(frame_rect, 10, 10)
        painter.setClipPath(clip_path)

        painter.fillRect(frame_rect, self._FRAME_BG)

        if self._source_pixmap and not self._source_pixmap.isNull():
            pm_ratio = float(self._source_pixmap.width()) / max(1.0, float(self._source_pixmap.height()))
            if pm_ratio > ratio:
                draw_w = frame_w
                draw_h = frame_w / pm_ratio
            else:
                draw_h = frame_h
                draw_w = frame_h * pm_ratio
            draw_x = frame_x + (frame_w - draw_w) / 2.0
            draw_y = frame_y + (frame_h - draw_h) / 2.0
            scaled_pm = self._get_scaled_cover(draw_w, draw_h, self.devicePixelRatioF())
            if scaled_pm is not None:
                painter.drawPixmap(QPointF(draw_x, draw_y), scaled_pm)
        else:
            painter.fillRect(frame_rect, self._EMPTY_BG)
            painter.setPen(self._EMPTY_TEXT_COLOR)
            painter.setFont(QFont(self._config.font_name, 10))
            painter.drawText(
                frame_rect,
                Qt.AlignmentFlag.AlignCenter,
                "未选择封面图片\n选择图片后将在此实时预览 16:9 画面与字幕效果",
            )

        scale_h = frame_h / 720.0
        zh_px = max(8.0, float(self._config.font_size) * scale_h * 1.45)
        orig_px = max(7.0, zh_px * 0.78)
        margin_v_px = float(self._config.margin_v) * scale_h
        margin_h_px = float(self._config.margin_h) * scale_h
        outline_px = max(0.0, float(self._config.outline_width) * scale_h * 1.35)
        shadow_px = max(0.0, float(self._config.shadow_depth) * scale_h * 1.35)

        bilingual = (
            self._config.subtitle_mode == "bilingual"
            and bool(self._sample_orig)
            and self._sample_orig != self._sample_zh
        )

        text_key = (
            round(frame_x, 1),
            round(frame_y, 1),
            round(frame_w, 1),
            round(frame_h, 1),
            self._sample_zh,
            self._sample_orig,
            bilingual,
            self._config.font_name,
            self._config.font_size,
            self._config.primary_color,
            self._config.outline_color,
            self._config.outline_width,
            self._config.shadow_depth,
            self._config.margin_v,
            self._config.margin_h,
        )

        if self._cached_text_key != text_key:
            zh_font = QFont(self._config.font_name)
            zh_font.setPixelSize(int(round(zh_px)))
            orig_font = QFont(self._config.font_name)
            orig_font.setPixelSize(int(round(orig_px)))

            avail_w = max(40.0, frame_w - 2.0 * margin_h_px)
            cursor_y = frame_y + frame_h - margin_v_px

            lines_to_draw: list[tuple[str, QFont, QColor]] = []
            if bilingual:
                lines_to_draw.append((self._sample_orig, orig_font, QColor("#E6E6E6")))
            lines_to_draw.append((self._sample_zh, zh_font, QColor(self._config.primary_color)))

            built_paths: list[tuple[QPainterPath, QPainterPath | None, QColor]] = []
            for text, font, fill_color in lines_to_draw:
                painter.setFont(font)
                fm = painter.fontMetrics()
                wrapped_lines = self._wrap_text(text, fm, avail_w)
                line_spacing = fm.lineSpacing()
                total_block_h = len(wrapped_lines) * line_spacing
                start_baseline_y = cursor_y - total_block_h + fm.ascent()

                for idx, wline in enumerate(wrapped_lines):
                    line_w = fm.horizontalAdvance(wline)
                    x = frame_x + (frame_w - line_w) / 2.0
                    y = start_baseline_y + idx * line_spacing
                    path = QPainterPath()
                    path.addText(QPointF(x, y), font, wline)
                    shadow_path = None
                    if shadow_px > 0.1:
                        shadow_path = QPainterPath()
                        shadow_path.addText(QPointF(x + shadow_px, y + shadow_px), font, wline)
                    built_paths.append((path, shadow_path, fill_color))

                cursor_y -= total_block_h + 3.0 * scale_h

            self._cached_text_paths = built_paths
            self._cached_text_key = text_key

        outline_pen = (
            QPen(
                QColor(self._config.outline_color),
                outline_px * 2.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            if outline_px > 0.05
            else None
        )
        for path, shadow_path, fill_color in self._cached_text_paths:
            if shadow_path is not None:
                painter.fillPath(shadow_path, self._SHADOW_COLOR)
            if outline_pen is not None:
                painter.strokePath(path, outline_pen)
            painter.fillPath(path, fill_color)

        painter.setClipping(False)
        painter.setPen(self._BORDER_PEN)
        painter.drawRoundedRect(frame_rect, 10, 10)

    @staticmethod
    def _wrap_text(text: str, fm, max_width: float) -> list[str]:
        lines: list[str] = []
        for raw_para in text.splitlines() or [""]:
            if fm.horizontalAdvance(raw_para) <= max_width:
                lines.append(raw_para)
                continue
            buf = ""
            for ch in raw_para:
                if buf and fm.horizontalAdvance(buf + ch) > max_width:
                    lines.append(buf)
                    buf = ch
                else:
                    buf += ch
            if buf:
                lines.append(buf)
        return lines or [""]
