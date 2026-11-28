from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFontDatabase
from PySide6.QtWidgets import (
    QColorDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon,
    LineEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SimpleCardWidget,
    Slider,
    SubtitleLabel,
)

from app.config.config_manager import AppConfig
from app.ui.widgets import (
    SteppedSlider,
    VisibleCompactDoubleSpinBox,
    VisibleCompactSpinBox,
    set_combo_by_data,
)


_ENCODER_SHORT_LABELS = {
    "h264_nvenc": "NVENC GPU",
    "h264_qsv": "QSV GPU",
    "h264_videotoolbox": "VideoToolbox",
    "libx264": "x264 CPU",
}


class SynthesisPanel(SimpleCardWidget):
    """
    Encapsulates Card D ("压制与样式"):
    Media asset pickers, encoding parameters, and subtitle typography controls.
    """

    synthesize_requested = Signal()
    cover_changed = Signal(str)
    srt_selected = Signal(Path)
    style_changed = Signal()
    settings_changed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._primary_color: str = "#FFFFFF"
        self._outline_color: str = "#000000"
        self._preferred_encoder: str = "h264_nvenc"
        self._syncing: bool = False

        self._init_ui()
        self._connect_signals()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(SubtitleLabel("压制与样式", self))
        self.mini_status = CaptionLabel("待压制", self)
        self.mini_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.mini_status, 1)
        self.synth_btn = PrimaryPushButton(FluentIcon.VIDEO, "压制视频", self)
        self.synth_btn.clicked.connect(self.synthesize_requested.emit)
        top.addWidget(self.synth_btn)
        layout.addLayout(top)

        self.mini_bar = ProgressBar(self)
        self.mini_bar.setFixedHeight(3)
        self.mini_bar.setRange(0, 100)
        self.mini_bar.setValue(0)
        layout.addWidget(self.mini_bar)

        form = QFormLayout()
        form.setSpacing(6)

        # Cover Image
        img_row = QHBoxLayout()
        self.cover_edit = LineEdit(self)
        self.cover_edit.setPlaceholderText("封面 (.jpg / .png / .webp)")
        img_btn = PushButton("浏览", self)
        img_btn.clicked.connect(self._browse_cover)
        img_row.addWidget(self.cover_edit, 1)
        img_row.addWidget(img_btn)
        form.addRow(BodyLabel("封面:", self), img_row)

        # Audio file
        aud_row = QHBoxLayout()
        self.audio_edit = LineEdit(self)
        self.audio_edit.setPlaceholderText("音频文件")
        aud_btn = PushButton("浏览", self)
        aud_btn.clicked.connect(self._browse_audio)
        aud_row.addWidget(self.audio_edit, 1)
        aud_row.addWidget(aud_btn)
        form.addRow(BodyLabel("音频:", self), aud_row)

        # Subtitle file
        sub_row = QHBoxLayout()
        self.sub_edit = LineEdit(self)
        self.sub_edit.setPlaceholderText("字幕 (.srt)")
        sub_btn = PushButton("浏览", self)
        sub_btn.clicked.connect(self._browse_sub)
        sub_row.addWidget(self.sub_edit, 1)
        sub_row.addWidget(sub_btn)
        form.addRow(BodyLabel("字幕:", self), sub_row)

        # Resolution & Encoder (fast default items; async EnvProbeWorker updates available HW encoders)
        enc_row = QHBoxLayout()
        self.res_combo = ComboBox(self)
        self.res_combo.setMinimumWidth(80)
        self.res_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.res_combo.setToolTip("导出视频分辨率；“原图比例”按封面图片原宽高比导出")
        for label, val in (
            ("1080p", "1920x1080"),
            ("720p", "1280x720"),
            ("2K", "2560x1440"),
            ("原图比例", "match_image"),
        ):
            self.res_combo.addItem(label, userData=val)

        self.encoder_combo = ComboBox(self)
        self.encoder_combo.setMinimumWidth(100)
        self.encoder_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.encoder_combo.setToolTip(
            "视频硬件/软件编码器：\n"
            "• NVENC GPU：NVIDIA 显卡硬件加速，压制速度极快\n"
            "• QSV GPU：Intel 核显硬件加速\n"
            "• x264 CPU：软件编码，兼容性与静态压缩率最好但较慢"
        )
        self.encoder_combo.addItem("NVENC GPU", userData="h264_nvenc")
        self.encoder_combo.addItem("x264 CPU", userData="libx264")

        enc_row.addWidget(self.res_combo, 1)
        enc_row.addWidget(self.encoder_combo, 2)
        form.addRow(BodyLabel("输出:", self), enc_row)

        # Bitrate + FPS + Stillimage
        br_row = QHBoxLayout()
        self.bitrate_slider = SteppedSlider(100, Qt.Orientation.Horizontal, self)
        self.bitrate_slider.setRange(500, 8000)
        self.bitrate_slider.setToolTip(
            "视频目标码率（500~8000 kbps，步进 100 kbps）：静态图+语音场景推荐 1500~2000 kbps"
        )
        self.bitrate_value_label = BodyLabel("1800 kbps", self)
        self.bitrate_value_label.setMinimumWidth(68)
        self.bitrate_slider.valueChanged.connect(
            lambda v: self.bitrate_value_label.setText(f"{v} kbps")
        )

        self.fps_combo = ComboBox(self)
        self.fps_combo.setMinimumWidth(72)
        self.fps_combo.setToolTip("输出帧率：静态封面图推荐 2~5 fps，体积小且压制极快")
        for fps_val in (1, 2, 5, 10, 24, 30):
            self.fps_combo.addItem(f"{fps_val}fps", userData=fps_val)

        self.stillimage_check = CheckBox("静态优化", self)
        self.stillimage_check.setToolTip("启用 x264 -tune stillimage 优化参数，大幅压缩静态画面视频体积")

        br_row.addWidget(self.bitrate_slider, 1)
        br_row.addWidget(self.bitrate_value_label)
        br_row.addWidget(self.fps_combo)
        br_row.addWidget(self.stillimage_check)
        form.addRow(BodyLabel("码率:", self), br_row)

        # Font & Size
        font_row = QHBoxLayout()
        self.font_combo = ComboBox(self)
        self.font_combo.setMinimumWidth(90)
        self.font_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        families = QFontDatabase.families()
        preferred = [
            "黑体",
            "SimHei",
            "微软雅黑",
            "Microsoft YaHei",
            "PingFang SC",
            "Noto Sans CJK SC",
            "Source Han Sans SC",
        ]
        ordered_fonts = [f for f in preferred if f in families] + [
            f for f in families if f not in preferred
        ]
        for fname in ordered_fonts:
            self.font_combo.addItem(fname, userData=fname)

        self.font_size_slider = Slider(Qt.Orientation.Horizontal, self)
        self.font_size_slider.setRange(12, 56)
        self.font_size_spin = VisibleCompactSpinBox(self)
        self.font_size_spin.setRange(12, 56)
        self.font_size_spin.setMinimumWidth(80)
        self.font_size_slider.valueChanged.connect(self.font_size_spin.setValue)
        self.font_size_spin.valueChanged.connect(self.font_size_slider.setValue)

        font_row.addWidget(self.font_combo, 1)
        font_row.addWidget(self.font_size_slider, 1)
        font_row.addWidget(self.font_size_spin)
        form.addRow(BodyLabel("字体:", self), font_row)

        # Colors, Outline, Shadow
        color_row = QHBoxLayout()
        self.primary_color_btn = PushButton("字色", self)
        self.primary_color_btn.clicked.connect(lambda: self._pick_color(is_outline=False))
        self.outline_color_btn = PushButton("描边色", self)
        self.outline_color_btn.clicked.connect(lambda: self._pick_color(is_outline=True))

        self.outline_width_spin = VisibleCompactDoubleSpinBox(self)
        self.outline_width_spin.setRange(0.0, 6.0)
        self.outline_width_spin.setSingleStep(0.5)
        self.outline_width_spin.setDecimals(1)
        self.outline_width_spin.setMinimumWidth(80)
        self.outline_width_spin.setToolTip("字幕外轮廓描边粗细（默认 1.0）")

        self.shadow_spin = VisibleCompactDoubleSpinBox(self)
        self.shadow_spin.setRange(0.0, 5.0)
        self.shadow_spin.setSingleStep(0.5)
        self.shadow_spin.setDecimals(1)
        self.shadow_spin.setMinimumWidth(80)
        self.shadow_spin.setToolTip("字幕投影深度")

        color_row.addWidget(self.primary_color_btn, 1)
        color_row.addWidget(self.outline_color_btn, 1)
        color_row.addWidget(BodyLabel("描边:", self))
        color_row.addWidget(self.outline_width_spin)
        color_row.addWidget(BodyLabel("阴影:", self))
        color_row.addWidget(self.shadow_spin)
        form.addRow(BodyLabel("色彩:", self), color_row)

        # Margins
        margin_row = QHBoxLayout()
        self.margin_v_spin = VisibleCompactSpinBox(self)
        self.margin_v_spin.setRange(0, 300)
        self.margin_v_spin.setMinimumWidth(84)
        self.margin_v_spin.setToolTip("字幕距离画面底部的垂直边距（像素）")

        self.margin_h_spin = VisibleCompactSpinBox(self)
        self.margin_h_spin.setRange(0, 200)
        self.margin_h_spin.setMinimumWidth(84)
        self.margin_h_spin.setToolTip("字幕距离画面左右边缘的安全边距（像素）")

        margin_row.addWidget(BodyLabel("底距:", self))
        margin_row.addWidget(self.margin_v_spin)
        margin_row.addSpacing(12)
        margin_row.addWidget(BodyLabel("边距:", self))
        margin_row.addWidget(self.margin_h_spin)
        margin_row.addStretch(1)
        form.addRow(BodyLabel("位置:", self), margin_row)

        layout.addLayout(form)

    def _connect_signals(self) -> None:
        self.cover_edit.textChanged.connect(self._on_cover_text_changed)

        for sig in (
            self.res_combo.currentIndexChanged,
            self.font_combo.currentIndexChanged,
            self.font_size_spin.valueChanged,
            self.outline_width_spin.valueChanged,
            self.shadow_spin.valueChanged,
            self.margin_v_spin.valueChanged,
            self.margin_h_spin.valueChanged,
        ):
            sig.connect(self._emit_style_and_settings)

        for sig in (
            self.encoder_combo.currentIndexChanged,
            self.bitrate_slider.valueChanged,
            self.fps_combo.currentIndexChanged,
            self.stillimage_check.stateChanged,
        ):
            sig.connect(self._emit_settings_only)

    def _on_cover_text_changed(self, txt: str) -> None:
        self.cover_changed.emit(txt)
        if not self._syncing:
            self.settings_changed.emit()

    def _emit_style_and_settings(self) -> None:
        if self._syncing:
            return
        self.style_changed.emit()
        self.settings_changed.emit()

    def _emit_settings_only(self) -> None:
        if self._syncing:
            return
        self.settings_changed.emit()

    def set_available_encoders(self, encoders: list[tuple[str, str]]) -> None:
        """Populate encoder dropdown from async EnvProbeWorker while preserving user selection."""
        current_codec = self.encoder_combo.currentData() or self._preferred_encoder
        self._syncing = True
        try:
            self.encoder_combo.clear()
            for codec, _ in encoders:
                label = _ENCODER_SHORT_LABELS.get(codec, codec)
                self.encoder_combo.addItem(label, userData=codec)
            if not set_combo_by_data(self.encoder_combo, current_codec):
                if not set_combo_by_data(self.encoder_combo, self._preferred_encoder):
                    self.encoder_combo.setCurrentIndex(0)
        finally:
            self._syncing = False

    def load_from_config(self, cfg: AppConfig) -> None:
        self._syncing = True
        try:
            self._preferred_encoder = cfg.video_encoder
            set_combo_by_data(self.res_combo, cfg.resolution_preset)
            set_combo_by_data(self.encoder_combo, cfg.video_encoder)

            br_val = int(cfg.video_bitrate_kbps)
            self.bitrate_slider.setValue(br_val)
            self.bitrate_value_label.setText(f"{br_val} kbps")
            set_combo_by_data(self.fps_combo, int(cfg.video_fps))
            self.stillimage_check.setChecked(bool(cfg.tune_stillimage))

            font_target = cfg.font_name
            if not set_combo_by_data(self.font_combo, font_target) and font_target in ("SimHei", "黑体"):
                set_combo_by_data(self.font_combo, "黑体" if font_target == "SimHei" else "SimHei")

            self.font_size_spin.setValue(int(cfg.font_size))
            self.outline_width_spin.setValue(float(cfg.outline_width))
            self.shadow_spin.setValue(float(cfg.shadow_depth))
            self.margin_v_spin.setValue(int(cfg.margin_v))
            self.margin_h_spin.setValue(int(cfg.margin_h))

            self._primary_color = cfg.primary_color.upper()
            self._outline_color = cfg.outline_color.upper()
            self.primary_color_btn.setText(f"字色 {self._primary_color}")
            self.outline_color_btn.setText(f"描边色 {self._outline_color}")

            if cfg.last_cover_image and Path(cfg.last_cover_image).is_file() and not self.cover_edit.text():
                self.cover_edit.setText(cfg.last_cover_image)
        finally:
            self._syncing = False

    def apply_to_config(self, cfg: AppConfig) -> AppConfig:
        cfg.resolution_preset = self.res_combo.currentData() or "1920x1080"
        cfg.video_encoder = self.encoder_combo.currentData() or "h264_nvenc"
        cfg.video_bitrate_kbps = int(self.bitrate_slider.value())
        cfg.video_fps = int(self.fps_combo.currentData() or 2)
        cfg.tune_stillimage = self.stillimage_check.isChecked()

        cfg.font_name = self.font_combo.currentData() or cfg.font_name
        cfg.font_size = int(self.font_size_spin.value())
        cfg.primary_color = self._primary_color
        cfg.outline_color = self._outline_color
        cfg.outline_width = float(self.outline_width_spin.value())
        cfg.shadow_depth = float(self.shadow_spin.value())
        cfg.margin_v = int(self.margin_v_spin.value())
        cfg.margin_h = int(self.margin_h_spin.value())

        cover = self.cover_edit.text().strip()
        if cover:
            cfg.last_cover_image = cover
        return cfg

    def set_busy(self, busy: bool) -> None:
        self.synth_btn.setEnabled(not busy)
        if busy:
            self.mini_bar.setValue(0)

    def set_progress(self, pct: int, status_text: str | None = None) -> None:
        self.mini_bar.setValue(pct)
        if status_text is not None:
            self.mini_status.setText(status_text)

    def _pick_color(self, is_outline: bool) -> None:
        init_hex = self._outline_color if is_outline else self._primary_color
        color = QColorDialog.getColor(QColor(init_hex), self, "选择字幕颜色")
        if color.isValid():
            hex_val = color.name().upper()
            if is_outline:
                self._outline_color = hex_val
                self.outline_color_btn.setText(f"描边色 {hex_val}")
            else:
                self._primary_color = hex_val
                self.primary_color_btn.setText(f"字色 {hex_val}")
            self.style_changed.emit()
            self.settings_changed.emit()

    def _browse_cover(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择封面图片", "", "Image Files (*.jpg *.jpeg *.png *.webp *.bmp);;All Files (*)"
        )
        if path:
            self.cover_edit.setText(path)

    def _browse_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择音频文件",
            "",
            "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg *.aac *.opus);;All Files (*)",
        )
        if path:
            self.audio_edit.setText(path)

    def _browse_sub(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择字幕文件", "", "Subtitle Files (*.srt *.ass);;All Files (*)"
        )
        if path:
            self.sub_edit.setText(path)
            if path.lower().endswith(".srt"):
                self.srt_selected.emit(Path(path))
