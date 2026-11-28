from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CheckBox,
    ComboBox,
    FluentIcon,
    LineEdit,
    PasswordLineEdit,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    SimpleCardWidget,
    StrongBodyLabel,
    SubtitleLabel,
)

from app.config.config_manager import (
    API_BASE_PRESETS,
    AppConfig,
    ConfigManager,
    DEFAULT_SYSTEM_PROMPT,
    MODEL_PRESETS,
    SOURCE_LANGUAGES,
    WHISPER_MODELS,
)
from app.core.ffmpeg_utils import find_ffmpeg
from app.core.workers import ConnectionTestWorker
from app.ui.widgets import (
    VisibleCompactDoubleSpinBox,
    VisibleCompactSpinBox,
    set_combo_by_data,
    show_toast,
)


class SettingsInterface(QWidget):
    config_saved = Signal(AppConfig)

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("SettingsInterface")
        self.config_manager = config_manager
        self._test_worker: ConnectionTestWorker | None = None

        self._init_ui()
        self.load_from_config(self.config_manager.config)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 16)
        root.setSpacing(10)

        header_row = QHBoxLayout()
        header_row.addWidget(SubtitleLabel("模型与识别设置", self))
        header_row.addStretch(1)
        self.save_btn = PrimaryPushButton(FluentIcon.SAVE, "保存设置", self)
        self.save_btn.clicked.connect(self.save_settings)
        header_row.addWidget(self.save_btn)
        root.addLayout(header_row)

        top_split = QHBoxLayout()
        top_split.setSpacing(12)
        top_split.addWidget(self._build_llm_card(), 1)
        top_split.addWidget(self._build_asr_card(), 1)
        root.addLayout(top_split, 0)

        root.addWidget(self._build_prompt_card(), 1)

    def _build_llm_card(self) -> SimpleCardWidget:
        card = SimpleCardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        layout.addWidget(StrongBodyLabel("大模型接口", card))

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        base_row = QHBoxLayout()
        self.base_preset_combo = ComboBox(card)
        self.base_preset_combo.setMinimumWidth(110)
        self.base_preset_combo.addItem("服务商预设...", userData="")
        for label, url in API_BASE_PRESETS.items():
            self.base_preset_combo.addItem(label, userData=url)
        self.base_preset_combo.currentIndexChanged.connect(self._on_base_preset_changed)

        self.api_base_edit = LineEdit(card)
        self.api_base_edit.setPlaceholderText("Base URL (如 https://api.deepseek.com/v1)")
        base_row.addWidget(self.api_base_edit, 2)
        base_row.addWidget(self.base_preset_combo, 1)
        form.addRow(BodyLabel("Base URL:", card), base_row)

        self.api_key_edit = PasswordLineEdit(card)
        self.api_key_edit.setPlaceholderText("API Key")
        form.addRow(BodyLabel("API Key:", card), self.api_key_edit)

        model_row = QHBoxLayout()
        self.model_name_edit = LineEdit(card)
        self.model_name_edit.setPlaceholderText("模型名称 (如 deepseek-chat)")

        self.model_preset_combo = ComboBox(card)
        self.model_preset_combo.setMinimumWidth(90)
        self.model_preset_combo.addItem("预设...", userData="")
        for m in MODEL_PRESETS:
            self.model_preset_combo.addItem(m, userData=m)
        self.model_preset_combo.currentIndexChanged.connect(self._on_model_preset_changed)

        self.test_conn_btn = PushButton(FluentIcon.SYNC, "测试", card)
        self.test_conn_btn.clicked.connect(self._on_test_connection)

        model_row.addWidget(self.model_name_edit, 2)
        model_row.addWidget(self.model_preset_combo, 1)
        model_row.addWidget(self.test_conn_btn)
        form.addRow(BodyLabel("模型:", card), model_row)

        perf_row1 = QHBoxLayout()
        self.batch_size_spin = VisibleCompactSpinBox(card)
        self.batch_size_spin.setRange(1, 80)
        self.batch_size_spin.setMinimumWidth(82)
        self.ctx_win_spin = VisibleCompactSpinBox(card)
        self.ctx_win_spin.setRange(0, 20)
        self.ctx_win_spin.setMinimumWidth(82)
        self.concurrency_spin = VisibleCompactSpinBox(card)
        self.concurrency_spin.setRange(1, 8)
        self.concurrency_spin.setMinimumWidth(82)
        perf_row1.addWidget(BodyLabel("每批:", card))
        perf_row1.addWidget(self.batch_size_spin)
        perf_row1.addWidget(BodyLabel("上文:", card))
        perf_row1.addWidget(self.ctx_win_spin)
        perf_row1.addWidget(BodyLabel("并发:", card))
        perf_row1.addWidget(self.concurrency_spin)
        form.addRow(BodyLabel("批处理:", card), perf_row1)

        perf_row2 = QHBoxLayout()
        self.timeout_spin = VisibleCompactSpinBox(card)
        self.timeout_spin.setRange(10, 300)
        self.timeout_spin.setMinimumWidth(82)
        self.retries_spin = VisibleCompactSpinBox(card)
        self.retries_spin.setRange(0, 10)
        self.retries_spin.setMinimumWidth(82)
        self.temp_spin = VisibleCompactDoubleSpinBox(card)
        self.temp_spin.setRange(0.0, 1.5)
        self.temp_spin.setSingleStep(0.1)
        self.temp_spin.setMinimumWidth(82)
        perf_row2.addWidget(BodyLabel("超时:", card))
        perf_row2.addWidget(self.timeout_spin)
        perf_row2.addWidget(BodyLabel("重试:", card))
        perf_row2.addWidget(self.retries_spin)
        perf_row2.addWidget(BodyLabel("温度:", card))
        perf_row2.addWidget(self.temp_spin)
        form.addRow(BodyLabel("容错:", card), perf_row2)

        layout.addLayout(form)
        return card

    def _build_asr_card(self) -> SimpleCardWidget:
        card = SimpleCardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        layout.addWidget(StrongBodyLabel("Whisper 与 FFmpeg", card))

        form = QFormLayout()
        form.setSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        engine_row = QHBoxLayout()
        self.asr_engine_combo = ComboBox(card)
        self.asr_engine_combo.setMinimumWidth(95)
        self.asr_engine_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.asr_engine_combo.addItem("本地 faster-whisper", userData="faster-whisper")
        self.asr_engine_combo.addItem("Whisper API", userData="openai-api")

        self.whisper_model_combo = ComboBox(card)
        self.whisper_model_combo.setMinimumWidth(75)
        self.whisper_model_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for wm in WHISPER_MODELS:
            self.whisper_model_combo.addItem(wm, userData=wm)

        self.source_lang_combo = ComboBox(card)
        self.source_lang_combo.setMinimumWidth(85)
        self.source_lang_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for code, name in SOURCE_LANGUAGES:
            self.source_lang_combo.addItem(name, userData=code)

        engine_row.addWidget(self.asr_engine_combo, 1)
        engine_row.addWidget(self.whisper_model_combo, 1)
        engine_row.addWidget(self.source_lang_combo, 1)
        form.addRow(BodyLabel("识别:", card), engine_row)

        hw_row = QHBoxLayout()
        self.device_combo = ComboBox(card)
        self.device_combo.addItem("自动(CUDA)", userData="auto")
        self.device_combo.addItem("CUDA", userData="cuda")
        self.device_combo.addItem("CPU", userData="cpu")

        self.compute_combo = ComboBox(card)
        for ct in ("auto", "float16", "int8_float16", "int8", "float32"):
            self.compute_combo.addItem(ct, userData=ct)

        self.beam_spin = VisibleCompactSpinBox(card)
        self.beam_spin.setRange(1, 10)
        self.beam_spin.setMinimumWidth(80)
        self.beam_spin.setToolTip("集束搜索宽度（1~10），越大识别越准但耗时略增")

        hw_row.addWidget(self.device_combo, 1)
        hw_row.addWidget(self.compute_combo, 1)
        hw_row.addWidget(BodyLabel("Beam:", card))
        hw_row.addWidget(self.beam_spin)
        form.addRow(BodyLabel("硬件:", card), hw_row)

        vad_row = QHBoxLayout()
        self.vad_check = CheckBox("VAD静音过滤", card)
        self.vad_check.setToolTip("语音活动检测：跳过长静音和纯呼吸片段，防止 Whisper 产生重复乱码幻觉")
        self.vad_silence_spin = VisibleCompactSpinBox(card)
        self.vad_silence_spin.setRange(100, 3000)
        self.vad_silence_spin.setSingleStep(100)
        self.vad_silence_spin.setMinimumWidth(90)
        self.vad_silence_spin.setToolTip("判定静音切分的最小停顿时长（毫秒）")
        self.cond_prev_check = CheckBox("上下文续写", card)
        self.cond_prev_check.setToolTip("是否让 Whisper 参考上一句文本继续识别；音声场景建议关闭以防循环幻觉")
        vad_row.addWidget(self.vad_check)
        vad_row.addWidget(BodyLabel("静音(ms):", card))
        vad_row.addWidget(self.vad_silence_spin)
        vad_row.addWidget(self.cond_prev_check)
        form.addRow(BodyLabel("防幻觉:", card), vad_row)

        hf_row = QHBoxLayout()
        self.hf_endpoint_edit = LineEdit(card)
        self.hf_endpoint_edit.setPlaceholderText("HF 镜像 (如 https://hf-mirror.com)")
        self.model_dir_edit = LineEdit(card)
        self.model_dir_edit.setPlaceholderText("模型目录 (可选)")
        browse_model_btn = PushButton("浏览", card)
        browse_model_btn.clicked.connect(self._browse_model_dir)
        hf_row.addWidget(self.hf_endpoint_edit, 1)
        hf_row.addWidget(self.model_dir_edit, 1)
        hf_row.addWidget(browse_model_btn)
        form.addRow(BodyLabel("模型源:", card), hf_row)

        ffmpeg_row = QHBoxLayout()
        self.ffmpeg_path_edit = LineEdit(card)
        self.ffmpeg_path_edit.setPlaceholderText("自动检测 ffmpeg.exe")
        browse_ffmpeg_btn = PushButton("浏览", card)
        browse_ffmpeg_btn.clicked.connect(self._browse_ffmpeg)
        check_ffmpeg_btn = PushButton("检测", card)
        check_ffmpeg_btn.clicked.connect(self._check_ffmpeg_status)
        ffmpeg_row.addWidget(self.ffmpeg_path_edit, 1)
        ffmpeg_row.addWidget(browse_ffmpeg_btn)
        ffmpeg_row.addWidget(check_ffmpeg_btn)
        form.addRow(BodyLabel("FFmpeg:", card), ffmpeg_row)

        layout.addLayout(form)
        return card

    def _build_prompt_card(self) -> SimpleCardWidget:
        card = SimpleCardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.addWidget(StrongBodyLabel("System Prompt 与 术语表", card))
        header.addStretch(1)
        reset_prompt_btn = PushButton("恢复默认 Prompt", card)
        reset_prompt_btn.clicked.connect(
            lambda: self.system_prompt_edit.setPlainText(DEFAULT_SYSTEM_PROMPT)
        )
        header.addWidget(reset_prompt_btn)
        layout.addLayout(header)

        text_split = QHBoxLayout()
        text_split.setSpacing(10)

        p_col = QVBoxLayout()
        p_col.addWidget(BodyLabel("System Prompt:", card))
        self.system_prompt_edit = PlainTextEdit(card)
        p_col.addWidget(self.system_prompt_edit, 1)

        g_col = QVBoxLayout()
        g_col.addWidget(BodyLabel("术语表 (原词=译词):", card))
        self.glossary_edit = PlainTextEdit(card)
        self.glossary_edit.setPlaceholderText("さくら=小樱\n先輩=前辈")
        g_col.addWidget(self.glossary_edit, 1)

        text_split.addLayout(p_col, 2)
        text_split.addLayout(g_col, 1)
        layout.addLayout(text_split, 1)
        return card

    def load_from_config(self, cfg: AppConfig) -> None:
        self.api_base_edit.setText(cfg.api_base_url)
        self.api_key_edit.setText(cfg.api_key)
        self.model_name_edit.setText(cfg.model_name)
        self.batch_size_spin.setValue(int(cfg.batch_size))
        self.ctx_win_spin.setValue(int(cfg.context_window))
        self.concurrency_spin.setValue(int(cfg.max_concurrency))
        self.timeout_spin.setValue(int(cfg.timeout_seconds))
        self.retries_spin.setValue(int(cfg.max_retries))
        self.temp_spin.setValue(float(cfg.temperature))

        self.system_prompt_edit.setPlainText(cfg.system_prompt or DEFAULT_SYSTEM_PROMPT)
        self.glossary_edit.setPlainText(cfg.glossary)

        set_combo_by_data(self.asr_engine_combo, cfg.asr_engine)
        set_combo_by_data(self.whisper_model_combo, cfg.whisper_model)
        set_combo_by_data(self.source_lang_combo, cfg.source_language)
        set_combo_by_data(self.device_combo, cfg.device)
        set_combo_by_data(self.compute_combo, cfg.compute_type)
        self.beam_spin.setValue(int(cfg.beam_size))
        self.vad_check.setChecked(bool(cfg.vad_filter))
        self.vad_silence_spin.setValue(int(cfg.vad_min_silence_ms))
        self.cond_prev_check.setChecked(bool(cfg.condition_on_previous_text))
        self.hf_endpoint_edit.setText(cfg.hf_endpoint)
        self.model_dir_edit.setText(cfg.whisper_download_root)
        self.ffmpeg_path_edit.setText(cfg.ffmpeg_path)

    def collect_into_config(self, cfg: AppConfig) -> AppConfig:
        cfg.api_base_url = self.api_base_edit.text().strip()
        cfg.api_key = self.api_key_edit.text().strip()
        cfg.model_name = self.model_name_edit.text().strip()
        cfg.batch_size = int(self.batch_size_spin.value())
        cfg.context_window = int(self.ctx_win_spin.value())
        cfg.max_concurrency = int(self.concurrency_spin.value())
        cfg.timeout_seconds = int(self.timeout_spin.value())
        cfg.max_retries = int(self.retries_spin.value())
        cfg.temperature = float(self.temp_spin.value())

        cfg.system_prompt = self.system_prompt_edit.toPlainText().strip() or DEFAULT_SYSTEM_PROMPT
        cfg.glossary = self.glossary_edit.toPlainText().strip()

        cfg.asr_engine = self.asr_engine_combo.currentData() or "faster-whisper"
        cfg.whisper_model = self.whisper_model_combo.currentData() or "medium"
        cfg.source_language = self.source_lang_combo.currentData() or "auto"
        cfg.device = self.device_combo.currentData() or "auto"
        cfg.compute_type = self.compute_combo.currentData() or "auto"
        cfg.beam_size = int(self.beam_spin.value())
        cfg.vad_filter = self.vad_check.isChecked()
        cfg.vad_min_silence_ms = int(self.vad_silence_spin.value())
        cfg.condition_on_previous_text = self.cond_prev_check.isChecked()
        cfg.hf_endpoint = self.hf_endpoint_edit.text().strip()
        cfg.whisper_download_root = self.model_dir_edit.text().strip()
        cfg.ffmpeg_path = self.ffmpeg_path_edit.text().strip()
        return cfg

    def save_settings(self) -> None:
        cfg = self.collect_into_config(self.config_manager.config)
        self.config_manager.save(cfg)
        self.config_saved.emit(cfg)
        show_toast(
            self,
            "success",
            "设置已保存",
            f"配置已持久化至 {self.config_manager.config_path}",
            duration=3000,
        )

    def _on_base_preset_changed(self) -> None:
        url = self.base_preset_combo.currentData()
        if url:
            self.api_base_edit.setText(url)

    def _on_model_preset_changed(self) -> None:
        m = self.model_preset_combo.currentData()
        if m:
            self.model_name_edit.setText(m)

    def _browse_model_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择 Whisper 模型缓存目录")
        if folder:
            self.model_dir_edit.setText(folder)

    def _browse_ffmpeg(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择 FFmpeg 可执行文件", "", "Executable (*.exe);;All Files (*)"
        )
        if file_path:
            self.ffmpeg_path_edit.setText(file_path)

    def _check_ffmpeg_status(self) -> None:
        exe = find_ffmpeg(self.ffmpeg_path_edit.text().strip())
        if exe:
            show_toast(self, "success", "FFmpeg 可用", f"已检测到: {exe}", duration=3500)
        else:
            show_toast(
                self,
                "error",
                "未找到 FFmpeg",
                "请安装 FFmpeg 并添加到 PATH，或手动浏览选择 ffmpeg.exe",
                duration=5000,
            )

    def _on_test_connection(self) -> None:
        if self._test_worker and self._test_worker.isRunning():
            return
        cfg = self.collect_into_config(self.config_manager.config.clone())
        self.test_conn_btn.setEnabled(False)
        self.test_conn_btn.setText("测试中...")

        worker = ConnectionTestWorker(cfg, self)
        worker.finished_test.connect(self._on_test_finished)
        worker.finished.connect(worker.deleteLater)
        self._test_worker = worker
        worker.start()

    def _on_test_finished(self, ok: bool, msg: str) -> None:
        self._test_worker = None
        self.test_conn_btn.setEnabled(True)
        self.test_conn_btn.setText("测试")
        if ok:
            show_toast(self, "success", "大模型连接成功", msg, duration=4500)
        else:
            show_toast(self, "error", "大模型连接失败", msg, duration=6000)
