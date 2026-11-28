from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QListWidgetItem,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    CaptionLabel,
    CheckBox,
    ComboBox,
    FluentIcon,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    SimpleCardWidget,
    StrongBodyLabel,
    SubtitleLabel,
)

from app.config.config_manager import (
    AppConfig,
    ConfigManager,
    SOURCE_LANGUAGES,
    WHISPER_MODELS,
)
from app.core.ffmpeg_utils import VideoSynthesizer
from app.core.subtitle_io import (
    SubtitleItem,
    dump_srt,
    infer_sibling_srt_paths,
    load_orig_and_zh_srt,
    resolve_srt_pair,
    save_srt_files,
)
from app.core.workers import (
    AlignWorker,
    BaseTaskWorker,
    PipelineWorker,
    SynthesizeWorker,
    TaskStage,
    TranscribeWorker,
    TranslateWorker,
)
from app.ui.preview_widget import SubtitlePreviewWidget
from app.ui.subtitle_table import SubtitleEditorTable
from app.ui.synthesis_panel import SynthesisPanel
from app.ui.widgets import AudioQueueList, set_combo_by_data, show_toast


SUPPORTED_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma"}
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class WorkbenchInterface(QWidget):
    log_emitted = Signal(str)

    def __init__(self, config_manager: ConfigManager, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("WorkbenchInterface")
        self.config_manager = config_manager
        self._active_worker: BaseTaskWorker | None = None
        self._detached_workers: list[BaseTaskWorker] = []
        self._current_stage: TaskStage = TaskStage.IDLE
        self._audio_queue: list[Path] = []
        self._current_audio: Path | None = None
        self._syncing_config = False

        self.setAcceptDrops(True)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(16)
        self._preview_timer.timeout.connect(self._apply_live_preview)

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(300)
        self._autosave_timer.timeout.connect(self.persist_workbench_settings)

        self._init_ui()
        self._bind_controls()
        self.sync_from_config(self.config_manager.config)

    # ==================== DRAG & DROP ====================
    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.toLocalFile()]
            self._handle_dropped_paths(paths)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    # ==================== UI CONSTRUCTION ====================
    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 14)
        root.setSpacing(10)

        root.addWidget(self._build_top_bar())

        split_row = QHBoxLayout()
        split_row.setSpacing(12)

        left_col = QVBoxLayout()
        left_col.setSpacing(10)
        left_col.addWidget(self._build_asr_card(), 0)
        left_col.addWidget(self._build_editor_card(), 1)
        split_row.addLayout(left_col, 11)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        right_col.addWidget(self._build_preview_card(), 1)

        self.synth_panel = SynthesisPanel(self)
        self.synth_panel.synthesize_requested.connect(self._on_run_synthesize_only)
        self.synth_panel.cover_changed.connect(self.preview_widget.set_cover_image)
        self.synth_panel.srt_selected.connect(self._load_srt_path)
        self.synth_panel.style_changed.connect(self._refresh_live_preview)
        self.synth_panel.settings_changed.connect(self._schedule_autosave)
        right_col.addWidget(self.synth_panel, 0)

        split_row.addLayout(right_col, 9)
        root.addLayout(split_row, 1)

    def _build_top_bar(self) -> SimpleCardWidget:
        top_card = SimpleCardWidget(self)
        top_layout = QVBoxLayout(top_card)
        top_layout.setContentsMargins(14, 10, 14, 10)
        top_layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(8)
        self.stage_label = StrongBodyLabel("就绪", top_card)
        self.progress_detail_label = CaptionLabel("支持拖入音频 / 封面 / SRT", top_card)
        self.progress_detail_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        header.addWidget(self.stage_label)
        header.addWidget(self.progress_detail_label, 1)

        self.run_all_btn = PrimaryPushButton(FluentIcon.PLAY, "一键全流程", top_card)
        self.run_all_btn.clicked.connect(self._on_run_full_pipeline)

        self.cancel_btn = PushButton(FluentIcon.CLOSE, "停止", top_card)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._on_cancel_task)

        self.open_dir_btn = PushButton(FluentIcon.FOLDER, "输出目录", top_card)
        self.open_dir_btn.clicked.connect(self._on_open_output_folder)

        header.addWidget(self.run_all_btn)
        header.addWidget(self.cancel_btn)
        header.addWidget(self.open_dir_btn)
        top_layout.addLayout(header)

        self.progress_bar = ProgressBar(top_card)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        top_layout.addWidget(self.progress_bar)
        return top_card

    def _build_asr_card(self) -> SimpleCardWidget:
        card = SimpleCardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(SubtitleLabel("音频与识别", card))
        self.asr_mini_status = CaptionLabel("未开始", card)
        self.asr_mini_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.asr_mini_status, 1)

        add_btn = PushButton(FluentIcon.ADD, "导入", card)
        add_btn.clicked.connect(self._on_add_audio_files)
        clear_btn = PushButton(FluentIcon.DELETE, "清空", card)
        clear_btn.clicked.connect(self._on_clear_audio_queue)
        top.addWidget(add_btn)
        top.addWidget(clear_btn)
        layout.addLayout(top)

        self.audio_list = AudioQueueList(card)
        self.audio_list.files_dropped.connect(self._handle_dropped_paths)
        self.audio_list.currentRowChanged.connect(self._on_audio_selection_changed)
        layout.addWidget(self.audio_list)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(6)
        self.quick_lang_combo = ComboBox(card)
        self.quick_lang_combo.setMinimumWidth(75)
        self.quick_lang_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for code, label in SOURCE_LANGUAGES:
            self.quick_lang_combo.addItem(label, userData=code)

        self.quick_model_combo = ComboBox(card)
        self.quick_model_combo.setMinimumWidth(70)
        self.quick_model_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for wm in WHISPER_MODELS:
            self.quick_model_combo.addItem(wm, userData=wm)

        self.quick_vad_check = CheckBox("VAD", card)
        self.quick_vad_check.setToolTip(
            "语音活动检测（VAD）静音过滤：\n自动跳过音声/广播剧中的长停顿与纯呼吸/环境音片段，\n防止 Whisper 模型在静音段产生重复乱码或幻觉。"
        )

        self.quick_align_check = CheckBox("对齐校正", card)
        self.quick_align_check.setToolTip(
            "字幕时间轴与语音对齐校正：\n在语音识别完成后自动对比音频真实人声波形区间，\n消除首尾静音幻觉，将字幕时间戳严密校正贴合真实说话声。"
        )

        self.step_asr_btn = PrimaryPushButton(FluentIcon.MICROPHONE, "识别", card)
        self.step_asr_btn.setToolTip("仅对当前选中音频执行 Whisper 语音识别并校验时间轴对齐")
        self.step_asr_btn.clicked.connect(self._on_run_asr_only)

        self.step_trans_btn = PrimaryPushButton(FluentIcon.LANGUAGE, "汉化", card)
        self.step_trans_btn.setToolTip("使用大模型对当前字幕表进行上下文滑动窗口汉化并保存 .zh.srt")
        self.step_trans_btn.clicked.connect(self._on_run_translate_only)

        ctrl.addWidget(self.quick_lang_combo, 1)
        ctrl.addWidget(self.quick_model_combo, 1)
        ctrl.addWidget(self.quick_vad_check)
        ctrl.addWidget(self.quick_align_check)
        ctrl.addWidget(self.step_asr_btn)
        ctrl.addWidget(self.step_trans_btn)
        layout.addLayout(ctrl)

        self.asr_mini_bar = ProgressBar(card)
        self.asr_mini_bar.setFixedHeight(3)
        self.asr_mini_bar.setRange(0, 100)
        self.asr_mini_bar.setValue(0)
        layout.addWidget(self.asr_mini_bar)
        return card

    def _build_editor_card(self) -> SimpleCardWidget:
        card = SimpleCardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(SubtitleLabel("字幕编辑", card))
        self.srt_paths_label = CaptionLabel("未载入 SRT", card)
        self.srt_paths_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.srt_paths_label, 1)

        self.align_btn = PushButton(FluentIcon.ACCEPT, "校验对齐", card)
        self.align_btn.setToolTip("立即以当前音频的人声音频检测，校验并纠正表格内字幕的起止时间轴")
        self.align_btn.clicked.connect(self._on_manual_align_timeline)

        load_btn = PushButton(FluentIcon.DOCUMENT, "载入", card)
        load_btn.clicked.connect(self._on_load_srt_into_editor)
        save_btn = PushButton(FluentIcon.SAVE, "保存", card)
        save_btn.clicked.connect(self._on_save_editor_srt)

        top.addWidget(self.align_btn)
        top.addWidget(load_btn)
        top.addWidget(save_btn)
        layout.addLayout(top)

        self.editor_mini_bar = ProgressBar(card)
        self.editor_mini_bar.setFixedHeight(3)
        self.editor_mini_bar.setRange(0, 100)
        self.editor_mini_bar.setValue(0)
        layout.addWidget(self.editor_mini_bar)

        self.sub_table = SubtitleEditorTable(card)
        self.sub_table.setMinimumHeight(140)
        self.sub_table.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.sub_table, 1)
        return card

    def _build_preview_card(self) -> SimpleCardWidget:
        card = SimpleCardWidget(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)

        top = QHBoxLayout()
        top.addWidget(SubtitleLabel("画面预览", card))
        top.addStretch(1)
        self.sub_mode_combo = ComboBox(card)
        self.sub_mode_combo.setMinimumWidth(130)
        self.sub_mode_combo.addItem("双语 (中上原下)", userData="bilingual")
        self.sub_mode_combo.addItem("仅中文", userData="zh_only")
        top.addWidget(self.sub_mode_combo)
        layout.addLayout(top)

        self.preview_widget = SubtitlePreviewWidget(card)
        self.preview_widget.setMinimumHeight(160)
        layout.addWidget(self.preview_widget, 1)
        return card

    def _bind_controls(self) -> None:
        self.sub_table.row_preview_requested.connect(self.preview_widget.set_sample_texts)
        self.sub_mode_combo.currentIndexChanged.connect(self._refresh_live_preview)

        for sig in (
            self.quick_lang_combo.currentIndexChanged,
            self.quick_model_combo.currentIndexChanged,
            self.quick_vad_check.stateChanged,
            self.quick_align_check.stateChanged,
            self.sub_mode_combo.currentIndexChanged,
        ):
            sig.connect(self._schedule_autosave)

    # ==================== CONFIG SYNC ====================
    def set_available_encoders(self, encoders: list[tuple[str, str]]) -> None:
        self.synth_panel.set_available_encoders(encoders)

    def _schedule_autosave(self) -> None:
        if not self._syncing_config:
            self._autosave_timer.start()

    def sync_from_config(self, cfg: AppConfig) -> None:
        self._syncing_config = True
        try:
            set_combo_by_data(self.quick_lang_combo, cfg.source_language)
            set_combo_by_data(self.quick_model_combo, cfg.whisper_model)
            self.quick_vad_check.setChecked(bool(cfg.vad_filter))
            self.quick_align_check.setChecked(bool(cfg.align_timeline_with_voice))
            set_combo_by_data(self.sub_mode_combo, cfg.subtitle_mode)
            self.synth_panel.load_from_config(cfg)
        finally:
            self._syncing_config = False

        self._refresh_live_preview()

    def build_effective_config(self) -> AppConfig:
        cfg = self.config_manager.config.clone()
        cfg.source_language = self.quick_lang_combo.currentData() or cfg.source_language
        cfg.whisper_model = self.quick_model_combo.currentData() or cfg.whisper_model
        cfg.vad_filter = self.quick_vad_check.isChecked()
        cfg.align_timeline_with_voice = self.quick_align_check.isChecked()
        cfg.subtitle_mode = self.sub_mode_combo.currentData() or "bilingual"
        return self.synth_panel.apply_to_config(cfg)

    def persist_workbench_settings(self) -> AppConfig:
        cfg = self.build_effective_config()
        self.config_manager.save(cfg)
        return cfg

    def _refresh_live_preview(self) -> None:
        if not self._syncing_config:
            self._preview_timer.start()

    def _apply_live_preview(self) -> None:
        if not self._syncing_config:
            self.preview_widget.update_style_config(self.build_effective_config())

    # ==================== FILE IMPORT & SRT ====================
    def _handle_dropped_paths(self, raw_paths: list[str]) -> None:
        added_audio = 0
        for rp in raw_paths:
            p = Path(rp)
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.suffix.lower() in SUPPORTED_AUDIO_EXTS and self._enqueue_audio(child):
                        added_audio += 1
            elif p.is_file():
                ext = p.suffix.lower()
                if ext in SUPPORTED_AUDIO_EXTS:
                    if self._enqueue_audio(p):
                        added_audio += 1
                elif ext in SUPPORTED_IMAGE_EXTS:
                    self.synth_panel.cover_edit.setText(str(p))
                    self.log_emitted.emit(f"已拖入封面图片: {p}")
                elif ext == ".srt":
                    self._load_srt_path(p)

        if added_audio > 0:
            self.log_emitted.emit(f"已添加 {added_audio} 个音频文件至任务队列")

    def _enqueue_audio(self, path: Path) -> bool:
        resolved = path.resolve()
        if resolved in self._audio_queue:
            return False
        self._audio_queue.append(resolved)
        item = QListWidgetItem(f"{resolved.name}   —   {resolved.parent}")
        item.setData(Qt.ItemDataRole.UserRole, str(resolved))
        self.audio_list.addItem(item)
        if self.audio_list.currentRow() < 0:
            self.audio_list.setCurrentRow(0)
        return True

    def _on_add_audio_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "导入音频文件（支持批量多选）",
            "",
            "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg *.aac *.opus);;All Files (*)",
        )
        if files:
            self._handle_dropped_paths(files)

    def _on_clear_audio_queue(self) -> None:
        self._audio_queue.clear()
        self.audio_list.clear()
        self._current_audio = None

    def _on_audio_selection_changed(self, row: int) -> None:
        if not (0 <= row < len(self._audio_queue)):
            return
        audio = self._audio_queue[row]
        self._current_audio = audio
        self.synth_panel.audio_edit.setText(str(audio))

        orig_srt, zh_srt = infer_sibling_srt_paths(audio)
        has_orig = orig_srt.exists()
        has_zh = zh_srt.exists()

        if has_zh:
            self.synth_panel.sub_edit.setText(str(zh_srt))
        elif has_orig:
            self.synth_panel.sub_edit.setText(str(orig_srt))
        else:
            self.synth_panel.sub_edit.clear()

        if has_orig or has_zh:
            items = load_orig_and_zh_srt(
                orig_srt if has_orig else None,
                zh_srt if has_zh else None,
            )
            self.sub_table.set_items(items)
            self._update_srt_paths_hint(orig_srt if has_orig else None, zh_srt if has_zh else None)

    def _on_load_srt_into_editor(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "载入 SRT 字幕", "", "SRT Files (*.srt)")
        if path:
            self._load_srt_path(Path(path))

    def _load_srt_path(self, srt_path: Path) -> None:
        orig_p, zh_p = resolve_srt_pair(srt_path)
        items = load_orig_and_zh_srt(orig_p, zh_p)
        self._update_srt_paths_hint(orig_p, zh_p)
        self.sub_table.set_items(items)
        self.synth_panel.sub_edit.setText(str(srt_path))
        self.log_emitted.emit(f"已载入字幕文件: {srt_path} ({len(items)} 条)")

    def _on_save_editor_srt(self, silent: bool = False) -> None:
        items = self.sub_table.get_items()
        if not items:
            if not silent:
                show_toast(self, "warning", "提示", "没有可保存的字幕内容")
            return

        target_audio = self._resolve_target_audio()
        if target_audio is not None:
            orig_p, zh_p = save_srt_files(target_audio, items)
            self._update_srt_paths_hint(orig_p, zh_p if zh_p.exists() else None)
            if zh_p.exists():
                self.synth_panel.sub_edit.setText(str(zh_p))
            if not silent:
                show_toast(
                    self,
                    "success",
                    "字幕已保存",
                    f"已更新保存至音频同目录：{orig_p.name}"
                    + (f" & {zh_p.name}" if zh_p.exists() else ""),
                )
            return

        if silent:
            return
        out_path, _ = QFileDialog.getSaveFileName(
            self, "另存为 SRT", "subtitles.zh.srt", "SRT Files (*.srt)"
        )
        if out_path:
            p = Path(out_path)
            p.write_text(
                dump_srt(items, use_zh=any(it.zh_text.strip() for it in items)), encoding="utf-8"
            )
            self.synth_panel.sub_edit.setText(str(p))

    def _resolve_target_audio(self) -> Path | None:
        txt = self.synth_panel.audio_edit.text().strip()
        if txt and Path(txt).exists():
            return Path(txt)
        if self._current_audio and self._current_audio.exists():
            return self._current_audio
        if self._audio_queue:
            return self._audio_queue[0]
        return None

    def _update_srt_paths_hint(self, orig_path: Path | None, zh_path: Path | None) -> None:
        parts = []
        if orig_path:
            parts.append(f"原语言: {orig_path.name}")
        if zh_path:
            parts.append(f"汉化: {zh_path.name}")
        if parts:
            folder = (zh_path or orig_path).parent  # type: ignore[union-attr]
            self.srt_paths_label.setText(f"已保留于 {folder} | " + " | ".join(parts))
        else:
            self.srt_paths_label.setText("字幕留存路径：尚未生成或载入 SRT")

    # ==================== TASK EXECUTION ====================
    def _has_active_worker(self) -> bool:
        return bool(self._active_worker and self._active_worker.isRunning())

    def _set_busy(self, busy: bool) -> None:
        self.run_all_btn.setEnabled(not busy)
        self.step_asr_btn.setEnabled(not busy)
        self.step_trans_btn.setEnabled(not busy)
        self.align_btn.setEnabled(not busy)
        self.synth_panel.set_busy(busy)
        self.cancel_btn.setEnabled(busy)
        if busy:
            self.progress_bar.setValue(0)
            self.asr_mini_bar.setValue(0)
            self.editor_mini_bar.setValue(0)
        else:
            self._current_stage = TaskStage.IDLE

    def _start_worker(self, worker: BaseTaskWorker) -> None:
        worker.stage_changed.connect(self._on_stage_changed)
        worker.progress.connect(self._on_worker_progress)
        worker.log.connect(self.log_emitted.emit)
        worker.failed.connect(self._on_worker_failed)
        worker.finished.connect(self._on_worker_finished)
        self._active_worker = worker
        self._set_busy(True)
        worker.start()

    def _on_worker_finished(self) -> None:
        sender = self.sender()
        if sender is self._active_worker:
            self._active_worker = None
        if sender in self._detached_workers:
            self._detached_workers.remove(sender)
        if sender is not None:
            sender.deleteLater()

    def _on_cancel_task(self) -> None:
        worker = self._active_worker
        if not worker or not worker.isRunning():
            return

        worker.cancel()
        self.stage_label.setText("正在中止任务...")
        self.cancel_btn.setEnabled(False)

        # If the worker is blocked in C++/network I/O and hasn't exited within 250ms,
        # detach its UI signals and unlock the workbench immediately while it winds down safely.
        QTimer.singleShot(250, lambda w=worker: self._detach_stalled_worker(w))

    def _detach_stalled_worker(self, worker: BaseTaskWorker) -> None:
        if worker is not self._active_worker or not worker.isRunning():
            return
        self._active_worker = None
        self._detached_workers.append(worker)
        for sig_name in (
            "stage_changed",
            "progress",
            "log",
            "failed",
            "completed",
            "segment_added",
            "batch_translated",
            "items_reset",
            "file_started",
            "srt_ready",
            "video_ready",
        ):
            sig = getattr(worker, sig_name, None)
            if sig is not None:
                try:
                    sig.disconnect()
                except (RuntimeError, TypeError):
                    pass

        self._set_busy(False)
        self.stage_label.setText("任务已中止")
        self.progress_detail_label.setText("已手动停止当前任务")
        self.log_emitted.emit("任务已手动中止（后台线程正在安全释放资源）")

    def _on_manual_align_timeline(self) -> None:
        if self._has_active_worker():
            return
        items = self.sub_table.get_items()
        if not items:
            show_toast(self, "warning", "提示", "当前没有字幕可进行对齐校正")
            return
        target_audio = self._resolve_target_audio()
        if not target_audio or not target_audio.exists():
            show_toast(self, "warning", "提示", "请先在上方导入或关联对应的音频文件")
            return

        self.srt_paths_label.setText("正在后台分析音频真实语音区间并校正时间轴...")
        self.log_emitted.emit(f"开始手动时间轴校验与对齐: {target_audio.name} ({len(items)} 条字幕)")

        worker = AlignWorker(target_audio, items, self)
        worker.completed.connect(self._on_align_completed)
        self._start_worker(worker)

    def _on_run_full_pipeline(self) -> None:
        if self._has_active_worker():
            return
        if not self._audio_queue:
            show_toast(self, "warning", "提示", "请先导入至少一个音频文件")
            return
        cover_txt = self.synth_panel.cover_edit.text().strip()
        cover_path = Path(cover_txt) if cover_txt else None
        if not cover_path or not cover_path.is_file():
            show_toast(self, "warning", "提示", "一键全流程需要封面图片，请先选择或拖入一张封面图")
            return

        cfg = self.persist_workbench_settings()
        worker = PipelineWorker(
            audio_files=list(self._audio_queue),
            cover_image=cover_path,
            config=cfg,
            do_transcribe=True,
            do_translate=True,
            do_synthesize=True,
            parent=self,
        )
        worker.file_started.connect(self._on_pipeline_file_started)
        worker.items_reset.connect(self.sub_table.set_items)
        worker.segment_added.connect(self.sub_table.append_item)
        worker.batch_translated.connect(self.sub_table.update_translations)
        worker.srt_ready.connect(self._on_srt_ready)
        worker.video_ready.connect(lambda v: self.log_emitted.emit(f"生成视频: {v}"))
        worker.completed.connect(self._on_pipeline_completed)
        self._start_worker(worker)

    def _on_run_asr_only(self) -> None:
        if self._has_active_worker():
            return
        audio = self._current_audio or (self._audio_queue[0] if self._audio_queue else None)
        if not audio or not audio.exists():
            show_toast(self, "warning", "提示", "请先在音频队列中选择或导入一个音频文件")
            return

        cfg = self.persist_workbench_settings()
        self.sub_table.set_items([])

        worker = TranscribeWorker(audio, cfg, self)
        worker.segment_added.connect(self.sub_table.append_item)
        worker.completed.connect(self._on_asr_completed)
        self._start_worker(worker)

    def _on_run_translate_only(self) -> None:
        if self._has_active_worker():
            return
        items = self.sub_table.get_items()
        if not items:
            show_toast(self, "warning", "提示", "当前字幕编辑器为空，请先执行语音识别或载入 SRT 字幕")
            return

        cfg = self.persist_workbench_settings()
        target = self._resolve_target_audio()
        if target is None and self.synth_panel.sub_edit.text().strip():
            target = Path(self.synth_panel.sub_edit.text().strip())

        worker = TranslateWorker(items, cfg, target, self)
        worker.batch_translated.connect(self.sub_table.update_translations)
        worker.completed.connect(self._on_translate_completed)
        self._start_worker(worker)

    def _on_run_synthesize_only(self) -> None:
        if self._has_active_worker():
            return
        cover_txt = self.synth_panel.cover_edit.text().strip()
        audio_txt = self.synth_panel.audio_edit.text().strip()
        sub_txt = self.synth_panel.sub_edit.text().strip()

        if not cover_txt or not Path(cover_txt).is_file():
            show_toast(self, "warning", "提示", "请先选择有效的封面图片")
            return
        if not audio_txt or not Path(audio_txt).is_file():
            show_toast(self, "warning", "提示", "请先选择有效的音频文件")
            return

        audio_path = Path(audio_txt)
        sub_path = Path(sub_txt) if sub_txt and Path(sub_txt).is_file() else None
        editor_items = self.sub_table.get_items() or None
        if not editor_items and not sub_path:
            show_toast(self, "warning", "提示", "请先生成或选择一个字幕文件 (.srt)")
            return

        default_out = VideoSynthesizer.build_output_path(audio_path)
        out_file, _ = QFileDialog.getSaveFileName(
            self, "选择输出 MP4 视频路径", str(default_out), "MP4 Video (*.mp4)"
        )
        if not out_file:
            return

        cfg = self.persist_workbench_settings()
        worker = SynthesizeWorker(
            image_path=Path(cover_txt),
            audio_path=audio_path,
            subtitle_items=editor_items,
            subtitle_path=sub_path,
            output_path=Path(out_file),
            config=cfg,
            parent=self,
        )
        worker.completed.connect(self._on_synth_completed)
        self._start_worker(worker)

    # ==================== WORKER SLOTS ====================
    def _on_stage_changed(self, stage: TaskStage, label: str) -> None:
        self._current_stage = stage
        self.stage_label.setText(label)

    def _on_worker_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.progress_detail_label.setText(msg)

        if self._current_stage == TaskStage.ASR:
            self.asr_mini_bar.setValue(pct)
            self.asr_mini_status.setText(f"{pct}%")
        elif self._current_stage in (TaskStage.ALIGN, TaskStage.TRANSLATE):
            self.editor_mini_bar.setValue(pct)
        elif self._current_stage == TaskStage.SYNTHESIZE:
            self.synth_panel.set_progress(pct, f"{pct}%")

    def _on_pipeline_file_started(self, _idx: int, _total: int, audio_str: str) -> None:
        p = Path(audio_str)
        self._current_audio = p
        self.synth_panel.audio_edit.setText(str(p))

    def _on_srt_ready(self, orig_str: str, zh_str: str) -> None:
        orig_p = Path(orig_str) if orig_str else None
        zh_p = Path(zh_str) if zh_str else None
        self._update_srt_paths_hint(orig_p, zh_p)
        if zh_p and zh_p.exists():
            self.synth_panel.sub_edit.setText(str(zh_p))
        elif orig_p and orig_p.exists():
            self.synth_panel.sub_edit.setText(str(orig_p))

    def _on_asr_completed(self, items: list, orig_srt_path: str) -> None:
        self._set_busy(False)
        self.asr_mini_bar.setValue(100)
        self.asr_mini_status.setText("完成")
        self.sub_table.set_items(items)
        p = Path(orig_srt_path)
        self._update_srt_paths_hint(p, None)
        self.synth_panel.sub_edit.setText(orig_srt_path)
        self.stage_label.setText(f"语音识别完成：共 {len(items)} 条字幕")
        show_toast(self, "success", "语音识别完成", f"已保存原语言字幕: {p.name}", duration=4000)

    def _on_align_completed(self, aligned_items: list) -> None:
        self._set_busy(False)
        self.editor_mini_bar.setValue(100)
        self.sub_table.set_items(aligned_items)
        self._on_save_editor_srt(silent=True)
        self.stage_label.setText(f"时间轴对齐校正完成：共 {len(aligned_items)} 条字幕")
        show_toast(
            self,
            "success",
            "时间轴对齐校正完成",
            "已对比音频真实语音起止区间并修正字幕时间轴",
            duration=4000,
        )

    def _on_translate_completed(self, items: list, zh_srt_path: str) -> None:
        self._set_busy(False)
        self.editor_mini_bar.setValue(100)
        self.sub_table.set_items(items)
        if zh_srt_path:
            orig_p, zh_p = resolve_srt_pair(Path(zh_srt_path))
            self._update_srt_paths_hint(orig_p, zh_p)
            self.synth_panel.sub_edit.setText(zh_srt_path)
        self.stage_label.setText(f"大模型汉化完成：共 {len(items)} 条字幕")
        show_toast(
            self,
            "success",
            "大模型汉化完成",
            "可在左侧表格双击微调译文，随后直接点击“压制视频”",
            duration=4500,
        )

    def _on_synth_completed(self, out_video_path: str) -> None:
        self._set_busy(False)
        self.synth_panel.set_progress(100, "完成")
        self.stage_label.setText(f"视频压制完成：{Path(out_video_path).name}")
        show_toast(self, "success", "视频压制完成", f"已输出至: {out_video_path}", duration=5000)

    def _on_pipeline_completed(self, last_out: str) -> None:
        self._set_busy(False)
        self.asr_mini_bar.setValue(100)
        self.asr_mini_status.setText("完成")
        self.editor_mini_bar.setValue(100)
        self.synth_panel.set_progress(100, "完成")
        self.stage_label.setText("全自动流水线全部完成！")
        show_toast(
            self,
            "success",
            "全部任务完成",
            f"已保留双语/单语 SRT 并输出视频: {Path(last_out).name}",
            duration=5000,
        )

    def _on_worker_failed(self, err_msg: str) -> None:
        self._set_busy(False)
        self.stage_label.setText("任务中断或失败")
        self.log_emitted.emit(f"[错误] {err_msg}")
        show_toast(self, "error", "任务未完成", err_msg, duration=6500)

    def _on_open_output_folder(self) -> None:
        target = self._resolve_target_audio()
        folder = target.parent if target and target.parent.exists() else Path.cwd()
        if platform.system() == "Windows":
            os.startfile(str(folder))  # noqa: S606
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def shutdown_worker(self) -> None:
        workers: list[BaseTaskWorker] = []
        if self._active_worker and self._active_worker.isRunning():
            workers.append(self._active_worker)
        workers.extend(w for w in self._detached_workers if w.isRunning())
        for w in workers:
            w.cancel()
        for w in workers:
            if not w.wait(800):
                w.terminate()
                w.wait(400)
