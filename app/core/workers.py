from __future__ import annotations

import threading
from enum import Enum
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QThread, Signal

from app.config.config_manager import AppConfig
from app.core.ffmpeg_utils import VideoSynthesizer, detect_available_encoders, find_ffmpeg
from app.core.subtitle_io import SubtitleItem, infer_sibling_srt_paths, load_orig_and_zh_srt
from app.core.translator_service import TranslationService
from app.core.whisper_service import WhisperService


class TaskStage(str, Enum):
    IDLE = "idle"
    ASR = "asr"
    ALIGN = "align"
    TRANSLATE = "translate"
    SYNTHESIZE = "synthesize"


class BaseTaskWorker(QThread):
    """Unified background task worker with cancellation, typed stage, progress, and error handling."""

    progress = Signal(int, str)
    stage_changed = Signal(object, str)  # TaskStage, display label
    log = Signal(str)
    failed = Signal(str)

    _error_prefix: str = "任务执行失败"

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.cancel_event = threading.Event()
        self._cancel_lock = threading.Lock()
        self._cancel_hooks: list[Callable[[], None]] = []

    def register_cancel_hook(self, hook: Callable[[], None]) -> None:
        with self._cancel_lock:
            if self.cancel_event.is_set():
                try:
                    hook()
                except Exception:
                    pass
                return
            self._cancel_hooks.append(hook)

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._cancel_lock:
            hooks = list(self._cancel_hooks)
            self._cancel_hooks.clear()
        for hook in hooks:
            try:
                hook()
            except Exception:
                pass

    def _execute(self) -> None:
        raise NotImplementedError

    def run(self) -> None:
        try:
            self._execute()
        except InterruptedError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:
            self.failed.emit(f"{self._error_prefix}: {exc}")


class TranscribeWorker(BaseTaskWorker):
    segment_added = Signal(object)  # SubtitleItem
    completed = Signal(list, str)  # items, orig_srt_path
    _error_prefix = "语音识别失败"

    def __init__(self, audio_path: Path, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.audio_path = audio_path
        self.config = config

    def _execute(self) -> None:
        self.stage_changed.emit(TaskStage.ASR, f"正在语音识别: {self.audio_path.name}")
        items, orig_path = WhisperService.transcribe(
            audio_path=self.audio_path,
            config=self.config,
            cancel_event=self.cancel_event,
            progress_cb=self.progress.emit,
            segment_cb=self.segment_added.emit,
            log_cb=self.log.emit,
        )
        self.completed.emit(items, str(orig_path))


class AlignWorker(BaseTaskWorker):
    """Runs VAD audio decoding & subtitle timestamp alignment off the UI thread."""

    completed = Signal(list)  # aligned items
    _error_prefix = "时间轴对齐失败"

    def __init__(self, audio_path: Path, items: list[SubtitleItem], parent=None) -> None:
        super().__init__(parent)
        self.audio_path = audio_path
        self.items = items

    def _execute(self) -> None:
        self.stage_changed.emit(TaskStage.ALIGN, f"正在校验时间轴对齐: {self.audio_path.name}")
        aligned = WhisperService.align_subtitles_with_audio_vad(
            audio_path=self.audio_path,
            items=self.items,
            log_cb=self.log.emit,
            cancel_event=self.cancel_event,
            progress_cb=self.progress.emit,
        )
        self.completed.emit(aligned)


class TranslateWorker(BaseTaskWorker):
    batch_translated = Signal(list)  # list[tuple[row_index, zh_text]]
    completed = Signal(list, str)  # items, zh_srt_path
    _error_prefix = "大模型汉化失败"

    def __init__(
        self,
        items: list[SubtitleItem],
        config: AppConfig,
        audio_or_srt_path: Path | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.items = items
        self.config = config
        self.audio_or_srt_path = audio_or_srt_path

    def _execute(self) -> None:
        self.stage_changed.emit(TaskStage.TRANSLATE, "正在执行大模型字幕汉化...")
        out_items, zh_path = TranslationService.translate_items(
            items=self.items,
            config=self.config,
            audio_or_srt_path=self.audio_or_srt_path,
            cancel_event=self.cancel_event,
            progress_cb=self.progress.emit,
            batch_cb=self.batch_translated.emit,
            log_cb=self.log.emit,
            register_cancel_hook=self.register_cancel_hook,
        )
        self.completed.emit(out_items, str(zh_path) if zh_path else "")


class SynthesizeWorker(BaseTaskWorker):
    completed = Signal(str)  # output_video_path
    _error_prefix = "视频压制失败"

    def __init__(
        self,
        image_path: Path,
        audio_path: Path,
        subtitle_items: list[SubtitleItem] | None,
        subtitle_path: Path | None,
        output_path: Path,
        config: AppConfig,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_path = image_path
        self.audio_path = audio_path
        self.subtitle_items = subtitle_items
        self.subtitle_path = subtitle_path
        self.output_path = output_path
        self.config = config

    def _execute(self) -> None:
        self.stage_changed.emit(TaskStage.SYNTHESIZE, f"正在压制视频: {self.output_path.name}")
        out = VideoSynthesizer.synthesize(
            image_path=self.image_path,
            audio_path=self.audio_path,
            subtitle_items=self.subtitle_items,
            subtitle_path=self.subtitle_path,
            output_path=self.output_path,
            config=self.config,
            cancel_event=self.cancel_event,
            progress_cb=self.progress.emit,
            log_cb=self.log.emit,
        )
        self.completed.emit(str(out))


class PipelineWorker(BaseTaskWorker):
    """Runs full pipeline (ASR -> LLM Translation -> Video Synthesis) across an audio queue."""

    file_started = Signal(int, int, str)  # current_idx(1-based), total, audio_path
    items_reset = Signal(list)
    segment_added = Signal(object)
    batch_translated = Signal(list)
    srt_ready = Signal(str, str)  # orig_srt_path, zh_srt_path
    video_ready = Signal(str)
    completed = Signal(str)
    _error_prefix = "流水线执行失败"

    def __init__(
        self,
        audio_files: list[Path],
        cover_image: Path | None,
        config: AppConfig,
        do_transcribe: bool = True,
        do_translate: bool = True,
        do_synthesize: bool = True,
        existing_items: list[SubtitleItem] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.audio_files = audio_files
        self.cover_image = cover_image
        self.config = config
        self.do_transcribe = do_transcribe
        self.do_translate = do_translate
        self.do_synthesize = do_synthesize
        self.existing_items = existing_items

    def _execute(self) -> None:
        total_files = len(self.audio_files)
        if total_files == 0:
            raise ValueError("任务队列为空，请先导入音频文件")
        if self.do_synthesize and (self.cover_image is None or not self.cover_image.exists()):
            raise ValueError("一键全流程包含视频压制，请先选择有效的封面图片")

        last_output = ""
        for f_idx, audio_path in enumerate(self.audio_files, start=1):
            if self.cancel_event.is_set():
                raise InterruptedError("流水线任务已取消")

            self.file_started.emit(f_idx, total_files, str(audio_path))
            self.log.emit(f"=== 开始处理 ({f_idx}/{total_files}): {audio_path.name} ===")
            self.items_reset.emit([])

            orig_path, zh_path = infer_sibling_srt_paths(audio_path)
            items: list[SubtitleItem] = []

            if self.do_transcribe:
                self.stage_changed.emit(TaskStage.ASR, f"[{f_idx}/{total_files}] 阶段 1/3：Whisper 语音识别")
                items, orig_path = WhisperService.transcribe(
                    audio_path=audio_path,
                    config=self.config,
                    cancel_event=self.cancel_event,
                    progress_cb=self.progress.emit,
                    segment_cb=self.segment_added.emit,
                    log_cb=self.log.emit,
                )
                self.items_reset.emit(items)
                self.srt_ready.emit(str(orig_path), str(zh_path) if zh_path.exists() else "")
            elif self.existing_items and total_files == 1:
                items = self.existing_items
            elif orig_path.exists() or zh_path.exists():
                items = load_orig_and_zh_srt(
                    orig_path if orig_path.exists() else None,
                    zh_path if zh_path.exists() else None,
                )
                self.items_reset.emit(items)

            if self.cancel_event.is_set():
                raise InterruptedError("流水线任务已取消")

            if self.do_translate:
                if not items:
                    raise ValueError(f"{audio_path.name} 没有可翻译的字幕内容")
                self.stage_changed.emit(
                    TaskStage.TRANSLATE, f"[{f_idx}/{total_files}] 阶段 2/3：大模型字幕汉化"
                )
                items, out_zh = TranslationService.translate_items(
                    items=items,
                    config=self.config,
                    audio_or_srt_path=audio_path,
                    cancel_event=self.cancel_event,
                    progress_cb=self.progress.emit,
                    batch_cb=self.batch_translated.emit,
                    log_cb=self.log.emit,
                    register_cancel_hook=self.register_cancel_hook,
                )
                if out_zh:
                    zh_path = out_zh
                self.srt_ready.emit(str(orig_path), str(zh_path))

            if self.cancel_event.is_set():
                raise InterruptedError("流水线任务已取消")

            if self.do_synthesize and self.cover_image is not None:
                self.stage_changed.emit(
                    TaskStage.SYNTHESIZE, f"[{f_idx}/{total_files}] 阶段 3/3：FFmpeg 视频压制"
                )
                out_video = VideoSynthesizer.build_output_path(audio_path)
                VideoSynthesizer.synthesize(
                    image_path=self.cover_image,
                    audio_path=audio_path,
                    subtitle_items=items,
                    subtitle_path=zh_path if zh_path.exists() else orig_path,
                    output_path=out_video,
                    config=self.config,
                    cancel_event=self.cancel_event,
                    progress_cb=self.progress.emit,
                    log_cb=self.log.emit,
                )
                last_output = str(out_video)
                self.video_ready.emit(last_output)

        self.completed.emit(last_output or str(self.audio_files[-1].parent))


class ConnectionTestWorker(QThread):
    finished_test = Signal(bool, str)

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)
        self.config = config

    def run(self) -> None:
        ok, msg = TranslationService.test_connection(self.config)
        self.finished_test.emit(ok, msg)


class EnvProbeWorker(QThread):
    """Asynchronously probes FFmpeg binary and available H.264 hardware encoders at startup."""

    probed = Signal(str, list)  # ffmpeg_exe (empty if missing), encoders list[(codec, label)]

    def __init__(self, custom_ffmpeg_path: str = "", parent=None) -> None:
        super().__init__(parent)
        self.custom_ffmpeg_path = custom_ffmpeg_path

    def run(self) -> None:
        exe = find_ffmpeg(self.custom_ffmpeg_path)
        encoders = detect_available_encoders(exe)
        self.probed.emit(exe or "", encoders)
