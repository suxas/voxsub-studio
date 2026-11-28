from __future__ import annotations

import bisect
import io
import os
import threading
import time
from pathlib import Path
from typing import Callable

from app.config.config_manager import AppConfig, get_app_dir
from app.core.ffmpeg_utils import get_media_duration_seconds
from app.core.subtitle_io import SubtitleItem, save_orig_srt


ProgressCallback = Callable[[int, str], None]
SegmentCallback = Callable[[SubtitleItem], None]
LogCallback = Callable[[str], None]


class WhisperService:
    """Thread-safe faster-whisper + OpenAI Whisper API transcription engine."""

    _model_lock = threading.Lock()
    _cached_model = None
    _cached_key: tuple[str, str, str, str] | None = None

    @staticmethod
    def resolve_device_and_compute(device: str, compute_type: str) -> tuple[str, str]:
        resolved_device = device
        if resolved_device == "auto":
            try:
                import ctranslate2

                resolved_device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                try:
                    import torch

                    resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
                except Exception:
                    resolved_device = "cpu"

        resolved_compute = compute_type
        if resolved_compute == "auto":
            resolved_compute = "float16" if resolved_device == "cuda" else "int8"
        elif resolved_device == "cpu" and resolved_compute in ("float16", "int8_float16"):
            resolved_compute = "int8"

        return resolved_device, resolved_compute

    @classmethod
    def clear_cache(cls) -> None:
        with cls._model_lock:
            cls._cached_model = None
            cls._cached_key = None

    @staticmethod
    def _is_valid_ct2_model_dir(path: Path) -> bool:
        return path.is_dir() and (path / "model.bin").is_file() and (path / "config.json").is_file()

    @classmethod
    def _candidate_model_roots(cls, download_root: str = "") -> list[Path]:
        roots: list[Path] = []
        if download_root and download_root.strip():
            roots.append(Path(download_root.strip()))

        roots.append(get_app_dir() / "models")

        # Auto-discover PotPlayer's pre-downloaded Faster-Whisper CTranslate2 models on Windows
        appdata = os.environ.get("APPDATA", "")
        localappdata = os.environ.get("LOCALAPPDATA", "")
        if appdata:
            roots.append(Path(appdata) / "PotPlayerMini64" / "Model")
            roots.append(Path(appdata) / "PotPlayerMini" / "Model")
        if localappdata:
            roots.append(Path(localappdata) / "PotPlayerMini64" / "Model")
        for drive_dir in (
            Path(r"C:\Program Files\DAUM\PotPlayer\Model"),
            Path(r"C:\Program Files (x86)\DAUM\PotPlayer\Model"),
            Path(r"D:\Program Files\DAUM\PotPlayer\Model"),
        ):
            roots.append(drive_dir)

        seen: set[str] = set()
        unique: list[Path] = []
        for r in roots:
            key = str(r).lower()
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique

    @classmethod
    def find_local_model_dir(cls, model_size: str, download_root: str = "") -> Path | None:
        """
        Locate an already-downloaded CTranslate2 faster-whisper model directory locally
        (e.g. user-specified folder or PotPlayer's Model/faster-whisper-<size> directory).
        """
        direct = Path(model_size)
        if cls._is_valid_ct2_model_dir(direct):
            return direct

        sub_names = (
            f"faster-whisper-{model_size}",
            model_size,
            f"whisper-{model_size}",
        )
        for root in cls._candidate_model_roots(download_root):
            if not root.is_dir():
                continue
            # If user explicitly pointed download_root directly to a model folder containing model.bin
            if download_root and root == Path(download_root.strip()) and cls._is_valid_ct2_model_dir(root):
                return root
            for name in sub_names:
                cand = root / name
                if cls._is_valid_ct2_model_dir(cand):
                    return cand
        return None

    @staticmethod
    def _format_download_bar(
        label: str, done_bytes: float, total_bytes: float, speed_bps: float, width: int = 20
    ) -> str:
        pct = min(100.0, max(0.0, (done_bytes / total_bytes) * 100.0)) if total_bytes > 0 else 0.0
        filled = int(round((pct / 100.0) * width))
        bar = "█" * filled + "░" * (width - filled)
        done_mb = done_bytes / (1024 * 1024)
        total_mb = total_bytes / (1024 * 1024)
        speed_mb = speed_bps / (1024 * 1024)
        return f"下载模型 {label} [{bar}] {pct:5.1f}% ({done_mb:.1f}/{total_mb:.1f} MB | {speed_mb:.1f} MB/s)"

    @classmethod
    def _download_model_with_progress(
        cls,
        model_size: str,
        download_root: str | None,
        cancel_event: threading.Event | None,
        progress_cb: ProgressCallback | None,
        log_cb: LogCallback,
    ) -> str:
        """
        Download a faster-whisper CTranslate2 model from HuggingFace/mirror with a
        real-time ASCII progress bar in the log view and instant cancellation support.
        """
        import re
        import huggingface_hub
        from faster_whisper.utils import _MODELS
        from huggingface_hub.utils import tqdm as hf_tqdm

        repo_id = model_size if re.match(r".*/.*", model_size) else _MODELS.get(model_size)
        if not repo_id:
            return model_size

        allow_patterns = [
            "config.json",
            "preprocessor_config.json",
            "model.bin",
            "tokenizer.json",
            "vocabulary.*",
        ]

        # Fast path: check if already fully cached locally without hitting network
        try:
            cached_path = huggingface_hub.snapshot_download(
                repo_id,
                allow_patterns=allow_patterns,
                cache_dir=download_root,
                local_files_only=True,
            )
            if cached_path and cls._is_valid_ct2_model_dir(Path(cached_path)):
                log_cb(f"复用本地缓存的 Whisper 模型: {cached_path}")
                return cached_path
        except Exception:
            pass

        log_cb(f"开始从镜像下载 Whisper 模型 '{model_size}' ({repo_id})，请稍候...")

        class _LogProgressTqdm(hf_tqdm):
            def __init__(self, *args, **kwargs):
                kwargs["file"] = io.StringIO()
                kwargs["disable"] = False
                super().__init__(*args, **kwargs)
                self._start_t = time.monotonic()
                self._last_log_t = 0.0
                self._last_log_pct = -10.0

            def update(self, n=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Whisper 模型下载已取消")
                res = super().update(n)
                total = self.total or 0
                # Log clean progress bar for actual model/data files (>= 1 MB)
                if total >= 1024 * 1024:
                    now = time.monotonic()
                    pct = min(100.0, (self.n / total) * 100.0)
                    if pct >= 100.0 or (pct - self._last_log_pct) >= 5.0 or (now - self._last_log_t) >= 2.0:
                        self._last_log_t = now
                        self._last_log_pct = pct
                        elapsed = max(0.05, now - self._start_t)
                        speed = self.n / elapsed
                        bar_line = cls._format_download_bar(model_size, self.n, total, speed)
                        log_cb(bar_line)
                        if progress_cb is not None:
                            ui_pct = min(98, max(2, int(pct)))
                            done_mb = self.n / (1024 * 1024)
                            total_mb = total / (1024 * 1024)
                            progress_cb(
                                ui_pct,
                                f"正在下载 Whisper 模型 '{model_size}': {pct:.1f}% ({done_mb:.0f}/{total_mb:.0f} MB)",
                            )
                return res

        local_path = huggingface_hub.snapshot_download(
            repo_id,
            allow_patterns=allow_patterns,
            cache_dir=download_root,
            tqdm_class=_LogProgressTqdm,
        )
        log_cb(f"Whisper 模型 '{model_size}' 下载完成: {local_path}")
        return local_path

    @classmethod
    def _load_faster_whisper_model(
        cls,
        model_size: str,
        device: str,
        compute_type: str,
        download_root: str,
        hf_endpoint: str,
        log_cb: LogCallback,
        cancel_event: threading.Event | None = None,
        progress_cb: ProgressCallback | None = None,
    ):
        if hf_endpoint:
            os.environ["HF_ENDPOINT"] = hf_endpoint.strip()

        from faster_whisper import WhisperModel

        resolved_device, resolved_compute = cls.resolve_device_and_compute(device, compute_type)
        root_dir = download_root.strip() if download_root and download_root.strip() else None
        local_model_dir = cls.find_local_model_dir(model_size, root_dir or "")

        if local_model_dir is not None:
            model_arg = str(local_model_dir)
            use_local_only = True
        else:
            model_arg = cls._download_model_with_progress(
                model_size=model_size,
                download_root=root_dir,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                log_cb=log_cb,
            )
            use_local_only = Path(model_arg).is_dir()

        cache_key = (model_arg, resolved_device, resolved_compute, root_dir or "")

        with cls._model_lock:
            if cls._cached_model is not None and cls._cached_key == cache_key:
                log_cb(f"复用已加载的 Whisper 模型: {model_size} ({resolved_device}/{resolved_compute})")
                return cls._cached_model, resolved_device, resolved_compute

            log_cb(
                f"正在加载本地 Whisper 模型: {model_arg} ({resolved_device}/{resolved_compute})..."
            )

            def _instantiate(dev: str, comp: str):
                return WhisperModel(
                    model_arg,
                    device=dev,
                    compute_type=comp,
                    download_root=None if use_local_only else root_dir,
                    local_files_only=use_local_only,
                )

            try:
                model = _instantiate(resolved_device, resolved_compute)
            except Exception as exc:
                if resolved_device == "cuda":
                    log_cb(f"CUDA 加载失败 ({exc})，自动回退至 CPU (int8) 模式...")
                    resolved_device = "cpu"
                    resolved_compute = "int8"
                    cache_key = (model_arg, resolved_device, resolved_compute, root_dir or "")
                    model = _instantiate(resolved_device, resolved_compute)
                else:
                    raise

            cls._cached_model = model
            cls._cached_key = cache_key
            return model, resolved_device, resolved_compute

    @classmethod
    def transcribe(
        cls,
        audio_path: Path,
        config: AppConfig,
        cancel_event: threading.Event,
        progress_cb: ProgressCallback,
        segment_cb: SegmentCallback,
        log_cb: LogCallback,
    ) -> tuple[list[SubtitleItem], Path]:
        if not audio_path.exists():
            raise FileNotFoundError(f"找不到音频文件: {audio_path}")

        if config.asr_engine == "openai-api":
            items = cls._transcribe_via_openai_api(
                audio_path=audio_path,
                config=config,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                segment_cb=segment_cb,
                log_cb=log_cb,
            )
        else:
            items = cls._transcribe_via_faster_whisper(
                audio_path=audio_path,
                config=config,
                cancel_event=cancel_event,
                progress_cb=progress_cb,
                segment_cb=segment_cb,
                log_cb=log_cb,
            )

        if cancel_event.is_set():
            raise InterruptedError("语音识别任务已取消")

        if config.align_timeline_with_voice and items:
            try:
                progress_cb(95, "正在校验与修正字幕时间轴与语音对齐...")
                items = cls.align_subtitles_with_audio_vad(
                    audio_path=audio_path,
                    items=items,
                    log_cb=log_cb,
                    cancel_event=cancel_event,
                )
            except InterruptedError:
                raise
            except Exception as exc:
                log_cb(f"时间轴对齐校验跳过或异常: {exc}")

        orig_path = save_orig_srt(audio_path, items)
        log_cb(f"已保留原语言字幕文件: {orig_path}")
        return items, orig_path

    @classmethod
    def align_subtitles_with_audio_vad(
        cls,
        audio_path: Path,
        items: list[SubtitleItem],
        log_cb: LogCallback,
        max_shift_ms: int = 1500,
        pad_edge_ms: int = 80,
        cancel_event: threading.Event | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> list[SubtitleItem]:
        """
        Align subtitle timestamps with real voice activity intervals (O(N log M)).
        Trims leading/trailing silence hallucination and locks subtitle boundaries
        closely to speech boundaries.
        """
        try:
            from faster_whisper.audio import decode_audio
            from faster_whisper.vad import get_speech_timestamps
        except Exception:
            return items

        if progress_cb:
            progress_cb(15, "正在解码音频波形...")
        waveform = decode_audio(str(audio_path), sampling_rate=16000)

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("时间轴对齐任务已取消")

        if progress_cb:
            progress_cb(55, "正在执行人声 VAD 区间检测...")
        raw_chunks = get_speech_timestamps(waveform, sampling_rate=16000)
        if not raw_chunks:
            if progress_cb:
                progress_cb(100, "未检测到可校正的语音区间")
            return items

        speech_intervals = sorted(
            (int(round(c["start"] / 16.0)), int(round(c["end"] / 16.0)))
            for c in raw_chunks
            if c["end"] > c["start"]
        )
        if not speech_intervals:
            return items

        corrected_count = cls._snap_items_to_intervals(
            items=items,
            speech_intervals=speech_intervals,
            max_shift_ms=max_shift_ms,
            pad_edge_ms=pad_edge_ms,
        )

        if corrected_count > 0:
            log_cb(f"时间轴对齐检查完成：已自动校正 {corrected_count} 处字幕语音起止时间轴")
        if progress_cb:
            progress_cb(100, f"时间轴对齐完成（校正 {corrected_count} 处）")
        return items

    @staticmethod
    def _snap_items_to_intervals(
        items: list[SubtitleItem],
        speech_intervals: list[tuple[int, int]],
        max_shift_ms: int = 1500,
        pad_edge_ms: int = 80,
    ) -> int:
        """Snap subtitle items to sorted speech intervals in O(N log M)."""
        starts = [iv[0] for iv in speech_intervals]
        # Prefix max of interval ends allows O(log M) lookup for earliest overlapping interval
        prefix_max_end: list[int] = []
        running_max = -1
        for _, iv_end in speech_intervals:
            if iv_end > running_max:
                running_max = iv_end
            prefix_max_end.append(running_max)

        corrected_count = 0
        for it in items:
            s_orig, e_orig = it.start_ms, it.end_ms
            win_start = s_orig - 400
            win_end = e_orig + 400

            right = bisect.bisect_right(starts, win_end)
            left = bisect.bisect_left(prefix_max_end, win_start, 0, right)

            merged_start: int | None = None
            merged_end: int | None = None
            for idx in range(left, right):
                sp_s, sp_e = speech_intervals[idx]
                if sp_e >= win_start and sp_s <= win_end:
                    if merged_start is None or sp_s < merged_start:
                        merged_start = sp_s
                    if merged_end is None or sp_e > merged_end:
                        merged_end = sp_e

            if merged_start is not None and merged_end is not None:
                new_start = s_orig
                new_end = e_orig

                if abs(merged_start - s_orig) <= max_shift_ms:
                    new_start = max(0, merged_start - pad_edge_ms)
                if abs(merged_end - e_orig) <= max_shift_ms:
                    new_end = merged_end + pad_edge_ms

                if new_end > new_start + 150 and (new_start != s_orig or new_end != e_orig):
                    it.start_ms = new_start
                    it.end_ms = new_end
                    corrected_count += 1

        for i in range(len(items) - 1):
            if items[i + 1].start_ms < items[i].start_ms + 120:
                items[i + 1].start_ms = min(
                    max(items[i + 1].start_ms, items[i].start_ms + 120),
                    max(items[i + 1].end_ms - 100, items[i].start_ms + 120),
                )
                items[i + 1].end_ms = max(items[i + 1].end_ms, items[i + 1].start_ms + 100)
            if items[i].end_ms > items[i + 1].start_ms:
                items[i].end_ms = max(items[i].start_ms + 100, items[i + 1].start_ms - 20)

        return corrected_count

    @staticmethod
    def _split_long_segment(start_ms: int, end_ms: int, text: str) -> list[tuple[int, int, str]]:
        """
        Split overly long ASR segments into readable subtitle chunks at natural punctuation
        boundaries, allocating timestamps proportionally by text length.
        """
        cleaned = text.strip()
        if not cleaned:
            return []

        # Distinguish CJK-heavy text (~36 char threshold) vs Latin/space-separated text (~76 char threshold)
        cjk_count = sum(1 for ch in cleaned if ord(ch) >= 0x2E80)
        max_chars = 36 if cjk_count >= len(cleaned) * 0.3 else 76
        if len(cleaned) <= max_chars:
            return [(start_ms, end_ms, cleaned)]

        punc = set("。！？；、，.!?;, ")
        parts: list[str] = []
        pos = 0
        n = len(cleaned)
        while pos < n:
            if n - pos <= max_chars:
                tail = cleaned[pos:].strip()
                if tail:
                    parts.append(tail)
                break

            target_end = min(n, pos + max_chars)
            cut = -1
            # Prefer strong punctuation in the second half of the window
            for i in range(target_end - 1, pos + max(6, max_chars // 2) - 1, -1):
                if cleaned[i] in punc:
                    cut = i + 1
                    break
            if cut == -1:
                cut = target_end

            chunk = cleaned[pos:cut].strip()
            if chunk:
                parts.append(chunk)
            pos = cut
            while pos < n and cleaned[pos] == " ":
                pos += 1

        if len(parts) <= 1:
            return [(start_ms, end_ms, cleaned)]

        total_dur = max(100 * len(parts), end_ms - start_ms)
        total_len = max(1, sum(len(p) for p in parts))
        results: list[tuple[int, int, str]] = []
        cursor = start_ms
        for idx, part in enumerate(parts):
            if idx == len(parts) - 1:
                seg_end = max(cursor + 100, end_ms)
            else:
                share = max(150, int(round(total_dur * (len(part) / total_len))))
                seg_end = min(end_ms - 100 * (len(parts) - 1 - idx), cursor + share)
                seg_end = max(cursor + 100, seg_end)
            results.append((cursor, seg_end, part))
            cursor = seg_end
        return results

    @classmethod
    def _transcribe_via_faster_whisper(
        cls,
        audio_path: Path,
        config: AppConfig,
        cancel_event: threading.Event,
        progress_cb: ProgressCallback,
        segment_cb: SegmentCallback,
        log_cb: LogCallback,
    ) -> list[SubtitleItem]:
        progress_cb(2, "正在准备 Whisper 模型...")
        model, used_device, used_compute = cls._load_faster_whisper_model(
            model_size=config.whisper_model,
            device=config.device,
            compute_type=config.compute_type,
            download_root=config.whisper_download_root,
            hf_endpoint=config.hf_endpoint,
            log_cb=log_cb,
            cancel_event=cancel_event,
            progress_cb=progress_cb,
        )

        if cancel_event.is_set():
            raise InterruptedError("语音识别任务已取消")

        lang = None if config.source_language in ("", "auto", None) else config.source_language
        vad_params = (
            {
                "min_silence_duration_ms": max(100, int(config.vad_min_silence_ms)),
                "speech_pad_ms": max(0, int(config.vad_speech_pad_ms)),
            }
            if config.vad_filter
            else None
        )

        log_cb(
            f"开始识别: {audio_path.name} | 语言={lang or '自动检测'} | VAD={'开启' if config.vad_filter else '关闭'} | {used_device}/{used_compute}"
        )
        progress_cb(5, "正在执行语音识别与 VAD 静音过滤...")

        segments, info = model.transcribe(
            str(audio_path),
            language=lang,
            beam_size=max(1, int(config.beam_size)),
            vad_filter=bool(config.vad_filter),
            vad_parameters=vad_params,
            condition_on_previous_text=bool(config.condition_on_previous_text),
            word_timestamps=False,
        )

        detected_lang = getattr(info, "language", None)
        detected_prob = getattr(info, "language_probability", 0.0)
        info_duration = getattr(info, "duration", 0.0) or get_media_duration_seconds(
            audio_path, config.ffmpeg_path
        )
        if detected_lang:
            log_cb(f"检测到音频语言: {detected_lang} (置信度 {detected_prob:.2%})")

        items: list[SubtitleItem] = []
        for seg in segments:
            if cancel_event.is_set():
                raise InterruptedError("语音识别任务已取消")

            text = (seg.text or "").strip()
            if not text:
                continue

            start_ms = max(0, int(round(seg.start * 1000)))
            end_ms = max(start_ms + 100, int(round(seg.end * 1000)))
            for sub_s, sub_e, sub_text in cls._split_long_segment(start_ms, end_ms, text):
                item = SubtitleItem(
                    index=len(items) + 1,
                    start_ms=sub_s,
                    end_ms=sub_e,
                    orig_text=sub_text,
                )
                items.append(item)
                segment_cb(item)

            if info_duration and info_duration > 0:
                pct = min(94, max(5, int((seg.end / info_duration) * 89) + 5))
            else:
                pct = min(94, 5 + len(items))
            progress_cb(pct, f"正在转录第 {len(items)} 句 ({seg.end:.1f}s)...")

        progress_cb(100, f"语音识别完成，共生成 {len(items)} 条字幕")
        return items

    @classmethod
    def _transcribe_via_openai_api(
        cls,
        audio_path: Path,
        config: AppConfig,
        cancel_event: threading.Event,
        progress_cb: ProgressCallback,
        segment_cb: SegmentCallback,
        log_cb: LogCallback,
    ) -> list[SubtitleItem]:
        from openai import OpenAI

        if not config.api_key.strip():
            raise ValueError("使用 OpenAI Whisper API 需要先配置有效的 API Key")

        progress_cb(10, "正在上传音频至 OpenAI Whisper API...")
        log_cb(f"调用兼容 Whisper API 端点: {config.api_base_url}")
        client = OpenAI(
            api_key=config.api_key.strip(),
            base_url=config.api_base_url.strip().rstrip("/"),
            timeout=float(max(30, config.timeout_seconds)),
        )

        lang = None if config.source_language in ("", "auto", None) else config.source_language
        with open(audio_path, "rb") as f:
            resp = client.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                language=lang,
                response_format="verbose_json",
            )

        if cancel_event.is_set():
            raise InterruptedError("语音识别任务已取消")

        raw_segments = getattr(resp, "segments", None) or []
        items: list[SubtitleItem] = []
        for seg in raw_segments:
            text = (
                (seg.get("text") if isinstance(seg, dict) else getattr(seg, "text", "")) or ""
            ).strip()
            if not text:
                continue
            start_s = float(
                seg.get("start") if isinstance(seg, dict) else getattr(seg, "start", 0.0)
            )
            end_s = float(
                seg.get("end") if isinstance(seg, dict) else getattr(seg, "end", start_s + 1.0)
            )
            s_ms = max(0, int(round(start_s * 1000)))
            e_ms = max(s_ms + 100, int(round(end_s * 1000)))
            for sub_s, sub_e, sub_text in cls._split_long_segment(s_ms, e_ms, text):
                item = SubtitleItem(
                    index=len(items) + 1,
                    start_ms=sub_s,
                    end_ms=sub_e,
                    orig_text=sub_text,
                )
                items.append(item)
                segment_cb(item)

        if not items:
            plain_text = (getattr(resp, "text", "") or "").strip()
            if plain_text:
                item = SubtitleItem(index=1, start_ms=0, end_ms=5000, orig_text=plain_text)
                items.append(item)
                segment_cb(item)

        progress_cb(100, f"API 转录完成，共 {len(items)} 条字幕")
        return items
