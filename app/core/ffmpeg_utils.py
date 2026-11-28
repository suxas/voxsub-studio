from __future__ import annotations

import platform
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from PIL import Image, ImageOps

from app.config.config_manager import AppConfig, get_app_dir
from app.core.subtitle_io import (
    SubtitleItem,
    format_ass_timestamp,
    load_orig_and_zh_srt,
    resolve_srt_pair,
)


ProgressCallback = Callable[[int, str], None]
LogCallback = Callable[[str], None]

_ENCODER_CACHE: dict[str, list[tuple[str, str]]] = {}
_CACHE_LOCK = threading.Lock()


def _creation_flags() -> int:
    return subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0


def find_ffmpeg(custom_path: str = "") -> str | None:
    if custom_path and custom_path.strip():
        p = Path(custom_path.strip())
        if p.is_file():
            return str(p)
        if p.is_dir():
            exe = p / ("ffmpeg.exe" if platform.system() == "Windows" else "ffmpeg")
            if exe.is_file():
                return str(exe)

    app_dir = get_app_dir()
    for cand in (
        app_dir / "ffmpeg.exe",
        app_dir / "bin" / "ffmpeg.exe",
        app_dir / "ffmpeg" / "ffmpeg.exe",
        app_dir / "ffmpeg",
    ):
        if cand.is_file():
            return str(cand)

    return shutil.which("ffmpeg")


def find_ffprobe(ffmpeg_exe: str | None) -> str | None:
    if ffmpeg_exe:
        p = Path(ffmpeg_exe)
        probe_name = "ffprobe.exe" if p.name.lower().endswith(".exe") else "ffprobe"
        sibling = p.with_name(probe_name)
        if sibling.is_file():
            return str(sibling)
    return shutil.which("ffprobe")


def get_media_duration_seconds(media_path: Path, custom_ffmpeg: str = "") -> float:
    ffmpeg_exe = find_ffmpeg(custom_ffmpeg)
    ffprobe_exe = find_ffprobe(ffmpeg_exe)
    if ffprobe_exe:
        try:
            proc = subprocess.run(
                [
                    ffprobe_exe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(media_path),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                creationflags=_creation_flags(),
            )
            val = proc.stdout.strip()
            if val:
                return max(0.0, float(val))
        except Exception:
            pass

    if ffmpeg_exe:
        try:
            proc = subprocess.run(
                [ffmpeg_exe, "-i", str(media_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                creationflags=_creation_flags(),
            )
            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
            if m:
                return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
        except Exception:
            pass
    return 0.0


def hex_to_ass_color(hex_color: str, alpha: int = 0) -> str:
    """Convert #RRGGBB to ASS &HAABBGGRR color string."""
    cleaned = hex_color.strip().lstrip("#")
    if len(cleaned) != 6:
        cleaned = "FFFFFF"
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError:
        r, g, b = 255, 255, 255
    a = max(0, min(255, int(alpha)))
    return f"&H{a:02X}{b:02X}{g:02X}{r:02X}"


def detect_available_encoders(ffmpeg_exe: str | None) -> list[tuple[str, str]]:
    """Return available H.264 encoders [(codec, display_label)], cached per ffmpeg path."""
    cpu_encoder = ("libx264", "CPU 软件编码 (libx264 - 兼容/画质最佳)")
    if not ffmpeg_exe:
        return [cpu_encoder]

    with _CACHE_LOCK:
        cached = _ENCODER_CACHE.get(ffmpeg_exe)
        if cached is not None:
            return list(cached)

    hw_encoders: list[tuple[str, str]] = []
    try:
        proc = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=_creation_flags(),
        )
        out = proc.stdout
        if "h264_nvenc" in out:
            hw_encoders.append(("h264_nvenc", "NVIDIA GPU 硬件加速 (h264_nvenc - 极速推荐)"))
        if "h264_qsv" in out:
            hw_encoders.append(("h264_qsv", "Intel QSV 硬件加速 (h264_qsv)"))
        if "h264_videotoolbox" in out and platform.system() == "Darwin":
            hw_encoders.append(("h264_videotoolbox", "Apple VideoToolbox (h264_videotoolbox)"))
    except Exception:
        pass

    result = hw_encoders + [cpu_encoder]
    with _CACHE_LOCK:
        _ENCODER_CACHE[ffmpeg_exe] = result
    return list(result)


def resolve_output_dimensions(image_path: Path, resolution_preset: str) -> tuple[int, int]:
    presets = {
        "1920x1080": (1920, 1080),
        "1280x720": (1280, 720),
        "2560x1440": (2560, 1440),
    }
    if resolution_preset in presets:
        return presets[resolution_preset]

    try:
        with Image.open(image_path) as im:
            w, h = im.size
        return max(2, w - (w % 2)), max(2, h - (h % 2))
    except Exception:
        return 1920, 1080


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape path for FFmpeg libass/subtitles filter on Windows & POSIX."""
    s = path.resolve().as_posix().replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    s = s.replace("[", "\\[").replace("]", "\\]")
    return s


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}").replace("\n", "\\N")


_BREAK_AFTER_CHARS = set("，。、！？；：,.;!?）)》】」』 ")


def _char_visual_width(ch: str, font_size: float) -> float:
    code = ord(ch)
    # Full-width CJK / Kana / Hangul / CJK punctuation
    if (
        0x2E80 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFE10 <= code <= 0xFE6F
        or 0xFF00 <= code <= 0xFF60
    ):
        return font_size * 1.04
    if ch == " ":
        return font_size * 0.35
    return font_size * 0.56


def _measure_text_width(text: str, font_size: float) -> float:
    return sum(_char_visual_width(ch, font_size) for ch in text)


def wrap_ass_text(text: str, max_px: float, font_size: float) -> str:
    """
    Wrap CJK & Latin subtitle text into balanced lines fitting within `max_px` (ASS PlayResX units).
    Solves libass WrapStyle:0 failing to break spaceless Chinese/Japanese lines.
    """
    if not text or max_px <= 0 or font_size <= 0:
        return text

    out_lines: list[str] = []
    for raw_para in text.splitlines() or [""]:
        para = raw_para.strip()
        if not para:
            continue
        total_w = _measure_text_width(para, font_size)
        if total_w <= max_px:
            out_lines.append(para)
            continue

        # Target balanced line width so e.g. a 1.3-line sentence splits ~65%/35% instead of leaving 2 orphan chars
        line_count = max(2, int(total_w / max_px) + 1)
        target_w = min(max_px, (total_w / line_count) * 1.08)

        start = 0
        n = len(para)
        while start < n:
            rem_w = _measure_text_width(para[start:], font_size)
            if rem_w <= max_px:
                out_lines.append(para[start:].strip())
                break

            cur_w = 0.0
            hard_end = start
            best_break = -1
            for i in range(start, n):
                cw = _char_visual_width(para[i], font_size)
                if cur_w + cw > max_px and i > start:
                    break
                cur_w += cw
                hard_end = i + 1
                if para[i] in _BREAK_AFTER_CHARS and cur_w >= target_w * 0.55:
                    best_break = i + 1
                    if cur_w >= target_w:
                        break

            # If no punctuation break found, try breaking near target_w for balanced lines
            if best_break != -1 and best_break < n:
                cut = best_break
            else:
                cut = hard_end
                if rem_w <= max_px * 1.85:
                    bal_w = 0.0
                    for i in range(start, hard_end):
                        bal_w += _char_visual_width(para[i], font_size)
                        if bal_w >= target_w:
                            cut = i + 1
                            break

            segment = para[start:cut].strip()
            if segment:
                out_lines.append(segment)
            start = cut
            while start < n and para[start] == " ":
                start += 1

    return "\n".join(out_lines) if out_lines else text


def generate_styled_ass_file(
    items: list[SubtitleItem],
    out_ass_path: Path,
    play_res_x: int,
    play_res_y: int,
    config: AppConfig,
) -> Path:
    """
    Generate an ASS subtitle file matching exact user typography, position, outline, shadow,
    and bilingual (Chinese on top, original below) formatting.
    PlayRes is fixed at 1920x1080 so subtitle proportions remain uniform across 720p/1080p/2K.
    """
    _ = (play_res_x, play_res_y)
    primary_ass = hex_to_ass_color(config.primary_color, alpha=0)
    secondary_ass = hex_to_ass_color("#DCDCDC", alpha=0)
    outline_ass = hex_to_ass_color(config.outline_color, alpha=0)
    back_ass = "&H80000000"

    ass_font_size = max(14, int(round(config.font_size * 2.15)))
    ass_orig_size = max(12, int(round(ass_font_size * 0.78)))
    ass_outline = max(0.0, float(config.outline_width) * 1.35)
    ass_shadow = max(0.0, float(config.shadow_depth) * 1.35)
    ass_margin_v = max(0, int(round(config.margin_v * 1.5)))
    ass_margin_h = max(0, int(round(config.margin_h * 1.5)))
    safe_line_px = max(360.0, 1920.0 - 2.0 * ass_margin_h - 40.0)

    header = f"""[Script Info]
Title: VoxSub Studio Generated Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{config.font_name},{ass_font_size},{primary_ass},{secondary_ass},{outline_ass},{back_ass},0,0,0,0,100,100,0,0,1,{ass_outline:.2f},{ass_shadow:.2f},{int(config.alignment)},{ass_margin_h},{ass_margin_h},{ass_margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines: list[str] = [header]
    bilingual = config.subtitle_mode == "bilingual"

    for it in items:
        start = format_ass_timestamp(it.start_ms)
        end = format_ass_timestamp(max(it.start_ms + 50, it.end_ms))
        zh = (it.zh_text or "").strip()
        orig = (it.orig_text or "").strip()

        if bilingual and zh and orig and zh != orig:
            zh_wrapped = wrap_ass_text(zh, safe_line_px, ass_font_size)
            orig_wrapped = wrap_ass_text(orig, safe_line_px, ass_orig_size)
            zh_esc = _escape_ass_text(zh_wrapped)
            orig_esc = _escape_ass_text(orig_wrapped)
            text = f"{zh_esc}\\N{{\\fs{ass_orig_size}\\c&H00E6E6E6&}}{orig_esc}"
        else:
            chosen = wrap_ass_text(zh or orig, safe_line_px, ass_font_size)
            text = _escape_ass_text(chosen)

        lines.append(f"Dialogue: 0,{start},{end},Default,,0,0,0,,{text}\n")

    out_ass_path.write_text("".join(lines), encoding="utf-8-sig")
    return out_ass_path


def _parse_progress_time(line: str) -> float | None:
    if line.startswith("out_time_us="):
        val = line.split("=", 1)[1].strip()
        if val.isdigit():
            return int(val) / 1_000_000.0
    elif line.startswith("out_time_ms="):
        val = line.split("=", 1)[1].strip()
        if val.isdigit():
            return int(val) / 1_000_000.0
    elif line.startswith("out_time="):
        m = re.search(r"(\d+):(\d+):(\d+(?:\.\d+)?)", line)
        if m:
            return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    return None


def _terminate_process(proc: subprocess.Popen, output_path: Path) -> None:
    try:
        if proc.stdin:
            proc.stdin.write("q\n")
            proc.stdin.flush()
    except Exception:
        pass
    try:
        proc.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
    if output_path.exists():
        try:
            output_path.unlink()
        except OSError:
            pass


class VideoSynthesizer:
    @staticmethod
    def build_output_path(audio_path: Path) -> Path:
        return audio_path.parent / f"{audio_path.stem}.mp4"

    @classmethod
    def synthesize(
        cls,
        image_path: Path,
        audio_path: Path,
        subtitle_items: list[SubtitleItem] | None,
        subtitle_path: Path | None,
        output_path: Path,
        config: AppConfig,
        cancel_event: threading.Event,
        progress_cb: ProgressCallback,
        log_cb: LogCallback,
    ) -> Path:
        ffmpeg_exe = find_ffmpeg(config.ffmpeg_path)
        if not ffmpeg_exe:
            raise FileNotFoundError(
                "未检测到 FFmpeg 可执行文件！请安装 FFmpeg 并将其加入系统 PATH 环境变量，或在设置页中指定 ffmpeg.exe 路径。"
            )
        if not image_path.exists():
            raise FileNotFoundError(f"找不到封面图片: {image_path}")
        if not audio_path.exists():
            raise FileNotFoundError(f"找不到音频文件: {audio_path}")

        items = subtitle_items
        if (not items) and subtitle_path and subtitle_path.exists():
            orig_p, zh_p = resolve_srt_pair(subtitle_path)
            items = load_orig_and_zh_srt(orig_p, zh_p)

        width, height = resolve_output_dimensions(image_path, config.resolution_preset)
        duration = get_media_duration_seconds(audio_path, config.ffmpeg_path)
        fps = max(1, min(30, int(config.video_fps)))
        gop_size = max(2, min(250, fps * 2))
        bitrate = max(300, min(15000, int(config.video_bitrate_kbps)))
        encoder = config.video_encoder or "libx264"

        log_cb(
            f"准备压制: {width}x{height} | {fps}fps | {bitrate}kbps | {encoder} | GOP={gop_size}"
        )
        progress_cb(3, "正在构建字幕样式与滤镜链...")

        with tempfile.TemporaryDirectory(prefix="voxsub_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            prepared_image = tmp_dir / "prepared_cover.png"
            try:
                with Image.open(image_path) as src_im:
                    fitted = ImageOps.pad(
                        src_im.convert("RGB"),
                        (width, height),
                        color=(0, 0, 0),
                        method=Image.Resampling.LANCZOS,
                    )
                    fitted.save(prepared_image, format="PNG")
                input_image_path = prepared_image
                vf_parts = ["format=yuv420p"]
                log_cb(f"封面图已在内存完成快速单次等比黑边预缩放: {width}x{height}")
            except Exception as exc:
                log_cb(f"封面图预缩放异常，使用滤镜链处理: {exc}")
                input_image_path = image_path
                vf_parts = [
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease",
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black",
                    "format=yuv420p",
                ]

            if items:
                ass_path = tmp_dir / "styled_subs.ass"
                generate_styled_ass_file(items, ass_path, width, height, config)
                vf_parts.append(f"ass='{escape_ffmpeg_filter_path(ass_path)}'")
            elif subtitle_path and subtitle_path.exists():
                copied_sub = tmp_dir / f"sub{subtitle_path.suffix}"
                shutil.copy2(subtitle_path, copied_sub)
                vf_parts.append(f"subtitles='{escape_ffmpeg_filter_path(copied_sub)}'")

            cmd = cls._build_ffmpeg_cmd(
                ffmpeg_exe=ffmpeg_exe,
                input_image_path=input_image_path,
                audio_path=audio_path,
                output_path=output_path,
                vf_chain=",".join(vf_parts),
                encoder=encoder,
                fps=fps,
                gop_size=gop_size,
                bitrate=bitrate,
                duration=duration,
                tune_stillimage=config.tune_stillimage,
            )

            log_cb("执行 FFmpeg 命令: " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
            progress_cb(6, "正在启动 FFmpeg 视频压制...")

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=_creation_flags(),
            )

            stderr_tail: deque[str] = deque(maxlen=80)
            progress_queue: queue.Queue[float | None] = queue.Queue()

            def _drain_stderr() -> None:
                assert proc.stderr is not None
                for raw in proc.stderr:
                    s = raw.strip()
                    if s:
                        stderr_tail.append(s)

            def _read_stdout_progress() -> None:
                assert proc.stdout is not None
                for raw in proc.stdout:
                    t = _parse_progress_time(raw.strip())
                    if t is not None:
                        progress_queue.put(t)
                progress_queue.put(None)

            t_err = threading.Thread(target=_drain_stderr, daemon=True)
            t_out = threading.Thread(target=_read_stdout_progress, daemon=True)
            t_err.start()
            t_out.start()

            last_emit_ts = 0.0
            last_pct = -1
            eof = False
            while not eof:
                if cancel_event.is_set():
                    _terminate_process(proc, output_path)
                    raise InterruptedError("视频压制任务已取消")

                try:
                    cur_time = progress_queue.get(timeout=0.1)
                except queue.Empty:
                    if proc.poll() is not None and not t_out.is_alive():
                        break
                    continue

                if cur_time is None:
                    eof = True
                    break

                now = time.monotonic()
                if duration > 0:
                    pct = min(98, max(6, int((cur_time / duration) * 92) + 6))
                    if pct != last_pct or (now - last_emit_ts) >= 0.4:
                        last_pct = pct
                        last_emit_ts = now
                        progress_cb(pct, f"正在压制视频 {cur_time:.1f}s / {duration:.1f}s ({pct}%)...")
                elif (now - last_emit_ts) >= 0.4:
                    last_emit_ts = now
                    progress_cb(50, f"正在压制视频 ({cur_time:.1f}s)...")

            ret = proc.wait()
            t_err.join(timeout=1.0)
            t_out.join(timeout=1.0)
            if ret != 0:
                tail = "\n".join(list(stderr_tail)[-12:])
                raise RuntimeError(f"FFmpeg 压制失败 (退出码 {ret}):\n{tail}")

        size_mb = output_path.stat().st_size / (1024 * 1024) if output_path.exists() else 0.0
        progress_cb(100, f"视频压制完成！输出体积: {size_mb:.2f} MB")
        log_cb(f"视频压制成功: {output_path} ({size_mb:.2f} MB)")
        return output_path

    @staticmethod
    def _build_ffmpeg_cmd(
        *,
        ffmpeg_exe: str,
        input_image_path: Path,
        audio_path: Path,
        output_path: Path,
        vf_chain: str,
        encoder: str,
        fps: int,
        gop_size: int,
        bitrate: int,
        duration: float,
        tune_stillimage: bool,
    ) -> list[str]:
        cmd: list[str] = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-nostats",
            "-progress",
            "pipe:1",
            "-threads",
            "0",
            "-loop",
            "1",
            "-framerate",
            str(fps),
            "-i",
            str(input_image_path),
            "-i",
            str(audio_path),
        ]
        if duration > 0:
            cmd.extend(["-t", f"{duration:.3f}"])
        else:
            cmd.append("-shortest")

        cmd.extend(["-vf", vf_chain, "-c:v", encoder])

        if encoder == "libx264":
            cmd.extend(
                ["-preset", "veryfast", "-g", str(gop_size), "-keyint_min", str(gop_size), "-sc_threshold", "0"]
            )
            if tune_stillimage:
                cmd.extend(["-tune", "stillimage"])
        elif encoder == "h264_nvenc":
            cmd.extend(
                [
                    "-preset",
                    "p2",
                    "-multipass",
                    "disabled",
                    "-g",
                    str(gop_size),
                    "-forced-idr",
                    "1",
                    "-profile:v",
                    "high",
                    "-level",
                    "4.1",
                ]
            )
        elif encoder in ("h264_qsv", "h264_videotoolbox"):
            cmd.extend(["-g", str(gop_size)])

        cmd.extend(
            [
                "-b:v",
                f"{bitrate}k",
                "-maxrate",
                f"{int(bitrate * 1.5)}k",
                "-bufsize",
                f"{bitrate * 2}k",
                "-fps_mode",
                "cfr",
                "-r",
                str(fps),
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
        return cmd
