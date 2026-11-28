from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass
class SubtitleItem:
    index: int
    start_ms: int
    end_ms: int
    orig_text: str
    zh_text: str = ""

    @property
    def start_str(self) -> str:
        return format_srt_timestamp(self.start_ms)

    @property
    def end_str(self) -> str:
        return format_srt_timestamp(self.end_ms)


_TIME_RE = re.compile(
    r"(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,3}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def format_srt_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def format_ass_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1_000)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}.{millis // 10:02d}"


def _parse_ts(h: str, m: str, s: str, ms: str) -> int:
    return ((int(h) * 3600 + int(m) * 60 + int(s)) * 1000) + int(ms.ljust(3, "0")[:3])


def parse_srt(content: str) -> list[SubtitleItem]:
    content = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n\s*\n", content.strip())
    items: list[SubtitleItem] = []
    seq = 1
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        time_idx = -1
        match = None
        for idx, line in enumerate(lines[:3]):
            m = _TIME_RE.search(line)
            if m:
                time_idx = idx
                match = m
                break
        if match is None:
            continue
        start_ms = _parse_ts(match.group(1), match.group(2), match.group(3), match.group(4))
        end_ms = _parse_ts(match.group(5), match.group(6), match.group(7), match.group(8))
        text = "\n".join(lines[time_idx + 1 :]).strip()
        items.append(
            SubtitleItem(
                index=seq,
                start_ms=start_ms,
                end_ms=max(start_ms + 1, end_ms),
                orig_text=text,
            )
        )
        seq += 1
    return items


def load_srt_file(path: Path) -> list[SubtitleItem]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    return parse_srt(raw)


def resolve_srt_pair(srt_path: Path) -> tuple[Path | None, Path | None]:
    """Given any .srt path (.orig.srt, .zh.srt, or plain .srt), locate existing (orig, zh) pair."""
    name = srt_path.name
    if name.endswith(".zh.srt"):
        orig_cand = srt_path.with_name(name[: -len(".zh.srt")] + ".orig.srt")
        return (orig_cand if orig_cand.exists() else None, srt_path if srt_path.exists() else None)
    if name.endswith(".orig.srt"):
        zh_cand = srt_path.with_name(name[: -len(".orig.srt")] + ".zh.srt")
        return (srt_path if srt_path.exists() else None, zh_cand if zh_cand.exists() else None)
    return (srt_path if srt_path.exists() else None, None)


def base_stem_for_media(path: Path) -> str:
    """Return canonical stem stripping .orig.srt / .zh.srt or normal file suffix."""
    name = path.name
    for suffix in (".orig.srt", ".zh.srt"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def infer_sibling_srt_paths(audio_or_srt_path: Path) -> tuple[Path, Path]:
    stem = base_stem_for_media(audio_or_srt_path)
    parent = audio_or_srt_path.parent
    return parent / f"{stem}.orig.srt", parent / f"{stem}.zh.srt"


def load_orig_and_zh_srt(orig_path: Path | None, zh_path: Path | None) -> list[SubtitleItem]:
    """Load paired .orig.srt and .zh.srt into unified SubtitleItem list."""
    has_orig = bool(orig_path and orig_path.exists())
    has_zh = bool(zh_path and zh_path.exists())

    if has_orig and has_zh:
        assert orig_path is not None and zh_path is not None
        orig_items = load_srt_file(orig_path)
        zh_items = load_srt_file(zh_path)
        if len(orig_items) == len(zh_items):
            for o, z in zip(orig_items, zh_items):
                o.zh_text = z.orig_text
            return orig_items
        if zh_items:
            zh_sorted = sorted(zh_items, key=lambda z: z.start_ms)
            zh_starts = [z.start_ms for z in zh_sorted]
            for o in orig_items:
                pos = bisect.bisect_left(zh_starts, o.start_ms)
                best = None
                best_diff = 1501
                for idx in (pos - 1, pos):
                    if 0 <= idx < len(zh_sorted):
                        diff = abs(zh_sorted[idx].start_ms - o.start_ms)
                        if diff < best_diff:
                            best_diff = diff
                            best = zh_sorted[idx]
                if best is not None:
                    o.zh_text = best.orig_text
        return orig_items

    if has_zh:
        assert zh_path is not None
        items = load_srt_file(zh_path)
        for it in items:
            lines = it.orig_text.splitlines()
            if len(lines) >= 2:
                it.zh_text = lines[0]
                it.orig_text = "\n".join(lines[1:])
            else:
                it.zh_text = it.orig_text
        return items

    if has_orig:
        assert orig_path is not None
        return load_srt_file(orig_path)
    return []


def dump_srt(items: Iterable[SubtitleItem], use_zh: bool = False, bilingual: bool = False) -> str:
    chunks: list[str] = []
    for idx, item in enumerate(items, start=1):
        if bilingual:
            zh = (item.zh_text or "").strip()
            orig = (item.orig_text or "").strip()
            body = f"{zh}\n{orig}" if (zh and orig and zh != orig) else (zh or orig)
        elif use_zh:
            body = (item.zh_text or item.orig_text or "").strip()
        else:
            body = (item.orig_text or "").strip()
        chunks.append(f"{idx}\n{item.start_str} --> {item.end_str}\n{body}")
    return "\n\n".join(chunks) + ("\n" if chunks else "")


def save_orig_srt(audio_path: Path, items: list[SubtitleItem]) -> Path:
    orig_path, _ = infer_sibling_srt_paths(audio_path)
    orig_path.write_text(dump_srt(items, use_zh=False, bilingual=False), encoding="utf-8")
    return orig_path


def save_zh_srt(audio_path: Path, items: list[SubtitleItem]) -> Path:
    _, zh_path = infer_sibling_srt_paths(audio_path)
    zh_path.write_text(dump_srt(items, use_zh=True, bilingual=False), encoding="utf-8")
    return zh_path


def save_srt_files(audio_path: Path, items: list[SubtitleItem]) -> tuple[Path, Path]:
    """Save <stem>.orig.srt and (when translated) <stem>.zh.srt beside input audio."""
    orig_path, zh_path = infer_sibling_srt_paths(audio_path)
    orig_path.write_text(dump_srt(items, use_zh=False, bilingual=False), encoding="utf-8")
    if any(it.zh_text.strip() for it in items):
        zh_path.write_text(dump_srt(items, use_zh=True, bilingual=False), encoding="utf-8")
    return orig_path, zh_path
