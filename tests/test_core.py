from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from app.config.config_manager import AppConfig, ConfigManager, parse_glossary
from app.core.ffmpeg_utils import (
    VideoSynthesizer,
    _parse_progress_time,
    escape_ffmpeg_filter_path,
    generate_styled_ass_file,
    hex_to_ass_color,
    resolve_output_dimensions,
    wrap_ass_text,
)
from app.core.subtitle_io import (
    SubtitleItem,
    dump_srt,
    infer_sibling_srt_paths,
    load_orig_and_zh_srt,
    parse_srt,
    resolve_srt_pair,
    save_srt_files,
)
from app.core.translator_service import TranslationService
from app.core.whisper_service import WhisperService


class VoxSubCoreTests(unittest.TestCase):
    def test_config_roundtrip_clone_and_glossary(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "config.json"
            mgr = ConfigManager(cfg_path)
            mgr.config.api_base_url = "https://example.com/v1"
            mgr.config.model_name = "gpt-4o-mini"
            mgr.config.glossary = "さくら=小樱\n先輩 -> 前辈"
            mgr.save()

            cloned = mgr.config.clone()
            cloned.model_name = "other-model"
            self.assertEqual(mgr.config.model_name, "gpt-4o-mini")

            mgr2 = ConfigManager(cfg_path)
            self.assertEqual(mgr2.config.api_base_url, "https://example.com/v1")
            self.assertEqual(mgr2.config.model_name, "gpt-4o-mini")
            pairs = parse_glossary(mgr2.config.glossary)
            self.assertEqual(pairs, [("さくら", "小樱"), ("先輩", "前辈")])

    def test_srt_roundtrip_and_sibling_preservation(self):
        with tempfile.TemporaryDirectory() as td:
            audio = Path(td) / "track01.wav"
            audio.write_bytes(b"RIFF")

            items = [
                SubtitleItem(1, 500, 2500, "おはよう", "早上好"),
                SubtitleItem(2, 3000, 5200, "今日もよろしく", "今天也请多关照"),
            ]
            orig_p, zh_p = save_srt_files(audio, items)
            self.assertEqual(orig_p.name, "track01.orig.srt")
            self.assertEqual(zh_p.name, "track01.zh.srt")
            self.assertTrue(orig_p.exists())
            self.assertTrue(zh_p.exists())

            self.assertEqual(resolve_srt_pair(zh_p), (orig_p, zh_p))
            self.assertEqual(resolve_srt_pair(orig_p), (orig_p, zh_p))
            self.assertEqual(infer_sibling_srt_paths(orig_p), (orig_p, zh_p))

            loaded = load_orig_and_zh_srt(orig_p, zh_p)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].orig_text, "おはよう")
            self.assertEqual(loaded[0].zh_text, "早上好")
            self.assertEqual(loaded[1].orig_text, "今日もよろしく")
            self.assertEqual(loaded[1].zh_text, "今天也请多关照")

            bilingual_srt = dump_srt(loaded, bilingual=True)
            parsed_bi = parse_srt(bilingual_srt)
            self.assertIn("早上好\nおはよう", parsed_bi[0].orig_text)

    def test_srt_timestamp_fallback_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            orig_p = Path(td) / "a.orig.srt"
            zh_p = Path(td) / "a.zh.srt"
            orig_p.write_text(
                dump_srt(
                    [
                        SubtitleItem(1, 1000, 2000, "one"),
                        SubtitleItem(2, 5000, 6000, "two"),
                    ]
                ),
                encoding="utf-8",
            )
            zh_p.write_text(
                dump_srt([SubtitleItem(1, 5100, 6000, "二")]),
                encoding="utf-8",
            )
            loaded = load_orig_and_zh_srt(orig_p, zh_p)
            self.assertEqual(loaded[0].zh_text, "")
            self.assertEqual(loaded[1].zh_text, "二")

    def test_translation_json_strict_mapping(self):
        raw = """```json
        {"translations": [{"id": 1, "text": "早上好"}, {"id": 2, "text": "晚上好"}]}
        ```"""
        mapped = TranslationService._parse_translation_map(raw, [1, 2])
        self.assertEqual(mapped, {1: "早上好", 2: "晚上好"})

        with self.assertRaises(ValueError):
            TranslationService._parse_translation_map(
                '{"translations": [{"id": 1, "text": "only one"}]}', [1, 2]
            )

    def test_vad_interval_snapping_fast(self):
        items = [
            SubtitleItem(1, 500, 3200, "first"),
            SubtitleItem(2, 3800, 6200, "second"),
        ]
        speech_intervals = [(900, 2800), (4000, 5800)]
        corrected = WhisperService._snap_items_to_intervals(items, speech_intervals)
        self.assertEqual(corrected, 2)
        self.assertEqual(items[0].start_ms, 820)
        self.assertEqual(items[0].end_ms, 2880)
        self.assertEqual(items[1].start_ms, 3920)
        self.assertEqual(items[1].end_ms, 5880)
        self.assertLessEqual(items[0].end_ms, items[1].start_ms)

        # Verify adjacent overlap clamping
        overlapping_items = [
            SubtitleItem(1, 1000, 2500, "a"),
            SubtitleItem(2, 2200, 3500, "b"),
        ]
        WhisperService._snap_items_to_intervals(overlapping_items, [(1000, 2500)])
        self.assertLessEqual(overlapping_items[0].end_ms, overlapping_items[1].start_ms)

    def test_local_ct2_whisper_model_discovery(self):
        with tempfile.TemporaryDirectory() as td:
            model_dir = Path(td) / "faster-whisper-medium"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(b"ct2")
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            found = WhisperService.find_local_model_dir("medium", td)
            self.assertEqual(found, model_dir)
            # Also works if pointed directly at the model folder itself
            found_direct = WhisperService.find_local_model_dir("medium", str(model_dir))
            self.assertEqual(found_direct, model_dir)

            bar = WhisperService._format_download_bar("medium", 512 * 1024 * 1024, 1024 * 1024 * 1024, 10 * 1024 * 1024)
            self.assertIn("50.0%", bar)
            self.assertIn("512.0/1024.0 MB", bar)

    def test_cjk_ass_wrapping_and_long_segment_splitting(self):
        long_zh = "这是一句非常非常长的中文字幕测试内容，如果不在ASS中主动插入换行符的话，libass在没有空格的情况下就会直接超出视频左右边界导致观众根本看不全。"
        wrapped = wrap_ass_text(long_zh, max_px=1800.0, font_size=52.0)
        lines = wrapped.splitlines()
        self.assertGreaterEqual(len(lines), 2)
        for ln in lines:
            # Every wrapped line must stay comfortably within max_px
            self.assertLessEqual(len(ln) * 52.0, 1920.0)

        with tempfile.TemporaryDirectory() as td:
            ass_p = Path(td) / "wrap.ass"
            items = [SubtitleItem(1, 0, 5000, "これはとても長い日本語のテスト字幕文章で、画面の幅を超えてしまうため自動的に改行される必要があります。", long_zh)]
            cfg = AppConfig(subtitle_mode="bilingual", font_name="SimHei", font_size=24)
            generate_styled_ass_file(items, ass_p, 1920, 1080, cfg)
            content = ass_p.read_text(encoding="utf-8-sig")
            # At least 2 explicit \N line breaks (within zh + between zh/orig + within orig)
            self.assertGreaterEqual(content.count("\\N"), 2)

        parts = WhisperService._split_long_segment(0, 8000, long_zh)
        self.assertGreaterEqual(len(parts), 2)
        self.assertEqual(parts[0][0], 0)
        self.assertEqual(parts[-1][1], 8000)
        for i in range(len(parts) - 1):
            self.assertEqual(parts[i][1], parts[i + 1][0])

    def test_ass_generation_color_and_ffmpeg_progress(self):
        self.assertEqual(hex_to_ass_color("#FFFFFF"), "&H00FFFFFF")
        self.assertEqual(hex_to_ass_color("#112233"), "&H00332211")
        self.assertAlmostEqual(_parse_progress_time("out_time_us=12500000"), 12.5)
        self.assertAlmostEqual(_parse_progress_time("out_time=00:01:02.50"), 62.5)

        with tempfile.TemporaryDirectory() as td:
            ass_p = Path(td) / "test.ass"
            items = [SubtitleItem(1, 0, 2000, "テスト", "测试字幕")]
            cfg = AppConfig(subtitle_mode="bilingual", font_name="SimHei", font_size=24)
            generate_styled_ass_file(items, ass_p, 1920, 1080, cfg)
            content = ass_p.read_text(encoding="utf-8-sig")
            self.assertIn("Style: Default,SimHei", content)
            self.assertIn("测试字幕\\N", content)
            escaped = escape_ffmpeg_filter_path(ass_p)
            self.assertNotIn("'", escaped.replace("\\'", ""))

            w, h = resolve_output_dimensions(Path(td) / "missing.png", "1280x720")
            self.assertEqual((w, h), (1280, 720))

            cmd = VideoSynthesizer._build_ffmpeg_cmd(
                ffmpeg_exe="ffmpeg",
                input_image_path=Path(td) / "cover.png",
                audio_path=Path(td) / "audio.wav",
                output_path=Path(td) / "out.mp4",
                vf_chain="format=yuv420p",
                encoder="h264_nvenc",
                fps=2,
                gop_size=4,
                bitrate=1800,
                duration=12.0,
                tune_stillimage=True,
            )
            self.assertIn("-progress", cmd)
            self.assertIn("pipe:1", cmd)
            self.assertIn("h264_nvenc", cmd)


class VoxSubUiSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def test_virtualized_subtitle_table_and_main_window_sync(self):
        from app.ui.main_window import MainWindow

        with tempfile.TemporaryDirectory() as td:
            cfg_mgr = ConfigManager(Path(td) / "config.json")
            win = MainWindow(cfg_mgr)
            try:
                table = win.workbench_interface.sub_table
                table.set_items(
                    [
                        SubtitleItem(1, 0, 1000, "hello", ""),
                        SubtitleItem(2, 1000, 2000, "world", ""),
                    ]
                )
                table.append_item(SubtitleItem(3, 2000, 3000, "third", ""))
                table.flush_pending()
                table.update_translations([(0, "你好"), (1, "世界")])
                items = table.get_items()
                self.assertEqual(len(items), 3)
                self.assertEqual(items[0].zh_text, "你好")
                self.assertEqual(items[1].zh_text, "世界")

                # Verify workbench edits are preserved when closing without visiting settings tab
                win.workbench_interface.quick_vad_check.setChecked(False)
                win.close()
                reloaded = ConfigManager(Path(td) / "config.json").config
                self.assertFalse(reloaded.vad_filter)
            finally:
                win.deleteLater()


if __name__ == "__main__":
    unittest.main()
