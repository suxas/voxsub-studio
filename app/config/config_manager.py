from __future__ import annotations

import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any


DEFAULT_SYSTEM_PROMPT = """你是一位精通日语、英语与中文的资深影视、广播剧及音声字幕本地化翻译专家。
你的任务是将输入的字幕批量精准翻译为自然、传神、符合语境的简体中文。

请严格遵守以下要求：
1. 【忠实且自然】准确传达原意、说话人语气、情绪起伏与人物关系（敬语、口癖、亲昵称呼等），避免生硬直译和机器腔；对于音声/广播剧中的叹息、拟声词或短促喘息，请自然地融入或保留恰当的中文表达。
2. 【称谓与人称一致】结合提供的“上文译文参考”和“专有名词术语表”，确保人称代词（你/我/他/她）、角色称呼和语境前后严格连贯。
3. 【字幕精炼】中文译文需简洁易读，适合屏幕字幕展示，不要添加多余的注释、括号说明或译者注。
4. 【严格结构化输出】你必须严格按照输入的 JSON 条目编号（id）逐条返回一一对应的中文译文，绝不能合并、拆分、遗漏或增删任何条目！
5. 仅输出合法的 JSON 对象，格式为：
{"translations": [{"id": 1, "text": "译文1"}, {"id": 2, "text": "译文2"}]}
不要输出任何 Markdown 代码块以外的额外解释文字。"""


MODEL_PRESETS = [
    "deepseek-chat",
    "deepseek-reasoner",
    "gpt-4o-mini",
    "gpt-4o",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "qwen-plus",
    "qwen-turbo",
    "claude-3-5-sonnet-latest",
    "llama3.1",
]

API_BASE_PRESETS = {
    "DeepSeek": "https://api.deepseek.com/v1",
    "OpenAI": "https://api.openai.com/v1",
    "Gemini (OpenAI兼容)": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "阿里云百炼 (Qwen)": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "本地 Ollama": "http://127.0.0.1:11434/v1",
}

WHISPER_MODELS = [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "large-v3-turbo",
]

SOURCE_LANGUAGES = [
    ("auto", "自动检测"),
    ("ja", "日语 (Japanese)"),
    ("en", "英语 (English)"),
    ("ko", "韩语 (Korean)"),
    ("zh", "中文 (Chinese)"),
    ("yue", "粤语 (Cantonese)"),
    ("fr", "法语 (French)"),
    ("de", "德语 (German)"),
    ("es", "西班牙语 (Spanish)"),
    ("ru", "俄语 (Russian)"),
]


def default_cjk_font() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        # Qt QFontDatabase reports localized Chinese name "黑体" on Chinese Windows
        return "黑体"
    if sys_name == "Darwin":
        return "PingFang SC"
    return "Noto Sans CJK SC"


def get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def get_config_path() -> Path:
    app_dir = get_app_dir()
    candidate = app_dir / "config.json"
    try:
        if candidate.exists():
            if os.access(candidate, os.W_OK):
                return candidate
        elif os.access(app_dir, os.W_OK):
            return candidate
    except OSError:
        pass
    appdata = Path(os.environ.get("APPDATA", Path.home())) / "VoxSubStudio"
    appdata.mkdir(parents=True, exist_ok=True)
    return appdata / "config.json"


@dataclass
class AppConfig:
    # ASR settings
    asr_engine: str = "faster-whisper"  # "faster-whisper" | "openai-api"
    whisper_model: str = "medium"
    source_language: str = "auto"
    device: str = "auto"  # "auto" | "cuda" | "cpu"
    compute_type: str = "auto"  # "auto" | "float16" | "int8_float16" | "int8" | "float32"
    vad_filter: bool = True
    vad_min_silence_ms: int = 500
    vad_speech_pad_ms: int = 300
    align_timeline_with_voice: bool = True
    condition_on_previous_text: bool = False
    beam_size: int = 5
    hf_endpoint: str = "https://hf-mirror.com"
    whisper_download_root: str = ""

    # LLM Translation settings
    api_base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model_name: str = "deepseek-chat"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    glossary: str = ""
    batch_size: int = 20
    context_window: int = 5
    max_concurrency: int = 2
    timeout_seconds: int = 60
    max_retries: int = 4
    temperature: float = 0.3

    # Video synthesis & FFmpeg settings
    ffmpeg_path: str = ""
    subtitle_mode: str = "bilingual"  # "zh_only" | "bilingual"
    resolution_preset: str = "1920x1080"  # "1920x1080" | "1280x720" | "2560x1440" | "match_image"
    video_encoder: str = "h264_nvenc"  # "h264_nvenc" | "libx264" | "h264_qsv" | "h264_videotoolbox"
    video_bitrate_kbps: int = 1800
    video_fps: int = 2
    tune_stillimage: bool = True

    # Subtitle visual style
    font_name: str = field(default_factory=default_cjk_font)
    font_size: int = 24
    primary_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    outline_width: float = 1.0
    shadow_depth: float = 1.0
    margin_v: int = 32
    margin_h: int = 24
    alignment: int = 2

    # UI preferences
    theme_mode: str = "Dark"  # "Dark" | "Light"
    last_cover_image: str = ""

    def clone(self) -> AppConfig:
        """Fast shallow copy (all fields are immutable primitives/strings)."""
        return replace(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        valid_fields = cls.__dataclass_fields__
        kwargs = {
            k: v for k, v in data.items() if k in valid_fields and v is not None
        }
        return cls(**kwargs)


def parse_glossary(glossary_text: str) -> list[tuple[str, str]]:
    """Parse lines like 'さくら=小樱' or '先輩 -> 前辈' into (source, target) pairs."""
    pairs: list[tuple[str, str]] = []
    for raw_line in glossary_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        for sep in ("->", "=>", "=", "：", ":"):
            if sep in line:
                left, right = line.split(sep, 1)
                left, right = left.strip(), right.strip()
                if left and right:
                    pairs.append((left, right))
                break
    return pairs


class ConfigManager:
    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path: Path = config_path or get_config_path()
        self.config: AppConfig = self.load()

    def load(self) -> AppConfig:
        if not self.config_path.exists():
            cfg = AppConfig()
            self.save(cfg)
            return cfg
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return AppConfig.from_dict(data)
        except Exception:
            pass
        return AppConfig()

    def save(self, config: AppConfig | None = None) -> None:
        if config is not None:
            self.config = config
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.config_path.with_suffix(".json.tmp")
        try:
            tmp_path.write_text(
                json.dumps(self.config.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.config_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
