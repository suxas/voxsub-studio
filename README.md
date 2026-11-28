# VoxSub Studio

面向影视、广播剧与音声字幕场景的桌面端语音识别、大模型批量汉化与视频压制一体化工具（PySide6 + Fluent Design）。

## 主要功能
- **Whisper 语音识别**：支持本地 `faster-whisper`（CUDA/CPU）与 OpenAI Whisper API，内置 VAD 静音防幻觉、人声时间轴对齐校正与超长句智能切分；支持自动识别本地 `models/` 目录或带实时进度条的镜像下载。
- **大模型批量汉化**：兼容 OpenAI / DeepSeek / Gemini / OpenRouter / Qwen / 本地 Ollama，支持滑动窗口上下文注入、专有名词术语表、JSON 严格条目映射与单条兜底重试。
- **实时字幕编辑与预览**：基于 Model/View 虚拟化表格支持流畅编辑与双语/单语实时画面预览。
- **一键视频压制**：基于 FFmpeg + libass 自动换行渲染双语/单语硬字幕，支持 NVENC / QSV / VideoToolbox / x264 编码与静态封面优化。

## 快速开始

### 1. 安装依赖
需要 Python 3.10+ 与 FFmpeg（加入系统 `PATH` 或在软件设置页中指定 `ffmpeg.exe` 路径）：

```bash
pip install -r requirements.txt
```

### 2. 运行源码
```bash
python main.py
```

### 3. 运行单元测试
```bash
python -m unittest discover -s tests -v
```

### 4. 打包为可执行程序（Windows）
```bash
python -m PyInstaller --noconfirm VoxSubStudio.spec
```
生成的程序位于 `dist/VoxSubStudio/VoxSubStudio.exe`。如需离线使用 Whisper 模型，可将 CTranslate2 格式模型（如 `faster-whisper-medium`）放入程序同级的 `models/` 目录中。
