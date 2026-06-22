# 🎤 VocalPitch

> 从干净人声录音中自动提取 **音高、时长、BPM**，一键导出 **MIDI**。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 Web UI
python -m vocalpitch.main
# 浏览器打开 http://127.0.0.1:7860
```

## 功能

- 🎵 **音高检测**: 基于 CREPE 深度学习模型，精度领先
- ⏱️  **BPM 检测**: 自动检测 + 手动覆盖
- 🎹 **音符分割**: 音高 + 能量联合，自动识别音符边界
- 🎼 **MIDI 导出**: 直接生成 .mid 文件，可导入 DAW
- 📊 **可视化**: 波形标注 + Piano Roll 音高曲线
- 📋 **多格式输出**: JSON / TXT / MIDI

## 支持格式

- WAV (PCM, 任意采样率)
- MP3 (建议 128kbps+)
- FLAC (无损)

## 项目结构

```
VocalPitch/
├── vocalpitch/
│   ├── main.py          # Gradio UI 入口
│   ├── pipeline.py      # 端到端处理管线
│   ├── audio_loader.py  # 音频加载 + 预处理
│   ├── pitch_detector.py # CREPE 音高检测
│   ├── energy.py        # RMS 能量计算
│   ├── segmenter.py     # 音符分割 + 后处理
│   ├── bpm.py           # BPM 检测
│   ├── notation.py      # 音名转换 + 节拍量化
│   ├── midi_writer.py   # MIDI 文件生成
│   ├── reporter.py      # JSON/TXT 报告
│   └── config.py        # 全局配置
├── docs/
│   └── DEV_DOC.md       # 开发文档
├── requirements.txt
└── README.md
```

## License

MIT
