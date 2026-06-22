# VocalPitch

从干净人声录音中自动提取**音高、时长、BPM**，一键导出 **MIDI**（带歌词，支持 Synthesizer V）。

## 安装

```bash
git clone https://github.com/weshare-sun/VocalPitch.git
cd VocalPitch
pip install -r requirements.txt
```

> 首次运行会自动下载 CREPE 模型（~50MB），请保持网络连接。

## 使用

### Web UI（推荐）

```bash
python -m vocalpitch
```

浏览器打开 `http://127.0.0.1:8755`，上传音频即可分析。

### 命令行

```bash
# 基本用法
python -m vocalpitch.cli input.wav

# 指定 BPM + 输出目录
python -m vocalpitch.cli input.wav --bpm 120 -o ./output/

# 只生成 MIDI，不生成 JSON/TXT
python -m vocalpitch.cli input.wav --no-json --no-txt
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 置信度阈值 | 0.5 | CREPE 音高检测置信度，越低越不容易断音 |
| 音高切分阈值 | 50 cents | 音高变化多大算新音符 |
| 最短音符 | 50 ms | 短于此值的音符被过滤 |
| 音节起点灵敏度 | 0.2 | 同音高换字检测，越低越敏感 |
| 同音合并间隙 | 20 ms | 同音高碎片合并窗口 |
| 中值滤波窗口 | 0（关闭） | 平滑音高毛刺，推荐 5，仅对高置信度帧生效 |

## 歌词写入 MIDI

在 Web UI 的歌词框输入歌词，空格分行：

```
yi shan yi shan liang jing jing
man tian dou shi xiao xing xing
```

- 每行 = 一个乐句
- 空格拆分 = 一字一音
- 留空 = 不写歌词

> **注意**：标准 MIDI 1.0 不支持中文，歌词请用拼音。导入 SynthV 后用 `Ctrl+L` 替换为中文。

## 支持的格式

- WAV（PCM，任意采样率）
- MP3（建议 128kbps+）
- FLAC（无损）

## 输出

- **JSON** — 结构化音符数据（音名、频率、起止时间、时长、置信度）
- **TXT** — 人类可读的文本报告
- **MIDI** — 可直接导入 DAW / Synthesizer V

## 运行测试

```bash
pip install pytest
python -m pytest tests/ -v
```

## 项目结构

```
VocalPitch/
├── vocalpitch/           # 核心包
│   ├── pipeline.py       # 端到端处理管线
│   ├── pitch_detector.py # CREPE 音高检测
│   ├── segmenter.py      # 音符分割 + 后处理
│   ├── midi_writer.py    # MIDI + 歌词生成
│   ├── lyrics_aligner.py # 歌词乐句对齐
│   ├── main.py           # Gradio Web UI
│   ├── cli.py            # 命令行接口
│   └── config.py         # 全局配置
├── tests/                # 单元测试 (74 tests)
├── examples/             # 测试音频
├── docs/DEV_DOC.md       # 开发文档
├── requirements.txt
├── LICENSE
└── README.md
```

## License

MIT
