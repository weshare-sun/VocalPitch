"""Gradio Web UI 入口"""

import atexit
import shutil
import tempfile
import uuid
from pathlib import Path
import gradio as gr
import numpy as np
import matplotlib.pyplot as plt

from .pipeline import run_pipeline
from .config import (
    PITCH_THRESHOLD_CENTS,
    MIN_NOTE_MS,
    MERGE_GAP_MS,
    MEDIAN_FILTER_WINDOW,
    CONFIDENCE_THRESHOLD,
    ONSET_SENSITIVITY,
)

# 持久化临时根目录，进程退出时自动清理
_BASE_DIR: Path | None = None


def _get_base_dir() -> Path:
    """获取持久化临时根目录（惰性创建，进程退出自动清理）"""
    global _BASE_DIR
    if _BASE_DIR is None:
        _BASE_DIR = Path(tempfile.mkdtemp(prefix="vocalpitch_"))
        atexit.register(lambda: shutil.rmtree(str(_BASE_DIR), ignore_errors=True))
    return _BASE_DIR


def analyze(
    audio_file: str | None,
    manual_bpm: float | None,
    confidence_threshold: float,
    pitch_threshold: float,
    min_note_ms: float,
    onset_sensitivity: float,
    merge_gap_ms: float,
    median_filter_window: float,
    lyrics_text: str,
):
    """主分析函数，连接 Gradio 控件"""
    if audio_file is None:
        return None, None, "### ⚠️ 请先上传音频文件", "", None, None

    file_path = str(audio_file)
    out_dir = _get_base_dir() / uuid.uuid4().hex[:8]
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        result = run_pipeline(
            file_path=file_path,
            manual_bpm=manual_bpm if manual_bpm and manual_bpm > 0 else None,
            confidence_threshold=confidence_threshold,
            pitch_threshold_cents=pitch_threshold,
            min_note_ms=min_note_ms,
            onset_sensitivity=onset_sensitivity,
            merge_gap_ms=merge_gap_ms,
            median_filter_window=int(median_filter_window) if median_filter_window > 0 else 0,
            output_dir=str(out_dir),
            generate_midi=True,
            generate_json=True,
            generate_txt=True,
            lyrics_text=lyrics_text if lyrics_text.strip() else None,
        )
    except Exception as e:
        return (
            None, None,
            f"### ❌ 分析过程发生异常\n\n```\n{type(e).__name__}: {e}\n```\n\n"
            f"请尝试:\n- 检查音频文件是否完整\n- 将音频转为 WAV 格式后再试\n- 调整参数后重试",
            "", None, None,
        )

    if not result.ok:
        error_text = "### ❌ 分析失败\n\n"
        for err in result.errors:
            error_text += f"- {err}\n"
        error_text += "\n请检查音频文件并重试"
        return None, None, error_text, "", None, None

    # 收集输出文件路径 — Gradio File 组件需要路径字符串
    base = Path(file_path).stem
    json_path = out_dir / f"{base}_analysis.json"
    txt_path = out_dir / f"{base}_analysis.txt"
    midi_path = out_dir / f"{base}_vocal.mid"

    txt_content = txt_path.read_text(encoding="utf-8") if txt_path.exists() else ""
    json_file = str(json_path) if json_path.exists() else None
    midi_file = str(midi_path) if midi_path.exists() else None

    # ── 生成图表 ──
    waveform_fig = _plot_waveform_with_notes(result)
    pianoroll_fig = _plot_piano_roll(result)

    # ── 结果摘要（中文）──
    device_name = {
        "cuda": "NVIDIA GPU (CUDA)",
        "cpu": "CPU",
        "mps": "Apple M 系列 (MPS)",
    }.get(result.pitch_data.get("device", ""), result.pitch_data.get("device", "N/A"))

    summary = (
        f"### ✅ 分析完成\n\n"
        f"| 项目 | 结果 |\n|------|------|\n"
        f"| **BPM** | {result.metadata['bpm']:.1f}"
        f"{' (手动设置)' if result.metadata['bpm_manual_override'] else ' (自动检测)'} |\n"
        f"| **音符数** | {result.metadata['notes_detected']} 个 |\n"
        f"| **时长** | {result.metadata['duration_seconds']:.1f} 秒 |\n"
        f"| **计算设备** | {device_name} |"
    )

    if result.warnings:
        summary += f"\n\n**⚠️ 提醒:** {'; '.join(result.warnings)}"

    # 歌词对齐报告
    if getattr(result, "lyrics_report", ""):
        summary += f"\n\n### 🔤 歌词对齐\n```\n{result.lyrics_report}\n```"

    return (
        waveform_fig,
        pianoroll_fig,
        summary,
        txt_content,
        json_file,
        midi_file,
    )


def _plot_waveform_with_notes(result):
    """绘制波形图 + 音符标注"""
    audio = result.audio
    times = np.arange(len(audio)) / 16000

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(times, audio, color="#3498db", alpha=0.7, linewidth=0.5)
    ax.set_xlabel("时间 (秒)")
    ax.set_ylabel("幅度")
    ax.set_title("波形图 + 音符标注")

    # 标注音符
    colors = plt.cm.Set3(np.linspace(0, 1, 12))
    for i, note in enumerate(result.notes):
        onset = note["onset_seconds"]
        offset = note["offset_seconds"]
        color = colors[i % 12]
        ax.axvspan(onset, offset, alpha=0.25, color=color)
        mid = (onset + offset) / 2
        ax.text(
            mid, ax.get_ylim()[1] * 0.9,
            note["pitch_name"],
            fontsize=7, ha="center", va="top",
            color=color, weight="bold",
        )

    ax.set_xlim(0, times[-1])
    fig.tight_layout()
    return fig


def _plot_piano_roll(result):
    """绘制 Piano Roll (音高曲线)"""
    pitch_data = result.pitch_data

    fig, ax = plt.subplots(figsize=(14, 5))

    times = pitch_data["times"]
    pitch = pitch_data["pitch"]
    conf = pitch_data["confidence"]

    # 仅绘制有声音的帧
    voiced = pitch > 0
    t_voiced = times[voiced]
    p_voiced = pitch[voiced]
    c_voiced = conf[voiced]

    if len(t_voiced) > 0:
        sc = ax.scatter(
            t_voiced, p_voiced,
            c=c_voiced, cmap="RdYlGn",
            s=2, alpha=0.6, vmin=0, vmax=1,
        )
        plt.colorbar(sc, ax=ax, label="置信度")

    # 标注音符片段
    for note in result.notes:
        if note["pitch_hz"] > 0:
            onset = note["onset_seconds"]
            offset = note["offset_seconds"]
            ax.plot(
                [onset, offset],
                [note["pitch_hz"], note["pitch_hz"]],
                color="black", linewidth=2,
            )

    ax.set_xlabel("时间 (秒)")
    ax.set_ylabel("频率 (Hz)")
    ax.set_title("Piano Roll — 音高曲线")
    ax.set_yscale("log")
    ax.set_ylim(60, 2200)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0f}Hz"))
    ax.set_xlim(0, times[-1] if len(times) > 0 else 1)
    fig.tight_layout()
    return fig


def create_ui():
    """创建 Gradio 界面"""
    with gr.Blocks(title="VocalPitch — 人声音高分析") as app:
        gr.Markdown(
            """
            # 🎤 VocalPitch — 人声音高分析
            上传干净的人声录音，自动分析 **BPM、音高、时长**，并导出 **MIDI**。
            支持 mp3 / wav / flac 格式。
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    label="📁 上传音频",
                    type="filepath",
                    sources=["upload"],
                )

                gr.Markdown("### ⚙️ 参数设置")
                manual_bpm = gr.Number(
                    label="BPM (留空 = 自动检测)",
                    value=None,
                    precision=1,
                )
                confidence_threshold = gr.Slider(
                    label="置信度阈值",
                    minimum=0.0,
                    maximum=1.0,
                    value=CONFIDENCE_THRESHOLD,
                    step=0.05,
                )
                pitch_threshold = gr.Slider(
                    label="音高切分阈值 (cents)",
                    minimum=10,
                    maximum=200,
                    value=PITCH_THRESHOLD_CENTS,
                    step=5,
                )
                min_note_ms = gr.Slider(
                    label="最短音符 (ms)",
                    minimum=20,
                    maximum=500,
                    value=MIN_NOTE_MS,
                    step=10,
                )
                onset_sensitivity = gr.Slider(
                    label="音节起点灵敏度 (0=最敏感)",
                    minimum=0.1,
                    maximum=2.0,
                    value=ONSET_SENSITIVITY,
                    step=0.05,
                )
                merge_gap_ms = gr.Slider(
                    label="同音合并间隙 (ms)",
                    minimum=20,
                    maximum=500,
                    value=MERGE_GAP_MS,
                    step=10,
                )
                median_filter_window = gr.Slider(
                    label="中值滤波窗口 (帧, 0=关闭, 5=推荐)",
                    minimum=0,
                    maximum=15,
                    value=MEDIAN_FILTER_WINDOW,
                    step=2,
                )
                lyrics_input = gr.Textbox(
                    label="歌词 (暂不支持，MIDI歌词在SV中兼容性有问题)",
                    placeholder="暂不可用",
                    lines=2,
                    interactive=False,
                )

                analyze_btn = gr.Button("🚀 开始分析", variant="primary", size="lg")

            with gr.Column(scale=2):
                result_summary = gr.Markdown(
                    "上传音频后点击「开始分析」"
                )

                with gr.Tabs():
                    with gr.TabItem("📊 波形 + 音符标注"):
                        waveform_plot = gr.Plot(label="波形图")
                    with gr.TabItem("🎹 Piano Roll"):
                        pianoroll_plot = gr.Plot(label="音高曲线")

                gr.Markdown("### 📥 下载结果")
                with gr.Row():
                    txt_output = gr.Textbox(
                        label="TXT 文本报告",
                        lines=15,
                        max_lines=30,
                    )
                with gr.Row():
                    json_output = gr.File(label="JSON 数据文件")
                    midi_output = gr.File(label="MIDI 文件 (.mid)")

        analyze_btn.click(
            fn=analyze,
            inputs=[
                audio_input,
                manual_bpm,
                confidence_threshold,
                pitch_threshold,
                min_note_ms,
                onset_sensitivity,
                merge_gap_ms,
                median_filter_window,
                lyrics_input,
            ],
            outputs=[
                waveform_plot,
                pianoroll_plot,
                result_summary,
                txt_output,
                json_output,
                midi_output,
            ],
        )

    return app


def main():
    """启动 Gradio 服务"""
    app = create_ui()
    app.launch(
        server_name="127.0.0.1",
        server_port=8755,
        share=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
