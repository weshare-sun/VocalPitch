"""JSON / TXT 报告生成"""

import json
from pathlib import Path
from datetime import datetime
from .notation import seconds_to_beats, quantize_to_notation


def build_metadata(
    filename: str,
    duration: float,
    bpm: float,
    bpm_confidence: float,
    bpm_manual: bool,
    sample_rate: int,
    config: dict,
    note_count: int,
) -> dict:
    """构建分析元数据"""
    return {
        "filename": filename,
        "duration_seconds": round(duration, 3),
        "bpm": bpm,
        "bpm_confidence": bpm_confidence,
        "bpm_manual_override": bpm_manual,
        "sample_rate": sample_rate,
        "notes_detected": note_count,
        "analysis_timestamp": datetime.now().isoformat(),
        **config,
    }


def build_note_entry(
    note: dict,
    index: int,
    bpm: float,
) -> dict:
    """为单个音符构建含节拍换算的输出条目"""
    dur_sec = note["duration_seconds"]
    dur_beats = seconds_to_beats(dur_sec, bpm)
    notation = quantize_to_notation(dur_beats)

    return {
        "index": index,
        "pitch_name": note.get("pitch_name", "N/A"),
        "pitch_hz": round(note["pitch_hz"], 2),
        "midi_number": note.get("midi_number", -1),
        "onset_seconds": round(note["onset_seconds"], 3),
        "offset_seconds": round(note["offset_seconds"], 3),
        "duration_seconds": round(dur_sec, 3),
        "duration_beats": round(dur_beats, 3),
        "duration_notation": notation,
        "confidence": round(note.get("confidence", 0), 3),
        "is_voiced": bool(note.get("is_voiced", True)),
    }


def to_json(
    metadata: dict,
    notes_out: list[dict],
    output_path: str,
) -> str:
    """生成 JSON 报告"""
    result = {
        "metadata": metadata,
        "notes": notes_out,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return output_path


def to_txt(
    metadata: dict,
    notes_out: list[dict],
    output_path: str,
) -> str:
    """生成人类可读的 TXT 报告"""
    lines = []
    w = 60  # 行宽

    # ── 头部 ──
    lines.append("═" * w)
    lines.append(" VocalPitch 分析报告".center(w - 1))
    lines.append("═" * w)

    dur_sec = metadata["duration_seconds"]
    mins = int(dur_sec // 60)
    secs = dur_sec % 60

    lines.append(f"文件: {metadata['filename']}")
    lines.append(f"时长: {mins:02d}:{secs:06.3f}")
    lines.append(
        f"BPM:  {metadata['bpm']} "
        f"({'手动设置' if metadata['bpm_manual_override'] else '自动检测'}"
        f", 置信度 {metadata['bpm_confidence']:.0%})"
    )
    lines.append(f"分析时间: {metadata['analysis_timestamp']}")

    # ── 表格 ──
    lines.append("")
    lines.append("─" * w)
    header = (
        f"{'序号':<5} {'时间':>10} {'音名':<6} "
        f"{'时值(秒)':>8} {'时值(拍)':>8} {'标准时值':<12} {'置信度':>6}"
    )
    lines.append(header)
    lines.append("─" * w)

    for n in notes_out:
        onset = n["onset_seconds"]
        o_min = int(onset // 60)
        o_sec = onset % 60
        time_str = f"{o_min:02d}:{o_sec:06.3f}"

        line = (
            f"{n['index']:<5} {time_str:>10} {n['pitch_name']:<6} "
            f"{n['duration_seconds']:>8.3f} {n['duration_beats']:>8.3f} "
            f"{n['duration_notation']:<12} {n['confidence']:>5.0%}"
        )
        lines.append(line)

    lines.append("─" * w)
    lines.append(f"共检测到 {metadata['notes_detected']} 个音符")
    lines.append("═" * w)

    text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(text)
    return output_path
