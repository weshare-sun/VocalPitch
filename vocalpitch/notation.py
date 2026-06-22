"""音名转换、节拍量化"""

import numpy as np
from .config import NOTE_NAMES, STANDARD_NOTE_VALUES, QUANTIZE_TOLERANCE


def hz_to_midi(freq_hz: float) -> int:
    """频率转 MIDI 编号

    >>> hz_to_midi(440.0)
    69
    """
    if freq_hz <= 0:
        return -1
    return int(round(12 * np.log2(freq_hz / 440.0) + 69))


def hz_to_note_name(freq_hz: float) -> str:
    """频率转音名

    >>> hz_to_note_name(440.0)
    'A4'
    >>> hz_to_note_name(261.63)
    'C4'
    """
    if freq_hz <= 0 or not np.isfinite(freq_hz):
        return "N/A"
    midi = hz_to_midi(freq_hz)
    note_idx = midi % 12
    octave = midi // 12 - 1
    return f"{NOTE_NAMES[note_idx]}{octave}"


def note_name_to_hz(name: str) -> float:
    """音名转频率

    >>> note_name_to_hz("A4")
    440.0
    """
    for i, n in enumerate(NOTE_NAMES):
        if name.startswith(n):
            octave = int(name[len(n):])
            midi = (octave + 1) * 12 + i
            return 440.0 * (2 ** ((midi - 69) / 12))
    raise ValueError(f"无法解析音名: {name}")


def cents_between(f1: float, f2: float) -> float:
    """计算两个频率之间的音分差 (绝对值)

    >>> round(cents_between(440.0, 466.16))  # A4 → A#4
    100
    """
    if f1 <= 0 or f2 <= 0:
        return 0.0
    return 1200.0 * abs(np.log2(f1 / f2))


def is_same_note(
    f1: float, f2: float, threshold_cents: float
) -> bool:
    """判断两个频率是否属于同一个音（在阈值范围内）"""
    if f1 <= 0 or f2 <= 0:
        return bool(f1 <= 0 and f2 <= 0)  # 都是无声 → 同音
    return bool(cents_between(f1, f2) < threshold_cents)


def quantize_to_notation(beats: float, tolerance: float = None) -> str:
    """将拍数匹配到最接近的标准音符时值

    >>> quantize_to_notation(1.0)
    '四分音符'
    >>> quantize_to_notation(0.5)
    '八分音符'
    >>> quantize_to_notation(0.68)
    '八分附点'
    """
    if tolerance is None:
        tolerance = QUANTIZE_TOLERANCE
    if beats <= 0:
        return "—"

    best_name = min(
        STANDARD_NOTE_VALUES,
        key=lambda k: abs(STANDARD_NOTE_VALUES[k] - beats) / beats,
    )
    best_beats = STANDARD_NOTE_VALUES[best_name]
    error = abs(best_beats - beats) / beats

    if error < tolerance:
        return best_name
    return f"≈{beats:.2f}拍"


def seconds_to_beats(seconds: float, bpm: float) -> float:
    """秒转拍数

    >>> seconds_to_beats(0.5, 120)
    1.0
    """
    if bpm <= 0:
        return 0.0
    return seconds * bpm / 60.0


def beats_to_seconds(beats: float, bpm: float) -> float:
    """拍数转秒

    >>> beats_to_seconds(1.0, 120)
    0.5
    """
    if bpm <= 0:
        return 0.0
    return beats * 60.0 / bpm
