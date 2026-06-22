"""BPM 检测"""

import numpy as np
import librosa
from .config import (
    SAMPLE_RATE,
    HOP_LENGTH,
    BPM_DEFAULT,
    BPM_MIN,
    BPM_MAX,
)


def detect_bpm(
    audio: np.ndarray,
) -> tuple[float, float]:
    """检测音频 BPM

    Args:
        audio: 音频数组 (float32, 16kHz)

    Returns:
        (bpm, confidence): BPM 值和置信度 (0~1)
    """
    try:
        # librosa 的 beat_track 使用 onset strength envelope
        onset_env = librosa.onset.onset_strength(
            y=audio,
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
        )

        tempo_arr, beats = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
            start_bpm=BPM_DEFAULT,
            tightness=100,
            trim=True,
        )

        # librosa 0.10+ 返回数组，取第一个元素
        tempo = float(np.asarray(tempo_arr).flat[0])

        # 合理性检查
        if tempo < BPM_MIN or tempo > BPM_MAX:
            return BPM_DEFAULT, 0.3  # 低置信度兜底

        # 置信度估算：基于 beat frame 的规律性
        if len(beats) >= 4:
            beat_intervals = np.diff(beats)
            # CV (变异系数) 越低越好
            cv = float(np.std(beat_intervals) / np.mean(beat_intervals))
            # 映射到 0~1: CV < 0.15 → 1.0, CV > 0.5 → 0.0
            confidence = max(0.0, min(1.0, 1.0 - (cv - 0.15) / 0.35))
        else:
            confidence = 0.4

        return tempo, round(confidence, 3)

    except (ValueError, RuntimeError, librosa.ParameterError):
        return BPM_DEFAULT, 0.0


def get_effective_bpm(
    auto_bpm: float,
    auto_confidence: float,
    manual_bpm: float | None,
) -> tuple[float, bool]:
    """根据自动检测和手动输入确定最终 BPM

    Args:
        auto_bpm: 自动检测的 BPM
        auto_confidence: 自动检测置信度
        manual_bpm: 用户手动输入的 BPM (None = 未设置)

    Returns:
        (bpm, is_manual): 最终 BPM 和是否为手动覆盖
    """
    if manual_bpm is not None and manual_bpm > 0:
        return manual_bpm, True
    return auto_bpm, False
