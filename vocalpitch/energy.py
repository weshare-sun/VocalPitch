"""能量计算 + 音节起点检测"""

import numpy as np
import librosa
from .config import SAMPLE_RATE, HOP_LENGTH, ONSET_BACKTRACK_MS, ONSET_SENSITIVITY


def compute_rms_energy(
    audio: np.ndarray,
    frame_length: int = None,
    hop_length: int = None,
) -> np.ndarray:
    """计算短时 RMS 能量

    使用 librosa.feature.rms (向量化实现)，比手动滑窗快 ~100x。

    Args:
        audio: 音频数组 (float32)
        frame_length: 帧长 (samples)，默认与音高检测对齐
        hop_length: 跳步 (samples)，默认与音高检测对齐

    Returns:
        rms: 每帧的 RMS 能量数组 (1D)
    """
    if hop_length is None:
        hop_length = HOP_LENGTH
    if frame_length is None:
        frame_length = hop_length * 4  # 40ms 窗口

    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length,
        center=False,
    )
    return rms.squeeze()  # (1, N) → (N,)


def rms_to_db(rms: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """RMS 转分贝"""
    return 20 * np.log10(np.maximum(rms, eps))


def find_silence(
    rms: np.ndarray,
    ratio: float = 0.1,
) -> np.ndarray:
    """基于 RMS 能量判断每帧是否为静音

    Args:
        rms: RMS 能量数组
        ratio: RMS < 均值 * ratio → 静音

    Returns:
        bool 数组 (True = 静音)
    """
    threshold = np.mean(rms) * ratio
    return rms < threshold


def detect_onsets(
    audio: np.ndarray,
    sensitivity: float = None,
    backtrack_ms: float = None,
) -> np.ndarray:
    """检测音节/音符起点（频谱通量 + 能量双重检测）

    核心升级：使用 mel 频谱 onset strength 而非纯能量包络。
    频谱通量能捕获辅音攻击 (p/t/k/s/sh) 时的高频瞬间爆发，
    在"同音高换字"场景下比纯能量检测有效得多。

    Args:
        audio: 音频数组 (float32, 16kHz)
        sensitivity: 灵敏度 0~1，越低越敏感（检测更多起点）
        backtrack_ms: 起点回溯 (ms)，略微提前起点以包含完整的辅音

    Returns:
        onset_flags: bool 数组，长度与 pitch 帧数相同，True = 检测到音节起点
    """
    if sensitivity is None:
        sensitivity = ONSET_SENSITIVITY
    if backtrack_ms is None:
        backtrack_ms = ONSET_BACKTRACK_MS

    hop = HOP_LENGTH
    sr = SAMPLE_RATE

    # ── 双通道 onset strength ──
    # 通道 1: mel 频谱 onset strength (捕获辅音/频谱变化)
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, hop_length=hop,
        n_mels=128, fmin=80, fmax=8000,  # 覆盖人声全部频段
    )
    mel_onset = librosa.onset.onset_strength(
        S=librosa.power_to_db(mel_spec, ref=np.max),
        sr=sr, hop_length=hop,
    )

    # 通道 2: 能量 onset strength (捕获音量突变)
    rms = librosa.feature.rms(y=audio, hop_length=hop, center=False).squeeze()
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10))

    # 融合: 两个通道取 max，确保不漏掉任何一种起点
    # 对齐长度 (mel_onset 和 rms_db 帧数可能不同)
    min_len = min(len(mel_onset), len(rms_db))
    combined = np.maximum(
        _normalize(mel_onset[:min_len]),
        _normalize(rms_db[:min_len]),
    )

    # delta 控制起点敏感度，sensitivity 越低 → delta 越小 → 越敏感
    delta = max(0.005, sensitivity * 0.15)

    try:
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=combined,
            sr=sr,
            hop_length=hop,
            backtrack=True,
            delta=delta,
            wait=int(20 / (hop / sr * 1000)),
        )
    except (ValueError, librosa.ParameterError):
        onset_frames = np.array([], dtype=int)

    n_frames = min_len
    onset_flags = np.zeros(n_frames, dtype=bool)
    for frame in onset_frames:
        backtrack_frames = int(backtrack_ms / (hop / sr * 1000))
        start = max(0, frame - backtrack_frames)
        if start < n_frames:
            onset_flags[start] = True

    return onset_flags


def _normalize(x: np.ndarray) -> np.ndarray:
    """归一化到 0~1"""
    x = x - np.min(x)
    peak = np.max(x)
    return x / peak if peak > 0 else x


def align_energy_to_pitch(
    rms: np.ndarray,
    pitch_len: int,
) -> np.ndarray:
    """将能量数组长度对齐到音高帧数"""
    if len(rms) == pitch_len:
        return rms
    # 截断或补零
    if len(rms) > pitch_len:
        return rms[:pitch_len]
    padded = np.zeros(pitch_len)
    padded[: len(rms)] = rms
    return padded
