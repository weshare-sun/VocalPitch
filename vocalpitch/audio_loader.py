"""音频加载与预处理"""

from pathlib import Path
import numpy as np
import librosa
from .config import SAMPLE_RATE, REMOVE_SILENCE_ENDS


class AudioLoadError(Exception):
    """音频加载失败"""
    pass


def load_audio(file_path: str | Path) -> tuple[np.ndarray, float]:
    """加载音频文件并预处理

    Args:
        file_path: 音频文件路径 (支持 mp3/wav/flac)

    Returns:
        (audio, duration_seconds): 处理后的音频数组 (float32, 归一化后)
                                   和原始时长 (秒)

    Raises:
        AudioLoadError: 加载失败，附带中文错误说明
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise AudioLoadError(f"文件不存在: {file_path}\n请检查文件路径是否正确")

    ext = file_path.suffix.lower()
    if ext not in (".mp3", ".wav", ".flac"):
        raise AudioLoadError(
            f"不支持的音频格式: {ext}\n"
            f"仅支持 MP3 / WAV / FLAC 三种格式\n"
            f"当前文件后缀为: {ext}"
        )

    try:
        audio, sr = librosa.load(str(file_path), sr=SAMPLE_RATE, mono=True)
    except Exception as e:
        raise AudioLoadError(
            f"音频解码失败: {e}\n"
            f"可能原因:\n"
            f"  - 文件已损坏或格式不正确\n"
            f"  - 缺少解码器 (MP3 需要 ffmpeg)\n"
            f"  → 尝试用音频转换工具将文件转为 WAV 格式再试"
        ) from e

    duration = len(audio) / sr
    return audio.astype(np.float32), float(duration)


def preprocess(audio: np.ndarray) -> np.ndarray:
    """预处理音频：归一化 + 去首尾静音

    Args:
        audio: 原始音频数组

    Returns:
        预处理后的音频数组
    """
    # 峰值归一化
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    # 去首尾静音
    if REMOVE_SILENCE_ENDS:
        audio, _ = librosa.effects.trim(audio, top_db=30)

    return audio.astype(np.float32)


def validate_audio(audio: np.ndarray, min_duration: float = 1.0) -> list[str]:
    """验证音频是否适合分析

    Args:
        audio: 音频数组
        min_duration: 最短有效时长 (秒)

    Returns:
        警告/错误信息列表（中文），空列表表示正常
    """
    warnings = []
    duration = len(audio) / SAMPLE_RATE

    if duration < min_duration:
        warnings.append(
            f"音频时长过短 ({duration:.1f} 秒)"
            f"，建议至少上传 {min_duration} 秒以上的音频"
        )

    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 0.001:
        warnings.append(
            "未检测到有效人声信号 —— 音频可能是静音文件"
        )

    if duration > 600:
        warnings.append(
            f"音频较长 ({duration:.0f} 秒), 分析可能需要一些时间"
        )

    return warnings
