"""CREPE 音高检测封装"""

import numpy as np
import torch
import torchcrepe
from .config import (
    SAMPLE_RATE,
    HOP_LENGTH,
    F0_MIN,
    F0_MAX,
    MODEL_CAPACITY,
    CONFIDENCE_THRESHOLD,
)


def get_device() -> str:
    """自动检测可用设备 (CUDA > MPS > CPU)

    注意: DirectML 对 CREPE 的卷积操作支持不完整，
    实际测试中比 CPU 慢，因此自动检测时优先 CPU。
    如需强制 DML，可手动传 device='dml'。
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_device(device: str | None):
    """将设备名解析为 torch.device 对象"""
    if device is None:
        device = get_device()
    if device == "dml":
        import torch_directml
        return torch_directml.device(0)
    return torch.device(device)


def detect_pitch(
    audio: np.ndarray,
    device: str = None,
    batch_size: int = 2048,
) -> dict:
    """使用 CREPE 检测音高

    Args:
        audio: 预处理后的音频 (float32, 16kHz, 单声道, 归一化)
        device: 计算设备 ("cuda"|"cpu"|"mps")，None 时自动检测
        batch_size: CREPE 推理批次大小

    Returns:
        {
            "times":   np.ndarray,  # 每帧的时间戳 (秒)
            "pitch":   np.ndarray,  # 每帧的基频 (Hz，静音帧为 0)
            "confidence": np.ndarray,  # 每帧的置信度 (0~1)
            "device":  str,          # 实际使用的设备
        }
    """
    if device is None:
        device = get_device()

    torch_device = _resolve_device(device)

    # 转 tensor — torchcrepe 需要 [batch=1, samples] 二维输入
    audio_tensor = torch.from_numpy(audio).unsqueeze(0).to(torch_device)

    with torch.no_grad():
        pitch, periodicity = torchcrepe.predict(
            audio_tensor,
            sample_rate=SAMPLE_RATE,
            hop_length=HOP_LENGTH,
            fmin=F0_MIN,
            fmax=F0_MAX,
            model=MODEL_CAPACITY,
            decoder=torchcrepe.decode.weighted_argmax,
            device=torch_device,
            batch_size=batch_size,
            return_periodicity=True,
        )
        # periodicity 即 CREPE 的置信度 (0~1)

    # 转回 numpy (squeeze 去掉 batch dim: [1,N] -> [N])
    pitch_np = pitch.squeeze().cpu().numpy()
    conf_np = periodicity.squeeze().cpu().numpy()

    # 低于置信度阈值 → 静音
    pitch_np[conf_np < CONFIDENCE_THRESHOLD] = 0.0

    # 生成时间戳
    times = np.arange(len(pitch_np)) * HOP_LENGTH / SAMPLE_RATE

    return {
        "times": times,
        "pitch": pitch_np,
        "confidence": conf_np,
        "device": device,
    }


def filter_by_confidence(
    pitch: np.ndarray,
    confidence: np.ndarray,
    threshold: float = None,
) -> tuple[np.ndarray, np.ndarray]:
    """按置信度过滤无效帧

    低于阈值的帧 pitch 置 0，置信度不变。

    Returns:
        (pitch_filtered, confidence)
    """
    if threshold is None:
        threshold = CONFIDENCE_THRESHOLD
    pitch = pitch.copy()
    pitch[confidence < threshold] = 0.0
    return pitch, confidence
