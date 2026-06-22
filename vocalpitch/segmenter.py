"""音符分割与后处理"""

import numpy as np
from .config import (
    HOP_LENGTH,
    SAMPLE_RATE,
    PITCH_THRESHOLD_CENTS,
    MIN_NOTE_MS,
    MIN_ZERO_RUN_FRAMES,
    MEDIAN_FILTER_WINDOW,
    MERGE_GAP_MS,
    OCTAVE_JUMP_CENTS,
    OCTAVE_CORRECTION,
    PITCH_ESTIMATE_CONF,
)
from .notation import cents_between, hz_to_note_name, hz_to_midi


def segment_notes(
    times: np.ndarray,
    pitch: np.ndarray,
    confidence: np.ndarray,
    silence_flags: np.ndarray,
    onset_flags: np.ndarray = None,
    pitch_threshold_cents: float = None,
    min_note_ms: float = None,
    median_filter_window: int = None,
) -> list[dict]:
    """从音高帧序列中切分出音符

    切分条件 (满足任一即切新音符):
    1. 音高变化 > 阈值
    2. 前一帧是静音且当前帧有声 (onset)
    3. 当前帧是静音且前一帧有声 (offset)
    4. 当前帧置信度 < 阈值且前一帧置信度 ≥ 阈值
    5. 检测到音节/能量起点 (同音高换字的边界)
    6. 音高 有声→无声 或 无声→有声

    Returns:
        [{pitch_hz, confidence, onset_seconds, offset_seconds, ...}]
    """
    if pitch_threshold_cents is None:
        pitch_threshold_cents = PITCH_THRESHOLD_CENTS
    if min_note_ms is None:
        min_note_ms = MIN_NOTE_MS

    n_frames = len(pitch)
    if n_frames == 0:
        return []

    hop_sec = HOP_LENGTH / SAMPLE_RATE
    min_note_frames = max(1, int(min_note_ms / 1000 / hop_sec))

    # ── 预处理 1: 填补短暂零值帧 (CREPE 掉帧修复) ──
    pitch_filled = _fill_short_zeros(pitch, MIN_ZERO_RUN_FRAMES)

    # ── 预处理 2: 中值滤波 (消除毛刺，保留真实变化) ──
    mf_window = median_filter_window if median_filter_window is not None else MEDIAN_FILTER_WINDOW
    if mf_window > 1:
        pitch_filled = _median_filter_pitch(pitch_filled, mf_window, confidence)

    # 找到所有边界
    boundaries = [0]  # 第一个音符起点

    for i in range(1, n_frames):
        cut = False

        # 条件 1: 音高跳变 (使用填补后的 pitch，避免被短暂零值打断)
        if pitch_filled[i - 1] > 0 and pitch_filled[i] > 0:
            if cents_between(pitch_filled[i - 1], pitch_filled[i]) > pitch_threshold_cents:
                cut = True

        # 条件 2 & 3: 静音 ↔ 有声
        if silence_flags[i - 1] != silence_flags[i]:
            cut = True

        # 条件 4: 置信度骤降 (由高声部掉入低声部)
        if confidence[i - 1] > 0.3 and confidence[i] < 0.1:
            cut = True

        # 条件 5: 音高 有声→无声 或 无声→有声 (短零值已被 fill 掉，这里只处理真正的长间隙)
        if (pitch_filled[i - 1] > 0 and pitch_filled[i] <= 0) or \
           (pitch_filled[i - 1] <= 0 and pitch_filled[i] > 0):
            cut = True

        # 条件 6: 音节/能量起点 (同音高换字检测)
        if onset_flags is not None and onset_flags[i]:
            cut = True

        if cut:
            boundaries.append(i)

    boundaries.append(n_frames)  # 最后一帧

    # 构建音符
    raw_notes = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        segment_pitch = pitch[start:end]
        segment_conf = confidence[start:end]
        segment_silence = silence_flags[start:end]

        # 跳过全是静音的片段
        if np.all(segment_silence):
            continue

        # 跳过太短的片段
        if end - start < min_note_frames:
            continue

        # 取高置信度帧的中位数音高 (避免低质量帧拉偏)
        # 存在判断: pitch > 0 → 这个音"存在"
        # 音高估算: 只用置信度 > PITCH_ESTIMATE_CONF 的帧 → 音高"准确"
        voiced = segment_pitch > 0
        high_conf = voiced & (segment_conf >= PITCH_ESTIMATE_CONF)
        if np.any(high_conf):
            rep_pitch = np.median(segment_pitch[high_conf])
            mean_conf = float(np.mean(segment_conf[high_conf]))
        elif np.any(voiced):
            # 没有高置信度帧，回退到所有有声帧
            rep_pitch = np.median(segment_pitch[voiced])
            mean_conf = float(np.mean(segment_conf[voiced]))
        else:
            rep_pitch = 0.0
            mean_conf = 0.0

        onset_sec = float(times[start])
        offset_sec = float(times[end - 1])

        # 检查 segment 范围内及其前后是否有 onset
        # onset 常落在音符间的零音高间隙中，需检测 segment 前后 ±5 帧
        near_onset = False
        if onset_flags is not None:
            look_start = max(0, start - 5)
            look_end = min(len(onset_flags), end + 5)
            near_onset = bool(np.any(onset_flags[look_start:look_end]))

        raw_notes.append({
            "pitch_hz": float(rep_pitch),
            "confidence": mean_conf,
            "onset_seconds": onset_sec,
            "offset_seconds": offset_sec,
            "is_voiced": float(np.any(voiced)),
            "has_onset": near_onset,
        })

    return raw_notes


def postprocess_notes(
    notes: list[dict],
    merge_gap_ms: float = None,
    onset_flags: np.ndarray = None,
    times: np.ndarray = None,
) -> list[dict]:
    """后处理音符列表

    1. 跨 N/A 合并: 有声 A → 短暂 N/A → 有声 A → 合并 (唱歌掉帧修复)
    2. 合并相邻同音音符 (间隙 < merge_gap_ms)
    3. 修正八度跳变

    新增: 如果两音之间的间隙包含 onset/音节起点，不合并 (保护真实的音节边界)
    """
    if not notes:
        return []

    if merge_gap_ms is None:
        merge_gap_ms = MERGE_GAP_MS

    merge_gap_sec = merge_gap_ms / 1000.0

    # ── 第 1 步：跨越 N/A 间隙合并同音高有声段 ──
    # 典型场景: 唱歌时短暂掉帧导致一个音被拆成 [F#3, N/A, F#3]
    i = 0
    after_na_merge = []
    while i < len(notes):
        curr = notes[i].copy()
        # 当前是有声 + 下一个是 N/A + 再下一个是同音高有声 → 合并三者
        while (
            curr["is_voiced"]
            and i + 2 < len(notes)
            and not notes[i + 1]["is_voiced"]
            and notes[i + 2]["is_voiced"]
            and not notes[i + 1].get("has_onset", False)
            and not notes[i + 2].get("has_onset", False)
            and abs(curr["pitch_hz"] - notes[i + 2]["pitch_hz"]) < 2.0
            and (notes[i + 2]["onset_seconds"] - curr["offset_seconds"]) < merge_gap_sec
        ):
            # 合并: curr → 跳过 N/A → 并入 n2
            n2 = notes[i + 2]
            dur1 = curr["offset_seconds"] - curr["onset_seconds"]
            dur2 = n2["offset_seconds"] - n2["onset_seconds"]
            total = dur1 + dur2
            curr["pitch_hz"] = (curr["pitch_hz"] * dur1 + n2["pitch_hz"] * dur2) / total
            curr["offset_seconds"] = n2["offset_seconds"]
            curr["confidence"] = max(curr["confidence"], n2["confidence"])
            i += 2  # 跳过 N/A 和 n2
        after_na_merge.append(curr)
        i += 1

    # ── 第 2 步：合并相邻同音有声段 ──
    # 辅助函数: 检查 gap 中是否有 onset
    def _gap_has_onset(offset_sec, next_onset_sec):
        if onset_flags is None or times is None:
            return False
        gap_start = max(0, int(offset_sec * SAMPLE_RATE / HOP_LENGTH))
        gap_end = min(len(onset_flags), int(next_onset_sec * SAMPLE_RATE / HOP_LENGTH) + 1)
        return bool(np.any(onset_flags[gap_start:gap_end]))

    merged = []
    current = after_na_merge[0].copy()
    for note in after_na_merge[1:]:
        gap = note["onset_seconds"] - current["offset_seconds"]
        # 间隙中有音节起点 → 不合并
        if _gap_has_onset(current["offset_seconds"], note["onset_seconds"]):
            merged.append(current)
            current = note.copy()
        elif note.get("has_onset", False):
            merged.append(current)
            current = note.copy()
        elif (
            current["is_voiced"] and note["is_voiced"]
            and gap < merge_gap_sec
            and abs(note["pitch_hz"] - current["pitch_hz"]) < 1.0
        ):
            dur1 = current["offset_seconds"] - current["onset_seconds"]
            dur2 = note["offset_seconds"] - note["onset_seconds"]
            total = dur1 + dur2
            current["pitch_hz"] = (current["pitch_hz"] * dur1 + note["pitch_hz"] * dur2) / total
            current["offset_seconds"] = note["offset_seconds"]
            current["confidence"] = max(current["confidence"], note["confidence"])
        else:
            merged.append(current)
            current = note.copy()
    merged.append(current)

    # ── 先计算衍生字段 (duration 不受八度修正影响) ──
    for note in merged:
        note["duration_seconds"] = (
            note["offset_seconds"] - note["onset_seconds"]
        )

    # ── 第 3 步：八度修正 ──
    if OCTAVE_CORRECTION:
        merged = _correct_octave_jumps(merged)

    # ── 计算音名/MIDI（八度修正后只算一次）──
    for note in merged:
        note["pitch_name"] = hz_to_note_name(note["pitch_hz"])
        note["midi_number"] = hz_to_midi(note["pitch_hz"])

    return merged


def _median_filter_pitch(
    pitch: np.ndarray,
    window: int,
    confidence: np.ndarray = None,
    min_conf: float = 0.7,
) -> np.ndarray:
    """中值滤波音高轮廓——仅对高置信度帧，保护过渡区不被平滑

    关键规则:
    - 只对置信度 > min_conf 的帧做中值滤波（稳定音符中心区）
    - 低置信度帧（过渡/气声/辅音）保持原样，不参与滤波也不被修改
    - 无声帧 (pitch=0) 始终不变

    Args:
        pitch: 原始音高数组
        window: 中值滤波窗口 (帧数)，必须为奇数
        confidence: 置信度数组（与 pitch 同长）
        min_conf: 最小置信度，低于此值的帧不参与滤波

    Returns:
        滤波后的音高数组
    """
    if window <= 1:
        return pitch.copy()

    from scipy.ndimage import median_filter

    n = len(pitch)
    if confidence is None:
        confidence = np.ones(n)

    # 只有"高置信度 + 有声"的帧参与中值滤波
    stable_mask = (pitch > 0) & (confidence >= min_conf)

    if not np.any(stable_mask):
        return pitch.copy()

    # 对全图做中值滤波（无声帧填充 0）
    work = np.where(stable_mask, pitch, 0.0).astype(np.float64)
    filtered = median_filter(work, size=window)

    # 恢复: 只更新稳定帧，其他帧保持原值
    result = pitch.copy()
    result[stable_mask] = filtered[stable_mask]

    return result.astype(pitch.dtype)


def _fill_short_zeros(pitch: np.ndarray, max_zero_run: int) -> np.ndarray:
    """填补短暂零值帧 (< max_zero_run 帧)，视为 CREPE 掉帧而非真实断音

    关键规则: 只在两边的音是**同一个音**(< 1个半音)时才填补。
    如果两边音高不同，零值代表真实的音高转换，不填补以免抹平旋律。

    Returns:
        filled pitch array
    """
    from .notation import cents_between

    filled = pitch.copy()
    n = len(filled)
    i = 0
    while i < n:
        if filled[i] <= 0:
            start = i
            while i < n and filled[i] <= 0:
                i += 1
            end = i
            run_len = end - start
            if run_len <= max_zero_run:
                prev_pitch = filled[start - 1] if start > 0 else 0
                next_pitch = filled[end] if end < n else 0
                # 关键: 两边同音才填补，不同音则保留零值
                if prev_pitch > 0 and next_pitch > 0:
                    if cents_between(prev_pitch, next_pitch) < 100:  # < 1 半音 = 同音
                        for j in range(start, end):
                            frac = (j - start + 1) / (run_len + 1)
                            filled[j] = prev_pitch + (next_pitch - prev_pitch) * frac
                    # 不同音 → 不填，保留零值让 segmenter 切分
                elif prev_pitch > 0:
                    filled[start:end] = prev_pitch  # 只有一边有音 → 向前填
                elif next_pitch > 0:
                    filled[start:end] = next_pitch
        else:
            i += 1
    return filled


def _correct_octave_jumps(notes: list[dict]) -> list[dict]:
    """修正短暂的八度跳变（纯函数，不修改输入）

    如果某音符与前后音符差 ≥ 12 半音且自身时长 < 150ms，
    修正到最近的邻居八度。
    """
    if len(notes) < 3:
        return notes

    corrected = [n.copy() for n in notes]

    for i in range(1, len(corrected) - 1):
        prev_pitch = corrected[i - 1]["pitch_hz"]
        curr_pitch = corrected[i]["pitch_hz"]
        next_pitch = corrected[i + 1]["pitch_hz"]
        curr_dur = corrected[i]["duration_seconds"]

        if prev_pitch <= 0 or curr_pitch <= 0 or next_pitch <= 0:
            continue

        if curr_dur > 0.15:
            continue

        prev_diff = cents_between(curr_pitch, prev_pitch)
        next_diff = cents_between(curr_pitch, next_pitch)

        if prev_diff > OCTAVE_JUMP_CENTS * 0.8 and next_diff > OCTAVE_JUMP_CENTS * 0.8:
            avg_pitch = (prev_pitch + next_pitch) / 2
            octaves = [0.5, 2.0, 1.0]
            candidates = [curr_pitch * o for o in octaves]
            best = min(candidates, key=lambda c: abs(c - avg_pitch))
            corrected[i]["pitch_hz"] = best

    return corrected
