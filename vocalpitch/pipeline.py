"""端到端处理管线"""

from pathlib import Path
from .config import (
    SAMPLE_RATE,
    HOP_SIZE_MS,
    PITCH_THRESHOLD_CENTS,
    MIN_NOTE_MS,
    MEDIAN_FILTER_WINDOW,
    MERGE_GAP_MS,
    CONFIDENCE_THRESHOLD,
    ONSET_DETECTION,
    ONSET_SENSITIVITY,
    ONSET_BACKTRACK_MS,
)
from .audio_loader import load_audio, preprocess, validate_audio
from .pitch_detector import detect_pitch
from .energy import compute_rms_energy, find_silence, align_energy_to_pitch, detect_onsets
from .segmenter import segment_notes, postprocess_notes
from .bpm import detect_bpm, get_effective_bpm
from .reporter import (
    build_metadata,
    build_note_entry,
    to_json,
    to_txt,
)
from .midi_writer import notes_to_midi
from .lyrics_aligner import split_into_phrases, parse_lyrics_lines, build_lyric_list


class PipelineResult:
    """处理结果容器"""

    def __init__(self):
        self.metadata: dict = {}
        self.notes: list[dict] = []
        self.audio: "np.ndarray | None" = None
        self.pitch_data: dict | None = None
        self.silence_flags: "np.ndarray | None" = None
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.lyrics_report: str = ""

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def run_pipeline(
    file_path: str,
    manual_bpm: float | None = None,
    pitch_threshold_cents: float | None = None,
    min_note_ms: float | None = None,
    confidence_threshold: float | None = None,
    onset_sensitivity: float | None = None,
    merge_gap_ms: float | None = None,
    median_filter_window: int | None = None,
    output_dir: str | None = None,
    generate_midi: bool = True,
    generate_json: bool = True,
    generate_txt: bool = True,
    lyrics_text: str | None = None,
) -> PipelineResult:
    """运行完整分析管线

    Args:
        file_path: 音频文件路径
        manual_bpm: 手动 BPM (None = 自动检测)
        pitch_threshold_cents: 音高切分阈值
        min_note_ms: 最短音符
        confidence_threshold: 置信度阈值
        output_dir: 输出目录 (None = 与输入同目录)
        generate_midi: 是否生成 MIDI
        generate_json: 是否生成 JSON
        generate_txt: 是否生成 TXT

    Returns:
        PipelineResult 包含所有中间和最终结果
    """
    result = PipelineResult()

    # 参数默认值
    p_thresh = pitch_threshold_cents or PITCH_THRESHOLD_CENTS
    n_min = min_note_ms or MIN_NOTE_MS
    c_thresh = confidence_threshold or CONFIDENCE_THRESHOLD

    # ── Step 1: 加载音频 ──
    try:
        audio, duration = load_audio(file_path)
    except Exception as e:
        result.errors.append(f"音频加载失败: {e}")
        return result

    # 验证
    audio_processed = preprocess(audio)
    warnings = validate_audio(audio_processed)
    result.warnings.extend(warnings)
    if any("未检测到有效人声" in w for w in warnings):
        result.errors.append("音频无法分析: 未检测到有效人声信号，请确认文件不是静音文件")
        return result

    result.audio = audio_processed

    # ── Step 2: CREPE 音高检测 ──
    pitch_data = detect_pitch(audio_processed)
    result.pitch_data = pitch_data
    pitch = pitch_data["pitch"]
    confidence = pitch_data["confidence"]

    # 按阈值过滤 (额外层，CREPE 内部已做一层)
    pitch_filtered = pitch.copy()
    pitch_filtered[confidence < c_thresh] = 0.0

    # ── Step 3: 能量 + 音节起点 ──
    rms = compute_rms_energy(audio_processed)
    rms_aligned = align_energy_to_pitch(rms, len(pitch))
    silence = find_silence(rms_aligned)
    result.silence_flags = silence

    # 音节起点检测 (同音高换字的边界)
    onset_flags = None
    if ONSET_DETECTION:
        onset_raw = detect_onsets(
            audio_processed,
            sensitivity=onset_sensitivity,
        )
        # 对齐到 pitch 帧数
        onset_flags = align_energy_to_pitch(onset_raw, len(pitch))

    # ── Step 4: 音符分割 ──
    raw_notes = segment_notes(
        pitch_data["times"],
        pitch_filtered,
        confidence,
        silence,
        onset_flags=onset_flags,
        pitch_threshold_cents=p_thresh,
        min_note_ms=n_min,
        median_filter_window=median_filter_window,
    )

    # ── Step 5: 后处理 ──
    notes = postprocess_notes(
        raw_notes,
        merge_gap_ms=merge_gap_ms,
        onset_flags=onset_flags,
        times=pitch_data["times"],
    )

    # ── Step 6: BPM ──
    auto_bpm, bpm_conf = detect_bpm(audio_processed)
    final_bpm, is_manual = get_effective_bpm(auto_bpm, bpm_conf, manual_bpm)

    # ── Step 7: 构建输出 ──
    notes_out = [
        build_note_entry(note, i, final_bpm)
        for i, note in enumerate(notes)
    ]

    config_info = {
        "hop_size_ms": HOP_SIZE_MS,
        "pitch_threshold_cents": p_thresh,
        "min_note_ms": n_min,
        "confidence_threshold": c_thresh,
        "merge_gap_ms": merge_gap_ms or MERGE_GAP_MS,
        "onset_sensitivity": onset_sensitivity or ONSET_SENSITIVITY,
        "onset_detection": ONSET_DETECTION,
    }

    metadata = build_metadata(
        filename=Path(file_path).name,
        duration=duration,
        bpm=final_bpm,
        bpm_confidence=bpm_conf,
        bpm_manual=is_manual,
        sample_rate=SAMPLE_RATE,
        config=config_info,
        note_count=len(notes_out),
    )

    result.metadata = metadata
    result.notes = notes_out
    result.raw_notes = notes  # 保留原始（含 pitch_hz 等）

    # ── Step 8: 输出文件 ──
    if output_dir is None:
        output_dir = str(Path(file_path).parent)
    base_name = Path(file_path).stem
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if generate_json:
        json_path = output_path / f"{base_name}_analysis.json"
        to_json(metadata, notes_out, str(json_path))

    if generate_txt:
        txt_path = output_path / f"{base_name}_analysis.txt"
        to_txt(metadata, notes_out, str(txt_path))

    if generate_midi and notes:
        # 歌词处理: 多行文本 → 乐句对齐 → 平铺列表
        # 如果歌词匹配触发了合并/拆分，用修改后的 notes 生成 MIDI
        midi_notes = notes
        flat_lyrics = None
        lyrics_report = ""
        if lyrics_text and lyrics_text.strip():
            voiced_notes = [n for n in notes if n.get("is_voiced", True)]
            phrases = split_into_phrases(voiced_notes)
            lyric_lines = parse_lyrics_lines(lyrics_text)
            flat_lyrics, modified, lyrics_report = build_lyric_list(phrases, lyric_lines)
            result.lyrics_report = lyrics_report
            if modified:
                midi_notes = modified

        midi_path = output_path / f"{base_name}_vocal.mid"
        notes_to_midi(midi_notes, final_bpm, str(midi_path), lyrics=flat_lyrics)

    return result
