"""MIDI 文件生成"""

import pretty_midi
from .config import (
    MIDI_TICKS_PER_BEAT,
    MIDI_DEFAULT_VELOCITY,
    MIDI_PROGRAM,
)


def notes_to_midi(
    notes: list[dict],
    bpm: float,
    output_path: str,
    instrument_name: str = "Synth Voice",
    program: int = None,
    lyrics: list[str] | None = None,
) -> pretty_midi.PrettyMIDI:
    """将音符列表导出为 MIDI 文件

    Args:
        notes: 音符列表 (已含 pitch_name, onset_seconds, offset_seconds 等)
        bpm: BPM 值
        output_path: 输出文件路径 (.mid)
        instrument_name: 音色名称
        program: GM program number
        lyrics: 可选的歌词列表，与 notes 一一对应，写入 MIDI Lyric 事件 (Synthesizer V 兼容)

    Returns:
        PrettyMIDI 对象
    """
    if program is None:
        program = MIDI_PROGRAM

    midi = pretty_midi.PrettyMIDI(
        resolution=MIDI_TICKS_PER_BEAT,
        initial_tempo=bpm,
    )

    instrument = pretty_midi.Instrument(
        program=program,
        name=instrument_name,
    )

    valid_notes = []
    for note_data in notes:
        if note_data.get("pitch_hz", 0) <= 0:
            continue
        if not note_data.get("is_voiced", True):
            continue

        midi_number = note_data.get("midi_number", -1)
        if midi_number < 0 or midi_number > 127:
            continue

        start = note_data["onset_seconds"]
        end = note_data["offset_seconds"]

        velocity = int(note_data.get("confidence", 0.5) * 100 + 27)
        velocity = max(1, min(127, velocity))

        midi_note = pretty_midi.Note(
            velocity=velocity,
            pitch=midi_number,
            start=start,
            end=end,
        )
        instrument.notes.append(midi_note)
        valid_notes.append(note_data)

    # ── 歌词写入 (Synthesizer V 兼容) ──
    # pretty_midi 把 lyrics 写到单独的 track 0，但 SV 需要它们
    # 跟音符在同一轨。用 mido 后处理合并轨道。
    _lyric_data = None
    if lyrics and len(lyrics) == len(valid_notes):
        _lyric_data = (valid_notes, lyrics)

    midi.instruments.append(instrument)
    midi.write(output_path)

    # 后处理: 将歌词从 conductor track 移到 instrument track
    if _lyric_data:
        _fix_lyrics_to_instrument_track(
            output_path, midi.resolution, _lyric_data[0], _lyric_data[1]
        )

    return midi


def _fix_lyrics_to_instrument_track(
    output_path: str,
    ticks_per_beat: int,
    notes: list[dict],
    lyrics: list[str],
) -> None:
    """将歌词 Lyric 事件从 conductor track 移到 instrument track

    pretty_midi 默认把 Lyric 写到 track 0 (conductor)，
    但 Synthesizer V 需要歌词和音符在同一个轨道上。
    这里用 mido 重写 MIDI 文件，把 Lyric 事件合并到音符轨。
    """
    import mido

    mid = mido.MidiFile(output_path, clip=True)
    mid.ticks_per_beat = ticks_per_beat

    # 找音符所在的轨道 (有 note_on 事件的第一个非 conductor 轨道)
    note_track_idx = None
    for i, track in enumerate(mid.tracks):
        for msg in track:
            if msg.type == "note_on":
                note_track_idx = i
                break
        if note_track_idx is not None:
            break

    if note_track_idx is None:
        return  # 没有音符轨，放弃

    # 构建 Lyric 事件 (FF 05)
    tempo = None
    for msg in mid.tracks[0]:
        if msg.type == "set_tempo":
            tempo = msg.tempo
            break
    if tempo is None:
        tempo = 500000  # 默认 120 BPM

    lyric_msgs = []
    for note, lyric in zip(notes, lyrics):
        lyric = lyric.strip()
        if not lyric:
            continue
        # 秒 → ticks (tempo 单位是微秒/拍，直接传给 second2tick)
        ticks = int(mido.second2tick(
            note["onset_seconds"], ticks_per_beat, tempo
        ))
        # 用 SMF Meta 消息写入 Lyric (type=5)
        # mido.MetaMessage('lyrics', text=lyric, time=...)
        lyric_msgs.append({
            "ticks": ticks,
            "text": lyric,
        })

    if not lyric_msgs:
        return

    # 重建 instrument track: 按时间插入 lyric 事件
    note_track = mid.tracks[note_track_idx]
    new_track = mido.MidiTrack()

    # 收集 note_track 中所有带绝对时间的消息
    abs_time = 0
    msgs_with_time = []
    for msg in note_track:
        abs_time += msg.time
        msgs_with_time.append((abs_time, msg))

    # 合并 lyric 事件 (按绝对 ticks 排序)
    for l in lyric_msgs:
        msgs_with_time.append((l["ticks"], mido.MetaMessage("lyrics", text=l["text"], time=0)))

    msgs_with_time.sort(key=lambda x: x[0])

    # 转回相对时间
    prev = 0
    for abs_t, msg in msgs_with_time:
        msg.time = abs_t - prev
        prev = abs_t
        new_track.append(msg)

    # 替换轨道并写回
    mid.tracks[note_track_idx] = new_track

    # 移除 conductor track 中的旧 lyrics
    if len(mid.tracks) > 0:
        old_t0 = mid.tracks[0]
        new_t0 = mido.MidiTrack()
        for msg in old_t0:
            if not (msg.type == "lyrics"):
                new_t0.append(msg)
        mid.tracks[0] = new_t0

    mid.save(output_path)
