"""测试全局配置常量的一致性"""

import pytest
from vocalpitch.config import (
    SAMPLE_RATE,
    HOP_LENGTH,
    HOP_SIZE_MS,
    NOTE_NAMES,
    STANDARD_NOTE_VALUES,
    BPM_MIN,
    BPM_MAX,
    BPM_DEFAULT,
    CONFIDENCE_THRESHOLD,
    PITCH_THRESHOLD_CENTS,
    MIN_NOTE_MS,
    MIDI_TICKS_PER_BEAT,
    MIDI_PROGRAM,
)


class TestConfigConsistency:
    def test_hop_length_consistent(self):
        """HOP_LENGTH 应与 SAMPLE_RATE 和 HOP_SIZE_MS 一致"""
        expected = int(SAMPLE_RATE * HOP_SIZE_MS / 1000)
        assert HOP_LENGTH == expected

    def test_note_names_count(self):
        """音名数组应有 12 个元素"""
        assert len(NOTE_NAMES) == 12

    def test_note_names_no_duplicates(self):
        assert len(set(NOTE_NAMES)) == 12

    def test_note_names_all_have_sharp(self):
        """检查所有升号音名存在"""
        sharps = ["C#", "D#", "F#", "G#", "A#"]
        for s in sharps:
            assert s in NOTE_NAMES

    def test_standard_note_values_descending(self):
        """标准时值应从大到小排列"""
        values = list(STANDARD_NOTE_VALUES.values())
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1], f"values[{i}] < values[{i+1}]"

    def test_standard_note_values_all_unique(self):
        assert len(set(STANDARD_NOTE_VALUES.values())) == len(STANDARD_NOTE_VALUES)

    def test_bpm_default_in_range(self):
        assert BPM_MIN <= BPM_DEFAULT <= BPM_MAX

    def test_bpm_sanity(self):
        """BPM 范围应合理"""
        assert BPM_MIN > 0
        assert BPM_MAX < 1000
        assert BPM_MIN < BPM_MAX

    def test_confidence_in_range(self):
        assert 0 <= CONFIDENCE_THRESHOLD <= 1

    def test_pitch_threshold_reasonable(self):
        """音高阈值应在合理范围 (1-200 cents)"""
        assert 1 <= PITCH_THRESHOLD_CENTS <= 200

    def test_min_note_reasonable(self):
        """最短音符应在 10-1000ms"""
        assert 10 <= MIN_NOTE_MS <= 1000

    def test_midi_ticks_standard(self):
        """MIDI ticks 应为标准值 (480 或 960)"""
        assert MIDI_TICKS_PER_BEAT in (480, 960)

    def test_midi_program_valid(self):
        """MIDI program 应在 0-127"""
        assert 0 <= MIDI_PROGRAM <= 127
