"""测试音名转换与节拍量化"""

import pytest
from vocalpitch.notation import (
    hz_to_midi,
    hz_to_note_name,
    note_name_to_hz,
    cents_between,
    is_same_note,
    quantize_to_notation,
    seconds_to_beats,
    beats_to_seconds,
)


class TestHzToMidi:
    def test_a4(self):
        assert hz_to_midi(440.0) == 69

    def test_c4(self):
        assert hz_to_midi(261.63) == 60  # C4 ≈ 261.63 Hz (MIDI 60)

    def test_zero(self):
        assert hz_to_midi(0) == -1

    def test_negative(self):
        assert hz_to_midi(-100) == -1

    def test_c8(self):
        # C8 = MIDI 108 ≈ 4186 Hz
        midi = hz_to_midi(4186.0)
        assert 107 <= midi <= 109  # 允许浮点误差


class TestHzToNoteName:
    def test_a4(self):
        assert hz_to_note_name(440.0) == "A4"

    def test_c4(self):
        assert hz_to_note_name(261.63) == "C4"

    def test_g4(self):
        assert hz_to_note_name(392.0) == "G4"

    def test_zero(self):
        assert hz_to_note_name(0) == "N/A"

    def test_c_sharp(self):
        # C#4 ≈ 277.18 Hz
        assert hz_to_note_name(277.18) == "C#4"


class TestNoteNameToHz:
    def test_a4(self):
        assert note_name_to_hz("A4") == pytest.approx(440.0)

    def test_c4(self):
        assert note_name_to_hz("C4") == pytest.approx(261.63, rel=0.01)

    def test_roundtrip(self):
        """hz → note_name → hz 应保持在同一半音内"""
        for hz in [220, 261.63, 329.63, 440, 523.25, 659.25]:
            name = hz_to_note_name(hz)
            recovered = note_name_to_hz(name)
            assert cents_between(hz, recovered) < 50


class TestCentsBetween:
    def test_octave(self):
        """一个八度 = 1200 cents"""
        assert cents_between(220.0, 440.0) == pytest.approx(1200.0, rel=0.001)

    def test_semitone(self):
        """一个半音 = 100 cents"""
        assert cents_between(440.0, 466.16) == pytest.approx(100.0, rel=0.01)

    def test_same(self):
        assert cents_between(440.0, 440.0) == 0.0

    def test_zero_zero(self):
        assert cents_between(0, 0) == 0.0


class TestIsSameNote:
    def test_same_within_threshold(self):
        # A4 = 440, 相差 10 cents → 同一音
        f2 = 440.0 * (2 ** (10 / 1200))  # +10 cents
        assert is_same_note(440.0, f2, 50) is True

    def test_different_beyond_threshold(self):
        # 差 100 cents → 不同音
        assert is_same_note(440.0, 466.16, 50) is False

    def test_both_silent(self):
        assert is_same_note(0, 0, 50) is True


class TestQuantizeToNotation:
    def test_quarter(self):
        assert quantize_to_notation(1.0) == "四分音符"

    def test_eighth(self):
        assert quantize_to_notation(0.5) == "八分音符"

    def test_dotted_eighth(self):
        result = quantize_to_notation(0.75)
        assert "八分附点" in result or "附点" in result

    def test_sixteenth(self):
        assert quantize_to_notation(0.25) == "十六分音符"

    def test_whole(self):
        assert quantize_to_notation(4.0) == "全音符"

    def test_half(self):
        assert quantize_to_notation(2.0) == "二分音符"

    def test_approx_when_no_match(self):
        """无法匹配时应返回近似标记"""
        result = quantize_to_notation(0.11, tolerance=0.01)
        assert "≈" in result or "拍" in result

    def test_zero(self):
        assert quantize_to_notation(0) == "—"


class TestSecondsToBeats:
    def test_120bpm(self):
        """120 BPM → 1拍 = 0.5秒"""
        assert seconds_to_beats(0.5, 120) == 1.0
        assert seconds_to_beats(1.0, 120) == 2.0

    def test_60bpm(self):
        """60 BPM → 1拍 = 1秒"""
        assert seconds_to_beats(1.0, 60) == 1.0

    def test_zero_bpm(self):
        assert seconds_to_beats(1.0, 0) == 0.0


class TestBeatsToSeconds:
    def test_120bpm(self):
        assert beats_to_seconds(1.0, 120) == 0.5

    def test_roundtrip(self):
        for bpm in [60, 90, 120, 140, 200]:
            for sec in [0.1, 0.5, 1.0, 2.0]:
                beats = seconds_to_beats(sec, bpm)
                recovered = beats_to_seconds(beats, bpm)
                assert recovered == pytest.approx(sec)
