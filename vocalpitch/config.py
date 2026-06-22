"""全局配置常量与默认值"""

# ── 音频预处理 ──────────────────────────────────
SAMPLE_RATE = 16000          # CREPE 要求的输入采样率 (Hz)
AUDIO_CHANNELS = 1           # 单声道

# ── CREPE 音高检测 ─────────────────────────────
MODEL_CAPACITY = "full"      # 模型精度: tiny | small | medium | large | full
HOP_SIZE_MS = 10             # 帧间隔 (ms)
HOP_LENGTH = int(SAMPLE_RATE * HOP_SIZE_MS / 1000)  # = 160 samples @ 16kHz
F0_MIN = 65.4                # 最低检测频率 (Hz) — C2
F0_MAX = 2093.0              # 最高检测频率 (Hz) — C7
CONFIDENCE_THRESHOLD = 0.5    # 音高检测置信度过滤
PITCH_ESTIMATE_CONF = 0.6    # 音高估算所需的最小置信度 (高于存在检测，避免低质量帧拉偏音高)

# ── 音符分割 ────────────────────────────────────
PITCH_THRESHOLD_CENTS = 50   # 音高变化切分阈值 (cents)
MIN_NOTE_MS = 50             # 最短有效音符 (ms)
MIN_ZERO_RUN_FRAMES = 5      # 连续零值帧最小数 (低于此数不切分，视为 CREPE 掉帧而非真实断音)
MEDIAN_FILTER_WINDOW = 0     # 中值滤波窗口 (帧数)，0=关闭。仅对高置信度帧生效
SILENCE_THRESHOLD_DB = -40   # 静音判定阈值 (dB)
MERGE_GAP_MS = 20            # 相邻同音音符合并间隙 (ms)，只合并真相邻碎片
OCTAVE_JUMP_CENTS = 1200     # 八度跳变阈值 (~12 半音)

# ── 音节起点检测 (解决同音高换字不切分的问题) ──
ONSET_DETECTION = True       # 是否启用能量起点检测
ONSET_BACKTRACK_MS = 5       # 起点回溯 (ms)，将检测到的起点稍微提前
ONSET_SENSITIVITY = 0.2      # 起点检测灵敏度 (0~1，越低越敏感)

# ── 歌词对齐 ──────────────────────────────────
PHRASE_GAP_MS = 400          # 乐句边界判定间隙 (ms)，音符间隔超过此值分句

# ── 能量检测 ────────────────────────────────────
RMS_WINDOW_MS = 50           # RMS 窗口 (ms)
SILENCE_RATIO = 0.1          # 静音判定：RMS < 均值 * 此比率

# ── BPM ─────────────────────────────────────────
BPM_DEFAULT = 120            # 默认 BPM（检测失败时使用）
BPM_MIN = 40                 # 合理 BPM 下限
BPM_MAX = 300                # 合理 BPM 上限

# ── 节拍量化 ────────────────────────────────────
QUANTIZE_TOLERANCE = 0.15    # 标准时值匹配容差 (15%)
QUANTIZE_ALLOW_APPROX = True # 无法匹配时显示近似值

# ── MIDI ─────────────────────────────────────────
MIDI_TICKS_PER_BEAT = 480   # MIDI 分辨率
MIDI_DEFAULT_VELOCITY = 80  # 默认力度（无能量信息时）
MIDI_PROGRAM = 54            # GM 音色 — Synth Voice
MIDI_TEMPO_TRACK = 0         # tempo 写入轨道索引

# ── 后处理 ──────────────────────────────────────
VIBRATO_SMOOTH_CENTS = 50    # 颤音平滑窗口 (cents)
OCTAVE_CORRECTION = True     # 是否启用八度修正
REMOVE_SILENCE_ENDS = True   # 是否去除首尾静音

# ── 音名映射 ────────────────────────────────────
NOTE_NAMES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]

# 标准时值映射 (名称 -> 拍数)
STANDARD_NOTE_VALUES = {
    "全音符":   4.0,
    "二分附点": 3.0,
    "二分音符": 2.0,
    "四分附点": 1.5,
    "四分三连": 1.333,
    "四分音符": 1.0,
    "八分附点": 0.75,
    "八分三连": 0.667,
    "八分音符": 0.5,
    "十六分附点": 0.375,
    "十六分三连": 0.333,
    "十六分音符": 0.25,
}
