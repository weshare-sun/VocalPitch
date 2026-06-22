"""命令行接口 (CLI)

用法:
    python -m vocalpitch.cli input.wav
    python -m vocalpitch.cli input.wav --bpm 120 --output ./results/
    python -m vocalpitch.cli input.wav --no-midi
"""

import argparse
import sys
from pathlib import Path
from .pipeline import run_pipeline
from .config import (
    PITCH_THRESHOLD_CENTS,
    MIN_NOTE_MS,
    MERGE_GAP_MS,
    CONFIDENCE_THRESHOLD,
    ONSET_SENSITIVITY,
)


def main():
    # 修复 Windows GBK 编码问题
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        prog="vocalpitch",
        description="从干净人声录音中提取音高、时长、BPM，输出 MIDI",
    )
    parser.add_argument(
        "input",
        type=str,
        help="输入音频文件路径 (mp3/wav/flac)",
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="输出目录 (默认与输入同目录)",
    )
    parser.add_argument(
        "--bpm",
        type=float,
        default=None,
        help="手动指定 BPM (留空 = 自动检测)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=CONFIDENCE_THRESHOLD,
        help=f"音高检测置信度阈值 (默认 {CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--pitch-threshold",
        type=float,
        default=PITCH_THRESHOLD_CENTS,
        help=f"音高切分阈值 cents (默认 {PITCH_THRESHOLD_CENTS})",
    )
    parser.add_argument(
        "--min-note",
        type=int,
        default=MIN_NOTE_MS,
        help=f"最短音符 ms (默认 {MIN_NOTE_MS})",
    )
    parser.add_argument(
        "--onset-sensitivity",
        type=float,
        default=ONSET_SENSITIVITY,
        help=f"音节起点灵敏度，0=最敏感 (默认 {ONSET_SENSITIVITY})",
    )
    parser.add_argument(
        "--merge-gap",
        type=int,
        default=MERGE_GAP_MS,
        help=f"同音高合并间隙 ms (默认 {MERGE_GAP_MS})，加大可合并断音",
    )
    parser.add_argument(
        "--no-midi",
        action="store_true",
        help="不生成 MIDI 文件",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="不生成 JSON 文件",
    )
    parser.add_argument(
        "--no-txt",
        action="store_true",
        help="不生成 TXT 报告",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"错误: 文件不存在 -- {args.input}", file=sys.stderr)
        sys.exit(1)

    print(f"VocalPitch -- analyzing: {input_path.name}")
    print(f"   params: confidence={args.confidence}, "
          f"pitch_threshold={args.pitch_threshold}, min_note={args.min_note}ms")

    result = run_pipeline(
        file_path=str(input_path),
        manual_bpm=args.bpm,
        confidence_threshold=args.confidence,
        pitch_threshold_cents=args.pitch_threshold,
        min_note_ms=args.min_note,
        onset_sensitivity=args.onset_sensitivity,
        merge_gap_ms=args.merge_gap,
        output_dir=args.output,
        generate_midi=not args.no_midi,
        generate_json=not args.no_json,
        generate_txt=not args.no_txt,
    )

    if not result.ok:
        print(f"ERROR: {'; '.join(result.errors)}", file=sys.stderr)
        sys.exit(1)

    # 输出摘要
    meta = result.metadata
    print()
    print("Analysis complete!")
    print(f"   BPM:     {meta['bpm']}"
          f"{' (manual)' if meta['bpm_manual_override'] else ' (auto)'}")
    print(f"   Notes:   {meta['notes_detected']}")
    print(f"   Duration:{meta['duration_seconds']:.1f}s")
    print(f"   Device:  {result.pitch_data.get('device', 'N/A')}")

    if result.warnings:
        print(f"   WARN:    {'; '.join(result.warnings)}")

    # 列出输出文件
    out_dir = Path(args.output) if args.output else input_path.parent
    base = input_path.stem
    files = []
    if not args.no_json:
        files.append(f"{base}_analysis.json")
    if not args.no_txt:
        files.append(f"{base}_analysis.txt")
    if not args.no_midi:
        files.append(f"{base}_vocal.mid")

    print(f"\nOutput directory: {out_dir}")
    for f in files:
        path = out_dir / f
        if path.exists():
            print(f"   [OK] {f} ({path.stat().st_size:,} bytes)")

    # 打印音符列表摘要
    if result.notes:
        print(f"\nNote list (first 10):")
        print(f"   {'#':<5} {'Time':>10} {'Note':<6} "
              f"{'Beats':>9} {'Duration':<12}")
        print(f"   {'-'*45}")
        for n in result.notes[:10]:
            onset = n["onset_seconds"]
            print(
                f"   {n['index']:<5} {onset:>9.3f}s {n['pitch_name']:<6} "
                f"{n['duration_beats']:>8.3f}  {n['duration_notation']:<12}"
            )
        if len(result.notes) > 10:
            print(f"   ... ({len(result.notes)} notes total)")

    sys.exit(0)


if __name__ == "__main__":
    main()
