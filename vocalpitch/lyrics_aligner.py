"""歌词对齐引擎

核心逻辑:
1. 自动检测乐句边界 (音符间长间隙 > PHRASE_GAP_MS)
2. 歌词按行拆分，每行对应一个乐句
3. 行内空格拆分 → 一字一音
4. 字数不匹配时智能分配: 多则合并短音，少则拆分长音
"""

from copy import deepcopy
from .config import PHRASE_GAP_MS


def split_into_phrases(
    notes: list[dict],
    phrase_gap_ms: float = None,
) -> list[list[dict]]:
    if phrase_gap_ms is None:
        phrase_gap_ms = PHRASE_GAP_MS
    """将音符列表按乐句边界分组

    边界判定: 相邻有声音符之间的间隙 > phrase_gap_ms → 新乐句

    Returns:
        [[note, note, ...], [note, ...], ...]  每个子列表是一个乐句
    """
    if not notes:
        return []

    phrases = []
    current_phrase = []

    for i, note in enumerate(notes):
        if not note.get("is_voiced", False):
            continue  # N/A 音符不参与乐句分组

        if current_phrase:
            gap = note["onset_seconds"] - current_phrase[-1]["offset_seconds"]
            if gap > phrase_gap_ms / 1000.0:
                phrases.append(current_phrase)
                current_phrase = []

        current_phrase.append(note)

    if current_phrase:
        phrases.append(current_phrase)

    return phrases


def parse_lyrics_lines(lyrics_text: str) -> list[list[str]]:
    """解析多行歌词文本

    每行 → 一个乐句
    行内按空格/逗号拆分 → 音节列表
    空行 → 强制分句标记 (产生一个空音节列表)

    Examples:
        "一闪一闪 亮晶晶" → [["一","闪","一","闪","亮","晶","晶"]]
        "do re mi\\nfa so la" → [["do","re","mi"], ["fa","so","la"]]
        "第一句\\n\\n第三句" → [["第","一","句"], [], ["第","三","句"]]
    """
    lines = lyrics_text.strip().split("\n")
    result = []
    for line in lines:
        line = line.strip()
        if not line:
            result.append([])  # 空行 = 强制乐句边界
            continue
        # 拆分: 空格 or 逗号 (中文逗号也支持)
        words = line.replace("，", " ").replace(",", " ").split()
        words = [w.strip() for w in words if w.strip()]
        result.append(words)
    return result


def align_lyrics_to_phrases(
    phrases: list[list[dict]],
    lyric_lines: list[list[str]],
) -> list[dict]:
    """将歌词按乐句对齐

    Args:
        phrases: 音符分句结果, [[note, note], [note, ...]]
        lyric_lines: 歌词分句结果, [["一","闪"], ["亮","晶","晶"]]

    Returns:
        [
          {"phrase_idx": 0, "notes": [...], "lyrics": [...], "ok": True/False, "warning": ""},
          ...
        ]

    对齐规则:
    - 非空歌词行按顺序匹配非空乐句
    - 空歌词行强制在当前位置插乐句边界
    - 字数不匹配时智能分配
    """
    # 过滤掉空乐句，过滤掉空歌词行（但空歌词行作为分隔标记使用）
    non_empty_phrases = [p for p in phrases if p]
    non_empty_lyrics = [l for l in lyric_lines if l]

    results = []

    # 先处理有歌词的行
    for line_idx, lyrics in enumerate(non_empty_lyrics):
        if line_idx >= len(non_empty_phrases):
            # 歌词行比乐句多 → 最后一句没对应音符
            results.append({
                "phrase_idx": line_idx,
                "notes": [],
                "lyrics": lyrics,
                "ok": False,
                "warning": f"第{line_idx+1}行: 有{len(lyrics)}个字但没有对应的音符了",
            })
            continue

        notes = non_empty_phrases[line_idx]
        results.append(_align_one_phrase(notes, lyrics, line_idx))

    # 剩余的乐句（没有对应歌词行）
    for phrase_idx in range(len(non_empty_lyrics), len(non_empty_phrases)):
        notes = non_empty_phrases[phrase_idx]
        results.append({
            "phrase_idx": phrase_idx,
            "notes": notes,
            "lyrics": [],
            "ok": False,
            "warning": f"乐句{phrase_idx+1}: 有{len(notes)}个音符但没有歌词",
        })

    return results


def _align_one_phrase(
    notes: list[dict],
    lyrics: list[str],
    phrase_idx: int,
) -> dict:
    """对齐一个乐句内的歌词和音符

    一音一字为主，字数不匹配时:
    - 字数多: 合并最短的相邻音符腾出位置
    - 字数少: 拆分最长音符给多余的字
    """
    n_notes = len(notes)
    n_lyrics = len(lyrics)

    if n_notes == n_lyrics:
        return {
            "phrase_idx": phrase_idx,
            "notes": notes,
            "lyrics": lyrics,
            "ok": True,
            "warning": "",
        }

    if n_lyrics > n_notes:
        # 字数多 → 需要合并音符
        return _merge_notes_for_lyrics(notes, lyrics, phrase_idx)
    else:
        # 字数少 → 需要拆分音符
        return _split_notes_for_lyrics(notes, lyrics, phrase_idx)


def _merge_notes_for_lyrics(
    notes: list[dict],
    lyrics: list[str],
    phrase_idx: int,
) -> dict:
    """字数多于音符数 → 合并最短的相邻音符来匹配字数"""
    merged = deepcopy(notes)
    excess = len(lyrics) - len(notes)

    for _ in range(excess):
        if len(merged) < 2:
            break
        # 找时长最短的相邻对，合并它们
        best = 0
        best_dur = float("inf")
        for i in range(len(merged) - 1):
            dur = merged[i]["duration_seconds"] + merged[i + 1]["duration_seconds"]
            if dur < best_dur:
                best_dur = dur
                best = i

        # 合并 best 和 best+1
        a, b = merged[best], merged[best + 1]
        a["offset_seconds"] = b["offset_seconds"]
        a["duration_seconds"] = a["offset_seconds"] - a["onset_seconds"]
        merged.pop(best + 1)

    return {
        "phrase_idx": phrase_idx,
        "notes": merged,
        "lyrics": lyrics,
        "ok": len(merged) == len(lyrics),
        "warning": (
            f"乐句{phrase_idx+1}: 字数({len(lyrics)}) > 音符数({len(notes)}), "
            f"已合并{excess}个音符" + ("" if len(merged) == len(lyrics) else " (未完全匹配)")
        ),
    }


def _split_notes_for_lyrics(
    notes: list[dict],
    lyrics: list[str],
    phrase_idx: int,
) -> dict:
    """字数少于音符数 → 拆分最长音符来匹配字数"""
    split = deepcopy(notes)
    deficit = len(notes) - len(lyrics)

    for _ in range(deficit):
        if len(split) >= len(lyrics):
            break
        # 找时长最长的音符拆分
        best = max(range(len(split)), key=lambda i: split[i]["duration_seconds"])
        note = split[best]
        mid = (note["onset_seconds"] + note["offset_seconds"]) / 2

        # 拆成两半
        second = deepcopy(note)
        note["offset_seconds"] = mid
        note["duration_seconds"] = mid - note["onset_seconds"]
        second["onset_seconds"] = mid
        second["duration_seconds"] = second["offset_seconds"] - mid
        split.insert(best + 1, second)

    return {
        "phrase_idx": phrase_idx,
        "notes": split,
        "lyrics": lyrics,
        "ok": len(split) == len(lyrics),
        "warning": (
            f"乐句{phrase_idx+1}: 字数({len(lyrics)}) < 音符数({len(notes)}), "
            f"已拆分{deficit}个音符" + ("" if len(split) == len(lyrics) else " (未完全匹配)")
        ),
    }


def build_lyric_list(
    phrases: list[list[dict]],
    lyric_lines: list[list[str]],
) -> tuple[list[str] | None, list[dict] | None, str]:
    """构建最终的歌词列表 + 修改后的音符 + 对齐报告

    Returns:
        (lyrics_list, modified_notes, report):
        - lyrics_list: 与修改后 notes 一一对应的平铺歌词
        - modified_notes: 经过合并/拆分后的音符列表（用于 MIDI）
        - report: 人类可读的对齐结果说明
    """
    aligned = align_lyrics_to_phrases(phrases, lyric_lines)

    flat_lyrics = []
    modified_notes = []
    report_lines = []

    for entry in aligned:
        lyrics = entry["lyrics"]
        notes = entry["notes"]  # 可能已被合并/拆分修改
        n = entry["phrase_idx"] + 1

        if not lyrics:
            modified_notes.extend(notes)
            if notes:
                report_lines.append(f"乐句{n}: {len(notes)}个音符 [无歌词]")
            continue

        if entry["ok"]:
            flat_lyrics.extend(lyrics)
            modified_notes.extend(notes)
            report_lines.append(f"乐句{n}: {len(lyrics)}字 -> {len(notes)}音 [OK]")
        else:
            flat_lyrics.extend(lyrics)
            modified_notes.extend(notes)
            report_lines.append(f"乐句{n}: {len(lyrics)}字 -> {len(notes)}音 [WARN] {entry['warning']}")

    if not flat_lyrics:
        return None, None, ""

    return flat_lyrics, modified_notes, "\n".join(report_lines)
