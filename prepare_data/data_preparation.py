"""
Data preparation for rutul_data.csv:
- Filter out rows where value is NO DATA or OTHER
- Filter out rows where target is '-', '—', empty, or 'nan'
- In stimuli: remove content inside (), {}, [] and the brackets
- If exactly two _ in stimuli, replace stimuli with the text between first and second _
- If stimuli has >1 '.' and target has same number of ';' as '.' in stimuli, split into one row per (stimuli_part, target_part)
- If exactly 2 dots in stimuli, exactly 1 dot in target, and the two target parts are very similar (Levenshtein): split into two rows (same stimuli, target = part1 or part2)
- If ',' not in stimuli and ',' in target: split target by ',' into separate rows (other fields unchanged)
- If ';' not in stimuli and ';' in target: split target by ';' into separate rows (other fields unchanged)
- In target: remove 'OK' and collapse extra spaces
- Drop row if target starts with '*' and contains no ';' or ','
- If 1–3 slashes in target: words around each "/" — if Levenshtein between them is small, split into rows
  (one row per variant: replace "w1/w2" with w1 or w2 in place). If any pair has large distance, split
  target by "/" into separate rows (each part becomes one row).
"""

import re
import itertools
import pandas as pd


def _levenshtein(a: str, b: str) -> int:
    """Levenshtein edit distance between two strings."""
    a, b = str(a), str(b)
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    # dp[i][j] = distance between a[:i] and b[:j]
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i]
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[m]


def _levenshtein_small(a: str, b: str, max_abs: int = 2, max_ratio: float = 0.4) -> bool:
    """True if Levenshtein distance is considered small (words are similar)."""
    d = _levenshtein(a, b)
    if d <= max_abs:
        return True
    m = max(len(a), len(b), 1)
    return (d / m) <= max_ratio


def remove_bracketed(s: str) -> str:
    """Remove anything inside (), {}, [] and the brackets themselves."""
    if not isinstance(s, str) or pd.isna(s):
        return s
    for left, right in [("(", ")"), ("[", "]"), ("{", "}")]:
        s = re.sub(re.escape(left) + r"[^" + re.escape(left + right) + r"]*" + re.escape(right), "", s)
    return s


def replace_underscore_content(s: str) -> str:
    """If _ appears (at least) twice, replace the whole string with content between first and second _."""
    if not isinstance(s, str) or pd.isna(s):
        return s
    underscores = [i for i, c in enumerate(s) if c == "_"]
    if len(underscores) >= 2:
        return s[underscores[0] + 1 : underscores[1]].strip()
    return s


def is_bad_target(t) -> bool:
    """True if target should cause the row to be dropped: whole target or any segment (split by ;) is -, —, empty, or 'nan'."""
    if pd.isna(t):
        return True
    s = str(t).strip()
    if not s:
        return True
    if s.lower() == "nan":
        return True
    if s in ("-", "—", "–"):
        return True
    for part in s.split(";"):
        p = part.strip()
        if not p or p.lower() == "nan" or p in ("-", "—", "–"):
            return True
    return False


def clean_stimuli_fields(val):
    """Apply bracket removal and _..._ replacement to a string (used for stimuli)."""
    if not isinstance(val, str) and pd.isna(val):
        return val
    s = str(val)
    s = remove_bracketed(s)
    s = replace_underscore_content(s)
    return s


def clean_target_ok_and_spaces(t) -> str:
    """Remove 'OK' (as whole word) and collapse extra spaces in target."""
    if pd.isna(t):
        return t
    s = str(t).strip()
    s = re.sub(r"\bOK\b", "", s, flags=re.IGNORECASE)
    return " ".join(s.split())


def should_drop_asterisk_only_target(t) -> bool:
    """True if target starts with * and has no ; or , — drop such rows."""
    if pd.isna(t):
        return False
    s = str(t).strip()
    if not s.startswith("*"):
        return False
    return ";" not in s and "," not in s


# Pattern: word [spaces] / [spaces] word
_SLASH_WORDS = re.compile(r"(\S+)\s*/\s*(\S+)")


def _expand_target_by_slash(t: str) -> list[str]:
    """
    If target has 1–3 slashes between words: when all word-pairs have small Levenshtein,
    return one string per variant (each variant picks word-before or word-after at each slash).
    When any pair has large distance, return list of parts from splitting by /.
    Otherwise (no slashes or >3) return [t].
    """
    if not t or pd.isna(t):
        return [t] if t is not None else []
    t = str(t).strip()
    parts_by_slash = t.split("/")
    n_slashes = len(parts_by_slash) - 1
    if n_slashes == 0:
        return [t]
    if n_slashes > 3:
        # same as “large distance”: split by /
        return [p.strip() for p in parts_by_slash if p.strip()]

    matches = list(_SLASH_WORDS.finditer(t))
    if len(matches) != n_slashes:
        # ambiguous slashes (e.g. / inside a token); split by /
        return [p.strip() for p in parts_by_slash if p.strip()]

    pairs = []
    all_small = True
    for m in matches:
        w_before, w_after = m.group(1), m.group(2)
        small = _levenshtein_small(w_before, w_after)
        pairs.append((w_before, w_after, m.start(), m.end(), small))
        if not small:
            all_small = False

    if not all_small:
        return [p.strip() for p in parts_by_slash if p.strip()]

    # all small: one output per combination of (before, after) at each slash
    out = []
    for bits in itertools.product([0, 1], repeat=len(pairs)):
        # replace from right to left so spans stay valid
        segs = sorted(range(len(pairs)), reverse=True)
        text = t
        for i in segs:
            w_before, w_after, start, end, _ = pairs[i]
            choice = w_before if bits[i] == 0 else w_after
            text = text[:start] + choice + text[end:]
        out.append(" ".join(text.split()))  # normalize spaces
    return out


def main():
    input_path = "verb_2025-23-08.csv"
    output_path = "verb_2025-23-08_cleaned.csv"

    df = pd.read_csv(input_path)

    # 1) Filter value: drop NO DATA, OTHER
    df = df[~df["value"].astype(str).str.strip().str.upper().isin(("NO DATA", "OTHER"))]

    # 2) Filter target: drop if -, —, empty, 'nan'
    df = df[~df["target"].apply(is_bad_target)]

    # 3) In stimuli column: remove bracket content, then apply _..._ rule
    df["stimuli"] = df["stimuli"].apply(clean_stimuli_fields)

    # 4) In target: remove 'OK' and extra spaces
    df["target"] = df["target"].apply(clean_target_ok_and_spaces)

    # 5) Split by . and ; when counts match
    def should_split_row(row):
        s = str(row["stimuli"]) if pd.notna(row["stimuli"]) else ""
        t = str(row["target"]) if pd.notna(row["target"]) else ""
        n_dots = s.count(".")
        n_semicolons = t.count(";")
        return n_dots > 1 and n_dots == n_semicolons

    split_mask = df.apply(should_split_row, axis=1)
    rows_unchanged = df[~split_mask].copy()
    to_split = df[split_mask].copy()

    expanded = []
    for _, row in to_split.iterrows():
        s = str(row["stimuli"])
        t = str(row["target"])
        stimuli_parts = [p.strip() for p in s.split(".")]
        target_parts = [p.strip() for p in t.split(";")]
        if len(stimuli_parts) != len(target_parts):
            expanded.append(row.to_dict())
            continue
        for sp, tp in zip(stimuli_parts, target_parts):
            new_row = row.to_dict()
            new_row["stimuli"] = sp
            new_row["target"] = tp
            expanded.append(new_row)

    if expanded:
        df_split = pd.DataFrame(expanded)
        df = pd.concat([rows_unchanged, df_split], ignore_index=True)
    else:
        df = rows_unchanged

    # 5b) If exactly 2 dots in stimuli, exactly 1 dot in target, and the two target parts are very similar → split into two rows
    out_rows = []
    for _, row in df.iterrows():
        s = str(row["stimuli"]).strip() if pd.notna(row["stimuli"]) else ""
        t = str(row["target"]).strip() if pd.notna(row["target"]) else ""
        n_dots_s, n_dots_t = s.count("."), t.count(".")
        if n_dots_s == 2 and n_dots_t == 1:
            parts = [p.strip() for p in t.split(".", 1) if p.strip()]
            if len(parts) == 2 and _levenshtein_small(parts[0], parts[1]):
                for part in parts:
                    r = row.to_dict()
                    r["target"] = part
                    out_rows.append(r)
                continue
        out_rows.append(row.to_dict())
    df = pd.DataFrame(out_rows)

    # 6) If ',' not in stimuli and ',' in target: split target by ',' into separate rows
    # 7) If ';' not in stimuli and ';' in target: split target by ';' into separate rows
    out_rows = []
    for _, row in df.iterrows():
        s = str(row["stimuli"]) if pd.notna(row["stimuli"]) else ""
        t = str(row["target"]).strip() if pd.notna(row["target"]) else ""
        if "," not in s and "," in t:
            for part in (p.strip() for p in t.split(",") if p.strip()):
                r = row.to_dict()
                r["target"] = part
                out_rows.append(r)
        elif ";" not in s and ";" in t:
            for part in (p.strip() for p in t.split(";") if p.strip()):
                r = row.to_dict()
                r["target"] = part
                out_rows.append(r)
        else:
            out_rows.append(row.to_dict())
    df = pd.DataFrame(out_rows)

    # 8) Drop rows where target starts with * and has no ; or ,
    df = df[~df["target"].apply(should_drop_asterisk_only_target)]

    # 9) Slash handling: 1–3 slashes in target → expand by variants or split by /
    out_rows = []
    for _, row in df.iterrows():
        t = row["target"]
        expanded = _expand_target_by_slash(t)
        for new_target in expanded:
            r = row.to_dict()
            r["target"] = new_target
            out_rows.append(r)
    df = pd.DataFrame(out_rows)

    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} rows to {output_path}")
    return df


def _assert_slash_expansion_examples():
    """Sanity-check: šud kantʼikʷan/kantʼikan → two rows with šud kantʼikʷan and šud kantʼikan."""
    out = _expand_target_by_slash("šud kantʼikʷan/kantʼikan")
    assert out == ["šud kantʼikʷan", "šud kantʼikan"], (
        f"Expected ['šud kantʼikʷan', 'šud kantʼikan'], got {out}"
    )


if __name__ == "__main__":
    _assert_slash_expansion_examples()
    main()
