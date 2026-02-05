"""
Translation preparation for rutul_data_ready_to_translate.csv.

0. Split rows by ; or | when BOTH stimuli and target contain the same delimiter.
   Trim leading/trailing spaces. Align ending punctuation: target gets same . ? ! as stimuli (or none).

1. Clean source column (strip, normalize empty).

2. If stimuli has pattern like ' word' //...// or 'word' //...//:
   set stimuli to the quoted gloss (content inside ''), delete //...// and extra spaces; add gloss to source.
   Use feature_lexeme only when stimuli contains '' (quotes).

3. If feature_lexeme (or stimuli) has pattern 'gloss' /phonetic/ and stimuli contains '':
   extract the quoted gloss and add to source.

4. LLM translation is in a separate script: translate_with_llm.py
"""

import argparse
import re
import pandas as pd


# Quote and bracket patterns (curly/smart quotes and straight)
QUOTE_CHARS = "'\u2018\u2019\u201c\u201d\""
RE_QUOTED = re.compile(r"[" + QUOTE_CHARS + r"]([^" + QUOTE_CHARS + r"]*)[" + QUOTE_CHARS + r"]")
RE_DOUBLE_SLASH = re.compile(r"//([^/]+)//")   # //content//
RE_SLASH = re.compile(r"/([^/]+)/")             # /content/ (non-greedy, first match)
RE_ENDING_PUNCT = re.compile(r"[.?!]+$")


def strip_leading_space(s: str) -> str:
    if not isinstance(s, str) or pd.isna(s):
        return s
    return s.strip()


def get_ending_punctuation(s: str) -> str:
    """Return trailing . ? ! or empty string."""
    if not s or pd.isna(s):
        return ""
    m = RE_ENDING_PUNCT.search(s.strip())
    return m.group(0) if m else ""


def align_punctuation(stimuli: str, target: str) -> str:
    """Make target end with the same sentence-ending punctuation as stimuli (. ? !)."""
    if not isinstance(target, str) or pd.isna(target):
        return target
    target = target.strip()
    want = get_ending_punctuation(stimuli) if isinstance(stimuli, str) else ""
    # Remove existing trailing . ? ! from target
    target_clean = RE_ENDING_PUNCT.sub("", target).strip()
    return target_clean + want if want else target_clean


def step0_split_and_align(df: pd.DataFrame) -> pd.DataFrame:
    # Split by ; or | when BOTH stimuli and target contain the same delimiter
    out = []
    for _, row in df.iterrows():
        s = str(row["stimuli"]).strip() if pd.notna(row["stimuli"]) else ""
        t = str(row["target"]).strip() if pd.notna(row["target"]) else ""
        # Choose delimiter: prefer ; if both have it, else |
        delim = None
        if ";" in s and ";" in t:
            delim = ";"
        elif "|" in s and "|" in t:
            delim = "|"
        if delim is not None:
            s_parts = [p.strip() for p in s.split(delim) if p.strip()]
            t_parts = [p.strip() for p in t.split(delim) if p.strip()]
            n = min(len(s_parts), len(t_parts))
            if n > 0:
                for i in range(n):
                    r = row.to_dict()
                    r["stimuli"] = s_parts[i]
                    r["target"] = align_punctuation(s_parts[i], t_parts[i])
                    out.append(r)
                continue
        # No split: still trim and align
        r = row.to_dict()
        r["stimuli"] = strip_leading_space(r["stimuli"])
        r["target"] = strip_leading_space(r["target"])
        r["target"] = align_punctuation(r["stimuli"], r["target"])
        out.append(r)
    df = pd.DataFrame(out)
    # Trim all string columns that we care about
    for col in ["stimuli", "source", "target"]:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
    return df


def step1_clean_source(df: pd.DataFrame) -> pd.DataFrame:
    if "source" not in df.columns:
        return df
    df["source"] = df["source"].apply(
        lambda x: (x.strip() if isinstance(x, str) else "") or ""
    )
    return df


def extract_quoted(s: str) -> str:
    """Return first quoted substring (between ' or " or curly quotes), stripped."""
    if not s or pd.isna(s):
        return ""
    m = RE_QUOTED.search(s)
    return m.group(1).strip() if m else ""


def extract_double_slash(s: str) -> str:
    """Return content of first //...//, stripped."""
    if not s or pd.isna(s):
        return ""
    m = RE_DOUBLE_SLASH.search(s)
    return m.group(1).strip() if m else ""


def has_quotes(s: str) -> bool:
    """True if string contains any quote character (' or " or curly)."""
    if not s or pd.isna(s):
        return False
    return any(q in str(s) for q in QUOTE_CHARS)


def step2_stimuli_brackets_and_source(df: pd.DataFrame) -> pd.DataFrame:
    """
    If stimuli has ' gloss' //rutul//: set stimuli = quoted gloss (content inside ''), delete //...// and extra spaces; add gloss to source.
    Use feature_lexeme only when stimuli contains '' (quotes).
    """
    for idx in df.index:
        stim = df.at[idx, "stimuli"]
        src = df.at[idx, "source"]
        if pd.isna(src):
            src = ""
        stim = str(stim) if pd.notna(stim) else ""
        lex = str(df.at[idx, "feature_lexeme"]) if pd.notna(df.at[idx, "feature_lexeme"]) else ""
        # Pattern ' gloss' //...// or 'word' //...//: use the quoted part for stimuli (not //...//)
        gloss = extract_quoted(stim)
        if extract_double_slash(stim) and gloss:
            # Leave only what is inside quotes: stimuli = gloss; add to source
            df.at[idx, "stimuli"] = gloss
            src = (src + " " + gloss).strip() if src else gloss
            df.at[idx, "source"] = src
        elif has_quotes(stim):
            # No //...// but stimuli has '': use feature_lexeme gloss only when '' present
            gloss_lex = extract_quoted(lex)
            if gloss_lex:
                src = (src + " " + gloss_lex).strip() if src else gloss_lex
                df.at[idx, "source"] = src
    return df


def step3_lexeme_gloss_to_source(df: pd.DataFrame) -> pd.DataFrame:
    """
    If feature_lexeme or stimuli has 'gloss' /phonetic/: add gloss to source.
    Use feature_lexeme only when stimuli contains '' (quotes).
    """
    for idx in df.index:
        src = df.at[idx, "source"]
        if pd.isna(src):
            src = ""
        if src.strip():
            continue  # already have source
        stim = str(df.at[idx, "stimuli"]) if pd.notna(df.at[idx, "stimuli"]) else ""
        lex = str(df.at[idx, "feature_lexeme"]) if pd.notna(df.at[idx, "feature_lexeme"]) else ""
        # Use feature_lexeme only when stimuli has quotes
        if has_quotes(stim) and lex:
            gloss = extract_quoted(lex)
            if gloss:
                df.at[idx, "source"] = gloss
                continue
        # Else try gloss from stimuli (e.g. 'tasting musty' /.../)
        if has_quotes(stim):
            gloss = extract_quoted(stim)
            if gloss:
                df.at[idx, "source"] = gloss
    return df


def main():
    parser = argparse.ArgumentParser(description="Translation prep for Rutul data")
    parser.add_argument("--input", default="rutul_data_ready_to_translate.csv", help="Input CSV")
    parser.add_argument("--output", default="rutul_data_translated.csv", help="Output CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    # Drop fully empty trailing column if present
    if df.columns[-1].startswith("Unnamed"):
        df = df.drop(columns=[df.columns[-1]], errors="ignore")

    df = step0_split_and_align(df)
    df = step1_clean_source(df)
    df = step2_stimuli_brackets_and_source(df)
    df = step3_lexeme_gloss_to_source(df)

    df.to_csv(args.output, index=False)
    print(f"Saved {len(df)} rows to {args.output}")
    return df


if __name__ == "__main__":
    main()
