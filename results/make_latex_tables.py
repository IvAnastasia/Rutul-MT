"""
Generate LaTeX tables from evaluation CSV results.
Bold the best score in each column: BLEU/chrF higher is better, CER lower is better.
Order: GPT-4o-mini before Claude everywhere.
"""

import os
import re
from typing import List, Tuple, Optional

import pandas as pd

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def get_average_row(csv_path: str) -> Optional[Tuple[float, float, float]]:
    """Read CSV and return (BLEU, chrF, CER) from the (average) row. Return None if not found."""
    path = os.path.join(RESULTS_DIR, csv_path) if not os.path.isabs(csv_path) else csv_path
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if "BLEU" not in df.columns or "chrF" not in df.columns or "CER" not in df.columns:
        return None
    # Find row where source == "(average)" or settlement == "average" or take last row
    avg = None
    if "source" in df.columns:
        avg = df[df["source"].astype(str).str.strip() == "(average)"]
    if (avg is None or len(avg) == 0) and "settlement" in df.columns:
        avg = df[df["settlement"].astype(str).str.strip().str.lower() == "average"]
    if avg is None or len(avg) == 0:
        avg = df.tail(1)
    if len(avg) == 0:
        return None
    row = avg.iloc[0]
    try:
        bleu = float(row["BLEU"])
        chrf = float(row["chrF"])
        cer = float(row["CER"])
    except (ValueError, TypeError):
        return None
    return (bleu, chrf, cer)


def get_all_dialects_two_rows(csv_path: str) -> Optional[List[Tuple[str, float, float, float]]]:
    """
    For english_all_dialects_results.csv: return two rows (label, BLEU, chrF, CER):
    (1) exact dialect match: BLEU, chrF, CER
    (2) any dialect match: BLEU_any_dialect, chrF_any_dialect, CER_any_dialect.
    Return None if file or columns missing.
    """
    path = os.path.join(RESULTS_DIR, csv_path) if not os.path.isabs(csv_path) else csv_path
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    if "settlement" not in df.columns:
        return None
    avg = df[df["settlement"].astype(str).str.strip().str.lower() == "average"]
    if len(avg) == 0:
        avg = df.tail(1)
    if len(avg) == 0:
        return None
    row = avg.iloc[0]
    out = []
    if "BLEU" in row and "chrF" in row and "CER" in row:
        try:
            out.append((
                "English $\\to$ all dialects (exact)",
                float(row["BLEU"]), float(row["chrF"]), float(row["CER"]),
            ))
        except (ValueError, TypeError):
            pass
    if "BLEU_any_dialect" in row and "chrF_any_dialect" in row and "CER_any_dialect" in row:
        try:
            out.append((
                "English $\\to$ all dialects (any)",
                float(row["BLEU_any_dialect"]), float(row["chrF_any_dialect"]), float(row["CER_any_dialect"]),
            ))
        except (ValueError, TypeError):
            pass
    return out if out else None


def filename_to_label(fname: str, style: str = "llm") -> str:
    """Convert filename (no .csv) to table row label."""
    fname = fname.replace(".csv", "").strip()
    if style == "t5":
        # english_kina_results -> English (Kina), etc.
        if fname == "english_rutul_results":
            return "English $\\to$ Rutul"
        if fname == "english_kina_results":
            return "English $\\to$ Kina"
        if fname == "english_khnov_results":
            return "English $\\to$ Khnov"
        if fname == "english_all_dialects_results":
            return "English $\\to$ all dialects"
        if fname == "myukhrek_dzhilikhur_results":
            return "Myukhrek $\\to$ Dzhilikhur (T5)"
        if fname == "rutul_dzhilikhur_results":
            return "Rutul $\\to$ Dzhilikhur (T5)"
        return fname.replace("_", " ").title()
    # LLM: gpt-4o-mini_rutul_no_context -> No context (GPT-4o-mini)
    exp_map = {
        "no_context": "no context",
        "feature_description": "feature desc.",
        "language_info": "language info",
        "top_k_context": "top-$k$ context",
        "top_k_context_feature_description": "top-$k$ + feat. desc.",
        "top_3_context": "top-3 context",
        "top_5_context": "top-$k$ context",
    }
    if fname.startswith("gpt-4o-mini_"):
        model = "GPT-4o-mini"
        rest = fname.replace("gpt-4o-mini_", "")
    elif "claude-sonnet" in fname or fname.startswith("claude"):
        model = "Claude Sonnet 4.5"
        rest = re.sub(r"claude-sonnet-4-5-20250929_", "", fname)
    else:
        model = fname.split("_")[0]
        rest = "_".join(fname.split("_")[1:])
    # rest can be rutul_no_context, rutul_dzhilikhur_no_context, myukhrek_dzhilikhur_feature_description, etc.
    for key, label in exp_map.items():
        if rest.endswith(key):
            exp = label
            dialect = rest[: -len(key)].rstrip("_").replace("_", " $\\to$ ").replace("rutul", "Rutul").replace("myukhrek", "Myukhrek").replace("dzhilikhur", "Dzhilikhur")
            if dialect and dialect != "rutul":
                return f"{exp} ({model})"
            return f"{exp} ({model})"
    # fallback
    rest = rest.replace("_", " ")
    return f"{rest} ({model})"


def build_table(
    files: List[str],
    style: str = "llm",
    order_gpt_first: bool = True,
) -> List[Tuple[str, float, float, float]]:
    """Return list of (label, BLEU, chrF, CER), ordered with GPT first if order_gpt_first."""
    rows = []
    for f in files:
        res = get_average_row(f)
        if res is None:
            continue
        bleu, chrf, cer = res
        label = filename_to_label(f, style=style)
        # For LLM tables use a cleaner label from filename
        if style == "llm" and "gpt-4o-mini" in f:
            model = "GPT-4o-mini"
        elif style == "llm" and "claude" in f:
            model = "Claude Sonnet 4.5"
        else:
            model = None
        rows.append((label, bleu, chrf, cer, f))
    # Sort: GPT first, then by filename for consistent order
    if order_gpt_first and style == "llm":
        def sort_key(item):
            label, b, c, cer, fname = item
            is_gpt = 0 if "gpt-4o-mini" in fname else 1
            exp_order = (
                "no_context", "feature_description", "language_info",
                "top_k_context", "top_k_context_feature_description",
                "top_3_context", "top_5_context",
            )
            exp_rank = next((i for i, e in enumerate(exp_order) if e in fname), 99)
            return (is_gpt, exp_rank, fname)
        rows.sort(key=sort_key)
    elif order_gpt_first and style == "t5":
        # Keep order as in files list
        pass
    # Drop fname for output
    return [(r[0], r[1], r[2], r[3]) for r in rows]


def latex_table(
    rows: List[Tuple[str, float, float, float]],
    caption: str = "",
    label: str = "tab:results",
) -> str:
    """Format rows as LaTeX table with best score in each column in bold."""
    if not rows:
        return ""
    # Best: BLEU max, chrF max, CER min
    bleus = [r[1] for r in rows]
    chrfs = [r[2] for r in rows]
    cers = [r[3] for r in rows]
    best_bleu = max(bleus)
    best_chrf = max(chrfs)
    best_cer = min(cers)

    def fmt(v: float, best: float, higher_is_better: bool) -> str:
        s = f"{v:.2f}"
        if higher_is_better and v >= best:
            return f"\\textbf{{{s}}}"
        if not higher_is_better and v <= best:
            return f"\\textbf{{{s}}}"
        return s

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        " & BLEU $\\uparrow$ & chrF $\\uparrow$ & CER $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for row_label, bleu, chrf, cer in rows:
        line = f"{row_label} & {fmt(bleu, best_bleu, True)} & {fmt(chrf, best_chrf, True)} & {fmt(cer, best_cer, False)} \\\\"
        lines.append(line)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def latex_table_best_per_group(
    rows: List[Tuple[str, float, float, float]],
    group_from_label_fn,
    caption: str = "",
    label: str = "tab:results",
) -> str:
    """Format rows as LaTeX table; bold the best value in each column within each group."""
    if not rows:
        return ""
    from collections import defaultdict
    groups: dict = defaultdict(list)
    for row_label, bleu, chrf, cer in rows:
        g = group_from_label_fn(row_label)
        groups[g].append((row_label, bleu, chrf, cer))
    # Best per group: BLEU/chrF max, CER min
    best_per_group = {}
    for g, group_rows in groups.items():
        bleus = [r[1] for r in group_rows]
        chrfs = [r[2] for r in group_rows]
        cers = [r[3] for r in group_rows]
        best_per_group[g] = (max(bleus), max(chrfs), min(cers))

    def fmt(v: float, best: float, higher_is_better: bool) -> str:
        s = f"{v:.2f}"
        if higher_is_better and v >= best:
            return f"\\textbf{{{s}}}"
        if not higher_is_better and v <= best:
            return f"\\textbf{{{s}}}"
        return s

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\begin{tabular}{lccc}",
        "\\toprule",
        " & BLEU $\\uparrow$ & chrF $\\uparrow$ & CER $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for row_label, bleu, chrf, cer in rows:
        g = group_from_label_fn(row_label)
        best_bleu, best_chrf, best_cer = best_per_group[g]
        line = f"{row_label} & {fmt(bleu, best_bleu, True)} & {fmt(chrf, best_chrf, True)} & {fmt(cer, best_cer, False)} \\\\"
        lines.append(line)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def latex_table_llm_dialect_pair_condition(
    rows: List[Tuple[str, str, str, float, float, float]],
    caption: str = "",
    label: str = "tab:results",
) -> str:
    """
    Table 4 format: rows are (pair, condition, model, bleu, chrf, cer).
    First column: dialect pair (multirow per pair). Second column: condition.
    Metric columns: "gpt / claude" in each cell; bold the better value.
    """
    if not rows:
        return ""
    from collections import defaultdict
    # Group by (pair, condition) -> { "GPT-4o-mini": (bleu, chrf, cer), "Claude Sonnet 4.5": (bleu, chrf, cer) }
    key_to_models = defaultdict(dict)
    for pair, condition, model, bleu, chrf, cer in rows:
        key = (pair, condition)
        key_to_models[key][model] = (bleu, chrf, cer)
    # Order: Rutul first, then Myukhrek; within each pair sort by condition
    pair_order = ["Rutul $\\to$ Dzhilikhur", "Myukhrek $\\to$ Dzhilikhur"]
    condition_order = [
        "no context", "feature desc.", "language info",
        "top-3 context", "top-5 context", "top-$k$ context", "top-$k$ + feat. desc.",
    ]

    def cond_rank(c: str) -> int:
        return next((i for i, x in enumerate(condition_order) if x in c or c in x), 99)

    flat = []
    for pair in pair_order:
        keys_for_pair = [(p, c) for (p, c) in key_to_models if p == pair]
        keys_for_pair.sort(key=lambda k: cond_rank(k[1]))
        for (p, condition) in keys_for_pair:
            flat.append((p, condition, key_to_models[(p, condition)]))
    if not flat:
        return ""

    def cell_fmt(gpt_val: Optional[float], claude_val: Optional[float], higher_is_better: bool) -> str:
        g_absent = gpt_val is None
        c_absent = claude_val is None
        if g_absent and c_absent:
            return "--"
        if g_absent:
            return f"-- / \\textbf{{{claude_val:.2f}}}" if claude_val is not None else "--"
        if c_absent:
            return f"\\textbf{{{gpt_val:.2f}}} / --"
        g = f"{gpt_val:.2f}"
        c = f"{claude_val:.2f}"
        if higher_is_better:
            best_g = gpt_val >= claude_val
        else:
            best_g = gpt_val <= claude_val
        if best_g:
            return f"\\textbf{{{g}}} / {c}"
        return f"{g} / \\textbf{{{c}}}"

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Dialect pair & Condition & BLEU $\\uparrow$ & chrF $\\uparrow$ & CER $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for i, (pair, condition, models) in enumerate(flat):
        gpt = models.get("GPT-4o-mini")
        claude = models.get("Claude Sonnet 4.5")
        gpt_bleu = gpt[0] if gpt else None
        gpt_chrf = gpt[1] if gpt else None
        gpt_cer = gpt[2] if gpt else None
        claude_bleu = claude[0] if claude else None
        claude_chrf = claude[1] if claude else None
        claude_cer = claude[2] if claude else None
        bleu_cell = cell_fmt(gpt_bleu, claude_bleu, True)
        chrf_cell = cell_fmt(gpt_chrf, claude_chrf, True)
        cer_cell = cell_fmt(gpt_cer, claude_cer, False)
        n_in_block = sum(1 for (p, _, _) in flat if p == pair)
        is_first_of_pair = (i == 0 or flat[i - 1][0] != pair)
        if is_first_of_pair:
            pair_cell = f"\\multirow{{{n_in_block}}}{{*}}{{{pair}}}"
        else:
            pair_cell = ""
        line = f"{pair_cell} & {condition} & {bleu_cell} & {chrf_cell} & {cer_cell} \\\\"
        lines.append(line)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def latex_table_llm_model_condition(
    rows: List[Tuple[str, float, float, float]],
    caption: str = "",
    label: str = "tab:results",
) -> str:
    """
    Format LLM table with two leading columns: Model (once per model, multirow)
    and Condition. Rows grouped by model (GPT first, then Claude). Best per model in bold.
    Expects row labels like "no context (GPT-4o-mini)" or "feature desc. (Claude Sonnet 4.5)".
    """
    if not rows:
        return ""
    from collections import defaultdict
    # Parse label -> (model, condition)
    def parse_label(lab: str) -> Tuple[str, str]:
        if " (GPT-4o-mini)" in lab:
            return "GPT-4o-mini", lab.replace(" (GPT-4o-mini)", "").strip()
        if " (Claude Sonnet 4.5)" in lab:
            return "Claude Sonnet 4.5", lab.replace(" (Claude Sonnet 4.5)", "").strip()
        return "?", lab
    # Group by model, keep (condition, bleu, chrf, cer)
    groups: dict = defaultdict(list)
    for row_label, bleu, chrf, cer in rows:
        model, condition = parse_label(row_label)
        groups[model].append((condition, bleu, chrf, cer))
    # Order: GPT first, then Claude
    model_order = ["GPT-4o-mini", "Claude Sonnet 4.5"]
    condition_order = ["no context", "feature desc.", "language info", "top-$k$ context", "top-$k$ + feat. desc."]
    def cond_rank(c):
        return next((i for i, x in enumerate(condition_order) if x in c or c in x), 99)
    # Build ordered list of (model, condition, bleu, chrf, cer)
    flat = []
    for model in model_order:
        if model not in groups:
            continue
        group_rows = groups[model]
        group_rows.sort(key=lambda r: cond_rank(r[0]))
        for condition, bleu, chrf, cer in group_rows:
            flat.append((model, condition, bleu, chrf, cer))
    if not flat:
        return ""
    # Best per model (by first column = model)
    best_per_model = {}
    for model in model_order:
        sub = [(b, c, cer) for m, cond, b, c, cer in flat if m == model]
        if sub:
            best_per_model[model] = (max(r[0] for r in sub), max(r[1] for r in sub), min(r[2] for r in sub))

    def fmt(v: float, best: float, higher_is_better: bool) -> str:
        s = f"{v:.2f}"
        if higher_is_better and v >= best:
            return f"\\textbf{{{s}}}"
        if not higher_is_better and v <= best:
            return f"\\textbf{{{s}}}"
        return s

    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Model & Condition & BLEU $\\uparrow$ & chrF $\\uparrow$ & CER $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for i, (model, condition, bleu, chrf, cer) in enumerate(flat):
        best_bleu, best_chrf, best_cer = best_per_model.get(model, (0, 0, 1))
        # First row of each model block: use \multirow
        n_in_block = sum(1 for m, *_ in flat if m == model)
        is_first_of_model = (i == 0 or flat[i - 1][0] != model)
        if is_first_of_model:
            model_cell = f"\\multirow{{{n_in_block}}}{{*}}{{GPT-4o-mini}}" if model == "GPT-4o-mini" else f"\\multirow{{{n_in_block}}}{{*}}{{Claude Sonnet 4.5}}"
        else:
            model_cell = ""
        line = f"{model_cell} & {condition} & {fmt(bleu, best_bleu, True)} & {fmt(chrf, best_chrf, True)} & {fmt(cer, best_cer, False)} \\\\"
        lines.append(line)
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if caption:
        lines.append(f"\\caption{{{caption}}}")
    if label:
        lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def main():
    # Table 1: T5 English→Rutul only (single-dialect + all-dialects in two settings)
    table1_files = [
        "english_rutul_results.csv",
        "english_kina_results.csv",
        "english_khnov_results.csv",
    ]
    rows1 = build_table(table1_files, style="t5", order_gpt_first=False)
    t1_labels = {
        "English $\\to$ Rutul": "English $\\to$ Rutul",
        "English $\\to$ Kina": "English $\\to$ Kina",
        "English $\\to$ Khnov": "English $\\to$ Khnov",
    }
    rows1 = [(t1_labels.get(r[0], r[0]), r[1], r[2], r[3]) for r in rows1]
    # Add two rows for English → all dialects (exact vs any)
    all_dialects_rows = get_all_dialects_two_rows("english_all_dialects_results.csv")
    if all_dialects_rows:
        rows1.extend(all_dialects_rows)

    # Table 2: T5 dialect→dialect only
    table2_t5_files = [
        "myukhrek_dzhilikhur_results.csv",
        "rutul_dzhilikhur_results.csv",
    ]
    rows2_t5 = build_table(table2_t5_files, style="t5", order_gpt_first=False)
    t2_t5_labels = {
        "Myukhrek $\\to$ Dzhilikhur (T5)": "Myukhrek $\\to$ Dzhilikhur (T5)",
        "Rutul $\\to$ Dzhilikhur (T5)": "Rutul $\\to$ Dzhilikhur (T5)",
    }
    rows2_t5 = [(t2_t5_labels.get(r[0], r[0]), r[1], r[2], r[3]) for r in rows2_t5]

    # Table 3: LLM English→Rutul (one settlement)
    table3_files = [
        "gpt-4o-mini_rutul_no_context.csv",
        "gpt-4o-mini_rutul_feature_description.csv",
        "gpt-4o-mini_rutul_language_info.csv",
        "gpt-4o-mini_rutul_top_k_context.csv",
        "gpt-4o-mini_rutul_top_k_context_feature_description.csv",
        "claude-sonnet-4-5-20250929_rutul_no_context.csv",
        "claude-sonnet-4-5-20250929_rutul_feature_description.csv",
        "claude-sonnet-4-5-20250929_rutul_language_info.csv",
        "claude-sonnet-4-5-20250929_rutul_top_k_context.csv",
        "claude-sonnet-4-5-20250929_rutul_top_k_context_feature_description.csv",
    ]
    def label_llm_rutul(fname: str) -> str:
        f = fname.replace(".csv", "")
        exp = "no context"
        if "feature_description" in f and "top_k" not in f:
            exp = "feature desc."
        elif "language_info" in f:
            exp = "language info"
        elif "top_k_context_feature_description" in f:
            exp = "top-$k$ + feat. desc."
        elif "top_k_context" in f:
            exp = "top-$k$ context"
        if "gpt-4o-mini" in f:
            return f"{exp} (GPT-4o-mini)"
        return f"{exp} (Claude Sonnet 4.5)"
    rows3 = []
    for f in table3_files:
        res = get_average_row(f)
        if res is None:
            continue
        rows3.append((label_llm_rutul(f), res[0], res[1], res[2]))
    exp_order = ["no context", "feature desc.", "language info", "top-$k$ context", "top-$k$ + feat. desc."]
    def key_llm(r):
        is_gpt = 0 if "GPT-4o-mini" in r[0] else 1
        exp_rank = next((i for i, e in enumerate(exp_order) if e in r[0]), 99)
        return (is_gpt, exp_rank)
    rows3.sort(key=key_llm)

    # Table 4: LLM dialect→dialect (Rutul→Dzhilikhur and Myukhrek→Dzhilikhur)
    table4_files = [
        "gpt-4o-mini_rutul_dzhilikhur_no_context.csv",
        "gpt-4o-mini_rutul_dzhilikhur_feature_description.csv",
        "gpt-4o-mini_rutul_dzhilikhur_language_info.csv",
        "gpt-4o-mini_rutul_dzhilikhur_top_3_context.csv",
        "gpt-4o-mini_rutul_dzhilikhur_top_5_context.csv",
        "gpt-4o-mini_rutul_dzhilikhur_feature_description_top_k_context.csv",
        "gpt-4o-mini_myukhrek_dzhilikhur_no_context.csv",
        "gpt-4o-mini_myukhrek_dzhilikhur_feature_description.csv",
        "gpt-4o-mini_myukhrek_dzhilikhur_language_info.csv",
        "gpt-4o-mini_myukhrek_dzhilikhur_top_k_context.csv",
        "gpt-4o-mini_myukhrek_dzhilikhur_feature_description_top_k_context.csv",
        "claude-sonnet-4-5-20250929_rutul_dzhilikhur_no_context.csv",
        "claude-sonnet-4-5-20250929_rutul_dzhilikhur_feature_description.csv",
        "claude-sonnet-4-5-20250929_rutul_dzhilikhur_language_info.csv",
        "claude-sonnet-4-5-20250929_rutul_dzhilikhur_top_k_context.csv",
        "claude-sonnet-4-5-20250929_rutul_dzhilikhur_top_k_context_feature_description.csv",
        "claude-sonnet-4-5-20250929_myukhrek_dzhilikhur_no_context.csv",
        "claude-sonnet-4-5-20250929_myukhrek_dzhilikhur_feature_description.csv",
        "claude-sonnet-4-5-20250929_myukhrek_dzhilikhur_language_info.csv",
        "claude-sonnet-4-5-20250929_myukhrek_dzhilikhur_top_k_context.csv",
        "claude-sonnet-4-5-20250929_myukhrek_dzhilikhur_feature_description_top_k_context.csv",
    ]
    rows4_raw = []
    for f in table4_files:
        res = get_average_row(f)
        if res is None:
            continue
        fname = f.replace(".csv", "")
        if "gpt-4o-mini" in fname:
            model = "GPT-4o-mini"
        else:
            model = "Claude Sonnet 4.5"
        if "rutul_dzhilikhur" in fname:
            pair = "Rutul $\\to$ Dzhilikhur"
        else:
            pair = "Myukhrek $\\to$ Dzhilikhur"
        exp = "no context"
        if "feature_description" in fname and "top_k" not in fname:
            exp = "feature desc."
        elif "language_info" in fname:
            exp = "language info"
        elif "top_k_context_feature_description" in fname or "feature_description_top_k_context" in fname:
            exp = "top-$k$ + feat. desc."
        elif "top_3_context" in fname:
            exp = "top-3 context"
        elif "top_5_context" in fname:
            exp = "top-5 context"
        elif "top_k_context" in fname:
            exp = "top-$k$ context"
        rows4_raw.append((pair, exp, model, res[0], res[1], res[2]))

    # Output
    out_dir = RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    latex1 = latex_table(rows1, caption="T5 English $\\to$ Rutul (train/val/test). BLEU and chrF $\\uparrow$; CER $\\downarrow$. Best in bold.", label="tab:t5_english_rutul")
    latex2_t5 = latex_table(rows2_t5, caption="T5 dialect $\\to$ dialect (train/val/test). Best in bold.", label="tab:t5_dialect")
    # Table 3: Model (first col) + Condition (second col); best per model in bold
    latex3 = latex_table_llm_model_condition(
        rows3,
        caption="LLM English $\\to$ Rutul. Best per model in bold.",
        label="tab:llm_rutul",
    )
    latex4 = latex_table_llm_dialect_pair_condition(
        rows4_raw,
        caption="LLM dialect $\\to$ dialect. GPT / Claude per cell; better value in bold.",
        label="tab:llm_dialect",
    )

    out_path = os.path.join(out_dir, "results_tables.tex")
    with open(out_path, "w") as f:
        f.write("% Table 1: T5 English→Rutul (single + all dialects, two settings)\n\n")
        f.write(latex1)
        f.write("\n\n% Table 2: T5 dialect→dialect\n\n")
        f.write(latex2_t5)
        f.write("\n\n% Table 3: LLM English→Rutul (requires \\usepackage{multirow})\n\n")
        f.write(latex3)
        f.write("\n\n% Table 4: LLM dialect→dialect (requires \\usepackage{multirow})\n\n")
        f.write(latex4)
    print(f"Wrote {out_path}")

    # Also print to stdout
    print("\n" + "=" * 60 + "\nTable 1 (T5 English→Rutul)\n" + "=" * 60)
    print(latex1)
    print("\n" + "=" * 60 + "\nTable 2 (T5 dialect→dialect)\n" + "=" * 60)
    print(latex2_t5)
    print("\n" + "=" * 60 + "\nTable 3 (LLM English→Rutul)\n" + "=" * 60)
    print(latex3)
    print("\n" + "=" * 60 + "\nTable 4 (LLM dialect→dialect)\n" + "=" * 60)
    print(latex4)


if __name__ == "__main__":
    main()
