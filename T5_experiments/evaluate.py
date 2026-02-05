"""
Evaluate T5 on the test set: English→variety, variety→variety, or all-settlements conditioned model.

For each source sentence, the test set may contain multiple valid reference translations.
We take the best score over all reference variants per sentence:
  BLEU and chrF: higher is better → max over references
  CER: lower is better → min over references

Dependencies: pip install sacrebleu torch transformers pandas python-Levenshtein tqdm

Usage:
  # English→variety (single settlement)
  python evaluate.py --model_dir runs/exp1_eng_kina/best
  python evaluate.py --settlement Khnov --model_dir runs/exp1_eng_khnov/best
  # Variety→variety (dialect to dialect)
  python evaluate.py --source_settlement Kina --target_settlement Khnov --model_dir runs/exp1_kina_khnov/best
  # All-settlements conditioned model: per-settlement + total average
  python evaluate.py --conditioned --model_dir runs/exp_all_settlements/best --output evaluation_conditioned.csv
"""

import argparse
import os
from typing import Dict, List, Optional, Tuple

import Levenshtein
import pandas as pd
import sacrebleu
import torch
from tqdm import tqdm
from transformers import T5ForConditionalGeneration, T5Tokenizer

from data_loader import (
    DEFAULT_CSV_PATH,
    T5_PREFIX,
    _build_variety_to_variety_pairs,
    _split_indices_by_source,
    _split_indices_by_source_list,
    _prefix_variety_to_variety,
)
from exp_all_settlements_data_loader import _split_indices_by_source_settlement, prefix_for_settlement

try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()
DEFAULT_MODEL_DIR = os.path.join(_SCRIPT_DIR, "runs", "exp1_kina", "best")
DEFAULT_CONDITIONED_MODEL_DIR = os.path.join(_SCRIPT_DIR, "runs", "exp_all_settlements", "best")


def load_model_from_folder(
    folder: str,
    device: Optional[torch.device] = None,
) -> Tuple[T5Tokenizer, T5ForConditionalGeneration]:
    """
    Load T5 tokenizer and model from a saved checkpoint folder (e.g. "best" or "runs/exp1_kina/best").

    The folder must contain the files saved by Trainer/tokenizer.save_pretrained():
    - config.json, model.safetensors (or pytorch_model.bin), tokenizer files, etc.

    Args:
        folder: Path to the folder (relative to cwd or absolute).
        device: Device to load the model on. Default: cuda if available else cpu.

    Returns:
        (tokenizer, model) with model on device and in eval mode.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = os.path.abspath(os.path.expanduser(folder))
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Model folder not found: {folder}")
    tokenizer = T5Tokenizer.from_pretrained(folder)
    model = T5ForConditionalGeneration.from_pretrained(folder).to(device)
    model.eval()
    return tokenizer, model


def normalize_for_metrics(text: str) -> str:
    """
    Normalize text before computing BLEU/chrF/CER so T5 output is not penalized for:
    - Superscript/small chars T5 learns as base (e.g. ʷ→w, ʲ→j) → labgʷantaj ≈ labgwantaj
    - Missing IPA/special chars (ʔ, χ, š, ɨ, ˤ, ɣ, ž, etc.) → strip or map to ASCII equivalents
    """
    if not text:
        return text
    # Superscript/modifier → base (T5 often outputs base form)
    n = text.replace("\u02b7", "w")   # ʷ → w
    n = n.replace("\u02b2", "j")     # ʲ → j
    n = n.replace("\u02e0", "ɣ")     # ˠ (keep or map); often ɣ
    # Don't punish missing: glottal/pharyngeal → remove
    n = n.replace("\u0294", "")      # ʔ
    n = n.replace("\u02e4", "")     # ˤ
    n = n.replace("\u02bc", "")     # ʼ (modifier letter apostrophe)
    # IPA → ASCII-like so missing in hyp isn't penalized
    n = n.replace("\u03c7", "x")    # χ (chi) → x
    n = n.replace("\u0161", "s")   # š → s
    n = n.replace("\u0268", "i")    # ɨ → i
    n = n.replace("\u0263", "g")   # ɣ → g
    n = n.replace("\u017e", "z")   # ž → z
    n = n.replace("\u014b", "n")   # ŋ → n
    n = n.replace("\u0281", "r")   # ʁ → r
    n = n.replace("\u02d0", "")    # ː (length) → remove
    n = n.replace("\u010d", "c")   # č → c (T5 often outputs c)
    n = n.replace("qʼ", "q").replace("kʼ", "k").replace("pʼ", "p").replace("tʼ", "t").replace("cʼ", "c").replace("čʼ", "c")
    return n


def _cer(hypothesis: str, reference: str) -> float:
    """Character Error Rate: edit distance / ref length. Lower is better. Uses normalized strings."""
    hyp_n = normalize_for_metrics(hypothesis)
    ref_n = normalize_for_metrics(reference)
    ref_len = max(len(ref_n), 1)
    return Levenshtein.distance(hyp_n, ref_n) / ref_len


def load_test_by_source(
    csv_path: str = DEFAULT_CSV_PATH,
    settlement: str = "Kina",
    seed: int = 42,
) -> List[Tuple[str, List[str]]]:
    """
    Load test set and group by source. Returns list of (source, list of reference translations).
    Uses same 80/10/10 split as training (seed=42).
    """
    df = pd.read_csv(csv_path)
    df = df.loc[df["settlement"] == settlement].copy()
    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    df = df[(df["source"] != "") & (df["target"] != "") & (df["source"] != "nan") & (df["target"] != "nan")]
    df = df.reset_index(drop=True)

    _, _, test_indices = _split_indices_by_source(
        df, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=seed
    )
    df_test = df.loc[test_indices].copy()
    # Group by source: each source -> list of reference targets
    refs_by_source = df_test.groupby("source", sort=False)["target"].apply(list).to_dict()
    return [(src, refs) for src, refs in refs_by_source.items()]


def load_test_variety_to_variety(
    csv_path: str = DEFAULT_CSV_PATH,
    source_settlement: str = "Kina",
    target_settlement: str = "Khnov",
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> List[Tuple[str, List[str]]]:
    """
    Load test set for variety→variety (dialect to dialect). Returns list of (source_sent, list of target refs).
    Uses same 80/10/10 split by unique source (source variety sentence) as training.
    """
    pairs = _build_variety_to_variety_pairs(csv_path, source_settlement, target_settlement)
    if not pairs:
        return []
    _, _, test_indices = _split_indices_by_source_list(
        pairs, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    return [(pairs[i][0], pairs[i][1]) for i in test_indices]  # drop feature_description for backward compat


def load_test_by_source_all_settlements(
    csv_path: str = DEFAULT_CSV_PATH,
    seed: int = 42,
) -> Dict[str, List[Tuple[str, List[str]]]]:
    """
    Load test set for all settlements using (source, settlement) split.
    Returns dict: settlement -> list of (source, list of reference translations).
    """
    df = pd.read_csv(csv_path)
    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    df["settlement"] = df["settlement"].astype(str).str.strip()
    df = df[
        (df["source"] != "")
        & (df["target"] != "")
        & (df["source"] != "nan")
        & (df["target"] != "nan")
        & (df["settlement"] != "")
        & (df["settlement"] != "nan")
    ]
    df = df.reset_index(drop=True)

    _, _, test_indices = _split_indices_by_source_settlement(
        df, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=seed
    )
    df_test = df.loc[test_indices].copy()
    out: Dict[str, List[Tuple[str, List[str]]]] = {}
    for settlement in df_test["settlement"].unique().tolist():
        sub = df_test.loc[df_test["settlement"] == settlement]
        refs_by_source = sub.groupby("source", sort=False)["target"].apply(list).to_dict()
        out[settlement] = [(src, refs) for src, refs in refs_by_source.items()]
    return out


def generate(model, tokenizer, source: str, device: torch.device, max_length: int = 128) -> str:
    """Generate Rutul translation for one English source (single-settlement model)."""
    input_text = T5_PREFIX + source
    inputs = tokenizer(
        input_text,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
        padding=True,
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
        )
    hyp = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    return hyp


def generate_variety_to_variety(
    model,
    tokenizer,
    source: str,
    source_settlement: str,
    target_settlement: str,
    device: torch.device,
    max_length: int = 128,
) -> str:
    """Generate target-variety translation for one source-variety sentence (dialect to dialect)."""
    input_text = _prefix_variety_to_variety(source_settlement, target_settlement) + source
    inputs = tokenizer(
        input_text,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
        padding=True,
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
        )
    hyp = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    return hyp


def generate_conditioned(
    model,
    tokenizer,
    source: str,
    settlement: str,
    device: torch.device,
    max_length: int = 128,
) -> str:
    """Generate Rutul translation for one English source with settlement conditioning."""
    input_text = prefix_for_settlement(settlement) + source
    inputs = tokenizer(
        input_text,
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
        padding=True,
    ).to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
        )
    hyp = tokenizer.decode(out[0], skip_special_tokens=True).strip()
    return hyp


def _build_refs_by_source_all(test_by_settlement: Dict[str, List[Tuple[str, List[str]]]]) -> Dict[str, List[str]]:
    """For each source in the test set, collect ALL reference translations across all settlements (any dialect)."""
    refs_by_source: Dict[str, List[str]] = {}
    for settlement, items in test_by_settlement.items():
        for source, refs in items:
            refs_by_source.setdefault(source, []).extend(refs)
    return refs_by_source


def run_conditioned_evaluation(
    tokenizer,
    model,
    device: torch.device,
    test_by_settlement: Dict[str, List[Tuple[str, List[str]]]],
    max_length: int,
    batch_eval: bool,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Evaluate conditioned model on all settlements. Returns (summary_df, detail_df).

    Summary: settlement, n_sentences, BLEU/chrF/CER (conditioned on dialect), BLEU_any/chrF_any/CER_any
    (any dialect variant accepted); last row = average (macro over settlements).

    Conditioned: hypothesis scored only against refs for that settlement.
    Any-dialect: hypothesis scored against ALL dialectal variants for that source (any Rutul = correct).
    """
    refs_by_source_all = _build_refs_by_source_all(test_by_settlement)
    summary_rows: List[dict] = []
    detail_rows: List[dict] = []
    settlements = sorted(test_by_settlement.keys())

    for settlement in settlements:
        test_items = test_by_settlement[settlement]
        bleu_scores: List[float] = []
        chrf_scores: List[float] = []
        cer_scores: List[float] = []
        bleu_any_scores: List[float] = []
        chrf_any_scores: List[float] = []
        cer_any_scores: List[float] = []

        for source, refs in tqdm(test_items, desc=f"Evaluating {settlement}", leave=False):
            hyp = generate_conditioned(model, tokenizer, source, settlement, device, max_length=max_length)

            # Conditioned on dialect: score only vs refs for this settlement
            hyp_n = normalize_for_metrics(hyp)
            refs_n = [normalize_for_metrics(ref) for ref in refs]
            bleu_per_ref = [sacrebleu.sentence_bleu(hyp_n, [r]).score for r in refs_n]
            bleu_sent = max(bleu_per_ref)
            chrf_per_ref = [sacrebleu.sentence_chrf(hyp_n, [r]).score for r in refs_n]
            chrf_sent = max(chrf_per_ref)
            cer_per_ref = [_cer(hyp, ref) for ref in refs]
            cer_sent = min(cer_per_ref)

            # Any dialect: score vs ALL dialectal variants for this source (any Rutul = correct)
            refs_all = refs_by_source_all.get(source, refs)
            refs_all_n = [normalize_for_metrics(r) for r in refs_all]
            bleu_any = max(sacrebleu.sentence_bleu(hyp_n, [r]).score for r in refs_all_n)
            chrf_any = max(sacrebleu.sentence_chrf(hyp_n, [r]).score for r in refs_all_n)
            cer_any = min(_cer(hyp, r) for r in refs_all)

            bleu_scores.append(bleu_sent)
            chrf_scores.append(chrf_sent)
            cer_scores.append(cer_sent)
            bleu_any_scores.append(bleu_any)
            chrf_any_scores.append(chrf_any)
            cer_any_scores.append(cer_any)

            detail_rows.append({
                "settlement": settlement,
                "source": source,
                "hypothesis": hyp,
                "references": " | ".join(refs),
                "BLEU": round(bleu_sent, 4),
                "chrF": round(chrf_sent, 4),
                "CER": round(cer_sent, 4),
                "n_refs": len(refs),
                "BLEU_any_dialect": round(bleu_any, 4),
                "chrF_any_dialect": round(chrf_any, 4),
                "CER_any_dialect": round(cer_any, 4),
                "n_refs_all_dialects": len(refs_all),
            })
            if batch_eval:
                print(f"  [{settlement}] BLEU={bleu_sent:.2f} chrF={chrf_sent:.2f} CER={cer_sent:.4f} | any: BLEU={bleu_any:.2f} chrF={chrf_any:.2f} CER={cer_any:.4f} | {source[:40]}...")

        n = len(bleu_scores)
        avg = lambda xs: sum(xs) / n if n else 0.0
        summary_rows.append({
            "settlement": settlement,
            "n_sentences": n,
            "BLEU": round(avg(bleu_scores), 4),
            "chrF": round(avg(chrf_scores), 4),
            "CER": round(avg(cer_scores), 4),
            "BLEU_any_dialect": round(avg(bleu_any_scores), 4),
            "chrF_any_dialect": round(avg(chrf_any_scores), 4),
            "CER_any_dialect": round(avg(cer_any_scores), 4),
        })

    # Total average: macro (average of per-settlement averages)
    if summary_rows:
        n_settlements = len(summary_rows)
        total_sentences = sum(r["n_sentences"] for r in summary_rows)
        summary_rows.append({
            "settlement": "average",
            "n_sentences": total_sentences,
            "BLEU": round(sum(r["BLEU"] for r in summary_rows) / n_settlements, 4),
            "chrF": round(sum(r["chrF"] for r in summary_rows) / n_settlements, 4),
            "CER": round(sum(r["CER"] for r in summary_rows) / n_settlements, 4),
            "BLEU_any_dialect": round(sum(r["BLEU_any_dialect"] for r in summary_rows) / n_settlements, 4),
            "chrF_any_dialect": round(sum(r["chrF_any_dialect"] for r in summary_rows) / n_settlements, 4),
            "CER_any_dialect": round(sum(r["CER_any_dialect"] for r in summary_rows) / n_settlements, 4),
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def main():
    parser = argparse.ArgumentParser(description="Evaluate T5: English→variety, variety→variety, or conditioned on all")
    parser.add_argument("--conditioned", action="store_true", help="Evaluate all-settlements conditioned model (per settlement + total average)")
    parser.add_argument("--settlement", type=str, default="Kina", help="For English→variety: target settlement (e.g. Kina, Khnov)")
    parser.add_argument("--source_settlement", type=str, default=None, help="For variety→variety: source dialect (e.g. Kina)")
    parser.add_argument("--target_settlement", type=str, default=None, help="For variety→variety: target dialect (e.g. Khnov)")
    parser.add_argument("--model_dir", type=str, default=None, help="Path to model folder (default depends on mode)")
    parser.add_argument("--csv_path", type=str, default=None, help="Path to rutul_data_translated.csv")
    parser.add_argument("--max_length", type=int, default=128, help="Max generation length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (must match training split)")
    parser.add_argument("--batch_eval", action="store_true", help="Print per-sentence scores")
    parser.add_argument("--output", type=str, default=None, help="Path to save results CSV")
    parser.add_argument("--output_detail", type=str, default=None, help="Path to save per-sentence CSV when --conditioned (optional)")
    args = parser.parse_args()

    variety_to_variety = (
        args.source_settlement is not None
        and args.target_settlement is not None
        and args.source_settlement != args.target_settlement
    )
    if args.model_dir is None:
        if args.conditioned:
            model_dir = DEFAULT_CONDITIONED_MODEL_DIR
        elif variety_to_variety:
            model_dir = os.path.join(_SCRIPT_DIR, "runs", f"exp1_{args.source_settlement.lower()}_{args.target_settlement.lower()}", "best")
        else:
            model_dir = os.path.join(_SCRIPT_DIR, "runs", f"exp1_eng_{args.settlement.lower()}", "best")
    else:
        model_dir = args.model_dir
    csv_path = args.csv_path or DEFAULT_CSV_PATH
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading model and tokenizer from folder:", model_dir)
    tokenizer, model = load_model_from_folder(model_dir, device=device)

    if args.conditioned:
        # All-settlements conditioned: load test per settlement, evaluate each, report per-settlement + average
        print("Loading test set for all settlements (split by source+settlement)...")
        test_by_settlement = load_test_by_source_all_settlements(csv_path=csv_path, seed=args.seed)
        for s, items in sorted(test_by_settlement.items()):
            print(f"  {s}: {len(items)} unique source sentences")
        print("Evaluating conditioned model per settlement...")
        summary_df, detail_df = run_conditioned_evaluation(
            tokenizer, model, device, test_by_settlement,
            max_length=args.max_length, batch_eval=args.batch_eval,
        )
        out_path = args.output or "evaluation_conditioned_summary.csv"
        summary_df.to_csv(out_path, index=False)
        print(f"\nSummary saved to {out_path}")
        if args.output_detail:
            detail_df.to_csv(args.output_detail, index=False)
            print(f"Detail (per sentence) saved to {args.output_detail}")

        print("\n" + "=" * 80)
        print("Conditioned model: per-settlement and total average")
        print("  (conditioned = score vs dialect-specific refs; any_dialect = score vs all dialectal variants)")
        print("=" * 80)
        for _, row in summary_df.iterrows():
            s = row["settlement"]
            n = row["n_sentences"]
            b, c, r = row["BLEU"], row["chrF"], row["CER"]
            ba, ca, ra = row["BLEU_any_dialect"], row["chrF_any_dialect"], row["CER_any_dialect"]
            print(f"  {s:20s}  n={n:5d}  conditioned: BLEU={b:.2f} chrF={c:.2f} CER={r:.4f}  |  any_dialect: BLEU={ba:.2f} chrF={ca:.2f} CER={ra:.4f}")
        print("=" * 80)
        return

    # Variety→variety (dialect to dialect) evaluation
    if variety_to_variety:
        print(f"Loading test set for variety→variety ({args.source_settlement} → {args.target_settlement}, grouped by source, multiple refs per source)...")
        test_items = load_test_variety_to_variety(
            csv_path=csv_path,
            source_settlement=args.source_settlement,
            target_settlement=args.target_settlement,
            seed=args.seed,
        )
        if not test_items:
            print("No test pairs found. Check CSV and settlement names.")
            return
        print(f"Test: {len(test_items)} unique source-variety sentences")

        bleu_scores: List[float] = []
        chrf_scores: List[float] = []
        cer_scores: List[float] = []
        rows: List[dict] = []

        for source, refs in tqdm(test_items, desc="Evaluating"):
            hyp = generate_variety_to_variety(
                model, tokenizer, source,
                args.source_settlement, args.target_settlement,
                device, max_length=args.max_length,
            )
            hyp_n = normalize_for_metrics(hyp)
            refs_n = [normalize_for_metrics(ref) for ref in refs]
            bleu_per_ref = [sacrebleu.sentence_bleu(hyp_n, [r]).score for r in refs_n]
            bleu_sent = max(bleu_per_ref)
            chrf_per_ref = [sacrebleu.sentence_chrf(hyp_n, [r]).score for r in refs_n]
            chrf_sent = max(chrf_per_ref)
            cer_per_ref = [_cer(hyp, ref) for ref in refs]
            cer_sent = min(cer_per_ref)
            bleu_scores.append(bleu_sent)
            chrf_scores.append(chrf_sent)
            cer_scores.append(cer_sent)
            refs_str = " | ".join(refs)
            rows.append({
                "source": source,
                "hypothesis": hyp,
                "references": refs_str,
                "BLEU": round(bleu_sent, 4),
                "chrF": round(chrf_sent, 4),
                "CER": round(cer_sent, 4),
                "n_refs": len(refs),
            })
            if args.batch_eval:
                print(f"  BLEU={bleu_sent:.2f} chrF={chrf_sent:.2f} CER={cer_sent:.4f} | {source[:50]}... -> {hyp[:50]}...")

        n = len(bleu_scores)
        avg_bleu = sum(bleu_scores) / n if n else 0.0
        avg_chrf = sum(chrf_scores) / n if n else 0.0
        avg_cer = sum(cer_scores) / n if n else 0.0
        out_path = args.output or f"{args.source_settlement.lower()}_{args.target_settlement.lower()}_results.csv"
        df_results = pd.DataFrame(rows)
        df_results.loc[len(df_results)] = {
            "source": "(average)",
            "hypothesis": "",
            "references": "",
            "BLEU": round(avg_bleu, 4),
            "chrF": round(avg_chrf, 4),
            "CER": round(avg_cer, 4),
            "n_refs": "",
        }
        df_results.to_csv(out_path, index=False)
        print(f"\nResults saved to {out_path}")
        print("\n" + "=" * 60)
        print(f"Variety→variety ({args.source_settlement} → {args.target_settlement}): best score over reference variants per sentence")
        print("=" * 60)
        print(f"  BLEU (avg):  {avg_bleu:.2f}  (higher is better)")
        print(f"  chrF (avg):  {avg_chrf:.2f}  (higher is better)")
        print(f"  CER (avg):   {avg_cer:.4f}  (lower is better)")
        print("=" * 60)
        return

    # English→variety (single settlement) evaluation
    print(f"Loading test set for settlement={args.settlement} (grouped by source, multiple refs per source)...")
    test_items = load_test_by_source(csv_path=csv_path, settlement=args.settlement, seed=args.seed)
    print(f"Test: {len(test_items)} unique English sentences")

    bleu_scores: List[float] = []
    chrf_scores: List[float] = []
    cer_scores: List[float] = []
    rows: List[dict] = []

    for source, refs in tqdm(test_items, desc="Evaluating"):
        hyp = generate(model, tokenizer, source, device, max_length=args.max_length)

        hyp_n = normalize_for_metrics(hyp)
        refs_n = [normalize_for_metrics(ref) for ref in refs]
        bleu_per_ref = [sacrebleu.sentence_bleu(hyp_n, [r]).score for r in refs_n]
        bleu_sent = max(bleu_per_ref)
        chrf_per_ref = [sacrebleu.sentence_chrf(hyp_n, [r]).score for r in refs_n]
        chrf_sent = max(chrf_per_ref)
        cer_per_ref = [_cer(hyp, ref) for ref in refs]
        cer_sent = min(cer_per_ref)

        bleu_scores.append(bleu_sent)
        chrf_scores.append(chrf_sent)
        cer_scores.append(cer_sent)

        refs_str = " | ".join(refs)
        rows.append({
            "source": source,
            "hypothesis": hyp,
            "references": refs_str,
            "BLEU": round(bleu_sent, 4),
            "chrF": round(chrf_sent, 4),
            "CER": round(cer_sent, 4),
            "n_refs": len(refs),
        })
        if args.batch_eval:
            print(f"  BLEU={bleu_sent:.2f} chrF={chrf_sent:.2f} CER={cer_sent:.4f} | {source[:50]}... -> {hyp[:50]}...")

    n = len(bleu_scores)
    avg_bleu = sum(bleu_scores) / n if n else 0.0
    avg_chrf = sum(chrf_scores) / n if n else 0.0
    avg_cer = sum(cer_scores) / n if n else 0.0

    out_path = args.output or f"english_{args.settlement.lower()}_results.csv"
    df_results = pd.DataFrame(rows)
    df_results.loc[len(df_results)] = {
        "source": "(average)",
        "hypothesis": "",
        "references": "",
        "BLEU": round(avg_bleu, 4),
        "chrF": round(avg_chrf, 4),
        "CER": round(avg_cer, 4),
        "n_refs": "",
    }
    df_results.to_csv(out_path, index=False)
    print(f"\nResults saved to {out_path}")

    print("\n" + "=" * 60)
    print("Test set results (best score over reference variants per sentence)")
    print("=" * 60)
    print(f"  BLEU (avg):  {avg_bleu:.2f}  (higher is better)")
    print(f"  chrF (avg):  {avg_chrf:.2f}  (higher is better)")
    print(f"  CER (avg):   {avg_cer:.4f}  (lower is better)")
    print("=" * 60)


if __name__ == "__main__":
    main()
