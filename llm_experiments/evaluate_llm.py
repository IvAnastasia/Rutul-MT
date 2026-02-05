"""
Evaluate an LLM on English→Rutul or dialect→dialect translation over the test set.

Tasks:
  - en_to_rutul: English source → Rutul target (one settlement). Default.
  - dialect_to_dialect: Rutul in source settlement → Rutul in target settlement (pairs aligned by English).

Takes test examples and optionally adds context:
  - feature_description: from the data (per source)
  - top_k_context: k few-shot examples from train+dev (similar sources by multilingual sentence embeddings)
  - language_info: optional linguistic info about Rutul (e.g. from a file you provide)

Experiment types (can be combined): no_context, feature_description, top_k_context, language_info.

Usage:
  python evaluate_llm.py --llm gpt-4o-mini --experiment no_context --output results/llm_no_context.csv
  python evaluate_llm.py --llm gpt-4o-mini --experiment feature_description+top_k_context --top_k 3
  python evaluate_llm.py --task dialect_to_dialect --source_settlement Kina --target_settlement Khnov --llm gpt-4o-mini --experiment no_context
  python evaluate_llm.py --llm claude-3-5-sonnet-20240620 --experiment language_info  # Anthropic (set ANTHROPIC_API_KEY). If 404, try another model ID (see docs.anthropic.com).
"""

import argparse
import os
import re
from typing import List, Optional, Tuple

import pandas as pd

# Load .env so OPENAI_API_KEY / ANTHROPIC_API_KEY are available (pip install python-dotenv)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from data_loader import (
    DEFAULT_CSV_PATH,
    _split_indices_by_source,
    _build_variety_to_variety_pairs,
    _split_indices_by_source_list,
)

try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()

# Metrics
try:
    import Levenshtein
    import sacrebleu
    _METRICS_AVAILABLE = True
except ImportError:
    _METRICS_AVAILABLE = False

# NumPy for similarity (sentence embeddings)
try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False
    np = None

# Sentence-transformers for top_k_context (default: multilingual embeddings)
SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
try:
    from sentence_transformers import SentenceTransformer
    _SENTENCE_TRANSFORMER_AVAILABLE = True
except ImportError:
    _SENTENCE_TRANSFORMER_AVAILABLE = False
    SentenceTransformer = None

# OpenAI
try:
    import openai
    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False
    openai = None

# Anthropic (Claude)
try:
    import anthropic
    _ANTHROPIC_AVAILABLE = True
except ImportError:
    _ANTHROPIC_AVAILABLE = False
    anthropic = None


# --- Prompt template (modify as needed) ---
PROMPT_HEADER = "Rutul is a language spoken in southern Dagestan (Russia) and northwestern Azerbaijan. Translate the following sentence from English to Rutul: {source}\n{context}\nWrite the translation in IPA.\nIf you are not sure what the translation should be, then give your best guess. Do not say that you do not speak Rutul. If your translation is wrong, that is fine, but provide a translation. OUTPUT ONLY THE TRANSLATION, NO OTHER TEXT.\n"
PROMPT_TAIL = "English: {source}\nRutul translation ({settlement} dialect), in IPA:"

# Dialect→dialect: Rutul in source dialect → Rutul in target dialect
PROMPT_HEADER_DIALECT = "Rutul is a language with several dialects. Translate the following sentence from Rutul ({source_settlement} dialect) to Rutul ({target_settlement} dialect). Keep the output in IPA.\n{context}\nIf you are not sure, give your best guess. OUTPUT ONLY THE TRANSLATION, NO OTHER TEXT.\n"
PROMPT_TAIL_DIALECT = "Rutul ({source_settlement}): {source}\nRutul ({target_settlement}), in IPA:"


def build_prompt(
    source: str,
    context: str,
    settlement: str = "Kina",
    task: str = "en_to_rutul",
    source_settlement: Optional[str] = None,
    target_settlement: Optional[str] = None,
) -> str:
    """Build the full prompt with optional context. task: 'en_to_rutul' | 'dialect_to_dialect'."""
    if task == "dialect_to_dialect" and source_settlement and target_settlement:
        return (
            PROMPT_HEADER_DIALECT.format(
                source_settlement=source_settlement,
                target_settlement=target_settlement,
                context=context.strip(),
            )
            + "\n"
            + PROMPT_TAIL_DIALECT.format(
                source_settlement=source_settlement,
                target_settlement=target_settlement,
                source=source,
            )
        )
    return PROMPT_HEADER.format(source=source, context=context.strip()) + "\n" + PROMPT_TAIL.format(source=source, settlement=settlement)


# --- Data loading ---

def load_split_data(
    csv_path: str = DEFAULT_CSV_PATH,
    settlement: str = "Kina",
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
):
    """
    Load CSV and split into train/val/test by unique source (same logic as data_loader).
    Returns:
      train_df, val_df, test_list
    where test_list is list of (source, list of refs, feature_description or "").
    """
    df = pd.read_csv(csv_path)
    df = df.loc[df["settlement"] == settlement].copy()
    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    if "feature_description" in df.columns:
        df["feature_description"] = df["feature_description"].astype(str).str.strip()
    else:
        df["feature_description"] = ""
    df = df[
        (df["source"] != "") & (df["target"] != "")
        & (df["source"] != "nan") & (df["target"] != "nan")
    ]
    df = df.reset_index(drop=True)

    train_indices, val_indices, test_indices = _split_indices_by_source(
        df, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    train_df = df.loc[train_indices].copy()
    val_df = df.loc[val_indices].copy()
    df_test = df.loc[test_indices].copy()

    # Test: group by source -> (source, list of refs, one feature_description)
    test_list = []
    for src in df_test["source"].unique().tolist():
        sub = df_test[df_test["source"] == src]
        refs = sub["target"].tolist()
        fd = ""
        if "feature_description" in sub.columns:
            non_empty = sub["feature_description"].replace("", pd.NA).dropna()
            if len(non_empty):
                fd = str(non_empty.iloc[0])
        test_list.append((src, refs, fd))

    return train_df, val_df, test_list


def load_split_data_dialect_to_dialect(
    csv_path: str = DEFAULT_CSV_PATH,
    source_settlement: str = "Kina",
    target_settlement: str = "Khnov",
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
):
    """
    Load dialect→dialect pairs (Rutul source dialect → Rutul target dialect) aligned by English.
    Returns train_df, val_df, test_list in same format as load_split_data:
    - train_df/val_df have columns source, target, feature_description (per-pair feature from CSV).
    - test_list is list of (source_sent, list of target refs, feature_description) per test item.
    """
    pairs = _build_variety_to_variety_pairs(
        csv_path, source_settlement, target_settlement
    )
    if not pairs:
        return (
            pd.DataFrame(columns=["source", "target", "feature_description"]),
            pd.DataFrame(columns=["source", "target", "feature_description"]),
            [],
        )
    train_indices, val_indices, test_indices = _split_indices_by_source_list(
        pairs, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    def flatten_pairs(indices: list) -> pd.DataFrame:
        rows = []
        for i in indices:
            src, refs, fd = pairs[i][0], pairs[i][1], (pairs[i][2] if len(pairs[i]) > 2 else "")
            for r in refs:
                rows.append({"source": src, "target": r, "feature_description": fd})
        return pd.DataFrame(rows)
    train_df = flatten_pairs(train_indices)
    val_df = flatten_pairs(val_indices)
    test_list = [(pairs[i][0], pairs[i][1], pairs[i][2] if len(pairs[i]) > 2 else "") for i in test_indices]
    return train_df, val_df, test_list


def get_train_dev_pairs(train_df: pd.DataFrame, val_df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return (sources, targets) for train+dev, one pair per row (may duplicate source with different targets)."""
    train_sources = train_df["source"].tolist()
    train_targets = train_df["target"].tolist()
    val_sources = val_df["source"].tolist()
    val_targets = val_df["target"].tolist()
    sources = train_sources + val_sources
    targets = train_targets + val_targets
    return sources, targets


def get_unique_sources_and_targets(
    sources: List[str], targets: List[str]
) -> Tuple[List[str], List[str]]:
    """Return (unique_sources, unique_targets): one entry per unique source, first-occurrence target."""
    seen = {}
    for s, t in zip(sources, targets):
        if s not in seen:
            seen[s] = t
    unique_sources = list(seen.keys())
    unique_targets = [seen[s] for s in unique_sources]
    return unique_sources, unique_targets


# --- Sentence embeddings for top_k_context ---

def get_sentence_transformer_embeddings(sentences: List[str], model_name: str = SENTENCE_TRANSFORMER_MODEL) -> "np.ndarray":
    """Embed sentences using sentence-transformers (multilingual). Returns numpy array."""
    if not _SENTENCE_TRANSFORMER_AVAILABLE or not _NUMPY_AVAILABLE:
        raise RuntimeError("sentence-transformers and numpy required. pip install sentence-transformers numpy")
    model = SentenceTransformer(model_name)
    emb = model.encode(sentences, convert_to_numpy=True)
    return np.asarray(emb, dtype=np.float32)


def get_top_k_examples(
    train_sources: List[str],
    train_targets: List[str],
    train_embeddings: "np.ndarray",
    query_embedding: "np.ndarray",
    k: int,
) -> List[Tuple[str, str]]:
    """Return k (source, target) pairs from train+dev most similar to query by cosine similarity."""
    if not _NUMPY_AVAILABLE or train_embeddings.shape[0] == 0 or k <= 0:
        return []
    dots = np.dot(train_embeddings, query_embedding)
    norms_q = np.linalg.norm(query_embedding)
    norms_t = np.linalg.norm(train_embeddings, axis=1)
    norms_t = np.maximum(norms_t, 1e-9)
    sims = dots / (norms_q * norms_t + 1e-9)
    idx = np.argsort(-sims)[:k]
    return [(train_sources[i], train_targets[i]) for i in idx]


def get_top_k_examples_with_scores(
    train_sources: List[str],
    train_targets: List[str],
    train_embeddings: "np.ndarray",
    query_embedding: "np.ndarray",
    k: int,
) -> List[Tuple[str, str, float]]:
    """Return k (source, target, similarity) from train+dev, sorted by cosine similarity (desc)."""
    if not _NUMPY_AVAILABLE or train_embeddings.shape[0] == 0 or k <= 0:
        return []
    dots = np.dot(train_embeddings, query_embedding)
    norms_q = np.linalg.norm(query_embedding)
    norms_t = np.linalg.norm(train_embeddings, axis=1)
    norms_t = np.maximum(norms_t, 1e-9)
    sims = dots / (norms_q * norms_t + 1e-9)
    idx = np.argsort(-sims)[:k]
    return [(train_sources[i], train_targets[i], float(sims[i])) for i in idx]


def _levenshtein_similarity(a: str, b: str) -> float:
    """1 - normalized Levenshtein distance; 1 = identical, 0 = max distance. Requires Levenshtein."""
    if not _METRICS_AVAILABLE:
        return 0.0
    d = Levenshtein.distance(a, b)
    max_len = max(len(a), len(b), 1)
    return 1.0 - (d / max_len)


def get_top_k_examples_levenshtein(
    unique_sources: List[str],
    unique_targets: List[str],
    query: str,
    k: int,
) -> List[Tuple[str, str, float]]:
    """Return k (source, target, similarity) from train+dev, sorted by Levenshtein similarity (desc). For dialect→dialect."""
    if not _METRICS_AVAILABLE or not unique_sources or k <= 0:
        return []
    sims = [_levenshtein_similarity(query, src) for src in unique_sources]
    idx = sorted(range(len(sims)), key=lambda i: -sims[i])[:k]
    return [(unique_sources[i], unique_targets[i], float(sims[i])) for i in idx]


# --- LLM call ---

def _provider_for_model(model: str) -> str:
    """Return 'anthropic' if model is Claude, else 'openai'."""
    return "anthropic" if (model and model.strip().lower().startswith("claude")) else "openai"


def _extract_anthropic_text(msg: object) -> List[str]:
    """Extract text from Anthropic message.content (handles object and dict blocks)."""
    parts = []
    content = getattr(msg, "content", None) or []
    for block in content:
        btype = getattr(block, "type", None) if not isinstance(block, dict) else block.get("type")
        if btype == "text":
            text = getattr(block, "text", None) if not isinstance(block, dict) else block.get("text")
            if text is not None and str(text).strip():
                parts.append(str(text).strip())
    return parts


def _debug_anthropic_response(msg: object) -> None:
    """Print raw Anthropic response for debugging empty output."""
    stop = getattr(msg, "stop_reason", None)
    content = getattr(msg, "content", None) or []
    print("[DEBUG Anthropic] stop_reason:", repr(stop), "| content blocks:", len(content))
    for i, block in enumerate(content):
        btype = getattr(block, "type", None) if not isinstance(block, dict) else (block.get("type") if isinstance(block, dict) else None)
        text = getattr(block, "text", None) if not isinstance(block, dict) else (block.get("text") if isinstance(block, dict) else None)
        preview = (str(text)[:200] + "..." if text and len(str(text)) > 200 else str(text)) if text else "(none)"
        print(f"  block[{i}] type={repr(btype)} text_len={len(str(text)) if text else 0} preview={preview!r}")


def call_llm(
    prompt: str,
    model: str,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
    debug_llm: bool = False,
) -> str:
    """Call OpenAI or Anthropic API and return the assistant message content.

    provider: 'openai' | 'anthropic' | None. If None, inferred from model (claude* -> anthropic).
    api_key: used for the chosen provider; if None, OPENAI_API_KEY or ANTHROPIC_API_KEY from env.
    debug_llm: if True and provider is Anthropic, print raw response (stop_reason, content blocks).
    """
    prov = (provider or _provider_for_model(model)).lower()
    if prov == "anthropic":
        if not _ANTHROPIC_AVAILABLE or anthropic is None:
            raise RuntimeError("Anthropic not available. pip install anthropic")
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key or not key.strip():
            raise ValueError(
                "Anthropic API key not set. Set ANTHROPIC_API_KEY in your environment, "
                "put it in a .env file, or pass --api_key."
            )
        client = anthropic.Anthropic(api_key=key.strip())
        try:
            msg = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
        except Exception as e:
            err_str = str(e).lower()
            if "404" in err_str or "not_found" in err_str:
                raise RuntimeError(
                    f"Model not found: {model!r}. Try another model ID, e.g. claude-3-5-sonnet-20240620 or claude-3-opus-20240229. "
                    "Current IDs: https://docs.anthropic.com/en/api/models-list or GET https://api.anthropic.com/v1/models"
                ) from e
            raise
        parts = _extract_anthropic_text(msg)
        content = "\n".join(parts).strip() if parts else ""
        if debug_llm or not content:
            _debug_anthropic_response(msg)
        return content
    else:
        if not _OPENAI_AVAILABLE or openai is None:
            raise RuntimeError("OpenAI not available. pip install openai")
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key or not key.strip():
            raise ValueError(
                "OpenAI API key not set. Set OPENAI_API_KEY in your environment, "
                "put it in a .env file (pip install python-dotenv), or pass --api_key."
            )
        client = openai.OpenAI(api_key=key.strip())
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = resp.choices[0].message.content if resp.choices else None
        return (content or "").strip()


def parse_translation(response: str) -> str:
    """Extract Rutul translation from model response (e.g. after 'Rutul translation:')."""
    if not response:
        return ""
    if response.startswith("/") and response.endswith("/"):
        return response[1:-1]
    elif response.startswith("[") and response.endswith("]"):
        return response[1:-1]
    elif response.startswith("\"") and response.endswith("\""):
        return response[1:-1]
    # Try to take text after "Rutul translation:" or "Rutul:"
    for marker in ["Rutul translation:", "Rutul translation", "Rutul:"]:
        if marker in response:
            parts = response.split(marker, 1)
            if len(parts) > 1:
                return parts[1].strip().split("\n")[0].strip()
    return response.strip().split("\n")[0].strip()


# --- Metrics ---

def normalize_for_metrics(text: str) -> str:
    """Normalize text for metric comparison. Treat ʃ (IPA esh) as š."""
    if not text:
        return text
    return text.replace("\u0283", "\u0161")  # ʃ → š

def _cer(hypothesis: str, reference: str) -> float:
    """Character Error Rate. Lower is better."""
    if not _METRICS_AVAILABLE:
        return 0.0
    ref_len = max(len(reference), 1)
    return Levenshtein.distance(hypothesis, reference) / ref_len


def sentence_bleu(hyp: str, refs: List[str]) -> float:
    """Best BLEU over references. Higher is better."""
    if not _METRICS_AVAILABLE or not refs:
        return 0.0
    return max(sacrebleu.sentence_bleu(hyp, [r]).score for r in refs)


def sentence_chrf(hyp: str, refs: List[str]) -> float:
    """Best chrF over references. Higher is better."""
    if not _METRICS_AVAILABLE or not refs:
        return 0.0
    return max(sacrebleu.sentence_chrf(hyp, [r]).score for r in refs)


def sentence_cer(hyp: str, refs: List[str]) -> float:
    """Best (min) CER over references. Lower is better."""
    if not _METRICS_AVAILABLE or not refs:
        return 0.0
    return min(_cer(hyp, r) for r in refs)


# --- Experiment runner ---

def _build_context_for_example(
    source: str,
    feature_description: str,
    use_feature: bool,
    use_top_k: bool,
    use_lang: bool,
    language_info: str,
    unique_sources: Optional[List[str]],
    unique_targets: Optional[List[str]],
    unique_embeddings: Optional["np.ndarray"],
    embed_model: Optional[object],
    top_k: int,
    task: str = "en_to_rutul",
    source_settlement: Optional[str] = None,
    target_settlement: Optional[str] = None,
    train_df: Optional[pd.DataFrame] = None,
    val_df: Optional[pd.DataFrame] = None,
) -> str:
    """Build context string for one test example (same logic as run_experiment loop).
    For dialect_to_dialect + top_k: if train_df/val_df have feature_description, pool is filtered to same feature as test item.
    """
    context_parts = []
    if use_feature and feature_description:
        context_parts.append("Feature description (linguistic context):\n" + feature_description)
    if use_top_k and unique_sources and unique_targets:
        if task == "dialect_to_dialect":
            # Use same-feature pool when train/val have feature_description and test item has one
            pool_sources, pool_targets = unique_sources, unique_targets
            if (
                feature_description
                and train_df is not None
                and val_df is not None
                and "feature_description" in train_df.columns
            ):
                combined = pd.concat([train_df, val_df], ignore_index=True)
                combined["feature_description"] = combined["feature_description"].astype(str).str.strip()
                fd_stripped = feature_description.strip()
                filtered = combined[combined["feature_description"] == fd_stripped]
                if len(filtered) > 0:
                    pool_sources, pool_targets = get_unique_sources_and_targets(
                        filtered["source"].tolist(), filtered["target"].tolist()
                    )
            examples = get_top_k_examples_levenshtein(
                pool_sources, pool_targets, source, top_k
            )
        elif unique_embeddings is not None and embed_model is not None:
            q_emb = embed_model.encode([source], convert_to_numpy=True)[0].astype(np.float32)
            examples = get_top_k_examples(
                unique_sources, unique_targets, unique_embeddings, q_emb, top_k
            )
        else:
            examples = []
        if examples:
            lines = ["Here are some example translations which should be helpful:\n"]
            if task == "dialect_to_dialect" and source_settlement and target_settlement:
                for src_ex, tgt_ex, _ in examples:
                    lines.append(f"Rutul ({source_settlement}): {src_ex}\nRutul ({target_settlement}): {tgt_ex}\n")
            else:
                for eng, rutul in examples:
                    lines.append(f"English: {eng}\nRutul: {rutul}\n")
            context_parts.append("\n".join(lines))
    if use_lang and language_info:
        context_parts.append("Linguistic information about Rutul that might be helpful:\n" + language_info)
    return "\n\n".join(context_parts) if context_parts else ""


def _print_first_prompt(
    experiment: str,
    test_list: List[Tuple[str, List[str], str]],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    language_info: str,
    top_k: int,
    settlement: str,
    task: str = "en_to_rutul",
    source_settlement: Optional[str] = None,
    target_settlement: Optional[str] = None,
) -> None:
    """Build and print the first prompt (to verify context/language_info) then exit."""
    use_feature = "feature_description" in experiment
    use_top_k = "top_k_context" in experiment
    use_lang = "language_info" in experiment

    train_sources, train_targets = get_train_dev_pairs(train_df, val_df)
    unique_sources, unique_targets, unique_embeddings, embed_model = None, None, None, None

    if use_top_k and top_k > 0:
        unique_sources, unique_targets = get_unique_sources_and_targets(train_sources, train_targets)
        if task != "dialect_to_dialect" and _SENTENCE_TRANSFORMER_AVAILABLE and _NUMPY_AVAILABLE:
            try:
                embed_model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
                unique_embeddings = np.asarray(
                    embed_model.encode(unique_sources, convert_to_numpy=True), dtype=np.float32
                )
            except Exception as e:
                print(f"Embedding failed: {e}. Top-k context will be empty.")
                use_top_k = False

    if not test_list:
        print("No test examples. Nothing to print.")
        return

    source, refs, feature_description = test_list[0]
    context = _build_context_for_example(
        source, feature_description, use_feature, use_top_k, use_lang, language_info,
        unique_sources, unique_targets, unique_embeddings, embed_model, top_k,
        task=task, source_settlement=source_settlement, target_settlement=target_settlement,
        train_df=train_df, val_df=val_df,
    )
    prompt = build_prompt(
        source, context, settlement=settlement,
        task=task, source_settlement=source_settlement, target_settlement=target_settlement,
    )
    print("=" * 72)
    print("FIRST PROMPT (to verify language_info / context):")
    print("=" * 72)
    print(prompt)
    print("=" * 72)
    if use_lang and language_info:
        print("^ Language info is present above (look for 'Linguistic information about Rutul').")


def run_experiment(
    experiment: str,
    test_list: List[Tuple[str, List[str], str]],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    llm_model: str,
    language_info: str = "",
    top_k: int = 3,
    settlement: str = "Kina",
    task: str = "en_to_rutul",
    source_settlement: Optional[str] = None,
    target_settlement: Optional[str] = None,
    api_key: Optional[str] = None,
    provider: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
    verbose: bool = False,
    debug_llm: bool = False,
) -> Tuple[List[dict], float, float, float]:
    """
    Run one experiment. experiment is a string like "no_context" or "feature_description+top_k_context+language_info".

    task: 'en_to_rutul' (English→Rutul) or 'dialect_to_dialect' (Rutul source dialect → Rutul target dialect).
    provider: 'openai' | 'anthropic' | None (auto from model: claude* -> anthropic).
    debug_llm: if True, print raw Anthropic response when content is empty (or always for first call).
    Returns (rows, avg_bleu, avg_chrf, avg_cer).
    """
    use_feature = "feature_description" in experiment
    use_top_k = "top_k_context" in experiment
    use_lang = "language_info" in experiment

    train_sources, train_targets = get_train_dev_pairs(train_df, val_df)
    unique_sources = None
    unique_targets = None
    unique_embeddings = None
    embed_model = None

    if use_top_k and top_k > 0:
        unique_sources, unique_targets = get_unique_sources_and_targets(train_sources, train_targets)
        if task == "dialect_to_dialect":
            if verbose:
                print(f"Top-k for dialect→dialect: using Levenshtein similarity (no embeddings)")
        elif _SENTENCE_TRANSFORMER_AVAILABLE and _NUMPY_AVAILABLE:
            try:
                if verbose:
                    print(f"Loading sentence transformer: {SENTENCE_TRANSFORMER_MODEL}")
                embed_model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
                if verbose:
                    print(f"Embedding {len(unique_sources)} unique sources (once each)...")
                unique_embeddings = np.asarray(
                    embed_model.encode(unique_sources, convert_to_numpy=True), dtype=np.float32
                )
            except Exception as e:
                if verbose:
                    print(f"Sentence-transformer embedding failed: {e}. Skipping top_k_context.")
                use_top_k = False
        else:
            if verbose:
                print("top_k_context requested but sentence-transformers not available. pip install sentence-transformers numpy. Skipping.")
            use_top_k = False

    rows = []
    bleu_scores = []
    chrf_scores = []
    cer_scores = []

    for source, refs, feature_description in test_list:
        context = _build_context_for_example(
            source, feature_description, use_feature, use_top_k, use_lang, language_info,
            unique_sources, unique_targets, unique_embeddings, embed_model, top_k,
            task=task, source_settlement=source_settlement, target_settlement=target_settlement,
            train_df=train_df, val_df=val_df,
        )
        prompt = build_prompt(
            source, context, settlement=settlement,
            task=task, source_settlement=source_settlement, target_settlement=target_settlement,
        )
        response_full = ""
        try:
            response_full = call_llm(
                prompt, llm_model, api_key=api_key, provider=provider,
                temperature=temperature, max_tokens=max_tokens,
                debug_llm=debug_llm,
            )
            hyp = parse_translation(response_full)
        except Exception as e:
            hyp = ""
            print(f"LLM call failed for '{source[:50]}...': {e}")

        hyp_norm = normalize_for_metrics(hyp)
        refs_norm = [normalize_for_metrics(r) for r in refs]
        bleu = sentence_bleu(hyp_norm, refs_norm)
        chrf = sentence_chrf(hyp_norm, refs_norm)
        cer = sentence_cer(hyp_norm, refs_norm)
        bleu_scores.append(bleu)
        chrf_scores.append(chrf)
        cer_scores.append(cer)

        rows.append({
            "source": source,
            "hypothesis": hyp,
            "llm_response": response_full,
            "references": " | ".join(refs),
            "BLEU": round(bleu, 4),
            "chrF": round(chrf, 4),
            "CER": round(cer, 4),
            "n_refs": len(refs),
        })
        if verbose:
            print(f"  BLEU={bleu:.2f} chrF={chrf:.2f} CER={cer:.4f} | {source[:40]}... -> {hyp[:40]}...")

    n = len(bleu_scores)
    avg_bleu = sum(bleu_scores) / n if n else 0.0
    avg_chrf = sum(chrf_scores) / n if n else 0.0
    avg_cer = sum(cer_scores) / n if n else 0.0
    return rows, avg_bleu, avg_chrf, avg_cer


def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM on English→Rutul or dialect→dialect translation")
    parser.add_argument("--task", type=str, default="en_to_rutul", choices=["en_to_rutul", "dialect_to_dialect"], help="en_to_rutul: English→Rutul (one settlement). dialect_to_dialect: Rutul source dialect → Rutul target dialect.")
    parser.add_argument("--llm", type=str, default="gpt-4o-mini", help="Model name (OpenAI: gpt-4o-mini, gpt-4o; Anthropic: claude-3-5-sonnet-20240620, claude-3-opus-20240229; if 404, try another ID from docs.anthropic.com)")
    parser.add_argument(
        "--experiment",
        type=str,
        default="no_context",
        help="Experiment: no_context, feature_description, top_k_context, language_info (combine with +, e.g. feature_description+top_k_context)",
    )
    parser.add_argument("--csv_path", type=str, default=None, help="Path to rutul_data_translated.csv")
    parser.add_argument("--settlement", type=str, default="Kina", help="For en_to_rutul: target settlement (e.g. Kina, Khnov)")
    parser.add_argument("--source_settlement", type=str, default=None, help="For dialect_to_dialect: source dialect settlement (e.g. Kina)")
    parser.add_argument("--target_settlement", type=str, default=None, help="For dialect_to_dialect: target dialect settlement (e.g. Khnov)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/val/test split")
    parser.add_argument("--top_k", type=int, default=3, help="Number of few-shot examples for top_k_context (uses paraphrase-multilingual-mpnet-base-v2)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path (default: llm_eval_<experiment>.csv)")
    parser.add_argument("--api_key", type=str, default=None, help="API key for OpenAI or Anthropic (or set OPENAI_API_KEY / ANTHROPIC_API_KEY)")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature")
    parser.add_argument("--max_tokens", type=int, default=256, help="Max tokens for LLM response")
    parser.add_argument("--max_examples", type=int, default=None, help="Limit test to first N examples (e.g. 1 for quick test)")
    parser.add_argument("--verbose", action="store_true", help="Print per-sentence scores")
    parser.add_argument("--print_first_prompt", action="store_true", help="Print the first prompt (to verify context/language_info) then exit")
    parser.add_argument("--provider", type=str, default=None, choices=["openai", "anthropic", "auto"], help="Provider: openai, anthropic, or auto (infer from --llm; default: auto)")
    parser.add_argument("--debug_llm", action="store_true", help="Print raw Anthropic response when Claude returns empty text (for debugging)")
    args = parser.parse_args()

    task = args.task
    if task == "dialect_to_dialect":
        if not args.source_settlement or not args.target_settlement:
            raise SystemExit("For --task dialect_to_dialect you must set --source_settlement and --target_settlement (e.g. Kina, Khnov).")
        source_settlement = args.source_settlement.strip()
        target_settlement = args.target_settlement.strip()
        settlement = target_settlement  # for prompt output dialect label when needed
    else:
        source_settlement = None
        target_settlement = None
        settlement = args.settlement

    csv_path = args.csv_path or DEFAULT_CSV_PATH
    language_info = "Rutul belongs to the small East Caucasian language family and has a high level of dialectal variation. Rutuls closest relative is Tsakhur, but there is no mutual intelligibility between them. As other Nakh-Daghestanian languages, Rutul has a rich system of consonants distinguishing between voiced, ejective and voiceless plosives and affricates. Secondary articulations include labialization and palatalization. Rutul is predominantly agglutinative, with most inflectional categories being expressed by suffixation. Nominal paradigms are rich, with a large system of spatial cases. Each noun belongs to one of four genders which trigger gender-agreeing markers in other word classes (verbs, numerals and a reflexive pronoun). Most verb stems possess a gender-agreeing slot, which is either prefixal or infixal. There are also verbal prefixes that express mostly spatial functions. Rutul verb shows a clear distinction between perfective and imperfective stems. Tense-aspect distinctions are rendered partially by synthetic forms, but also through a rich inventory of periphrastic forms. As other Nakh-Daghestanian languages, Rutul is poor in valency changing processes; the only valency-related category is the causative, which, unlike some other Lezgic languages, is expressed periphrastically. There is a three-way distinction in the system of demonstratives depending on the distance. The basic word order is SOV, with nominal dependent situated to the left from the head. As all families endemic to the Caucasus, Rutul is consistently ergative which means that case marking distinguishes S/P vs A (where S is sole argument of intransitive verb, P is a patient, A is an agent) and the agreement is largely controlled by nominative arguments. Conjunctions are almost never used, adverbial meanings being expressed mainly by converbs. Each Rutul village speaks its own dialect, but some of them are very close, while others very different.Traditionally, linguists consider four groups of dialects: Mukhad branch (villages of Rutul, Kiche, Kufa, Kala, Luchek and Amsar), Shinaz branch (Shinaz and Una), Myukhrek-Ikhrek branch (Ikhrek, Myukhrek, Natsma, Fartma and Dzhilikhur) and Borch-Khnov branch (Borch, Khnov)."

    print(f"Task: {task}. Loading data (train/val/test split by source)...")
    if task == "dialect_to_dialect":
        train_df, val_df, test_list = load_split_data_dialect_to_dialect(
            csv_path=csv_path,
            source_settlement=source_settlement,
            target_settlement=target_settlement,
            seed=args.seed,
        )
        print(f"Dialect→dialect ({source_settlement} → {target_settlement}): Train: {len(train_df)} rows, Val: {len(val_df)} rows, Test: {len(test_list)} unique sources")
    else:
        train_df, val_df, test_list = load_split_data(csv_path=csv_path, settlement=settlement, seed=args.seed)
        print(f"Train: {len(train_df)} rows, Val: {len(val_df)} rows, Test: {len(test_list)} unique sources")

    if args.max_examples is not None:
        test_list = test_list[: args.max_examples]
        print(f"Limiting to first {args.max_examples} test example(s)")

    if args.print_first_prompt:
        _print_first_prompt(
            args.experiment, test_list, train_df, val_df, language_info, args.top_k, settlement,
            task=task, source_settlement=source_settlement, target_settlement=target_settlement,
        )
        return

    provider = None if (args.provider in (None, "auto")) else args.provider
    effective_provider = provider or _provider_for_model(args.llm)
    print(f"Experiment: {args.experiment}, LLM: {args.llm} (provider: {effective_provider})")
    if "language_info" in args.experiment:
        print(f"Language info: included in prompt ({len(language_info)} chars)")
    rows, avg_bleu, avg_chrf, avg_cer = run_experiment(
        experiment=args.experiment,
        test_list=test_list,
        train_df=train_df,
        val_df=val_df,
        llm_model=args.llm,
        language_info=language_info,
        top_k=args.top_k,
        settlement=settlement,
        task=task,
        source_settlement=source_settlement,
        target_settlement=target_settlement,
        api_key=args.api_key,
        provider=provider,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
        debug_llm=args.debug_llm,
    )

    if task == "dialect_to_dialect":
        out_path = args.output or f"{args.llm}_{source_settlement.lower()}_{target_settlement.lower()}_{args.experiment.replace('+', '_')}.csv"
    else:
        out_path = args.output or f"{args.llm}_{settlement.lower()}_{args.experiment.replace('+', '_')}.csv"
    df = pd.DataFrame(rows)
    df.loc[len(df)] = {
        "source": "(average)",
        "hypothesis": "",
        "llm_response": "",
        "references": "",
        "BLEU": round(avg_bleu, 4),
        "chrF": round(avg_chrf, 4),
        "CER": round(avg_cer, 4),
        "n_refs": "",
    }
    df.to_csv(out_path, index=False)
    print(f"Results saved to {out_path}")

    print("\n" + "=" * 60)
    print(f"LLM evaluation ({args.experiment})")
    print("=" * 60)
    print(f"  BLEU (avg):  {avg_bleu:.2f}  (higher is better)")
    print(f"  chrF (avg):  {avg_chrf:.2f}  (higher is better)")
    print(f"  CER (avg):   {avg_cer:.4f}  (lower is better)")
    print("=" * 60)


if __name__ == "__main__":
    main()
