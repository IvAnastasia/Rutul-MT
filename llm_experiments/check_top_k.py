"""
Check whether similarity-based top-k retrieval works for LLM few-shot context.

Supports:
  - en_to_rutul: English source → Rutul target. Uses sentence embeddings (cosine similarity).
  - dialect_to_dialect: Rutul (source dialect) → Rutul (target dialect). Uses Levenshtein
    similarity (no embeddings). Use --random_k to show k random pairs instead (baseline).

Usage:
  python check_top_k.py
  python check_top_k.py --top_k 5
  python check_top_k.py --query "The cat sat on the mat" --top_k 5
  python check_top_k.py --task dialect_to_dialect --source_settlement Kina --target_settlement Khnov --max_queries 3
  python check_top_k.py --task dialect_to_dialect --source_settlement Kina --target_settlement Khnov --random_k  # random k baseline
"""

import argparse
import random
import sys
from typing import Optional

import numpy as np

from evaluate_llm import (
    SENTENCE_TRANSFORMER_MODEL,
    load_split_data,
    load_split_data_dialect_to_dialect,
    get_train_dev_pairs,
    get_unique_sources_and_targets,
    get_top_k_examples_with_scores,
    get_top_k_examples_levenshtein,
)
from data_loader import DEFAULT_CSV_PATH

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


def get_random_k_examples(
    unique_sources: list,
    unique_targets: list,
    k: int,
    seed: Optional[int] = None,
) -> list:
    """Return k random (source, target, 0.0) pairs. No similarity score."""
    if seed is not None:
        random.seed(seed)
    n = len(unique_sources)
    if n == 0 or k <= 0:
        return []
    indices = random.sample(range(n), min(k, n))
    return [(unique_sources[i], unique_targets[i], 0.0) for i in indices]


def main():
    parser = argparse.ArgumentParser(
        description="Check similarity-based (or random) top-k retrieval for few-shot context"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="en_to_rutul",
        choices=["en_to_rutul", "dialect_to_dialect"],
        help="en_to_rutul: English→Rutul. dialect_to_dialect: Rutul source dialect → Rutul target dialect.",
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        default=None,
        help=f"Path to data CSV (default: {DEFAULT_CSV_PATH})",
    )
    parser.add_argument(
        "--settlement",
        type=str,
        default="Kina",
        help="For en_to_rutul: settlement (e.g. Kina, Khnov)",
    )
    parser.add_argument(
        "--source_settlement",
        type=str,
        default=None,
        help="For dialect_to_dialect: source dialect settlement (e.g. Kina)",
    )
    parser.add_argument(
        "--target_settlement",
        type=str,
        default=None,
        help="For dialect_to_dialect: target dialect settlement (e.g. Khnov)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for train/val/test split (and for --random_k)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of examples to retrieve (similarity-based or random with --random_k)",
    )
    parser.add_argument(
        "--random_k",
        action="store_true",
        help="For dialect_to_dialect: show k random pairs instead of Levenshtein-based top-k (baseline)",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Single query sentence. For en_to_rutul: English. For dialect_to_dialect: Rutul (source dialect). If not set, use test set.",
    )
    parser.add_argument(
        "--max_queries",
        type=int,
        default=3,
        help="If using test set, max number of query sentences to try (default: 3)",
    )
    args = parser.parse_args()

    csv_path = args.csv_path or DEFAULT_CSV_PATH
    task = args.task

    if task == "dialect_to_dialect":
        if not args.source_settlement or not args.target_settlement:
            print("For --task dialect_to_dialect you must set --source_settlement and --target_settlement.", file=sys.stderr)
            sys.exit(1)
        source_settlement = args.source_settlement.strip()
        target_settlement = args.target_settlement.strip()
        print(f"Loading data from {csv_path} (dialect→dialect: {source_settlement} → {target_settlement})...")
        train_df, val_df, test_list = load_split_data_dialect_to_dialect(
            csv_path=csv_path,
            source_settlement=source_settlement,
            target_settlement=target_settlement,
            seed=args.seed,
        )
        source_label = f"Rutul ({source_settlement})"
        target_label = f"Rutul ({target_settlement})"
    else:
        source_settlement = target_settlement = None
        print(f"Loading data from {csv_path} (settlement={args.settlement})...")
        train_df, val_df, test_list = load_split_data(
            csv_path=csv_path,
            settlement=args.settlement,
            seed=args.seed,
        )
        source_label = "English"
        target_label = "Rutul"

    train_sources, train_targets = get_train_dev_pairs(train_df, val_df)
    unique_sources, unique_targets = get_unique_sources_and_targets(train_sources, train_targets)
    n_unique = len(unique_sources)
    n_pairs = len(train_sources)
    print(f"Train+val: {n_pairs} pairs, {n_unique} unique sources")

    use_levenshtein = task == "dialect_to_dialect" and not args.random_k
    use_embeddings = task == "en_to_rutul"
    if args.random_k and task == "dialect_to_dialect":
        print("Using --random_k: showing k random pairs per query (baseline).")
        model = None
        unique_embeddings = None
    elif use_levenshtein:
        print("Dialect→dialect: using Levenshtein similarity (no embeddings).")
        model = None
        unique_embeddings = None
    else:
        print(f"Loading sentence transformer: {SENTENCE_TRANSFORMER_MODEL}...")
        if SentenceTransformer is None:
            print("Error: sentence_transformers not installed.", file=sys.stderr)
            print("Install: pip install sentence-transformers numpy", file=sys.stderr)
            sys.exit(1)
        model = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        unique_embeddings = np.asarray(
            model.encode(unique_sources, convert_to_numpy=True), dtype=np.float32
        )
        print(f"Embeddings shape: {unique_embeddings.shape} (one per unique source)")

    if args.query is not None:
        queries = [args.query.strip()]
        print(f"Query: 1 user-provided sentence")
    else:
        if not test_list:
            print("No test set and no --query. Nothing to check.", file=sys.stderr)
            sys.exit(1)
        queries = [src for src, _, _ in test_list[: args.max_queries]]
        print(f"Queries: {len(queries)} sentences from test set (max_queries={args.max_queries})")

    k = min(args.top_k, n_unique)
    if k < args.top_k:
        print(f"Note: top_k reduced to {k} (only {n_unique} unique sources)")

    for i, query in enumerate(queries):
        print()
        print("=" * 72)
        print(f"Query {i + 1}: {query}")
        print("=" * 72)

        if use_levenshtein:
            results = get_top_k_examples_levenshtein(
                unique_sources, unique_targets, query, k=k
            )
        elif use_embeddings and model is not None and unique_embeddings is not None:
            q_emb = model.encode([query], convert_to_numpy=True)[0].astype(np.float32)
            results = get_top_k_examples_with_scores(
                unique_sources,
                unique_targets,
                unique_embeddings,
                q_emb,
                k=k,
            )
        else:
            results = get_random_k_examples(unique_sources, unique_targets, k, seed=args.seed + i)

        if not results:
            print("  (no results)")
            continue
        for rank, (src, tgt, sim) in enumerate(results, 1):
            if use_levenshtein:
                print(f"  #{rank}  Levenshtein sim={sim:.4f}")
            elif use_embeddings:
                print(f"  #{rank}  cosine sim={sim:.4f}")
            else:
                print(f"  #{rank}  (random)")
            print(f"       {source_label}: {src}")
            print(f"       {target_label}: {tgt}")
            print()
    if use_levenshtein:
        print("Done. Top-k by Levenshtein similarity (dialect→dialect).")
    elif use_embeddings:
        print("Done. If top results are semantically similar to the query, top-k retrieval works.")
    else:
        print("Done. (Random baseline; no similarity used.)")


if __name__ == "__main__":
    main()
