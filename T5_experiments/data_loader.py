"""
Data loader for fine-tuning T5-small: English→variety and variety→variety translation.

- English→variety: get_dataloaders(settlement="Kina") → (English source, Rutul target) for one settlement.
- Variety→variety: get_dataloaders(source_settlement="Kina", target_settlement="Khnov") → (Rutul in source variety, Rutul in target variety); pairs aligned by English, multiple right translations per source.
"""

import os
import random
from typing import List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from transformers import T5Tokenizer

try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()

DEFAULT_CSV_PATH = os.path.join(_SCRIPT_DIR, "..", "rutul_data_translated.csv")
T5_PREFIX_EN_TO_RUTUL = "translate English to Rutul: "
DEFAULT_SETTLEMENT = "Kina"


def _prefix_variety_to_variety(source_settlement: str, target_settlement: str) -> str:
    """Prefix for variety→variety translation."""
    return f"translate Rutul [{source_settlement}] to Rutul [{target_settlement}]: "


class SettlementTranslationDataset(Dataset):
    """Dataset of (English source, Rutul target) pairs for a given settlement."""

    def __init__(
        self,
        csv_path: str = DEFAULT_CSV_PATH,
        tokenizer: Optional[T5Tokenizer] = None,
        max_source_length: int = 128,
        max_target_length: int = 128,
        settlement: str = DEFAULT_SETTLEMENT,
    ):
        self.tokenizer = tokenizer or T5Tokenizer.from_pretrained("t5-small")
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.settlement = settlement

        df = pd.read_csv(csv_path)
        df = df.loc[df["settlement"] == settlement].copy()
        df["source"] = df["source"].astype(str).str.strip()
        df["target"] = df["target"].astype(str).str.strip()
        df = df[(df["source"] != "") & (df["target"] != "") & (df["source"] != "nan") & (df["target"] != "nan")]
        self.sources = df["source"].tolist()
        self.targets = df["target"].tolist()
        assert len(self.sources) == len(self.targets)

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int) -> dict:
        source = str(self.sources[idx])
        target = str(self.targets[idx])
        input_text = T5_PREFIX_EN_TO_RUTUL + source

        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            target,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": model_inputs.input_ids.squeeze(0),
            "attention_mask": model_inputs.attention_mask.squeeze(0),
            "labels": labels,
        }


def _split_indices_by_source(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split row indices by unique source: 80/10/10 train/val/test.
    No source sentence appears in more than one split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    df = df.reset_index(drop=True)
    unique_sources = df["source"].unique().tolist()
    random.seed(seed)
    random.shuffle(unique_sources)
    n = len(unique_sources)
    n_train = int(n * train_ratio)
    n_val = max(1, int(n * val_ratio))
    n_test = max(0, n - n_train - n_val)
    if n_test == 0:
        n_val = n - n_train
    train_sources = set(unique_sources[:n_train])
    val_sources = set(unique_sources[n_train : n_train + n_val])
    test_sources = set(unique_sources[n_train + n_val :])

    train_indices = [i for i in range(len(df)) if df.loc[i, "source"] in train_sources]
    val_indices = [i for i in range(len(df)) if df.loc[i, "source"] in val_sources]
    test_indices = [i for i in range(len(df)) if df.loc[i, "source"] in test_sources]
    return train_indices, val_indices, test_indices


# --- Variety→variety: pairs (source variety sentence -> list of target variety refs), aligned by English ---

def _build_variety_to_variety_pairs(
    csv_path: str,
    source_settlement: str,
    target_settlement: str,
) -> List[Tuple[str, List[str], str]]:
    """
    For each English that has translations in both settlements, form (source_sent, list of target_sents, feature_description).
    Returns list of (source_rutul, list of target_rutul, feature_description); feature_description is per English (same for all refs of that source_rutul).
    """
    df = pd.read_csv(csv_path)
    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    df["settlement"] = df["settlement"].astype(str).str.strip()
    if "feature_description" in df.columns:
        df["feature_description"] = df["feature_description"].astype(str).str.strip()
    else:
        df["feature_description"] = ""
    df = df[
        (df["source"] != "") & (df["target"] != "")
        & (df["source"] != "nan") & (df["target"] != "nan")
        & (df["settlement"].isin([source_settlement, target_settlement]))
    ]
    df_a = df[df["settlement"] == source_settlement][["source", "target"]].rename(columns={"target": "rutul_a"})
    df_b = df[df["settlement"] == target_settlement][["source", "target"]].rename(columns={"target": "rutul_b"})
    # Align by English: each English -> list of rutul_a, list of rutul_b; get feature_description per English
    merged = df_a.merge(df_b, on="source", how="inner")
    merged = merged.drop_duplicates()
    if "feature_description" in df.columns:
        eng_feature = df[["source", "feature_description"]].drop_duplicates(subset=["source"])
        merged = merged.merge(eng_feature, on="source", how="left")
    else:
        merged["feature_description"] = ""
    merged["feature_description"] = merged["feature_description"].astype(str).fillna("").str.strip()
    # For each (rutul_a, rutul_b) pair, collect: source_sent -> list of target refs, and feature per source_rutul
    refs_by_source: dict = {}
    feature_by_source: dict = {}
    for _, row in merged.iterrows():
        a, b = str(row["rutul_a"]).strip(), str(row["rutul_b"]).strip()
        if a == "" or b == "" or a == "nan" or b == "nan":
            continue
        refs_by_source.setdefault(a, []).append(b)
        feature_by_source[a] = str(row.get("feature_description", "") or "").strip()
    # Deduplicate refs per source
    for k in refs_by_source:
        refs_by_source[k] = list(dict.fromkeys(refs_by_source[k]))
    return [(src, refs, feature_by_source.get(src, "")) for src, refs in refs_by_source.items()]


def _split_indices_by_source_list(
    pairs: List[Tuple[str, List[str]]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """Split indices by unique source (first element of each pair). 80/10/10. No source in more than one split."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    sources = [p[0] for p in pairs]
    unique_sources = list(dict.fromkeys(sources))
    random.seed(seed)
    random.shuffle(unique_sources)
    n = len(unique_sources)
    n_train = int(n * train_ratio)
    n_val = max(1, int(n * val_ratio))
    n_test = max(0, n - n_train - n_val)
    if n_test == 0:
        n_val = n - n_train
    train_sources = set(unique_sources[:n_train])
    val_sources = set(unique_sources[n_train : n_train + n_val])
    test_sources = set(unique_sources[n_train + n_val :])
    train_indices = [i for i in range(len(pairs)) if sources[i] in train_sources]
    val_indices = [i for i in range(len(pairs)) if sources[i] in val_sources]
    test_indices = [i for i in range(len(pairs)) if sources[i] in test_sources]
    return train_indices, val_indices, test_indices


class VarietyToVarietyDataset(Dataset):
    """Dataset of (source variety sentence, target variety sentence) with multiple refs per source; samples one target per __getitem__."""

    def __init__(
        self,
        pairs: List[Tuple[str, List[str]]],
        tokenizer: Optional[T5Tokenizer] = None,
        max_source_length: int = 128,
        max_target_length: int = 128,
        source_settlement: str = "Kina",
        target_settlement: str = "Khnov",
    ):
        self.tokenizer = tokenizer or T5Tokenizer.from_pretrained("t5-small")
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length
        self.pairs = pairs
        self.prefix = _prefix_variety_to_variety(source_settlement, target_settlement)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        pair = self.pairs[idx]
        source, refs = pair[0], pair[1]  # support (src, refs) or (src, refs, feature_description)
        source = str(source)
        target = str(random.choice(refs))
        input_text = self.prefix + source

        model_inputs = self.tokenizer(
            input_text,
            max_length=self.max_source_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = self.tokenizer(
            target,
            max_length=self.max_target_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": model_inputs.input_ids.squeeze(0),
            "attention_mask": model_inputs.attention_mask.squeeze(0),
            "labels": labels,
        }


def get_dataloaders_variety_to_variety(
    csv_path: str = DEFAULT_CSV_PATH,
    tokenizer: Optional[T5Tokenizer] = None,
    max_source_length: int = 128,
    max_target_length: int = 128,
    batch_size: int = 16,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
    source_settlement: str = "Kina",
    target_settlement: str = "Khnov",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Returns (train_loader, val_loader, test_loader) for variety→variety. Pairs aligned by English; multiple refs per source."""
    pairs = _build_variety_to_variety_pairs(csv_path, source_settlement, target_settlement)
    if not pairs:
        raise ValueError(f"No (source, target) pairs found for {source_settlement} → {target_settlement}. Check CSV and settlement names.")
    train_indices, val_indices, test_indices = _split_indices_by_source_list(
        pairs, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    dataset = VarietyToVarietyDataset(
        pairs=pairs,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        source_settlement=source_settlement,
        target_settlement=target_settlement,
    )
    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True if torch.cuda.is_available() else False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True if torch.cuda.is_available() else False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True if torch.cuda.is_available() else False,
    )
    return train_loader, val_loader, test_loader


# Backward compatibility
T5_PREFIX = T5_PREFIX_EN_TO_RUTUL


def get_dataloaders(
    csv_path: str = DEFAULT_CSV_PATH,
    tokenizer: Optional[T5Tokenizer] = None,
    max_source_length: int = 128,
    max_target_length: int = 128,
    batch_size: int = 16,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    num_workers: int = 0,
    settlement: Optional[str] = None,
    source_settlement: Optional[str] = None,
    target_settlement: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader).

    - English→variety: set settlement (or target_settlement) only. Pairs (English source, Rutul target).
    - Variety→variety: set source_settlement and target_settlement (both, and different). Pairs (Rutul in source variety, Rutul in target variety) aligned by English; multiple right translations per source.

    Args:
        csv_path: Path to rutul_data_translated.csv
        tokenizer: T5 tokenizer (default: t5-small)
        max_source_length, max_target_length: Max lengths
        batch_size, train_ratio, val_ratio, test_ratio, seed, num_workers: DataLoader/split options
        settlement: For English→variety: target settlement (e.g. "Kina").
        source_settlement, target_settlement: For variety→variety: source and target settlement (e.g. "Kina", "Khnov").
    """
    if target_settlement is not None and source_settlement is not None and source_settlement != target_settlement:
        return get_dataloaders_variety_to_variety(
            csv_path=csv_path,
            tokenizer=tokenizer,
            max_source_length=max_source_length,
            max_target_length=max_target_length,
            batch_size=batch_size,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            num_workers=num_workers,
            source_settlement=source_settlement,
            target_settlement=target_settlement,
        )
    settlement = settlement if settlement is not None else (target_settlement if target_settlement is not None else DEFAULT_SETTLEMENT)

    df = pd.read_csv(csv_path)
    df = df.loc[df["settlement"] == settlement].copy()
    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    df = df[(df["source"] != "") & (df["target"] != "") & (df["source"] != "nan") & (df["target"] != "nan")]
    df = df.reset_index(drop=True)

    train_indices, val_indices, test_indices = _split_indices_by_source(
        df, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    dataset = SettlementTranslationDataset(
        csv_path=csv_path,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
        settlement=settlement,
    )
    train_ds = Subset(dataset, train_indices)
    val_ds = Subset(dataset, val_indices)
    test_ds = Subset(dataset, test_indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders(settlement="Kina", batch_size=4)
    print(f"Train: {len(train_loader.dataset)} samples, Val: {len(val_loader.dataset)} samples, Test: {len(test_loader.dataset)} samples")
    batch = next(iter(train_loader))
    print("Batch keys:", batch.keys())
    print("input_ids shape:", batch["input_ids"].shape)
    print("labels shape:", batch["labels"].shape)
