"""
Data loader for fine-tuning T5-small: English → Rutul on ALL data, conditioned on settlement.

Input format: "translate English to Rutul [Kina]: <source>" (or [Khnov], [Shinaz], etc.)
so the model learns to produce the dialect of the given settlement.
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

T5_PREFIX_BASE = "translate English to Rutul "


def prefix_for_settlement(settlement: str) -> str:
    """Input prefix that conditions on settlement, e.g. 'translate English to Rutul [Kina]: '."""
    return f"{T5_PREFIX_BASE}[{settlement}]: "


class AllSettlementsTranslationDataset(Dataset):
    """Dataset of (English source, Rutul target) for all settlements; input is conditioned on settlement."""

    def __init__(
        self,
        csv_path: str = DEFAULT_CSV_PATH,
        tokenizer: Optional[T5Tokenizer] = None,
        max_source_length: int = 128,
        max_target_length: int = 128,
    ):
        self.tokenizer = tokenizer or T5Tokenizer.from_pretrained("t5-small")
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

        df = pd.read_csv(csv_path)
        # All settlements; drop rows with missing or empty source/target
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
        self.sources = df["source"].tolist()
        self.targets = df["target"].tolist()
        self.settlements = df["settlement"].tolist()
        assert len(self.sources) == len(self.targets) == len(self.settlements)

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int) -> dict:
        source = str(self.sources[idx])
        target = str(self.targets[idx])
        settlement = str(self.settlements[idx])
        input_text = prefix_for_settlement(settlement) + source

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


def _split_indices_by_source_settlement(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Split row indices by unique (source, settlement) pairs: 80/10/10 train/val/test.
    No (source, settlement) pair appears in more than one split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    df = df.reset_index(drop=True)
    keys = list(zip(df["source"].tolist(), df["settlement"].tolist()))
    unique_pairs = list(dict.fromkeys(keys))  # preserve order, unique
    random.seed(seed)
    random.shuffle(unique_pairs)
    n = len(unique_pairs)
    n_train = int(n * train_ratio)
    n_val = max(1, int(n * val_ratio))
    n_test = max(0, n - n_train - n_val)
    if n_test == 0:
        n_val = n - n_train
    train_set = set(unique_pairs[:n_train])
    val_set = set(unique_pairs[n_train : n_train + n_val])
    test_set = set(unique_pairs[n_train + n_val :])

    train_indices = [i for i in range(len(df)) if (df.loc[i, "source"], df.loc[i, "settlement"]) in train_set]
    val_indices = [i for i in range(len(df)) if (df.loc[i, "source"], df.loc[i, "settlement"]) in val_set]
    test_indices = [i for i in range(len(df)) if (df.loc[i, "source"], df.loc[i, "settlement"]) in test_set]
    return train_indices, val_indices, test_indices


def get_all_settlements_dataloaders(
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
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader, test_loader) for English→Rutul on all data conditioned on settlement.

    80/10/10 split by unique (source, settlement): no (source, settlement) appears in more than one split.

    Args:
        csv_path: Path to rutul_data_translated.csv
        tokenizer: T5 tokenizer (default: t5-small)
        max_source_length: Max input length
        max_target_length: Max target length
        batch_size: Batch size
        train_ratio: Fraction of (source, settlement) pairs for train (default 0.8)
        val_ratio: Fraction for val (default 0.1)
        test_ratio: Fraction for test (default 0.1)
        seed: Random seed for split
        num_workers: DataLoader num_workers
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

    train_indices, val_indices, test_indices = _split_indices_by_source_settlement(
        df, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    dataset = AllSettlementsTranslationDataset(
        csv_path=csv_path,
        tokenizer=tokenizer,
        max_source_length=max_source_length,
        max_target_length=max_target_length,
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
    train_loader, val_loader, test_loader = get_all_settlements_dataloaders(batch_size=4)
    print(
        f"Train: {len(train_loader.dataset)} samples, Val: {len(val_loader.dataset)} samples, Test: {len(test_loader.dataset)} samples"
    )
    batch = next(iter(train_loader))
    print("Batch keys:", batch.keys())
    print("input_ids shape:", batch["input_ids"].shape)
    print("labels shape:", batch["labels"].shape)
