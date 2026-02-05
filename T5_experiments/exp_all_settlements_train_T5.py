"""
Fine-tune T5-small for English → Rutul on ALL data, conditioned on settlement.

Input: "translate English to Rutul [Kina]: <source>" (or [Khnov], etc.)
Uses exp_all_settlements_data_loader for 80/10/10 train/val/test split by (source, settlement).
Saves best model by validation loss and final checkpoint.

Usage:
  python exp_all_settlements_train_T5.py --output_dir runs/exp_all_settlements
  python exp_all_settlements_train_T5.py --output_dir runs/exp_all_settlements --epochs 10 --batch_size 8
  python exp_all_settlements_train_T5.py --wandb_project rutul-mt --wandb_run_name all-settlements
"""

import argparse
import os

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments

from exp_all_settlements_data_loader import get_all_settlements_dataloaders

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()
DEFAULT_OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "runs", "exp_all_settlements")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune T5-small for English→Rutul (all data, conditioned on settlement)")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Checkpoint and log directory")
    parser.add_argument("--model_name", type=str, default="t5-small", help="Pretrained model name")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Per-device train/eval batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--max_source_length", type=int, default=128, help="Max input length")
    parser.add_argument("--max_target_length", type=int, default=128, help="Max target length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--csv_path", type=str, default=None, help="Path to rutul_data_translated.csv")
    parser.add_argument("--wandb_project", type=str, default="rutul-t5-all-settlements", help="Weights & Biases project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name (default: output_dir basename)")
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging")
    args = parser.parse_args()

    use_wandb = _WANDB_AVAILABLE and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or os.path.basename(os.path.normpath(args.output_dir)),
            config=vars(args),
        )
    elif not _WANDB_AVAILABLE and not args.no_wandb:
        print("Weights & Biases not installed. Install with: pip install wandb")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = T5Tokenizer.from_pretrained(args.model_name)
    model = T5ForConditionalGeneration.from_pretrained(args.model_name)

    csv_path = args.csv_path or os.path.join(_SCRIPT_DIR, "..", "rutul_data_translated.csv")
    train_loader, val_loader, test_loader = get_all_settlements_dataloaders(
        csv_path=csv_path,
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        batch_size=args.batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=args.seed,
    )
    train_dataset = train_loader.dataset
    eval_dataset = val_loader.dataset

    report_to = ["wandb"] if use_wandb else ["none"]
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to=report_to,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
    )

    trainer.train()
    best_dir = os.path.join(args.output_dir, "best")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"Saved best model and tokenizer to {best_dir}")


if __name__ == "__main__":
    main()
