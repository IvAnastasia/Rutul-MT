"""
Fine-tune T5-small for English→variety or variety→variety translation.

- English→variety: --settlement Kina → (English source, Rutul target) for one settlement.
- Variety→variety: --source_settlement Kina --target_settlement Khnov → (Rutul in source variety, Rutul in target variety); pairs aligned by English, multiple right translations per source.

Uses data_loader for 80/10/10 train/val/test split by unique source.
Saves best model by validation loss and final checkpoint.

Usage:
  # English → Rutul (Kina)
  python exp1_train_T5.py --settlement Kina
  # English → Rutul (Khnov)
  python exp1_train_T5.py --settlement Khnov
  # Variety → variety (Kina → Khnov)
  python exp1_train_T5.py --source_settlement Kina --target_settlement Khnov
  python exp1_train_T5.py --epochs 10 --batch_size 8
"""

import argparse
import os

import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments

try:
    from data_loader import get_dataloaders
except ImportError:
    from exp1_data_loader import get_dataloaders

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

try:
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _SCRIPT_DIR = os.getcwd()


def main():
    parser = argparse.ArgumentParser(description="Fine-tune T5-small: English→variety or variety→variety")
    parser.add_argument("--settlement", type=str, default=None, help="For English→variety: target settlement (e.g. Kina, Khnov)")
    parser.add_argument("--source_settlement", type=str, default=None, help="For variety→variety: source settlement (e.g. Kina)")
    parser.add_argument("--target_settlement", type=str, default=None, help="For variety→variety: target settlement (e.g. Khnov). With --settlement only: ignored.")
    parser.add_argument("--output_dir", type=str, default=None, help="Checkpoint dir (default: runs/exp1_<settlement> or runs/exp1_<src>_<tgt>)")
    parser.add_argument("--model_name", type=str, default="t5-small", help="Pretrained model name")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Per-device train/eval batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--max_source_length", type=int, default=128, help="Max input length")
    parser.add_argument("--max_target_length", type=int, default=128, help="Max target length")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--csv_path", type=str, default=None, help="Path to rutul_data_translated.csv")
    parser.add_argument("--wandb_project", type=str, default="rutul-t5", help="Weights & Biases project name")
    parser.add_argument("--wandb_run_name", type=str, default=None, help="W&B run name (default: output_dir basename)")
    parser.add_argument("--no_wandb", action="store_true", help="Disable Weights & Biases logging")
    args = parser.parse_args()

    # Infer mode and output_dir
    variety_to_variety = (
        args.source_settlement is not None
        and args.target_settlement is not None
        and args.source_settlement != args.target_settlement
    )
    if variety_to_variety:
        run_name = f"{args.source_settlement.lower()}_{args.target_settlement.lower()}"
        output_dir = args.output_dir or os.path.join(_SCRIPT_DIR, "runs", f"exp1_{run_name}")
        mode_str = f"variety→variety ({args.source_settlement} → {args.target_settlement})"
    else:
        settlement = args.settlement or args.target_settlement or "Kina"
        output_dir = args.output_dir or os.path.join(_SCRIPT_DIR, "runs", f"exp1_eng_{settlement.lower()}")
        mode_str = f"English→variety ({settlement})"

    use_wandb = _WANDB_AVAILABLE and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or os.path.basename(os.path.normpath(output_dir)),
            config={**vars(args), "mode": mode_str},
        )
    elif not _WANDB_AVAILABLE and not args.no_wandb:
        print("Weights & Biases not installed. Install with: pip install wandb")

    print(f"Mode: {mode_str}")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    tokenizer = T5Tokenizer.from_pretrained(args.model_name)
    model = T5ForConditionalGeneration.from_pretrained(args.model_name)

    csv_path = args.csv_path or os.path.join(_SCRIPT_DIR, "..", "rutul_data_translated.csv")
    train_loader, val_loader, test_loader = get_dataloaders(
        csv_path=csv_path,
        tokenizer=tokenizer,
        max_source_length=args.max_source_length,
        max_target_length=args.max_target_length,
        batch_size=args.batch_size,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=args.seed,
        settlement=args.settlement,
        source_settlement=args.source_settlement,
        target_settlement=args.target_settlement,
    )
    train_dataset = train_loader.dataset
    eval_dataset = val_loader.dataset

    # Training config
    report_to = ["wandb"] if use_wandb else ["none"]
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_dir=os.path.join(output_dir, "logs"),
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
    best_dir = os.path.join(output_dir, "best")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"Saved best model and tokenizer to {best_dir}")


if __name__ == "__main__":
    main()
