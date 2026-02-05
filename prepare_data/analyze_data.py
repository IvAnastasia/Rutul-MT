"""
Create CSV and LaTeX tables with counts of features and examples per settlement
from rutul_data_ready_to_translate.csv, plus totals.
"""

import os
import argparse

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(SCRIPT_DIR, "rutul_data_ready_to_translate.csv")
DEFAULT_CSV_OUT = os.path.join(SCRIPT_DIR, "settlement_feature_example_counts.csv")
DEFAULT_TEX_OUT = os.path.join(SCRIPT_DIR, "settlement_feature_example_counts.tex")


def load_and_aggregate(csv_path: str) -> pd.DataFrame:
    """Load CSV and return a DataFrame with settlement, n_features, n_subfeatures, n_examples (per settlement).
    Features = distinct feature_id (or feature_title). Subfeatures = distinct (feature_id, value) pairs.
    """
    df = pd.read_csv(csv_path)
    if "settlement" not in df.columns:
        raise ValueError(f"CSV must have a 'settlement' column. Found: {list(df.columns)}")
    # Feature: use feature_id if present, else feature_title
    if "feature_id" in df.columns:
        feature_col = "feature_id"
    elif "feature_title" in df.columns:
        feature_col = "feature_title"
    else:
        feature_col = None
    if feature_col is None:
        raise ValueError("CSV must have 'feature_id' or 'feature_title' for feature count.")
    if "value" not in df.columns:
        raise ValueError("CSV must have a 'value' column for subfeature count.")

    # Drop rows with missing settlement
    df = df[df["settlement"].notna() & (df["settlement"].astype(str).str.strip() != "")]
    df = df.assign(settlement=df["settlement"].astype(str).str.strip())

    # Subfeatures = distinct (feature_id, value) per settlement
    df = df.assign(_fv=df[feature_col].astype(str) + "\0" + df["value"].astype(str))

    per_settlement = (
        df.groupby("settlement", as_index=False)
        .agg(
            n_features=(feature_col, "nunique"),
            n_subfeatures=("_fv", "nunique"),
            n_examples=(feature_col, "count"),
        )
    )
    return per_settlement


def run(input_path: str, csv_out: str, tex_out: str) -> None:
    df = load_and_aggregate(input_path)
    # Sort by settlement name
    df = df.sort_values("settlement").reset_index(drop=True)

    # Total row: total examples = sum; total features and subfeatures = unique across all data
    total_examples = df["n_examples"].sum()
    full = pd.read_csv(input_path)
    full = full[full["settlement"].notna() & (full["settlement"].astype(str).str.strip() != "")]
    if "feature_id" in full.columns:
        fc = "feature_id"
    else:
        fc = "feature_title"
    total_features = full[fc].nunique()
    full = full.assign(_fv=full[fc].astype(str) + "\0" + full["value"].astype(str))
    total_subfeatures = full["_fv"].nunique()
    total_row = pd.DataFrame(
        [
            {
                "settlement": "Total",
                "n_features": total_features,
                "n_subfeatures": total_subfeatures,
                "n_examples": total_examples,
            }
        ]
    )
    out_df = pd.concat([df, total_row], ignore_index=True)

    os.makedirs(os.path.dirname(csv_out) or ".", exist_ok=True)
    out_df.to_csv(csv_out, index=False)
    print(f"Wrote {csv_out}")

    # LaTeX table
    latex = dataframe_to_latex(out_df)
    os.makedirs(os.path.dirname(tex_out) or ".", exist_ok=True)
    with open(tex_out, "w") as f:
        f.write(latex)
    print(f"Wrote {tex_out}")


def dataframe_to_latex(df: pd.DataFrame) -> str:
    """Format DataFrame as a LaTeX table (settlement, n_features, n_subfeatures, n_examples)."""
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Settlement & \\# Features & \\# Subfeatures & \\# Examples \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        sett = str(row["settlement"])
        n_f = int(row["n_features"])
        n_s = int(row["n_subfeatures"])
        n_e = int(row["n_examples"])
        if sett == "Total":
            lines.append("\\midrule")
        lines.append(f"{sett} & {n_f} & {n_s} & {n_e} \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\caption{Number of features, subfeatures (feature--value pairs), and examples per settlement (from \\texttt{rutul\\_data\\_ready\\_to\\_translate.csv}).}")
    lines.append("\\label{tab:settlement-feature-example-counts}")
    lines.append("\\end{table}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Count features and examples per settlement; output CSV and LaTeX tables.")
    parser.add_argument("--input", "-i", default=DEFAULT_INPUT, help="Input CSV path")
    parser.add_argument("--csv", "-c", default=DEFAULT_CSV_OUT, help="Output CSV path")
    parser.add_argument("--tex", "-t", default=DEFAULT_TEX_OUT, help="Output LaTeX path")
    args = parser.parse_args()
    run(args.input, args.csv, args.tex)


if __name__ == "__main__":
    main()
