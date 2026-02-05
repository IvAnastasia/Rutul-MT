"""
LLM translation for Rutul data: translate stimuli that have no source from Russian to English.

Only rows where source is empty are considered. Collects all unique Russian stimuli,
translates each unique string once, then writes the English result to source for every
row that had that stimuli (avoids translating the same text many times).

Where to store the key (pick one):
  - Environment variable: export OPENAI_API_KEY=sk-... (in shell or ~/.zshrc)
  - .env file in this folder: add line OPENAI_API_KEY=sk-... (script loads it if python-dotenv is installed; add .env to .gitignore)

Usage:
  pip install openai
  python translate_with_llm.py   # if key is in .env or already exported

Options:
  --input   CSV to read (default: rutul_data_ready_to_translate.csv)
  --output  CSV to write (default: rutul_data_translated.csv)
  --model   OpenAI model (default: gpt-4o-mini)
"""

import argparse
import os
import re
import pandas as pd

# Load .env from script directory (optional: pip install python-dotenv)
try:
    from dotenv import load_dotenv
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    load_dotenv(os.path.join(_script_dir, ".env"))
except ImportError:
    pass


def is_russian(s) -> bool:
    if not s or not isinstance(s, str):
        return False
    return bool(re.search(r"[\u0400-\u04FF]", s))


def main():
    parser = argparse.ArgumentParser(description="Translate missing source (Russian → English) via LLM")
    parser.add_argument("--input", default="rutul_data_ready_to_translate.csv", help="Input CSV")
    parser.add_argument("--output", default="rutul_data_translated.csv", help="Output CSV")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name")
    args = parser.parse_args()
    out_path = args.output

    try:
        from openai import OpenAI
    except ImportError:
        print("Install openai: pip install openai")
        return
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Set OPENAI_API_KEY environment variable")
        return

    df = pd.read_csv(args.input)
    missing = df["source"].isna() | (df["source"].astype(str).str.strip() == "")
    to_translate_mask = missing & df["stimuli"].apply(is_russian)

    # Collect unique Russian stimuli that need translation (no duplicate API calls)
    stimuli_series = df.loc[to_translate_mask, "stimuli"].astype(str).str.strip()
    unique_stimuli = stimuli_series[stimuli_series != ""].unique().tolist()

    if not unique_stimuli:
        print("No rows to translate (all have source or no Russian stimuli).")
        df.to_csv(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")
        return

    print(f"Found {len(unique_stimuli)} unique Russian stimuli to translate (affecting {to_translate_mask.sum()} rows).")
    client = OpenAI(api_key=api_key)

    # Translate each unique stimuli once: stimuli -> English
    stimuli_to_english = {}
    for i, text in enumerate(unique_stimuli):
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": "Translate the following from Russian to English. These are stimuli from linguistic work, they may look abrupt, it is okay, translate exactly as is. Output only the translation, no explanation."},
                    {"role": "user", "content": text},
                ],
                max_tokens=300,
            )
            trans = (resp.choices[0].message.content or "").strip()
            if trans:
                stimuli_to_english[text] = trans
        except Exception as e:
            print(f"  Error translating {repr(text)[:50]}...: {e}")
        if (i + 1) % 50 == 0:
            print(f"  Translated {i + 1}/{len(unique_stimuli)} unique stimuli")

    # Write English result to source for every row where source is empty and stimuli is Russian
    for idx in df.index:
        if not to_translate_mask.loc[idx]:
            continue
        stim = str(df.at[idx, "stimuli"]).strip()
        if stim in stimuli_to_english:
            df.at[idx, "source"] = stimuli_to_english[stim]

    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
