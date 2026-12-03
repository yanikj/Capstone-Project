"""
Evaluation Sampling Tool for Timeline Extraction
------------------------------------------------
Selects a reproducible random sample (default 25%) of extracted timeline events per CSV,
exporting separate evaluation CSV and JSON files to 'output/eval/' along with a master sample
and human annotation columns.

Usage:
    python evaluation_sampler.py
    python evaluation_sampler.py --fraction 0.25 --seed 42
    python evaluation_sampler.py --input-dir "output" --output-dir "output/eval"
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


# --- Paths & Configuration ---

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = BASE_DIR / "output"
DEFAULT_EVAL_DIR = DEFAULT_INPUT_DIR / "eval"

# Default Human Annotation / Evaluation Columns
EVAL_ANNOTATION_COLUMNS = [
    "eval_event_is_valid",          # [yes / no / partial] Is this a genuine historical event?
    "eval_dating_accurate",         # [yes / no] Is the extracted dating (year_start/year_end) correct?
    "eval_correct_year_start",      # Corrected start year if inaccurate
    "eval_correct_year_end",        # Corrected end year if inaccurate
    "eval_epoch_accurate",          # [yes / no] Is epoch classification historically plausible?
    "eval_correct_epoch",           # Corrected epoch (medieval, transitional, early_modern, unclear)
    "eval_event_types_accurate",    # [yes / no] Are event types accurate?
    "eval_text_evidence_faithful",  # [yes / no] Does text evidence support the event faithfully?
    "eval_human_notes",             # Free-text commentary / historiographical rationale
]


def find_source_csv_files(input_dir, include_undated=False):
    """Finds all valid source timeline CSVs in the target directory."""
    p = Path(input_dir)
    if not p.exists():
        return []
    
    files = sorted(
        f for f in p.glob("*.csv")
        if not f.name.startswith("_") and not f.name.startswith("all_sources") and not f.parent.name == "eval"
    )
    if not include_undated:
        files = [f for f in files if not f.name.endswith("_undated.csv")]
    return files


def sample_dataframe(df, fraction=0.25, seed=42, stratify_col="epoch_classification"):
    """
    Randomly samples `fraction` (default 25%) of rows from df.
    If stratify_col is present in df, performs stratified sampling to ensure
    smaller categories (e.g. 'transitional') are proportionally represented.
    """
    total_rows = len(df)
    if total_rows == 0:
        return df.copy()

    target_n = max(1, math.ceil(total_rows * fraction))
    if target_n >= total_rows:
        sample_df = df.copy()
        sample_df = sample_df.sample(frac=1.0, random_state=seed) if seed is not None else sample_df
        return sample_df

    # Stratified sampling if requested and column is available
    if stratify_col and stratify_col in df.columns:
        rng = np.random.RandomState(seed) if seed is not None else np.random.RandomState()
        sampled_indices = []

        # Group by column to calculate proportional allocations
        grouped = df.groupby(stratify_col, group_keys=False)
        for val, group in grouped:
            g_len = len(group)
            g_target = max(1, round(g_len * fraction))
            g_target = min(g_len, g_target)
            if seed is not None:
                chosen_idx = rng.choice(group.index, size=g_target, replace=False)
            else:
                chosen_idx = np.random.choice(group.index, size=g_target, replace=False)
            sampled_indices.extend(chosen_idx)

        # Adjust total sample size to exact target_n if rounding produced slight divergence
        sampled_set = set(sampled_indices)
        if len(sampled_set) < target_n:
            remaining = [idx for idx in df.index if idx not in sampled_set]
            fill_n = min(len(remaining), target_n - len(sampled_set))
            if fill_n > 0:
                sampled_indices.extend(rng.choice(remaining, size=fill_n, replace=False))
        elif len(sampled_set) > target_n and target_n > 1:
            sampled_indices = rng.choice(list(sampled_set), size=target_n, replace=False).tolist()

        sample_df = df.loc[sorted(sampled_indices)].copy()
    else:
        sample_df = df.sample(n=target_n, random_state=seed).sort_index().copy()

    return sample_df


def add_eval_columns(df):
    """Appends empty evaluation annotation columns to the sample DataFrame."""
    df_eval = df.copy()
    for col in EVAL_ANNOTATION_COLUMNS:
        if col not in df_eval.columns:
            df_eval[col] = ""
    return df_eval


def run_evaluation_sampling(
    input_dir=None,
    output_dir=None,
    fraction=0.25,
    seed=42,
    stratified=True,
    include_undated=False,
    with_annotation_columns=True,
):
    """
    Main orchestrator for evaluation sampling.
    Reads all source CSVs, calculates 25% sample size, draws samples,
    and writes CSV + JSON files to the output evaluation folder.
    """
    in_dir = Path(input_dir) if input_dir else DEFAULT_INPUT_DIR
    out_dir = Path(output_dir) if output_dir else in_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = find_source_csv_files(in_dir, include_undated=include_undated)
    if not csv_files:
        print(f"Error: No source timeline CSV files found in '{in_dir}'.")
        return []

    print(f"\n=======================================================")
    print(f" Timeline Data Evaluation Sampling Tool")
    print(f" Input Directory:  {in_dir}")
    print(f" Output Directory: {out_dir}")
    print(f" Sample Rate:      {fraction * 100:.1f}%")
    print(f" Random Seed:      {seed} (reproducible)")
    print(f" Stratified:       {'Yes (by epoch_classification)' if stratified else 'No (pure random)'}")
    print(f" Annotation Cols:  {'Yes' if with_annotation_columns else 'No'}")
    print(f" Files Found:      {len(csv_files)}")
    print(f"=======================================================\n")

    summary_records = []
    all_sampled_dfs = []

    for csv_file in csv_files:
        stem = csv_file.stem
        try:
            df = pd.read_csv(csv_file, encoding="utf-8-sig")
        except Exception as e:
            print(f"  [Error] Could not read '{csv_file.name}': {e}")
            continue

        total_rows = len(df)
        if total_rows == 0:
            print(f"  [Skipped] '{csv_file.name}' is empty (0 rows).")
            continue

        # Draw 25% random sample
        sample_df = sample_dataframe(
            df=df,
            fraction=fraction,
            seed=seed,
            stratify_col="epoch_classification" if stratified else None,
        )
        sample_n = len(sample_df)
        sample_pct = (sample_n / total_rows * 100) if total_rows > 0 else 0

        # Optionally attach human annotation columns
        if with_annotation_columns:
            export_df = add_eval_columns(sample_df)
        else:
            export_df = sample_df.copy()

        # Insert metadata tracking
        export_df.insert(0, "sample_unit_id", [f"{stem}_sample_{i+1:03d}" for i in range(sample_n)])

        # Save individual evaluation CSV
        out_csv = out_dir / f"{stem}_eval_sample.csv"
        export_df.to_csv(out_csv, index=False, encoding="utf-8-sig", float_format="%.0f")

        # Save individual evaluation JSON
        out_json = out_dir / f"{stem}_eval_sample.json"
        # Convert records to JSON-friendly list of dictionaries
        json_records = export_df.replace({np.nan: None}).to_dict(orient="records")
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(
                {
                    "source_file": csv_file.name,
                    "source_total_events": total_rows,
                    "sample_fraction": fraction,
                    "sample_size": sample_n,
                    "sample_percentage": round(sample_pct, 2),
                    "random_seed": seed,
                    "created_at": datetime.now().isoformat(),
                    "events": json_records,
                },
                jf,
                ensure_ascii=False,
                indent=2,
            )

        print(f"  -> {stem[:45]:45s} | Total: {total_rows:4d} | Sample 25%: {sample_n:3d} ({sample_pct:.1f}%)")
        print(f"     [CSV]  {out_csv.name}")
        print(f"     [JSON] {out_json.name}")

        all_sampled_dfs.append(export_df)
        summary_records.append({
            "source_file": csv_file.name,
            "source_stem": stem,
            "total_events": total_rows,
            "sample_size": sample_n,
            "sample_percentage": round(sample_pct, 2),
            "csv_path": str(out_csv.resolve()),
            "json_path": str(out_json.resolve()),
        })

    # Export Consolidated Master Evaluation Files across all sources
    if all_sampled_dfs:
        master_df = pd.concat(all_sampled_dfs, ignore_index=True)
        master_csv = out_dir / "master_eval_sample.csv"
        master_df.to_csv(master_csv, index=False, encoding="utf-8-sig", float_format="%.0f")

        master_json = out_dir / "master_eval_sample.json"
        master_records = master_df.replace({np.nan: None}).to_dict(orient="records")
        total_corpus_events = sum(r["total_events"] for r in summary_records)
        total_corpus_sampled = sum(r["sample_size"] for r in summary_records)

        with open(master_json, "w", encoding="utf-8") as mjf:
            json.dump(
                {
                    "dataset_description": "Master Evaluation Sample (25% random sample across all sources)",
                    "created_at": datetime.now().isoformat(),
                    "total_sources": len(summary_records),
                    "total_corpus_events": total_corpus_events,
                    "total_sampled_events": total_corpus_sampled,
                    "overall_sample_percentage": round(total_corpus_sampled / total_corpus_events * 100, 2) if total_corpus_events > 0 else 0,
                    "random_seed": seed,
                    "sources_summary": summary_records,
                    "sampled_events": master_records,
                },
                mjf,
                ensure_ascii=False,
                indent=2,
            )

        print(f"\n-------------------------------------------------------")
        print(f" Master Evaluation Sample successfully created:")
        print(f"   Corpus Total:   {total_corpus_events} events")
        print(f"   Sampled Total:  {total_corpus_sampled} events ({total_corpus_sampled / total_corpus_events * 100:.1f}%)")
        print(f"   Master CSV:     {master_csv.name}")
        print(f"   Master JSON:    {master_json.name}")
        print(f"-------------------------------------------------------\n")

    return summary_records


def main():
    parser = argparse.ArgumentParser(description="Timeline Data Evaluation Sampling Tool (25% random sample).")
    parser.add_argument("--input-dir", "-i", type=str, default=None, help="Input directory containing source timeline CSVs (default: output).")
    parser.add_argument("--output-dir", "-o", type=str, default=None, help="Output directory for evaluation samples (default: output/eval).")
    parser.add_argument("--fraction", "-f", type=float, default=0.25, help="Sampling fraction (default: 0.25 for 25%%).")
    parser.add_argument("--seed", "-s", type=int, default=42, help="Random seed for reproducibility (default: 42).")
    parser.add_argument("--no-stratified", action="store_true", help="Disable stratified sampling by epoch_classification.")
    parser.add_argument("--include-undated", action="store_true", help="Also sample from '_undated.csv' files.")
    parser.add_argument("--no-eval-cols", action="store_true", help="Do not add empty human evaluation annotation columns.")
    args = parser.parse_args()

    run_evaluation_sampling(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        fraction=args.fraction,
        seed=args.seed,
        stratified=not args.no_stratified,
        include_undated=args.include_undated,
        with_annotation_columns=not args.no_eval_cols,
    )


if __name__ == "__main__":
    main()
