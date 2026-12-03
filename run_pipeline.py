"""
Timeline Data Extraction Pipeline (1420-1550)
---------------------------------------------
Extracts historical events and artworks from PDF textbooks using LLMs (Gemini, OpenAI, Ollama, Anthropic)
and saves the structured records as normalized CSV files.

Modules:
- schemas.py: Pydantic schemas for LLM Structured Outputs
- prompts.py: Historical & Art-Historical system instructions
- ocr_utils.py: Text cleaning & OCR year normalization
- llm_extractor.py: Universal LLM client, cache handling, backoff retry & rate-limiting
- consolidation.py: Generalized title matching & Union-Find deduplication
- date_normalizer.py: Historical fuzzy date normalization (ISO 8601-2 EDTF)
"""

import os
import sys
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from prompts import is_art_history_book
from ocr_utils import clean_ocr_text
from llm_extractor import (
    get_llm_client,
    load_cache,
    extract_events_from_page,
    load_env_variables,
    update_and_get_active_chapter,
    parse_and_cache_book_toc,
    audit_historical_accuracy,
    resolve_model_name,
)
from consolidation import consolidate_events
from date_normalizer import normalize_dates_in_df, save_timeline_csv


# --- Paths & Configuration ---

BASE_DIR = Path(__file__).resolve().parent
SOURCES_DIR = BASE_DIR / "sources"
OUTPUT_DIR = BASE_DIR / "output"
CACHE_FILE = OUTPUT_DIR / "llm_extraction_cache.json"
DECISIONS_FILE = OUTPUT_DIR / "consolidation_decisions.json"

YEAR_MIN = 1420
YEAR_MAX = 1550

load_env_variables(BASE_DIR)

MODEL_NAME = resolve_model_name()
INTERACTIVE_CONSOLIDATION = os.getenv("INTERACTIVE_CONSOLIDATION", "true").lower() in ("true", "1", "yes")

# Rate limit pacing: Free Tier 15 RPM = ~4.0s minimum gap. Default is 4.2s.
# On Paid Tier, set LLM_RATE_LIMIT_DELAY=0.3 in .env
RATE_LIMIT_DELAY = float(os.getenv("LLM_RATE_LIMIT_DELAY", os.getenv("GEMINI_RATE_LIMIT_DELAY", "4.2")))


# --- Book Processing ---

def is_meaningful_page(text):
    """Returns True if the page contains enough alphabetic words to warrant an API call."""
    if len(text.strip()) < 30:
        return False
    words = [w for w in text.split() if len(w) >= 3 and any(c.isalpha() for c in w)]
    return len(words) >= 5


def process_book(pdf_path, client, model_name, cache, overwrite=False, interactive=None, book_idx=None, total_books=None):
    """Processes a single PDF textbook through extraction, validation, and consolidation."""
    pdf_name = pdf_path.name
    book_title = pdf_path.stem
    is_interactive = INTERACTIVE_CONSOLIDATION if interactive is None else interactive

    first_char = pdf_name.strip()[:1].upper()
    if first_char not in ("A", "H"):
        print(f"  [Note] '{pdf_name}' does not start with 'H' or 'A'. Defaulting to History mode.")

    is_art = is_art_history_book(pdf_name)
    mode_label = "Art History" if is_art else "History"
    idx_tag = f"[{book_idx}/{total_books}] " if (book_idx and total_books) else ""
    print(f"\n{'=' * 78}\n  >>> {idx_tag}Processing: {pdf_name} ({mode_label} mode)\n{'=' * 78}")

    try:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
    except Exception as e:
        print(f"Could not open '{pdf_name}': {e}")
        return

    if total_pages == 0:
        print(f"  '{pdf_name}' has 0 pages. Skipping.")
        return

    csv_out = OUTPUT_DIR / f"{book_title}.csv"
    if csv_out.exists() and not overwrite:
        print(f"  Already processed ({csv_out.name}). Skipping.")
        return

    print(f"  Extracting text (pages 1 to {total_pages})...", flush=True)
    page_texts = {
        p_num: clean_ocr_text(page.extract_text() or "")
        for p_num, page in enumerate(reader.pages, start=1)
    }

    # Parse and cache Table of Contents (TOC) once per book
    toc_chapters = parse_and_cache_book_toc(
        client=client,
        model_name=model_name,
        pdf_name=pdf_name,
        reader=reader,
        cache=cache,
        cache_file=CACHE_FILE,
    )

    all_events = []
    current_chapter = ""
    current_book_page = None
    for p_num in range(1, total_pages + 1):
        curr_text = page_texts[p_num]
        current_chapter, current_book_page = update_and_get_active_chapter(
            cache=cache,
            pdf_name=pdf_name,
            page_num=p_num,
            page_text=curr_text,
            current_chapter=current_chapter,
            toc_chapters=toc_chapters,
            current_book_page=current_book_page,
        )

        # Skip blank or image-only pages (0 API cost)
        if not is_meaningful_page(curr_text):
            continue

        prev_words = page_texts.get(p_num - 1, "").split()
        next_words = page_texts.get(p_num + 1, "").split()
        ctx_prev = " ".join(prev_words[-30:])
        ctx_next = " ".join(next_words[:30])

        bp_label = f" (Book p. {current_book_page})" if current_book_page is not None else ""
        print(f"  [{p_num}/{total_pages}] Page {p_num}{bp_label}...", flush=True)

        events = extract_events_from_page(
            client=client,
            model_name=model_name,
            pdf_name=pdf_name,
            page_num=p_num,
            page_text=curr_text,
            context_prev=ctx_prev,
            context_next=ctx_next,
            cache=cache,
            cache_file=CACHE_FILE,
            year_min=YEAR_MIN,
            year_max=YEAR_MAX,
            rate_limit_delay=RATE_LIMIT_DELAY,
            current_chapter=current_chapter,
            toc_chapters=toc_chapters,
            current_book_page=current_book_page,
        )
        # Keep current_chapter synchronized if LLM detected a new chapter heading on this page
        current_chapter = cache.get("_chapter_cache", {}).get(pdf_name, {}).get(str(p_num), current_chapter)
        all_events.extend(events)

    print(f"  Extracted {len(all_events)} raw events from '{book_title}'. Consolidating...")
    unique_events = consolidate_events(
        all_events,
        interactive=is_interactive,
        decisions_file=DECISIONS_FILE,
        client=client,
        model_name=model_name,
    )

    # Second-Pass Historical Fact-Check Audit
    if unique_events and not is_art:
        unique_events = audit_historical_accuracy(
            events=unique_events,
            client=client,
            model_name=model_name,
            cache=cache,
            cache_file=CACHE_FILE,
            rate_limit_delay=RATE_LIMIT_DELAY,
        )

    # Save to CSV
    if unique_events:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(unique_events)
        df["source_book"] = book_title
        df = normalize_dates_in_df(df)
        save_timeline_csv(df, csv_out, split_undated=True)

    print(f"  Saved: {csv_out.name} ({len(unique_events)} events)")


# --- Main ---

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Timeline Data Extraction Pipeline (1420-1550) across textbooks.")
    parser.add_argument("--auto", "--no-interactive", dest="auto", action="store_true", help="Run without interactive disambiguation prompts.")
    parser.add_argument("--interactive", dest="interactive", action="store_true", help="Force interactive terminal prompts for ambiguous candidates.")
    parser.add_argument("--overwrite", dest="overwrite", action="store_true", help="Overwrite existing processed CSVs.")
    args = parser.parse_args()

    interactive = INTERACTIVE_CONSOLIDATION
    if args.auto:
        interactive = False
    elif args.interactive:
        interactive = True

    overwrite = args.overwrite

    client = get_llm_client()
    cache = load_cache(cache_file=CACHE_FILE)

    all_pdfs = sorted(SOURCES_DIR.glob("*.pdf"), key=lambda p: p.name.lower())
    if not all_pdfs:
        print(f"No PDF files found in '{SOURCES_DIR}'.")
        return

    provider_name = getattr(client, "provider_display_name", "LLM")
    print("\n" + "=" * 78)
    print("  Timeline Data Extraction Pipeline (1420–1550)")
    print("=" * 78)
    print(f"  Provider:      {provider_name}")
    print(f"  Model:         {MODEL_NAME}")
    print(f"  Interactive:   {'ON' if interactive else 'OFF'}")
    print(f"  Overwrite:     {'YES' if overwrite else 'NO'}")
    print("-" * 78)
    print(f"  Found {len(all_pdfs)} book(s) in '{SOURCES_DIR.name}/':")
    for idx, p in enumerate(all_pdfs, start=1):
        print(f"    [{idx}] {p.name}")
    print("=" * 78)

    for idx, pdf_path in enumerate(all_pdfs, start=1):
        process_book(
            pdf_path=pdf_path,
            client=client,
            model_name=MODEL_NAME,
            cache=cache,
            overwrite=overwrite,
            interactive=interactive,
            book_idx=idx,
            total_books=len(all_pdfs),
        )

    print("\n" + "=" * 78)
    print("  Finished processing all books.")
    print("=" * 78 + "\n")


if __name__ == "__main__":
    main()
