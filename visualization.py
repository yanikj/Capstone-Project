"""
Consolidated Timeline & Epoch Visualisation Tool (Single-Plot Architecture)
---------------------------------------------------------------------------
Features:
1. Single-Plot Architecture:
   - All visualisations render as ONE unified plot without grouping into subplots.
2. Collision-Free Non-Overlapping Layout:
   - Dynamic interval track allocation algorithm guarantees zero overlap between points and spans.
3. Statistically Calculated Transition Era (Two Complementary DH Methodologies):
   - Method A: Core Transition Interquartile Range (IQR Q25-Q75 Boxplot within empirical epoch coexistence)
   - Method B: Information-Theoretic Shannon Entropy (moving window of maximal classification ambiguity)
4. Fully Dynamic & Parameterized:
   - Dynamic x-axis scaling, dynamic track allocation, and configurable date ranges.
5. 100% English Presentation:
   - All titles, subtitles, axis labels, legends, and metric annotations are in English.
"""

import argparse
import math
import re
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# --- Paths & Directory Configuration ---

SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name == "visualization scripts" else SCRIPT_DIR

DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_PLOTS_DIR = BASE_DIR / "plots"

# Arbitrary 10-year visualization cap for open-ended EDTF bounds ('YYYY/..' and '../YYYY')
OPEN_BOUND_VISUALIZATION_CAP_YEARS = 10


# --- Color Palettes & Labels (100% English) ---

CLASSIFIED_EPOCHS = ["medieval", "transitional", "early_modern"]
EPOCH_ORDER = CLASSIFIED_EPOCHS  # Alias kept for compatibility
ALL_EPOCHS = ["medieval", "transitional", "early_modern", "unclear"]

EPOCH_CONFIG = {
    "medieval": {
        "facecolor": "#2563eb",   # Royal Blue
        "edgecolor": "#1e40af",
        "hatch": None,
        "label": "Medieval",
        "line_color": "#2563eb",
    },
    "transitional": {
        "facecolor": "#2563eb",   # Royal Blue fill
        "edgecolor": "#dc2626",   # Crimson Red hatch
        "hatch": "///",
        "label": "Transitional",
        "line_color": "#2563eb",
    },
    "early_modern": {
        "facecolor": "#dc2626",   # Crimson Red
        "edgecolor": "#991b1b",
        "hatch": None,
        "label": "Early Modern",
        "line_color": "#dc2626",
    },
    "unclear": {
        "facecolor": "#cbd5e1",   # Soft muted slate-gray
        "edgecolor": "#94a3b8",
        "hatch": None,
        "label": "Unclear / Unattributed",
        "line_color": "#cbd5e1",
    },
}

SOURCE_MARKERS = ["o", "s", "^", "D", "P", "v", "X", "*", "<", ">"]


# --- String Formatting Helpers ---

def clean_source_name(raw_name):
    """Formats a source filename or label into a clean citation string, e.g. 'Knefelkamp (2022)'."""
    name = re.sub(r"^[HA]_", "", str(raw_name))
    name = re.sub(r"(_page_reduction.*|_without_timeline.*|_reduced_pages.*|\.csv$)", "", name)
    m = re.match(r"^(.*?)\s*(\d{4})", name.strip())
    if m:
        return f"{m.group(1)} ({m.group(2)})"
    return name.strip()


def slugify_source_name(raw_name):
    """Generates an ASCII-safe filename slug for saving plots."""
    clean = clean_source_name(raw_name)
    clean = clean.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    clean = clean.replace("Ä", "Ae").replace("Ö", "Oe").replace("Ü", "Ue")
    clean = re.sub(r"[()]", "", clean)
    clean = re.sub(r"[^\w\-]+", "_", clean).strip("_")
    return clean


# --- Data Loading & Sanitization ---

def load_source_csv(csv_path, year_min=1420, year_max=1550, exclude_unclear=False):
    """
    Loads and sanitizes an event CSV for the specified target timeframe.
    Excludes 'unclear' events when exclude_unclear=True.
    Deduplicates events to one row per event_id (no event_type duplication).
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    df["year_start"] = pd.to_numeric(df.get("year_start"), errors="coerce")
    df["year_end"] = pd.to_numeric(df.get("year_end"), errors="coerce").fillna(df["year_start"])

    # Drop undated entries
    df = df.dropna(subset=["year_start"]).copy()
    df["year_start"] = df["year_start"].astype(int)
    df["year_end"] = df["year_end"].astype(int)

    # Parse optional fuzzy / open-bound metadata columns for visual representation
    if "is_fuzzy" in df.columns:
        df["is_fuzzy"] = df["is_fuzzy"].apply(
            lambda v: False if pd.isna(v) else (v if isinstance(v, bool) else str(v).strip().lower() in ("true", "1", "yes"))
        )
    else:
        df["is_fuzzy"] = False

    for num_col in ("fuzzy_anchor_year", "fuzzy_earliest", "fuzzy_latest"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        else:
            df[num_col] = np.nan

    for str_col, upper in (("imputation_rule", True), ("edtf_code", False)):
        if str_col in df.columns:
            ser = df[str_col].fillna("").astype(str).str.strip()
            df[str_col] = ser.str.upper() if upper else ser
        else:
            df[str_col] = ""

    # Restrict to target epoch bounds if specified
    if year_min is not None and year_max is not None:
        df = df[(df["year_start"] <= year_max) & (df["year_end"] >= year_min)].copy()

    # Standardize epoch_classification
    if "epoch_classification" in df.columns:
        df["epoch_classification"] = (
            df["epoch_classification"]
            .fillna("unclear")
            .astype(str)
            .str.strip()
            .str.lower()
        )
        valid_epochs = {"medieval", "early_modern", "transitional", "unclear"}
        df["epoch_classification"] = df["epoch_classification"].apply(
            lambda x: x if x in valid_epochs else "unclear"
        )
    else:
        df["epoch_classification"] = "unclear"

    # Filter out unclear if requested
    if exclude_unclear:
        df = df[df["epoch_classification"].isin(EPOCH_ORDER)].copy()

    # Ensure unique events (no exploding or duplication)
    if "event_id" in df.columns:
        df = df.drop_duplicates(subset=["event_id"]).copy()
    else:
        df = df.drop_duplicates().copy()

    return df


def get_unique_events_df(df):
    """Returns dataframe deduplicated to single events (one row per event_id)."""
    if "event_id" in df.columns:
        return df.drop_duplicates(subset=["event_id"]).copy()
    return df.drop_duplicates().copy()


def find_csv_files(search_dir):
    """Finds all non-undated, non-eval source CSV files in the target directory."""
    p = Path(search_dir)
    if not p.exists():
        return []
    return sorted(
        f for f in p.glob("*.csv")
        if not f.name.startswith("_")
        and not f.name.endswith("_undated.csv")
        and f.parent.name != "eval"
        and not f.name.startswith("master_eval")
    )


# --- Statistical Transition Era Calculations (Three Complementary DH Methodologies) ---

def compute_epoch_overlap_bounds(df):
    """
    Computes the empirical coexistence / overlap window between different historical epochs.
    Requires at least 2 distinct substantive epochs (medieval, transitional, early_modern).
    Returns (start, end, overlap_evs, has_transition, single_epoch_label).
    """
    classified = df[df["epoch_classification"].isin(CLASSIFIED_EPOCHS)].copy()
    present_epochs = sorted(classified["epoch_classification"].unique()) if not classified.empty else []

    if len(present_epochs) < 2:
        if not present_epochs:
            single_label = "Unclear / Unattributed only"
        elif present_epochs == ["medieval"]:
            single_label = "Medieval only"
        elif present_epochs == ["early_modern"]:
            single_label = "Early Modern only"
        else:
            single_label = "Transitional only"
        return None, None, pd.DataFrame(), False, single_label

    med = classified[classified["epoch_classification"] == "medieval"]
    em = classified[classified["epoch_classification"] == "early_modern"]
    tr = classified[classified["epoch_classification"] == "transitional"]

    if not em.empty:
        newer = classified[classified["epoch_classification"].isin(["transitional", "early_modern"])]
    else:
        newer = tr

    if not med.empty:
        older = classified[classified["epoch_classification"].isin(["medieval", "transitional"])]
    else:
        older = tr

    if not older.empty and not newer.empty:
        st = int(max(older["year_start"].min(), newer["year_start"].min()))
        en = int(min(older["year_end"].max(), newer["year_end"].max()))
        if st > en:
            st, en = en, st
    else:
        st, en = int(classified["year_start"].min()), int(classified["year_end"].max())

    overlap_evs = classified[(classified["year_start"] >= st) & (classified["year_start"] <= en)]
    if overlap_evs.empty:
        overlap_evs = classified

    return st, en, overlap_evs, True, None


def calculate_all_transition_methods(data, is_single_source=False, source_name=""):
    """
    Calculates the transition era using two complementary statistical Digital Humanities methodologies
    grounded in the empirical coexistence / simultaneity of different attributed historical epochs:
    - Method A: Core Transition Interquartile Range (IQR Q25-Q75 Boxplot within empirical epoch coexistence)
    - Method B: Information-Theoretic Shannon Entropy Window (maximal categorical mixture uncertainty)

    'unclear' events are strictly excluded from statistical transition calculations.
    If fewer than 2 distinct attributed epochs exist, returns has_transition=False without
    computing fake medians, quantiles, or windows.
    """
    if isinstance(data, dict):
        all_events = [get_unique_events_df(s_df) for s_df in data.values()]
        combined = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
    else:
        combined = get_unique_events_df(data)

    scope_prefix = f"Source ({source_name}): " if (is_single_source and source_name) else ("Source: " if is_single_source else "Corpus: ")
    scope_tag = "source-specific" if is_single_source else "corpus-wide"

    if combined.empty:
        coex_st, coex_en, overlap_evs, has_transition, single_label = None, None, pd.DataFrame(), False, "No dated events"
    else:
        coex_st, coex_en, overlap_evs, has_transition, single_label = compute_epoch_overlap_bounds(combined)

    if not has_transition:
        na_notice = (
            f"Single-Epoch Dataset ({single_label}): No transition window, median, or IQR applicable "
            f"(requires >= 2 distinct attributed epochs)."
        )
        return {
            "method_a": {
                "id": "method_a", "is_iqr_boxplot": True, "draw_center_line": True, "has_transition": False, "single_epoch_label": single_label,
                "name": f"{scope_prefix}Method A (Core IQR Boxplot)",
                "start": None, "end": None, "center": None, "median": None, "overlap_years": [],
                "center_label": f"N/A ({single_label})",
                "title": f"Method A (Core Transition IQR Boxplot): Not Applicable — {single_label}",
                "legend": f"No IQR Boxplot ({single_label}; >= 2 epochs required)",
                "notice": na_notice,
            },
            "method_b": {
                "id": "method_b", "is_iqr_boxplot": False, "is_entropy_curve": True, "draw_center_line": False, "has_transition": False,
                "single_epoch_label": single_label,
                "name": f"{scope_prefix}Method B (Shannon Entropy)",
                "start": None, "end": None, "center": None, "median": None, "overlap_years": [],
                "entropy_zones": [], "entropy_years": [], "entropy_values": [],
                "center_label": f"N/A ({single_label})",
                "title": f"Method B (Shannon Entropy): Not Applicable — {single_label}",
                "legend": f"No Entropy Window ({single_label}; >= 2 epochs required)",
                "notice": na_notice,
            },
        }

    classified = combined[combined["epoch_classification"].isin(CLASSIFIED_EPOCHS)].copy()

    # --- Method A: Core Transition / Interquartile Range (IQR) Boxplot ---
    overlap_years = sorted(overlap_evs["year_start"].astype(int).tolist())
    if len(overlap_years) >= 4:
        ma_st = int(round(overlap_evs["year_start"].quantile(0.25)))
        ma_en = int(round(overlap_evs["year_start"].quantile(0.75)))
        ma_cen = int(round(overlap_evs["year_start"].median()))
        if ma_st == ma_en:
            ma_st -= 1
            ma_en += 1
    elif len(overlap_years) >= 2:
        ma_st = int(overlap_evs["year_start"].min())
        ma_en = int(overlap_evs["year_start"].max())
        ma_cen = int(round(overlap_evs["year_start"].median()))
        if ma_st == ma_en:
            ma_st -= 1
            ma_en += 1
    else:
        ma_st, ma_en = coex_st, coex_en
        ma_cen = int(round(overlap_evs["year_start"].median()))

    ma_st = min(ma_st, ma_en)
    ma_en = max(ma_st, ma_en)
    ma_cen_lbl = f"Median: {ma_cen}"

    method_a = {
        "id": "method_a",
        "is_iqr_boxplot": True,
        "draw_center_line": True,
        "has_transition": True,
        "name": f"{scope_prefix}Method A (Core IQR Boxplot)",
        "start": ma_st,
        "end": ma_en,
        "q25": ma_st,
        "q75": ma_en,
        "coexistence_start": coex_st,
        "coexistence_end": coex_en,
        "center": ma_cen,
        "median": ma_cen,
        "overlap_years": overlap_years,
        "center_label": ma_cen_lbl,
        "title": f"Method A (Core Transition IQR Boxplot): Central 50% Span ({ma_st}–{ma_en}, {ma_cen_lbl})",
        "legend": f"Core Transition IQR Boxplot ({scope_tag}: Q25={ma_st}, Median={ma_cen}, Q75={ma_en})",
        "desc": "Interquartile range (Q25–Q75) boxplot of events within the empirical epoch coexistence window",
    }

    # --- Method B: Gaussian-Weighted Shannon Entropy Curve ---
    min_yr = int(classified["year_start"].min())
    max_yr = int(classified["year_start"].max())
    years = np.arange(min_yr, max_yr + 1)
    entropies = []

    sigma = 4.0 if len(classified) > 100 else 5.0
    min_k = 3 if len(classified) > 100 else 2
    ys = classified["year_start"].values.astype(float)
    eps = classified["epoch_classification"].values

    for yr in years:
        d = ys - yr
        mask = np.abs(d) <= 2.5 * sigma
        if int(mask.sum()) >= min_k:
            w = np.exp(-0.5 * (d[mask] / sigma) ** 2)
            tot_w = float(w.sum())
            if tot_w >= 1.2:
                ent = 0.0
                for c in CLASSIFIED_EPOCHS:
                    cw = float(w[eps[mask] == c].sum())
                    if cw > 0.0:
                        p = cw / tot_w
                        ent -= p * np.log2(p)
                entropies.append((int(yr), ent))

    df_ent = pd.DataFrame(entropies, columns=["year", "entropy"]) if entropies else pd.DataFrame()
    if not df_ent.empty and df_ent["entropy"].max() > 0.05:
        max_ent = float(df_ent["entropy"].max())
        threshold = max_ent * 0.70
        peak_yr = int(df_ent.loc[df_ent["entropy"].idxmax(), "year"])
        high_years = sorted(int(y) for y in df_ent[df_ent["entropy"] >= threshold]["year"].tolist())

        # Group into contiguous high-entropy zones (merging only 1-year micro-gaps)
        entropy_zones = []
        for y in high_years:
            if not entropy_zones or y > entropy_zones[-1][1] + 2:
                entropy_zones.append([y, y])
            else:
                entropy_zones[-1][1] = y
        entropy_zones = [(z[0], z[1]) for z in entropy_zones]
        zones_str = ", ".join(f"{z0}–{z1}" if z0 != z1 else str(z0) for z0, z1 in entropy_zones)

        peak_zone = next((z for z in entropy_zones if z[0] <= peak_yr <= z[1]), entropy_zones[0])
        mb_st, mb_en = peak_zone[0], peak_zone[1]
        mb_cen = peak_yr
        mb_cen_lbl = f"H_max = {max_ent:.2f} bits"
    else:
        max_ent = float(df_ent["entropy"].max()) if not df_ent.empty else 0.0
        threshold = max_ent * 0.70
        entropy_zones = [(ma_st, ma_en)]
        zones_str = f"{ma_st}–{ma_en}"
        mb_st, mb_en, mb_cen = ma_st, ma_en, ma_cen
        mb_cen_lbl = f"H_max = {max_ent:.2f} bits"

    mb_st = min(mb_st, mb_en)
    mb_en = max(mb_st, mb_en)

    method_b = {
        "id": "method_b",
        "is_iqr_boxplot": False,
        "is_entropy_curve": True,
        "draw_center_line": False,
        "has_transition": True,
        "name": f"{scope_prefix}Method B (Shannon Entropy)",
        "start": mb_st,
        "end": mb_en,
        "sigma": sigma,
        "entropy_zones": entropy_zones,
        "zones_label": zones_str,
        "entropy_years": df_ent["year"].astype(int).tolist() if not df_ent.empty else [],
        "entropy_values": [float(v) for v in df_ent["entropy"].tolist()] if not df_ent.empty else [],
        "entropy_max": max_ent,
        "entropy_threshold": threshold,
        "center": mb_cen,
        "median": mb_cen,
        "overlap_years": overlap_years,
        "center_label": mb_cen_lbl,
        "title": f"Method B (Gaussian Shannon Entropy, σ={int(sigma)}y): High-Ambiguity Zone(s) ({zones_str}, {mb_cen_lbl})",
        "legend": f"High-Entropy Zone(s) H >= 70% ({scope_tag}: {zones_str})",
        "desc": "Gaussian-weighted moving window of categorical mixture / entropy (contiguous zones with H >= 70% of peak)",
    }

    return {
        "method_a": method_a,
        "method_b": method_b,
    }


def calculate_statistical_transition_era(dfs_by_source):
    """Backward-compatibility wrapper returning Method A (Core IQR Boxplot) as primary."""
    methods = calculate_all_transition_methods(dfs_by_source)
    return methods["method_a"]


# --- Visual Geometry & Collision-Free Track Allocation ---

def _opt_int(val):
    """Converts a numeric value to int if finite and non-null, otherwise returns None."""
    if val is None or pd.isna(val):
        return None
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return None


def _get_event_visual_geometry(row, year_min=1420, year_max=1550):
    """
    Computes visual interval bounds and marker positions for an event row:
      - Exact point (st == en): dot at st, no line.
      - Exact span (st < en): solid bar [st, en] with dots at both ends.
      - Approximate with anchor (e.g. 'about 1460'): open uncertainty wings [fe, fl]
        with a single dot at the anchor year and open ends (no outer dots).
      - Post quem ('YYYY/..'): dot ONLY on the known left bound; right end open up to
        fuzzy_latest (arbitrary 10-year visualization cap), no dot on the open end.
      - Ante quem ('../YYYY'): dot ONLY on the known right bound; left end open down to
        fuzzy_earliest (arbitrary 10-year visualization cap), no dot on the open end.
      - Unanchored fuzzy span (e.g. century fraction / '1499~/1500~'): open bar [fe, fl]
        with no endpoint dots.
    """
    st = int(row["year_start"])
    en = int(row["year_end"])
    is_fuzzy = bool(row.get("is_fuzzy", False))
    rule = str(row.get("imputation_rule") or "").strip().upper()
    edtf = str(row.get("edtf_code") or "").strip()
    anchor = _opt_int(row.get("fuzzy_anchor_year"))
    fe = _opt_int(row.get("fuzzy_earliest"))
    fl = _opt_int(row.get("fuzzy_latest"))

    if rule == "RULE_POST_QUEM" or edtf.endswith("/.."):
        a = anchor if anchor is not None else (fe if fe is not None else st)
        r = fl if (fl is not None and fl >= a) else min(a + OPEN_BOUND_VISUALIZATION_CAP_YEARS, year_max)
        return {
            "kind": "post_quem",
            "plot_start": min(a, r),
            "plot_end": max(a, r),
            "markers_x": [a],
            "is_open_style": True,
        }

    if rule == "RULE_ANTE_QUEM" or edtf.startswith("../"):
        a = anchor if anchor is not None else (fl if fl is not None else en)
        l = fe if (fe is not None and fe <= a) else max(a - OPEN_BOUND_VISUALIZATION_CAP_YEARS, year_min)
        return {
            "kind": "ante_quem",
            "plot_start": min(l, a),
            "plot_end": max(l, a),
            "markers_x": [a],
            "is_open_style": True,
        }

    if is_fuzzy and anchor is not None:
        l = fe if fe is not None else min(st, anchor)
        r = fl if fl is not None else max(en, anchor)
        return {
            "kind": "approx_anchor",
            "plot_start": min(l, anchor),
            "plot_end": max(r, anchor),
            "markers_x": [anchor],
            "is_open_style": True,
        }

    if is_fuzzy:
        l = fe if fe is not None else st
        r = fl if fl is not None else en
        p_st, p_en = min(l, r), max(l, r)
        if p_st == p_en:
            return {
                "kind": "exact_point",
                "plot_start": p_st,
                "plot_end": p_en,
                "markers_x": [p_st],
                "is_open_style": False,
            }
        return {
            "kind": "fuzzy_span",
            "plot_start": p_st,
            "plot_end": p_en,
            "markers_x": [],
            "is_open_style": True,
        }

    if st == en:
        return {
            "kind": "exact_point",
            "plot_start": st,
            "plot_end": st,
            "markers_x": [st],
            "is_open_style": False,
        }

    return {
        "kind": "exact_span",
        "plot_start": min(st, en),
        "plot_end": max(st, en),
        "markers_x": [min(st, en), max(st, en)],
        "is_open_style": False,
    }


def compute_collision_free_tracks(df, min_buffer=0.8, safety_gap=0.25, year_min=1420, year_max=1550):
    """
    Assigns each event to an integer track (0, 1, 2, ...) such that
    no two events (including fuzzy wings and capped open-bound tails) overlap on the same track.
    Guarantees mathematically zero overlap between markers and span lines.
    """
    if df.empty:
        return {}, 1

    geom_rows = []
    for idx, row in df.iterrows():
        geom = _get_event_visual_geometry(row, year_min=year_min, year_max=year_max)
        geom_rows.append((geom["plot_start"], geom["plot_end"], idx))
    geom_rows.sort(key=lambda item: (item[0], item[1]))

    tracks = []
    assignments = {}

    for st, raw_en, idx in geom_rows:
        en = max(raw_en, st + min_buffer)
        assigned = False
        for t_idx, last_end in enumerate(tracks):
            if st >= last_end + safety_gap:
                tracks[t_idx] = en
                assignments[idx] = t_idx
                assigned = True
                break
        if not assigned:
            assignments[idx] = len(tracks)
            tracks.append(en)

    return assignments, len(tracks)


# --- Dynamic Axis Bounds Helper ---

def compute_dynamic_x_bounds(dfs_list, padding=3, year_min=1420, year_max=1550):
    """Dynamically determines round x-axis limits and major ticks based on full visual event extents."""
    all_starts = []
    all_ends = []
    for d in dfs_list:
        if not d.empty:
            for _, row in d.iterrows():
                geom = _get_event_visual_geometry(row, year_min=year_min, year_max=year_max)
                all_starts.append(geom["plot_start"])
                all_ends.append(geom["plot_end"])
    if not all_starts:
        x_min_tick = int(math.floor(year_min / 10.0) * 10)
        x_max_tick = int(math.ceil(year_max / 10.0) * 10)
        return (
            x_min_tick,
            x_max_tick,
            x_min_tick - padding,
            x_max_tick + padding,
            list(range(x_min_tick, x_max_tick + 1, 10)),
        )

    raw_min = min(all_starts)
    raw_max = max(all_ends)
    x_min_tick = int(math.floor(raw_min / 10.0) * 10)
    x_max_tick = int(math.ceil(raw_max / 10.0) * 10)
    x_lim_left = x_min_tick - padding
    x_lim_right = x_max_tick + padding
    ticks = list(range(x_min_tick, x_max_tick + 1, 10))
    return x_min_tick, x_max_tick, x_lim_left, x_lim_right, ticks


# --- Shared Lane Layout & Rendering Helpers ---

def _layout_source_lane(df_ev, track_spacing_cls=0.38, track_spacing_unc=0.22, year_min=1420, year_max=1550):
    """
    Computes collision-free vertical track layout for a source lane, placing attributed
    events prominently at the top and 'unclear' events in a compact muted sub-band below.
    """
    df_cls = df_ev[df_ev["epoch_classification"].isin(CLASSIFIED_EPOCHS)].copy()
    df_unc = df_ev[df_ev["epoch_classification"] == "unclear"].copy()

    pad_top = 0.35
    pad_bot = 0.35

    if not df_cls.empty:
        cls_assign, n_cls = compute_collision_free_tracks(
            df_cls, min_buffer=0.8, safety_gap=0.25, year_min=year_min, year_max=year_max
        )
        cls_height = max(0.75, n_cls * track_spacing_cls)
    else:
        cls_assign, n_cls, cls_height = {}, 0, 0.0

    if not df_unc.empty:
        unc_assign, n_unc = compute_collision_free_tracks(
            df_unc, min_buffer=0.65, safety_gap=0.20, year_min=year_min, year_max=year_max
        )
        unc_height = max(0.55, n_unc * track_spacing_unc)
    else:
        unc_assign, n_unc, unc_height = {}, 0, 0.0

    has_both = (not df_cls.empty) and (not df_unc.empty)
    gap = 0.62 if has_both else (0.32 if not df_unc.empty else 0.0)
    divider_rel_y = (pad_top + cls_height + 0.18) if has_both else None

    unc_top_rel = pad_top + cls_height + gap
    lane_height = pad_top + cls_height + gap + unc_height + pad_bot

    return {
        "df_cls": df_cls,
        "df_unc": df_unc,
        "cls_assign": cls_assign,
        "n_cls": n_cls,
        "cls_height": cls_height,
        "unc_assign": unc_assign,
        "n_unc": n_unc,
        "unc_height": unc_height,
        "pad_top": pad_top,
        "unc_top_rel": unc_top_rel,
        "divider_rel_y": divider_rel_y,
        "lane_height": lane_height,
    }


class _RepProxy:
    """Lightweight proxy handle for custom representation legend entries."""

    def __init__(self, kind):
        self.kind = kind


class _RepLegendHandler(HandlerBase):
    """Renders exact point, exact span, anchored open-wing, and open-bound legend glyphs."""

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        kind = getattr(orig_handle, "kind", "exact_point")
        x0 = xdescent + 2.0
        x1 = xdescent + width - 2.0
        xc = xdescent + width * 0.5
        yc = ydescent + height * 0.5
        col = "#475569"
        artists = []

        if kind == "exact_point":
            artists.append(Line2D([xc], [yc], marker="o", linestyle="None", markersize=6.5, markerfacecolor=col, markeredgecolor="#ffffff", markeredgewidth=0.7, transform=trans))
        elif kind == "exact_span":
            artists.append(Line2D([x0, x1], [yc, yc], color=col, linewidth=2.6, solid_capstyle="round", transform=trans))
            artists.append(Line2D([x0, x1], [yc, yc], marker="o", linestyle="None", markersize=4.5, markerfacecolor=col, markeredgecolor="#ffffff", markeredgewidth=0.5, transform=trans))
        elif kind == "approx_anchor":
            artists.append(Line2D([xdescent, xdescent + width], [yc, yc], color=col, linewidth=2.2, alpha=0.50, solid_capstyle="butt", transform=trans))
            artists.append(Line2D([xc], [yc], marker="o", linestyle="None", markersize=6.0, markerfacecolor=col, markeredgecolor="#ffffff", markeredgewidth=0.7, transform=trans))
        elif kind == "post_ante_quem":
            y_top_g = ydescent + height * 0.72
            y_bot_g = ydescent + height * 0.28
            # Post quem (●───) on upper mini-track
            artists.append(Line2D([x0, xdescent + width], [y_top_g, y_top_g], color=col, linewidth=1.8, alpha=0.50, solid_capstyle="butt", transform=trans))
            artists.append(Line2D([x0], [y_top_g], marker="o", linestyle="None", markersize=4.5, markerfacecolor=col, markeredgecolor="#ffffff", markeredgewidth=0.5, transform=trans))
            # Ante quem (───●) on lower mini-track
            artists.append(Line2D([xdescent, x1], [y_bot_g, y_bot_g], color=col, linewidth=1.8, alpha=0.50, solid_capstyle="butt", transform=trans))
            artists.append(Line2D([x1], [y_bot_g], marker="o", linestyle="None", markersize=4.5, markerfacecolor=col, markeredgecolor="#ffffff", markeredgewidth=0.5, transform=trans))
        elif kind == "fuzzy_span":
            artists.append(Line2D([xdescent, xdescent + width], [yc, yc], color=col, linewidth=2.2, alpha=0.50, solid_capstyle="butt", transform=trans))

        return artists


def _build_representation_legend_handles():
    """Returns proxy handles depicting exact, anchored-fuzzy, open-bound, and unanchored fuzzy representations."""
    return [
        _RepProxy("exact_point"),
        _RepProxy("exact_span"),
        _RepProxy("approx_anchor"),
        _RepProxy("post_ante_quem"),
        _RepProxy("fuzzy_span"),
    ]


def _get_representation_legend_labels():
    """Returns English legend labels matching _build_representation_legend_handles()."""
    return [
        "Single-Year Event (Point)",
        "Exact Multi-Year Span (Both Ends Dotted)",
        "Approx. Anchor ('about YYYY': Open Wings)",
        "Post / Ante Quem (Bounded Dot, Open 10y Cap)",
        "Fuzzy Span (No Anchor, Open Ends)",
    ]


def _draw_single_event_geometry(ax, geom, y_val, ep, cfg, marker="o", point_size=46, is_unclear=False):
    """Draws a single event's line segment (if any) and anchor/boundary marker(s) cleanly."""
    p_st = geom["plot_start"]
    p_en = geom["plot_end"]
    markers_x = geom["markers_x"]
    is_open = geom["is_open_style"]

    if p_en > p_st:
        if is_unclear:
            ax.plot(
                [p_st, p_en], [y_val, y_val],
                color="#cbd5e1",
                linewidth=1.5,
                solid_capstyle="butt" if is_open else "round",
                alpha=0.50 if is_open else 0.75,
                zorder=2,
            )
        elif ep == "transitional":
            ax.plot(
                [p_st, p_en], [y_val, y_val],
                color="#2563eb",
                linewidth=2.6 if is_open else 3.2,
                solid_capstyle="butt" if is_open else "round",
                alpha=0.45 if is_open else 1.0,
                zorder=3,
            )
            ax.plot(
                [p_st, p_en], [y_val, y_val],
                color="#dc2626",
                linewidth=2.6 if is_open else 3.2,
                linestyle=(0, (3, 3)),
                solid_capstyle="butt",
                alpha=0.58 if is_open else 1.0,
                zorder=4,
            )
        else:
            ax.plot(
                [p_st, p_en], [y_val, y_val],
                color=cfg["line_color"],
                linewidth=2.4 if is_open else 2.8,
                solid_capstyle="butt" if is_open else "round",
                alpha=0.50 if is_open else 0.88,
                zorder=3,
            )

    if markers_x:
        my_vals = [y_val] * len(markers_x)
        is_single_dot = len(markers_x) == 1
        if is_unclear:
            ax.scatter(
                markers_x, my_vals, marker=marker,
                s=22 if is_single_dot else 14,
                facecolor="#cbd5e1", edgecolor="#94a3b8",
                linewidth=0.55 if is_single_dot else 0.4,
                alpha=0.78 if is_single_dot else 0.75,
                zorder=3 if is_single_dot else 2,
            )
        elif ep == "transitional":
            ax.scatter(
                markers_x, my_vals, marker=marker,
                s=(point_size + 12) if is_single_dot else 24,
                facecolor="#2563eb", edgecolor="#dc2626",
                hatch="///",
                linewidth=1.8 if is_single_dot else 1.2,
                zorder=5,
            )
        else:
            ax.scatter(
                markers_x, my_vals, marker=marker,
                s=point_size if is_single_dot else 22,
                facecolor=cfg["facecolor"], edgecolor="#ffffff",
                linewidth=0.7 if is_single_dot else 0.5,
                alpha=0.95 if is_single_dot else 0.92,
                zorder=4,
            )


def _draw_lane_events(ax, layout, y_bottom, x_lim_left, marker="o", point_size=46, year_min=1420, year_max=1550):
    """
    Draws attributed events vibrantly and 'unclear' events softly in a muted lower sub-band
    with a subtle dotted separator so unclear data informs without creating visual clutter.
    """
    df_cls = layout["df_cls"]
    df_unc = layout["df_unc"]
    y_cls_top = y_bottom + layout["pad_top"]
    y_unc_top = y_bottom + layout["unc_top_rel"]

    if not df_cls.empty:
        step_cls = layout["cls_height"] / max(1, layout["n_cls"])
        for idx, row in df_cls.iterrows():
            t_idx = layout["cls_assign"][idx]
            y_val = y_cls_top + (t_idx + 0.5) * step_cls
            ep = row["epoch_classification"]
            cfg = EPOCH_CONFIG.get(ep, EPOCH_CONFIG["medieval"])
            geom = _get_event_visual_geometry(row, year_min=year_min, year_max=year_max)
            _draw_single_event_geometry(ax, geom, y_val, ep, cfg, marker=marker, point_size=point_size, is_unclear=False)

    if not df_unc.empty:
        if layout["divider_rel_y"] is not None:
            div_y = y_bottom + layout["divider_rel_y"]
            ax.axhline(div_y, color="#cbd5e1", linestyle=":", linewidth=1.0, zorder=1)
            label_y = div_y + 0.06
        else:
            label_y = y_unc_top - 0.28
        ax.text(
            x_lim_left + 1.0, label_y,
            f"unattributed ({len(df_unc)})",
            fontsize=7.5, color="#94a3b8", style="italic", ha="left", va="top", zorder=3,
        )

        step_unc = layout["unc_height"] / max(1, layout["n_unc"])
        for idx, row in df_unc.iterrows():
            t_idx = layout["unc_assign"][idx]
            y_val = y_unc_top + (t_idx + 0.5) * step_unc
            geom = _get_event_visual_geometry(row, year_min=year_min, year_max=year_max)
            _draw_single_event_geometry(ax, geom, y_val, "unclear", EPOCH_CONFIG["unclear"], marker=marker, point_size=point_size, is_unclear=True)


def _draw_transition_overlay(ax, stat_era, x_min_tick, x_max_tick):
    """
    Draws the statistical transition window (or a clean Single-Epoch notice banner when
    fewer than 2 distinct attributed epochs exist) plus the 1500 conventional caesura line.
    Returns recommended y_top_limit for ax.set_ylim().
    """
    has_trans = bool(stat_era and stat_era.get("has_transition", False))

    if has_trans:
        t_min = stat_era["start"]
        t_max = stat_era["end"]
        t_center = stat_era.get("center", stat_era.get("median", (t_min + t_max) // 2))
        center_label = stat_era.get("center_label", f"Center: {t_center}")

        zones = stat_era.get("entropy_zones")
        if zones:
            for z0, z1 in zones:
                span_l = z0 - 0.5 if z0 == z1 else z0
                span_r = z1 + 0.5 if z0 == z1 else z1
                ax.axvspan(span_l, span_r, color="#fef3c7", alpha=0.50, zorder=0)
        else:
            ax.axvspan(t_min, t_max, color="#fef3c7", alpha=0.50, zorder=0)

        if stat_era.get("draw_center_line", True):
            ax.axvline(t_center, color="#d97706", linestyle="--", linewidth=1.5, zorder=1)
            ax.text(t_center, -0.24, center_label, fontsize=8.5, color="#b45309", ha="center", va="top", fontweight="bold")
            if x_min_tick <= 1500 <= x_max_tick:
                ax.axvline(1500, color="#1e293b", linestyle="-.", linewidth=1.6, alpha=0.85, zorder=2)
                ax.text(1500, -0.54, "1500 (Caesura)", fontsize=8.5, color="#1e293b", ha="center", va="top", fontweight="bold")
            return -0.68
        else:
            if x_min_tick <= 1500 <= x_max_tick:
                ax.axvline(1500, color="#1e293b", linestyle="-.", linewidth=1.6, alpha=0.85, zorder=2)
                ax.text(1500, -0.24, "1500 (Caesura)", fontsize=8.5, color="#1e293b", ha="center", va="top", fontweight="bold")
            return -0.46
    else:
        if x_min_tick <= 1500 <= x_max_tick:
            ax.axvline(1500, color="#1e293b", linestyle="-.", linewidth=1.6, alpha=0.85, zorder=2)
            ax.text(1500, -0.24, "1500 (Caesura)", fontsize=8.5, color="#1e293b", ha="center", va="top", fontweight="bold")

        notice = (stat_era or {}).get(
            "notice",
            "Single-Epoch Dataset: No transition window, median, or IQR applicable (requires >= 2 distinct attributed epochs).",
        )
        ax.text(
            0.5, 0.985, notice,
            transform=ax.transAxes,
            ha="center", va="top",
            fontsize=9.0, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.40", facecolor="#f1f5f9", edgecolor="#94a3b8", linewidth=1.0, alpha=0.95),
            zorder=10,
        )
        return -1.05


def _draw_iqr_boxplot_band(ax, stat_era, y_band_top, x_lim_left, show_inline_label=True):
    """
    Draws an integrated horizontal IQR Boxplot (Method A) in a dedicated bottom band
    with zero collision (manage_ticks=False) and Q25/Median/Q75 labels.
    Returns band_height (0.0 if not IQR Boxplot or no transition).
    """
    if not stat_era or not stat_era.get("is_iqr_boxplot", False) or not stat_era.get("has_transition"):
        return 0.0
    overlap_years = stat_era.get("overlap_years") or []
    if len(overlap_years) < 2:
        return 0.0

    band_height = 1.65 if show_inline_label else 1.40
    y_box = y_band_top + (0.78 if show_inline_label else 0.56)

    ax.axhspan(y_band_top, y_band_top + band_height, color="#fffbeb", alpha=0.78, zorder=0)
    ax.axhline(y_band_top, color="#e2e8f0", linewidth=0.9, zorder=1)

    ax.boxplot(
        [overlap_years],
        positions=[y_box],
        orientation="horizontal",
        widths=0.44,
        manage_ticks=False,
        patch_artist=True,
        boxprops=dict(facecolor="#fde68a", edgecolor="#d97706", linewidth=1.8),
        medianprops=dict(color="#b45309", linewidth=2.4),
        whiskerprops=dict(color="#b45309", linewidth=1.4),
        capprops=dict(color="#b45309", linewidth=1.4),
        flierprops=dict(marker="o", markersize=4, markeredgecolor="#b45309", markerfacecolor="none", alpha=0.7),
        zorder=6,
    )

    q25 = stat_era.get("q25", stat_era["start"])
    q75 = stat_era.get("q75", stat_era["end"])
    med = stat_era.get("median", stat_era["center"])

    ax.text(q25 - 0.8, y_box + 0.36, f"Q25: {q25}", fontsize=8.0, color="#92400e", ha="right", va="top", fontweight="bold", zorder=7)
    ax.text(q75 + 0.8, y_box + 0.36, f"Q75: {q75}", fontsize=8.0, color="#92400e", ha="left", va="top", fontweight="bold", zorder=7)
    ax.text(med, y_box - 0.32, f"Med: {med}", fontsize=8.0, color="#b45309", ha="center", va="bottom", fontweight="bold", zorder=7)

    if show_inline_label:
        ax.text(
            x_lim_left + 1.0, y_band_top + 0.08,
            "Core Transition IQR Boxplot",
            fontsize=8.5, color="#92400e", ha="left", va="top", fontweight="bold", zorder=7,
        )

    return band_height


def _draw_entropy_curve_band(ax, stat_era, y_band_top, x_lim_left, x_lim_right, show_inline_label=True):
    """
    Draws an integrated continuous Shannon Entropy Curve H(t) (Method B) in a dedicated bottom band,
    displaying the H=0 baseline, 70% threshold line, filled area, and peak annotation.
    Returns band_height (0.0 if not Shannon Entropy or no transition).
    """
    if not stat_era or not stat_era.get("is_entropy_curve", False) or not stat_era.get("has_transition"):
        return 0.0
    ent_years = stat_era.get("entropy_years") or []
    ent_values = stat_era.get("entropy_values") or []
    if len(ent_years) < 2 or len(ent_years) != len(ent_values):
        return 0.0

    band_height = 1.90 if show_inline_label else 1.65
    y_zero = y_band_top + band_height - 0.22
    y_peak_top = y_band_top + (0.52 if show_inline_label else 0.30)
    curve_span = y_zero - y_peak_top

    h_max = max(float(stat_era.get("entropy_max", max(ent_values))), 0.1)
    h_thresh = float(stat_era.get("entropy_threshold", h_max * 0.70))
    h_scale = h_max * 1.10

    y_vals = [y_zero - (h / h_scale) * curve_span for h in ent_values]
    y_thresh = y_zero - (h_thresh / h_scale) * curve_span

    ax.axhspan(y_band_top, y_band_top + band_height, color="#fffbeb", alpha=0.72, zorder=0)
    ax.axhline(y_band_top, color="#e2e8f0", linewidth=0.9, zorder=1)
    ax.axhline(y_zero, color="#cbd5e1", linewidth=0.85, zorder=1)
    ax.axhline(y_thresh, color="#f59e0b", linestyle=":", linewidth=1.1, zorder=2)

    ax.fill_between(ent_years, y_zero, y_vals, color="#fde68a", alpha=0.60, zorder=3)
    ax.plot(ent_years, y_vals, color="#d97706", linewidth=1.8, zorder=5)

    peak_yr = stat_era.get("center", ent_years[int(np.argmax(ent_values))])
    y_pk = y_zero - (h_max / h_scale) * curve_span
    ax.scatter([peak_yr], [y_pk], s=34, facecolor="#b45309", edgecolor="#ffffff", linewidth=0.8, zorder=6)

    if peak_yr > x_lim_right - 18:
        ax.text(peak_yr - 1.2, y_pk, f"H_max = {h_max:.2f}", fontsize=8.0, color="#92400e", ha="right", va="center", fontweight="bold", zorder=7)
    else:
        ax.text(peak_yr + 1.2, y_pk, f"H_max = {h_max:.2f}", fontsize=8.0, color="#92400e", ha="left", va="center", fontweight="bold", zorder=7)

    ax.text(x_lim_right - 0.8, y_zero - 0.04, "H = 0", fontsize=7.5, color="#64748b", ha="right", va="bottom", zorder=7)
    ax.text(x_lim_right - 0.8, y_thresh - 0.04, "70% thresh.", fontsize=7.5, color="#b45309", ha="right", va="bottom", zorder=7)

    if show_inline_label:
        sigma_val = int(round(stat_era.get("sigma", 4)))
        ax.text(
            x_lim_left + 1.0, y_band_top + 0.08,
            f"Gaussian Shannon Entropy H(t) (bits, σ={sigma_val}y)",
            fontsize=8.5, color="#92400e", ha="left", va="top", fontweight="bold", zorder=7,
        )

    return band_height


# --- Plotting: Cross-Source Comprehensive Scatter Plot ---

def plot_cross_source_epoch_timeline(dfs_by_source, output_path, stat_era=None, dpi=300, year_min=1420, year_max=1550):
    """
    Renders and saves a unified, single-plot cross-source timeline scatter figure:
    - Exactly ONE plot (no subplots)
    - Zero collisions/overlaps via interval track allocation
    - Attributed epochs prominently displayed; 'unclear' displayed softly in muted lower sub-bands
    - Shaded statistical transition era (or clear notice when < 2 epochs exist), plus IQR Boxplot for Method B
    """
    if not dfs_by_source:
        print("  [Skipped] No sources available for cross-source epoch timeline.")
        return

    if stat_era is None:
        stat_era = calculate_all_transition_methods(dfs_by_source)["method_a"]

    source_names = list(dfs_by_source.keys())
    clean_names = [clean_source_name(s) for s in source_names]

    source_info = []
    curr_y = 0.0

    for s_idx, s in enumerate(source_names):
        df_ev = get_unique_events_df(dfs_by_source[s]).copy()
        df_ev = df_ev[df_ev["epoch_classification"].isin(ALL_EPOCHS)].copy()
        if df_ev.empty:
            continue

        layout = _layout_source_lane(df_ev, year_min=year_min, year_max=year_max)
        lane_height = layout["lane_height"]
        y_center = curr_y + lane_height / 2.0

        source_info.append({
            "name": s,
            "clean": clean_names[s_idx],
            "marker": SOURCE_MARKERS[s_idx % len(SOURCE_MARKERS)],
            "df": df_ev,
            "n_cls": len(layout["df_cls"]),
            "n_unc": len(layout["df_unc"]),
            "layout": layout,
            "y_bottom": curr_y,
            "y_top": curr_y + lane_height,
            "y_center": y_center,
        })
        curr_y += lane_height

    if not source_info:
        print("  [Skipped] No dated events across sources.")
        return

    total_height = curr_y
    total_events = sum(len(s["df"]) for s in source_info)
    total_cls = sum(s["n_cls"] for s in source_info)
    total_unc = sum(s["n_unc"] for s in source_info)

    x_min_tick, x_max_tick, x_lim_left, x_lim_right, ticks = compute_dynamic_x_bounds(
        [s["df"] for s in source_info], year_min=year_min, year_max=year_max
    )

    has_boxplot = bool(stat_era.get("is_iqr_boxplot", False) and stat_era.get("has_transition") and len(stat_era.get("overlap_years") or []) >= 2)
    has_ent_curve = bool(stat_era.get("is_entropy_curve", False) and stat_era.get("has_transition") and len(stat_era.get("entropy_years") or []) >= 2)
    extra_band_h = (1.40 if has_boxplot else 0.0) + (1.65 if has_ent_curve else 0.0)

    fig_height = max(8.5, (total_height + extra_band_h) * 0.42 + 3.4)
    fig, ax = plt.subplots(figsize=(20, fig_height), dpi=dpi)

    y_top_limit = _draw_transition_overlay(ax, stat_era, x_min_tick, x_max_tick)

    for s_idx, s_data in enumerate(source_info):
        bg_col = "#f8fafc" if s_idx % 2 == 0 else "#ffffff"
        ax.axhspan(s_data["y_bottom"], s_data["y_top"], color=bg_col, alpha=0.65, zorder=0)
        ax.axhline(s_data["y_top"], color="#e2e8f0", linewidth=0.8, zorder=1)
        _draw_lane_events(
            ax, s_data["layout"], s_data["y_bottom"], x_lim_left,
            marker=s_data["marker"], point_size=45, year_min=year_min, year_max=year_max,
        )

    box_h = _draw_iqr_boxplot_band(ax, stat_era, total_height, x_lim_left, show_inline_label=False)
    ent_h = _draw_entropy_curve_band(ax, stat_era, total_height + box_h, x_lim_left, x_lim_right, show_inline_label=False)

    ax.set_ylim(y_top_limit, total_height + box_h + ent_h + 0.35)
    ax.invert_yaxis()

    y_tick_locs = [s["y_center"] for s in source_info]
    y_labels = []
    for s in source_info:
        if s["n_unc"] > 0:
            y_labels.append(f"{s['clean']}\n(N = {len(s['df'])} | {s['n_cls']} attr., {s['n_unc']} uncl.)")
        else:
            y_labels.append(f"{s['clean']}\n(N = {len(s['df'])})")

    if box_h > 0:
        y_tick_locs.append(total_height + 0.56)
        y_labels.append("Corpus Core\nIQR Boxplot")
    if ent_h > 0:
        y_tick_locs.append(total_height + box_h + ent_h / 2.0)
        y_labels.append("Corpus Shannon\nEntropy H(t)")

    ax.set_yticks(y_tick_locs)
    ax.set_yticklabels(y_labels, fontsize=10.0, fontweight="bold")
    ax.set_xlim(x_lim_left, x_lim_right)
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(5))
    ax.set_xlabel(f"Historical Year ({x_min_tick}–{x_max_tick})", fontsize=11, fontweight="bold", labelpad=8)
    ax.grid(axis="x", which="major", linestyle="--", alpha=0.5, color="#cbd5e1", zorder=0)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")

    epoch_handles = [
        Patch(facecolor="#2563eb", edgecolor="#ffffff", label="Medieval"),
        Patch(facecolor="#2563eb", edgecolor="#dc2626", hatch="///", linewidth=1.8, label="Transitional"),
        Patch(facecolor="#dc2626", edgecolor="#ffffff", label="Early Modern"),
        Patch(facecolor="#cbd5e1", edgecolor="#94a3b8", label="Unclear / Unattributed"),
    ]
    if stat_era.get("has_transition"):
        stat_legend_label = stat_era.get("legend", f"Stat. Transition Window ({stat_era['start']}–{stat_era['end']})")
        epoch_handles.append(Patch(facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.2, label=stat_legend_label))
    epoch_handles.append(Line2D([0], [0], color="#1e293b", linestyle="-.", linewidth=1.6, label="1500 Caesura"))

    source_handles = [
        Line2D([0], [0], marker=s["marker"], color="w", markerfacecolor="#475569", markeredgecolor="#ffffff", markersize=8, label=s["clean"])
        for s in source_info
    ]
    rep_handles = _build_representation_legend_handles()
    rep_labels = _get_representation_legend_labels()

    all_handles = epoch_handles + source_handles + rep_handles
    all_labels = [h.get_label() for h in (epoch_handles + source_handles)] + rep_labels
    ax.legend(
        handles=all_handles,
        labels=all_labels,
        handler_map={_RepProxy: _RepLegendHandler()},
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=min(6, len(all_handles)),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9,
        title="Legend: Epoch Classification (Color) | Sources (Marker) | Representation",
        title_fontsize=9.5,
    )

    plot_title = stat_era.get("title", f"Cross-Source Epoch Transformation ({x_min_tick}–{x_max_tick})")
    ax.set_title(
        f"{plot_title}\n(N = {total_events} events across {len(source_info)} sources: {total_cls} attributed, {total_unc} unclear; collision-free layout)",
        fontsize=13.0,
        fontweight="bold",
        pad=18,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] Cross-Source Epoch Timeline Plot: '{Path(output_path).name}' ({len(source_info)} sources, {total_events} events, 0 overlaps)")


# --- Plotting: Single-Source Epoch Timeline (Single-Plot Architecture) ---

def plot_source_epoch_distribution(df, source_name, output_path, stat_era=None, dpi=300, year_min=1420, year_max=1550):
    """
    Renders and saves a single-source epoch timeline figure:
    - Exactly ONE plot (no subplots)
    - Collision-free track allocation with 'unclear' neatly separated in a muted lower sub-band
    - Handles single-epoch datasets clearly without plotting fake medians/windows
    - Renders an integrated horizontal IQR Boxplot for Method B when >= 2 epochs exist
    """
    df_ev = get_unique_events_df(df)
    df_ev = df_ev[df_ev["epoch_classification"].isin(ALL_EPOCHS)].copy()
    if df_ev.empty:
        print(f"  [Skipped] No valid dated records for '{source_name}'.")
        return

    total_events = len(df_ev)
    counts = df_ev["epoch_classification"].value_counts()
    n_cls = int(sum(counts.get(ep, 0) for ep in CLASSIFIED_EPOCHS))
    n_unc = int(counts.get("unclear", 0))

    x_min_tick, x_max_tick, x_lim_left, x_lim_right, ticks = compute_dynamic_x_bounds(
        [df_ev], year_min=year_min, year_max=year_max
    )
    layout = _layout_source_lane(df_ev, year_min=year_min, year_max=year_max)
    lane_height = layout["lane_height"]

    has_boxplot = bool(stat_era and stat_era.get("is_iqr_boxplot", False) and stat_era.get("has_transition") and len(stat_era.get("overlap_years") or []) >= 2)
    has_ent_curve = bool(stat_era and stat_era.get("is_entropy_curve", False) and stat_era.get("has_transition") and len(stat_era.get("entropy_years") or []) >= 2)
    extra_band_h = (1.65 if has_boxplot else 0.0) + (1.90 if has_ent_curve else 0.0)

    fig_height = max(5.8, (lane_height + extra_band_h) * 0.45 + 2.8)
    fig, ax = plt.subplots(figsize=(18, fig_height), dpi=dpi)

    y_top_limit = _draw_transition_overlay(ax, stat_era, x_min_tick, x_max_tick)
    _draw_lane_events(ax, layout, 0.0, x_lim_left, marker="o", point_size=48, year_min=year_min, year_max=year_max)
    box_h = _draw_iqr_boxplot_band(ax, stat_era, lane_height, x_lim_left, show_inline_label=True)
    ent_h = _draw_entropy_curve_band(ax, stat_era, lane_height + box_h, x_lim_left, x_lim_right, show_inline_label=True)

    ax.set_ylim(y_top_limit, lane_height + box_h + ent_h + 0.35)
    ax.invert_yaxis()
    ax.set_yticks([])
    ax.set_xlim(x_lim_left, x_lim_right)
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(5))
    ax.set_xlabel(f"Historical Year ({x_min_tick}–{x_max_tick})", fontsize=11, fontweight="bold", labelpad=8)
    ax.grid(axis="x", which="major", linestyle="--", alpha=0.5, color="#cbd5e1", zorder=0)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")

    legend_elements = []
    for ep in ALL_EPOCHS:
        cnt = int(counts.get(ep, 0))
        pct = (cnt / total_events * 100) if total_events > 0 else 0
        cfg = EPOCH_CONFIG[ep]
        lbl = f"{cfg['label']}: {pct:.1f}% ({cnt})"
        legend_elements.append(
            Patch(
                facecolor=cfg["facecolor"],
                edgecolor=cfg["edgecolor"],
                hatch=cfg["hatch"],
                linewidth=1.8 if cfg["hatch"] else 1.0,
                label=lbl,
            )
        )

    if stat_era and stat_era.get("has_transition"):
        stat_legend_label = stat_era.get("legend", f"Stat. Transition Era ({stat_era['start']}–{stat_era['end']})")
        legend_elements.append(Patch(facecolor="#fef3c7", edgecolor="#d97706", linewidth=1.2, label=stat_legend_label))

    legend_elements.append(Line2D([0], [0], color="#1e293b", linestyle="-.", linewidth=1.6, label="1500 Caesura"))
    rep_handles = _build_representation_legend_handles()
    rep_labels = _get_representation_legend_labels()
    all_handles = legend_elements + rep_handles
    all_labels = [h.get_label() for h in legend_elements] + rep_labels

    ax.legend(
        handles=all_handles,
        labels=all_labels,
        handler_map={_RepProxy: _RepLegendHandler()},
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=min(4, len(all_handles)),
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9,
        title="Epoch Distribution (Share & Count) | Representation",
        title_fontsize=9.5,
    )

    clean_title = clean_source_name(source_name)
    m_title = stat_era.get("title", "Statistical Transition Era") if stat_era else "Epoch Distribution"
    ax.set_title(
        f"{clean_title}: Epoch Transformation\n[{m_title}] (N = {total_events}: {n_cls} attributed, {n_unc} unclear)",
        fontsize=12,
        fontweight="bold",
        pad=16,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] Source Epoch Plot: '{Path(output_path).name}' ({total_events} events: {n_cls} attr., {n_unc} uncl.)")


# --- Plotting: Cross-Source Epoch Comparison (100% Stacked Single Plot) ---

def plot_cross_source_epoch_comparison(dfs_by_source, output_path, dpi=300):
    """
    Renders and saves a 100% stacked horizontal bar chart across all dated events,
    displaying attributed epochs alongside 'Unclear / Unattributed' in soft muted gray.
    """
    if not dfs_by_source:
        print("  [Skipped] No sources available for cross-source epoch comparison.")
        return

    source_names = list(dfs_by_source.keys())
    clean_names = [clean_source_name(s) for s in source_names]

    pct_matrix = np.zeros((len(source_names), len(ALL_EPOCHS)))
    source_totals = []

    for i, s in enumerate(source_names):
        df_ev = get_unique_events_df(dfs_by_source[s])
        df_ev = df_ev[df_ev["epoch_classification"].isin(ALL_EPOCHS)].copy()
        tot = len(df_ev)
        source_totals.append(tot)
        counts = df_ev["epoch_classification"].value_counts()
        for j, ep in enumerate(ALL_EPOCHS):
            c = counts.get(ep, 0)
            pct_matrix[i, j] = (c / tot * 100) if tot > 0 else 0

    fig, ax = plt.subplots(figsize=(16, max(6, len(source_names) * 0.9 + 2.5)), dpi=dpi)

    y_pos = np.arange(len(source_names))
    left_accum = np.zeros(len(source_names))

    for j, ep in enumerate(ALL_EPOCHS):
        widths = pct_matrix[:, j]
        cfg = EPOCH_CONFIG[ep]
        text_col = "#334155" if ep == "unclear" else "#ffffff"

        bars = ax.barh(
            y_pos, widths, left=left_accum,
            height=0.55,
            color=cfg["facecolor"],
            edgecolor=cfg["edgecolor"],
            hatch=cfg["hatch"],
            linewidth=1.8 if cfg["hatch"] else 1.0,
            label=cfg["label"],
            zorder=3,
        )

        for i, (b, w) in enumerate(zip(bars, widths)):
            if w >= 3.0:
                x_center = left_accum[i] + w / 2
                ax.text(
                    x_center, y_pos[i],
                    f"{w:.1f}%",
                    va="center", ha="center",
                    fontsize=9,
                    fontweight="bold",
                    color=text_col,
                    zorder=5,
                )

        left_accum += widths

    y_labels = [f"{cn}\n(N = {tot})" for cn, tot in zip(clean_names, source_totals)]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=10.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(ticker.PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel("Epoch Composition (% of All Dated Events)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title("Cross-Source Historiographical Epoch Profiles (100% Stacked, incl. Unclear)", fontsize=13, fontweight="bold", pad=14, loc="left")
    ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1", zorder=0)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")

    epoch_patches = [
        Patch(facecolor=EPOCH_CONFIG[ep]["facecolor"], edgecolor=EPOCH_CONFIG[ep]["edgecolor"],
              hatch=EPOCH_CONFIG[ep]["hatch"], linewidth=1.8 if EPOCH_CONFIG[ep]["hatch"] else 1.0,
              label=EPOCH_CONFIG[ep]["label"])
        for ep in ALL_EPOCHS
    ]
    ax.legend(
        handles=epoch_patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9.5,
        title="Epoch Classification",
        title_fontsize=10,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] Cross-Source Epoch Comparison Plot: '{Path(output_path).name}' ({len(source_names)} sources compared)")


# --- Orchestrator & CLI ---

def _format_method_log(m_data):
    """Formats a single transition method status line for console reporting."""
    if not m_data.get("has_transition"):
        return f"N/A — {m_data.get('single_epoch_label', 'Single epoch')} (>= 2 distinct epochs required)"
    if m_data.get("zones_label"):
        return f"{m_data['zones_label']} ({m_data['center_label']})"
    return f"{m_data['start']}–{m_data['end']} ({m_data['center_label']})"


def run_visualisation_pipeline(data_dir=None, plots_dir=None, year_min=1420, year_max=1550, dpi=300):
    """Orchestrates loading, statistical transition calculation, and single-plot exports (100% English)."""
    target_dir = Path(data_dir) if data_dir else DEFAULT_OUTPUT_DIR

    target_plots_dir = Path(plots_dir) if plots_dir else DEFAULT_PLOTS_DIR
    target_plots_dir.mkdir(parents=True, exist_ok=True)

    csv_files = find_csv_files(target_dir)
    if not csv_files:
        print(f"Error: No source timeline CSV files found in '{target_dir}'.")
        return

    print("\n=======================================================")
    print(" Consolidated Timeline & Epoch Visualisation (Single Plot)")
    print(f" Data Directory:   {target_dir}")
    print(f" Plots Directory:  {target_plots_dir}")
    print(f" Sources Found:    {len(csv_files)}")
    print(" Handling:         'unclear' shown (muted) | excluded from transition stats")
    print(" Language:         English (100%)")
    print("=======================================================\n")

    dfs_by_source = {}
    saved_files = []

    # 1. Load sources including 'unclear' for display (statistical helpers ignore 'unclear')
    for csv_file in csv_files:
        src_stem = csv_file.stem
        df = load_source_csv(csv_file, year_min=year_min, year_max=year_max, exclude_unclear=False)
        if df.empty:
            continue
        dfs_by_source[src_stem] = df

    # 2. Statistically calculate transition era across both methodologies for COLLECTIVE CORPUS
    corpus_methods = calculate_all_transition_methods(dfs_by_source, is_single_source=False)
    print("Statistical Transition Era (Collective Corpus - All Sources):")
    for m_key, m_data in corpus_methods.items():
        print(f"  -> {m_data['name']}: {_format_method_log(m_data)}")
    print()

    # 3. Process each individual source (Single Plots with SOURCE-SPECIFIC Methods A & B)
    for src_stem, df in dfs_by_source.items():
        slug = slugify_source_name(src_stem)
        src_clean = clean_source_name(src_stem)

        src_methods = calculate_all_transition_methods(df, is_single_source=True, source_name=src_clean)
        print(f"Transition Eras for '{src_clean}' (source-specific):")
        for m_key, m_data in src_methods.items():
            print(f"  [{m_key}] {m_data['name']}: {_format_method_log(m_data)}")

        # 1. Method A: Core Transition IQR Boxplot (source-specific)
        out_epoch_a = target_plots_dir / f"{slug}_epochs_method_a_core_iqr.png"
        plot_source_epoch_distribution(df, src_stem, out_epoch_a, stat_era=src_methods["method_a"], dpi=dpi, year_min=year_min, year_max=year_max)
        saved_files.append(out_epoch_a)

        # 2. Method B: Shannon Entropy Window (source-specific)
        out_epoch_b = target_plots_dir / f"{slug}_epochs_method_b_entropy.png"
        plot_source_epoch_distribution(df, src_stem, out_epoch_b, stat_era=src_methods["method_b"], dpi=dpi, year_min=year_min, year_max=year_max)
        saved_files.append(out_epoch_b)

    # 4. Process cross-source comparison (Single Plots with COLLECTIVE CORPUS Methods A & B)
    if len(dfs_by_source) >= 2:
        # A. Cross-Source Epoch Profile Comparison (100% Stacked Bar Chart)
        comp_epoch_file = target_plots_dir / "sources_epoch_comparison.png"
        plot_cross_source_epoch_comparison(dfs_by_source, comp_epoch_file, dpi=dpi)
        saved_files.append(comp_epoch_file)

        # B. Dedicated Plots for the 2 Methodologies (calculated over ALL sources):
        # 1. Method A: Core Transition IQR Boxplot
        timeline_a = target_plots_dir / "sources_epoch_timeline_method_a_core_iqr.png"
        plot_cross_source_epoch_timeline(dfs_by_source, timeline_a, stat_era=corpus_methods["method_a"], dpi=dpi, year_min=year_min, year_max=year_max)
        saved_files.append(timeline_a)

        # 2. Method B: Information-Theoretic Shannon Entropy Window
        timeline_b = target_plots_dir / "sources_epoch_timeline_method_b_entropy.png"
        plot_cross_source_epoch_timeline(dfs_by_source, timeline_b, stat_era=corpus_methods["method_b"], dpi=dpi, year_min=year_min, year_max=year_max)
        saved_files.append(timeline_b)
    else:
        print("Note: At least 2 sources are required for a cross-source comparison plot.")

    print(f"\nSuccessfully generated {len(saved_files)} plot image(s) in '{target_plots_dir}':")
    for f in saved_files:
        print(f"  -> {f.name}")
    print("\nVisualisation complete.")


def main():
    parser = argparse.ArgumentParser(description="Consolidated Timeline & Epoch Visualisation Tool (100% English, Single-Plot).")
    parser.add_argument("--dir", "-d", type=str, default=None, help="Directory containing event CSV files (default: output).")
    parser.add_argument("--plots-dir", "-o", type=str, default=None, help="Directory to save generated PNG plots (default: plots).")
    parser.add_argument("--year-min", type=int, default=1420, help="Lower year boundary for events (default: 1420).")
    parser.add_argument("--year-max", type=int, default=1550, help="Upper year boundary for events (default: 1550).")
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI for generated figures (default: 300).")
    args = parser.parse_args()

    run_visualisation_pipeline(
        data_dir=args.dir,
        plots_dir=args.plots_dir,
        year_min=args.year_min,
        year_max=args.year_max,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
