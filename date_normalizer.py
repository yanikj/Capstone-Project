"""
Historical Date Normalization & Codebook Module
-----------------------------------------------
Normalizes historical dates, approximate datings, relative century fractions,
and explicit / approximate spans according to the Historical Fuzzy Dating Codebook (ISO 8601-2 EDTF).

Codebook Rule Overview:
- RULE_EXACT: Exact single calendar year on annual timeline (e.g. '1495' -> EDTF '1495')
- RULE_SPAN_EXPLICIT: Exact multi-year interval without approximation markers (e.g. '1431-1449' -> EDTF '1431/1449', is_fuzzy=False)
- RULE_SPAN_APPROX: Approximate multi-year interval or historiographical dating debate (e.g. 'um 1435-39', '1515/16 oder der Spätdatierung 1518', 'ca. 1450-1460' -> EDTF '1515~/1518~', is_fuzzy=True)
- RULE_APPROX_GENERIC: General approximate point dating (e.g. 'um 1460' -> EDTF '1460~', +/- 5 years; or relative 'kurz nach' -> +1..+3 years)
- RULE_APPROX_CENTURY_TURN: Turn of the century (e.g. 'um 1500', 'Jahrhundertwende' -> EDTF '1500~', [1490, 1510])
- RULE_APPROX_DECADE: Decadal approximations (e.g. '1520er Jahre' -> EDTF '152X', 'um 1480/90' -> EDTF '1480/1499')
- RULE_SEC_H1 / RULE_SEC_H2: First / second half of a century (e.g. '1. Hälfte 15. Jh.' -> EDTF '1400/1450')
- RULE_SEC_Q1 - RULE_SEC_Q4: Century quarters (e.g. '1. Viertel 16. Jh.' -> EDTF '1500/1525')
- RULE_SEC_MID / RULE_SEC_EARLY / RULE_SEC_LATE: Relative century fractions (e.g. 'Mitte 15. Jh.')
- RULE_POST_QUEM / RULE_ANTE_QUEM: Asymmetric open-ended boundaries (e.g. 'nach 1480' -> EDTF '1480/..', 'vor 1510' -> EDTF '../1510').
  While edtf_code preserves strict ISO 8601-2 open-ended semantics, fuzzy_latest / fuzzy_earliest apply an arbitrary 10-year
  visualization cap (OPEN_BOUND_VISUALIZATION_CAP_YEARS = 10, clamped to [1420, 1550]) for timeline rendering only;
  fuzzy_anchor_year stores the known boundary and fuzzy_delta is None.
- RULE_FALLBACK: Dated fallback for expressions not matched by canonical rules; preserves upstream LLM dates/bounds (e.g. EDTF 'YYYY~' or 'YYYY')
- RULE_UNDATED: Events without dates in text

Standard Output Columns:
- raw_date_string: Verbatim string from source (never overwritten)
- is_fuzzy: Boolean flag (True for approximations, debated spans, century fractions; False for exact dates & spans)
- fuzzy_anchor_year: Exact anchor year if specified (e.g. 1460 for 'um 1460', or the known boundary for RULE_POST_QUEM / RULE_ANTE_QUEM), None for ranges/fractions
- fuzzy_earliest: Computed minimum plausible year (or arbitrary 10-year visualization cap for RULE_ANTE_QUEM)
- fuzzy_latest: Computed maximum plausible year (or arbitrary 10-year visualization cap for RULE_POST_QUEM)
- fuzzy_delta: Half-width of the symmetric interval (e.g. 5 for +/- 5 years); None for open-ended asymmetric bounds (RULE_POST_QUEM / RULE_ANTE_QUEM)
- edtf_code: Normalized ISO 8601-2 EDTF string (e.g. '1515~', '1400/1450', '1495', '1515~/1518~')
- imputation_rule: Identifier of the applied codebook rule (audit trail)
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from ocr_utils import repair_ocr_historical_dates


# --- Paths & Configuration ---

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output" if (BASE_DIR / "output").exists() else BASE_DIR.parent / "output"

EPOCH_MIN = 1420
EPOCH_MAX = 1550
# Arbitrary 10-year cap used solely for timeline visualization of open-ended EDTF bounds
# ('YYYY/..' and '../YYYY'); clamped to [EPOCH_MIN, EPOCH_MAX], not a real historical duration.
OPEN_BOUND_VISUALIZATION_CAP_YEARS = 10

VALID_EPOCH_CLASSES = {"medieval", "transitional", "early_modern", "unclear"}

# Relative century fraction rules: (regex_pattern, start_offset, end_offset, delta, rule_name)
CENTURY_FRACTION_RULES = [
    (r"\b1\.\s*hälfte\b|\berste\s+hälfte\b|\bfirst\s+half\b|\b1st\s+half\b", 0, 50, 25, "RULE_SEC_H1"),
    (r"\b2\.\s*hälfte\b|\bzweite\s+hälfte\b|\bsecond\s+half\b|\b2nd\s+half\b", 50, 99, 25, "RULE_SEC_H2"),
    (r"\b1\.\s*viertel\b|\berste[s]?\s+viertel\b|\bfirst\s+quarter\b|\b1st\s+quarter\b", 0, 25, 12, "RULE_SEC_Q1"),
    (r"\b2\.\s*viertel\b|\bzweite[s]?\s+viertel\b|\bsecond\s+quarter\b|\b2nd\s+quarter\b", 25, 50, 12, "RULE_SEC_Q2"),
    (r"\b3\.\s*viertel\b|\bdritte[s]?\s+viertel\b|\bthird\s+quarter\b|\b3rd\s+quarter\b", 50, 75, 12, "RULE_SEC_Q3"),
    (r"\b4\.\s*viertel\b|\bvierte[s]?\s+viertel\b|\bausgehend(?:e[sn]?)?\b|\bfourth\s+quarter\b|\b4th\s+quarter\b|\blate\s+part\b", 75, 99, 12, "RULE_SEC_Q4"),
    (r"\bmitte\b|\bmid(?:dle)?\b", 40, 60, 10, "RULE_SEC_MID"),
    (r"\banfang\b|\bbeginn\b|\bfrühe[sn]?\b|\bearly\b|\bbeginning\b|\bstart\b", 0, 15, 7, "RULE_SEC_EARLY"),
    (r"\bende\b|\bspäte[sn]?\b|\blate\b|\bend\b", 85, 99, 7, "RULE_SEC_LATE"),
]

STANDARD_COLUMNS = [
    "event_id",
    "pdf_page", "book_page", "additional_mention_pages",
    "year_start", "year_end",
    "raw_date_string",
    "is_undated", "is_fuzzy",
    "fuzzy_anchor_year", "fuzzy_earliest", "fuzzy_latest", "fuzzy_delta",
    "edtf_code", "imputation_rule",
    "event_name", "event_types",
    "is_historically_accurate", "historical_inaccuracy_reason",
    "epoch_classification", "epoch_reasoning",
    "first_text_evidence", "additional_text_evidence", "merged_event_ids", "source_book",
    "reasoning of changes by author / general remarks",
]

LEGACY_DROPPED_COLUMNS = {
    "is_corrected",
    "llm_decision_type",
    "source_year",
    "canonical_year_corrected",
    "historiographical_note",
}


# --- OCR Pre-Cleaning for Date Strings ---

def clean_ocr_date_string(text):
    """Pre-cleans OCR anomalies in date strings before codebook pattern matching."""
    if not text or not isinstance(text, str):
        return ""
    s = repair_ocr_historical_dates(text.strip())
    return " ".join(s.split())


# --- Core Codebook Transformation Engine ---

def _make_record(is_fuzzy, rule, edtf="", anchor=None, earliest=None, latest=None, delta=None, y_start=None, y_end=None):
    """Builds a normalized date dictionary with standard codebook keys."""
    rec = {
        "is_fuzzy": is_fuzzy,
        "fuzzy_anchor_year": anchor,
        "fuzzy_earliest": earliest,
        "fuzzy_latest": latest,
        "fuzzy_delta": delta,
        "edtf_code": edtf,
        "imputation_rule": rule,
    }
    if y_start is not None:
        rec["year_start"] = y_start
    if y_end is not None:
        rec["year_end"] = y_end
    return rec


def _enforce_invariants(res, year_start, year_end):
    """Guarantees mathematical validity: fuzzy_earliest <= year_start and fuzzy_latest >= year_end."""
    if not res.get("is_fuzzy"):
        res["fuzzy_earliest"] = None
        res["fuzzy_latest"] = None
        res["fuzzy_anchor_year"] = None
        res["fuzzy_delta"] = None
        return res

    if res.get("imputation_rule") == "RULE_UNDATED":
        return res

    fe, fl = res.get("fuzzy_earliest"), res.get("fuzzy_latest")
    if year_start is not None and fe is not None and fe > year_start:
        res["fuzzy_earliest"] = year_start
    if year_end is not None and fl is not None and fl < year_end:
        res["fuzzy_latest"] = year_end

    fe, fl = res.get("fuzzy_earliest"), res.get("fuzzy_latest")
    if fe is not None and fl is not None and fe > fl:
        res["fuzzy_earliest"], res["fuzzy_latest"] = fl, fe

    return res


def normalize_date_record(
    raw_date,
    year_start=None,
    year_end=None,
    is_fuzzy_init=False,
    fuzzy_e_init=None,
    fuzzy_l_init=None,
):
    """Applies canonical transformation rules (Classes A-D) to a single event record."""
    clean_raw = clean_ocr_date_string(str(raw_date or "")).lower()

    # Undated check
    is_empty_raw = not clean_raw or clean_raw in ("undated in text", "none", "nan") or not any(c.isdigit() for c in clean_raw)
    if is_empty_raw and year_start is None:
        return _make_record(is_fuzzy=False, rule="RULE_UNDATED")

    # Class B: Relative century halves, quarters, and fractions (e.g. '1. Hälfte 15. Jh.', 'Mitte des 15. Jahrhunderts', 'mid-15th century', '15th c.', 'XV. Jh.')
    m_cent = re.search(r"\b(1[456])(?:th|st|nd|rd|\.)?\s*(?:jahrhundert[sen]*|jhs?\.?|century|cent\.?|c\.)(?![a-zA-Z0-9])", clean_raw)
    cent_num = None
    if m_cent:
        cent_num = int(m_cent.group(1))
    else:
        m_roman = re.search(r"\b(xiv|xv|xvi)(?:th|\.)?\s*(?:jahrhundert[sen]*|jhs?\.?|century|cent\.?|c\.)(?![a-zA-Z0-9])", clean_raw)
        if m_roman:
            roman_map = {"xiv": 14, "xv": 15, "xvi": 16}
            cent_num = roman_map.get(m_roman.group(1))

    if cent_num is not None:
        base_year = (cent_num - 1) * 100
        for pattern, start_off, end_off, delta, rule_name in CENTURY_FRACTION_RULES:
            if re.search(pattern, clean_raw):
                earliest, latest = base_year + start_off, base_year + end_off
                return _make_record(
                    is_fuzzy=True,
                    rule=rule_name,
                    edtf=f"{earliest}/{latest}",
                    earliest=earliest,
                    latest=latest,
                    delta=delta,
                )

        # Full century fallback (e.g. '15. Jahrhundert', '15th century')
        return _make_record(
            is_fuzzy=True,
            rule="RULE_SEC_CENTURY_FULL",
            edtf=f"{base_year}/{base_year + 99}",
            earliest=base_year,
            latest=base_year + 99,
            delta=50,
        )

    # Class A3: Turn of the century (e.g. 'um 1500', 'Jahrhundertwende', 'turn of the century')
    m_turn_yr = re.search(r"\b(?:um|ca\.?|circa|c\.|gegen|etwa|around|about|approx\.?)\s*([12]\d)00\b", clean_raw)
    if m_turn_yr or "jahrhundertwende" in clean_raw or "turn of the century" in clean_raw:
        turn_base = int(m_turn_yr.group(1)) * 100 if m_turn_yr else (year_start or 1500)
        return _make_record(
            is_fuzzy=True,
            rule="RULE_APPROX_CENTURY_TURN",
            edtf=f"{turn_base}~",
            anchor=turn_base,
            earliest=turn_base - 10,
            latest=turn_base + 10,
            delta=10,
            y_start=year_start or turn_base,
            y_end=year_end or turn_base,
        )

    # Class A2: Decadal approximations (e.g. 'um 1480/90', '1520er Jahre', '1520s', '1520's')
    m_dec_span = re.search(
        r"\b(?:um|ca\.?|circa|c\.|gegen|etwa|around|about|approx\.?)\s+(1[345]\d)0\s*[-–/]\s*(?:(?:1[345])?(\d))0\b|"
        r"\b(1[345]\d)0\s*[-–/]\s*(\d)0\b",
        clean_raw,
    )
    if m_dec_span:
        g_start = m_dec_span.group(1) or m_dec_span.group(3)
        tail = m_dec_span.group(2) or m_dec_span.group(4)
        dec1 = int(g_start + "0")
        dec2 = int(g_start[:2] + tail + "0") if len(tail) == 1 else int(tail + "0")
        if dec2 < dec1:
            dec2 = int(g_start[:2] + str(tail) + "0")
        earliest, latest = min(dec1, dec2), max(dec1, dec2) + 9
        return _make_record(
            is_fuzzy=True,
            rule="RULE_APPROX_DECADE",
            edtf=f"{earliest}/{latest}",
            earliest=earliest,
            latest=latest,
            delta=(latest - earliest + 1) // 2,
        )

    m_dec_er = re.search(r"\b(1[345]\d0)(?:er|'s|s)\b", clean_raw)
    if m_dec_er:
        dec_base = int(m_dec_er.group(1))
        return _make_record(
            is_fuzzy=True,
            rule="RULE_APPROX_DECADE",
            edtf=f"{str(dec_base)[:3]}X",
            earliest=dec_base,
            latest=dec_base + 9,
            delta=5,
        )

    # Class D2: Multi-year spans (Explicit: RULE_SPAN_EXPLICIT vs. Approximate/Debated: RULE_SPAN_APPROX)
    has_lexical_approx = bool(
        re.search(
            r"\b(um|ca\.?|circa|c\.|etwa|gegen|vermutlich|wohl|around|about|approx\.?|approximately)\b|\(\?\)|~",
            clean_raw,
            re.IGNORECASE,
        )
    )
    has_date_alternative = bool(
        re.search(
            r"\b(?:spät|früh)datierung\b|"
            r"\b(?:oder|bzw\.?|or)\s+(?:der\s+)?(?:spät|früh)?datierung\b|"
            r"\b(?:oder|bzw\.?|or)\s+(?:im\s+jahr\s+|in\s+)?1[345]\d{2}\b|"
            r"\b1[345]\d{2}(?:/\d{2,4})?\s+(?:oder|bzw\.?|or)\s+1[345]\d{2}\b",
            clean_raw,
            re.IGNORECASE,
        )
    )
    has_span_approx = is_fuzzy_init or has_lexical_approx or has_date_alternative

    m_span = re.search(
        r"\b(1[345]\d\d)\s*[-–/]\s*(1[345]\d\d|\d{2})\b|"
        r"\bzwischen\s+(1[345]\d\d)\s+und\s+(1[345]\d\d)\b|"
        r"\bbetween\s+(1[345]\d\d)\s+and\s+(1[345]\d\d)\b|"
        r"\b(?:von|from\s+)?(1[345]\d\d)\s+(?:bis|to)\s+(1[345]\d\d)\b",
        clean_raw,
    )
    if m_span:
        raw_groups = [g for g in m_span.groups() if g]
        if len(raw_groups) >= 2:
            s_str, e_str = raw_groups[0], raw_groups[1]
            if len(e_str) == 2:
                e_str = s_str[:2] + e_str
            s_yr, e_yr = min(int(s_str), int(e_str)), max(int(s_str), int(e_str))

            all_raw_years = [int(y) for y in re.findall(r"\b1[345]\d{2}\b", clean_raw)]
            if year_start is not None:
                all_raw_years.append(year_start)
            if year_end is not None:
                all_raw_years.append(year_end)
            if all_raw_years:
                s_yr = min(s_yr, min(all_raw_years))
                e_yr = max(e_yr, max(all_raw_years))

            if has_span_approx:
                e_val = int(fuzzy_e_init or s_yr)
                l_val = int(fuzzy_l_init or e_yr)
                delta = (l_val - e_val) // 2
                res = _make_record(
                    is_fuzzy=True,
                    rule="RULE_SPAN_APPROX",
                    edtf=f"{s_yr}~/{e_yr}~",
                    earliest=e_val,
                    latest=l_val,
                    delta=delta,
                    y_start=s_yr,
                    y_end=e_yr,
                )
                return _enforce_invariants(res, s_yr, e_yr)
            else:
                res = _make_record(
                    is_fuzzy=False,
                    rule="RULE_SPAN_EXPLICIT",
                    edtf=f"{s_yr}/{e_yr}",
                    y_start=s_yr,
                    y_end=e_yr,
                )
                return _enforce_invariants(res, s_yr, e_yr)

    if year_start is not None and year_end is not None and year_end > year_start:
        if has_span_approx:
            e_val = int(fuzzy_e_init or year_start)
            l_val = int(fuzzy_l_init or year_end)
            delta = (l_val - e_val) // 2
            res = _make_record(
                is_fuzzy=True,
                rule="RULE_SPAN_APPROX",
                edtf=f"{year_start}~/{year_end}~",
                earliest=e_val,
                latest=l_val,
                delta=delta,
                y_start=year_start,
                y_end=year_end,
            )
            return _enforce_invariants(res, year_start, year_end)
        else:
            res = _make_record(
                is_fuzzy=False,
                rule="RULE_SPAN_EXPLICIT",
                edtf=f"{year_start}/{year_end}",
                y_start=year_start,
                y_end=year_end,
            )
            return _enforce_invariants(res, year_start, year_end)

    # Class A4: Short-after / relative event-anchored approximations (e.g. 'kurz nach Sigismunds Tod', 'bald nach', 'wenig später', 'shortly after...')
    if re.search(
        r"\b(?:kurz|bald|unmittelbar|wenig)\s+(?:nach|später|darauf|vor)\b|"
        r"\bnach\s+[\w\s]*tod\b|"
        r"\b(?:shortly|soon|immediately|short\s+time)\s+(?:after|later|before)\b|"
        r"\bafter\s+(?:the\s+)?death\s+of\b",
        clean_raw,
    ):
        m_yr = re.findall(r"\b(\d{3,4})\b", clean_raw)
        anchor_y = int(m_yr[0]) if m_yr else year_start
        if anchor_y is None:
            return _make_record(is_fuzzy=False, rule="RULE_UNDATED")
        is_after = bool(re.search(r"\b(?:kurz|bald|unmittelbar)\s+nach\b|\b(?:shortly|soon|immediately)\s+after\b|\bafter\b", clean_raw))
        earliest = anchor_y + 1 if is_after else anchor_y
        latest = anchor_y + 3
        delta = (latest - earliest) // 2
        return _make_record(
            is_fuzzy=True,
            rule="RULE_APPROX_GENERIC",
            edtf=f"{earliest}~",
            anchor=anchor_y,
            earliest=earliest,
            latest=latest,
            delta=delta,
            y_start=year_start or earliest,
            y_end=year_end or earliest,
        )

    # Class C: Asymmetric bounds (Post quem: 'nach 1450', 'ab 1450', 'seit 1502', 'after 1450', 'since 1450' / Ante quem: 'vor 1450', 'bis 1450', 'before 1450', 'until 1450', 'by 1450')
    m_post = re.search(
        r"(?<!nicht\s)(?<!not\s)(?<!\d\s)(?<!\d)(?<![-–/])\b(?:nach|vollendet\s+nach|ab|seit|since|after|from)\s*(?:(?:um|ca\.?|circa|c\.|etwa|about|around|approx\.?)\s+)?(1[345]\d\d)\b|"
        r"\bvon\s+(1[345]\d\d)\s+an\b",
        clean_raw,
    )
    if m_post:
        y_post = int(m_post.group(1) or m_post.group(2))
        latest = min(y_post + OPEN_BOUND_VISUALIZATION_CAP_YEARS, EPOCH_MAX)
        res = _make_record(
            is_fuzzy=True,
            rule="RULE_POST_QUEM",
            edtf=f"{y_post}/..",
            anchor=y_post,
            earliest=y_post,
            latest=latest,
            delta=None,
        )
        return _enforce_invariants(res, year_start, year_end)

    m_ante = re.search(
        r"(?<!\d\s)(?<!\d)(?<![-–/])(?<!von\s)(?<!from\s)\b(?:vor|bis|spätestens|before|until|by|no\s+later\s+than|not\s+after|at\s+the\s+latest|nicht\s+nach)\s*(?:(?:um|ca\.?|circa|c\.|etwa|about|around|approx\.?)\s+)?(1[345]\d\d)\b",
        clean_raw,
    )
    if m_ante:
        y_ante = int(m_ante.group(1))
        earliest = max(y_ante - OPEN_BOUND_VISUALIZATION_CAP_YEARS, EPOCH_MIN)
        res = _make_record(
            is_fuzzy=True,
            rule="RULE_ANTE_QUEM",
            edtf=f"../{y_ante}",
            anchor=y_ante,
            earliest=earliest,
            latest=y_ante,
            delta=None,
        )
        return _enforce_invariants(res, year_start, year_end)

    # Class A1: Point approximations ('um 1460', 'ca. 1475', '1490(?)', 'about 1522', 'approx. 1485', 'c. 1450', 'circa 1510')
    m_approx = re.search(
        r"\b(?:um|ca\.?|circa|c\.|gegen|etwa|around|about|approx\.?|approximately|towards)\s*(1[345]\d\d)\b|"
        r"\b(1[345]\d\d)\s*\(\?\)",
        clean_raw,
    )
    if m_approx:
        y_val = int(m_approx.group(1) or m_approx.group(2))
        delta = 5
        res = _make_record(
            is_fuzzy=True,
            rule="RULE_APPROX_GENERIC",
            edtf=f"{y_val}~",
            anchor=y_val,
            earliest=y_val - delta,
            latest=y_val + delta,
            delta=delta,
        )
        return _enforce_invariants(res, year_start, year_end)

    # Class D1: Exact single-year dating
    has_approx_marker = bool(re.search(r"\b(um|ca\.?|circa|etwa|vermutlich|wohl|around|about|approx|\(\?\))\b", clean_raw))
    has_explicit_year = bool(re.search(r"\b(1[345]\d{2})\b", clean_raw))

    if year_start is not None and (year_end is None or year_start == year_end):
        if not has_approx_marker and (not is_fuzzy_init or has_explicit_year):
            res = _make_record(
                is_fuzzy=False,
                rule="RULE_EXACT",
                edtf=str(year_start),
                y_start=year_start,
                y_end=year_start,
            )
            return _enforce_invariants(res, year_start, year_start)

    # Fallback for remaining dated records
    if year_start is not None:
        e_val = int(fuzzy_e_init or year_start) if is_fuzzy_init else None
        l_val = int(fuzzy_l_init or year_end or year_start) if is_fuzzy_init else None
        delta = ((l_val - e_val) // 2) if (e_val is not None and l_val is not None and l_val >= e_val) else (5 if is_fuzzy_init else None)
        res = _make_record(
            is_fuzzy=is_fuzzy_init,
            rule="RULE_FALLBACK",
            edtf=f"{year_start}~" if is_fuzzy_init else str(year_start),
            anchor=year_start if is_fuzzy_init else None,
            earliest=e_val,
            latest=l_val,
            delta=delta,
            y_start=year_start,
            y_end=year_end or year_start,
        )
        return _enforce_invariants(res, year_start, year_end)

    # Undated fallback if no date could be extracted or grounded
    return _make_record(is_fuzzy=False, rule="RULE_UNDATED")


# --- DataFrame Normalization ---

def _to_optional_int(val):
    """Converts a value to int if non-null and non-empty, otherwise returns None."""
    if pd.notna(val) and str(val).strip() != "":
        return int(val)
    return None


def _enrich_parenthetical_qualifier(event_name, rule, raw_date):
    """Ensures parenthetical years in event_name include 'since', 'about', 'shortly after', 'after', or 'before' when appropriate."""
    if not event_name or not isinstance(event_name, str):
        return event_name
    m_end = re.search(r"\((1[345]\d{2})\)\s*$", event_name)
    if not m_end:
        return event_name
    yr = m_end.group(1)
    raw_low = str(raw_date or "").lower()

    qualifier = None
    if rule == "RULE_POST_QUEM" or re.search(r"\b(?:seit|ab|von\b.*\ban|since|from)\b", raw_low):
        qualifier = f"since {yr}"
    elif rule == "RULE_ANTE_QUEM" or re.search(r"\b(?:vor|spätestens|before|until|by|no\s+later\s+than)\b", raw_low):
        qualifier = f"before {yr}"
    elif re.search(r"\b(?:kurz|bald|unmittelbar)\s+nach\b|\b(?:shortly|soon|immediately)\s+after\b", raw_low):
        m_anc = re.findall(r"\b(1[345]\d{2})\b", raw_low)
        anc_yr = m_anc[0] if m_anc else yr
        qualifier = f"shortly after {anc_yr}"
    elif re.search(r"\b(?:nach|after)\b", raw_low) and rule != "RULE_EXACT":
        qualifier = f"after {yr}"
    elif rule in ("RULE_APPROX_GENERIC", "RULE_SEC_MID", "RULE_APPROX_CENTURY_TURN") or re.search(r"\b(?:ca\.?|circa|c\.|etwa|gegen|mitte|about|around|approx\.?)\b|\bum\s+\d{4}\b", raw_low):
        qualifier = f"about {yr}"

    if qualifier:
        return re.sub(r"\((1[345]\d{2})\)\s*$", f"({qualifier})", event_name)
    return event_name


def normalize_dates_in_df(df):
    """
    Applies codebook date normalization and initializes historical fact-check and
    source-grounded epoch classification columns without NaNs across all rows of an event DataFrame.
    """
    df = df.copy()

    # Drop removed legacy columns if present
    cols_to_drop = [c for c in LEGACY_DROPPED_COLUMNS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    normalized_rows = []

    for _, row in df.iterrows():
        y_s = _to_optional_int(row.get("year_start"))
        y_e = _to_optional_int(row.get("year_end")) or y_s

        norm = normalize_date_record(
            raw_date=str(row.get("raw_date_string", "")),
            year_start=y_s,
            year_end=y_e,
            is_fuzzy_init=bool(row.get("is_fuzzy", False)),
            fuzzy_e_init=_to_optional_int(row.get("fuzzy_earliest")),
            fuzzy_l_init=_to_optional_int(row.get("fuzzy_latest")),
        )

        normalized_rows.append({
            "year_start": norm.get("year_start", y_s),
            "year_end": norm.get("year_end", y_e),
            "is_undated": norm["imputation_rule"] == "RULE_UNDATED",
            "is_fuzzy": norm["is_fuzzy"],
            "fuzzy_anchor_year": norm["fuzzy_anchor_year"],
            "fuzzy_earliest": norm["fuzzy_earliest"],
            "fuzzy_latest": norm["fuzzy_latest"],
            "fuzzy_delta": norm["fuzzy_delta"],
            "edtf_code": norm["edtf_code"],
            "imputation_rule": norm["imputation_rule"],
        })

    norm_df = pd.DataFrame(normalized_rows, index=df.index)
    for col in norm_df.columns:
        df[col] = norm_df[col]

    # Ensure new fact-check and source-grounded epoch columns exist and contain no NaNs
    for col, default_val in (
        ("is_historically_accurate", True),
        ("historical_inaccuracy_reason", ""),
        ("epoch_classification", "unclear"),
        ("epoch_reasoning", "[Unclear]: No explicit epoch attribution in sentence, active chapter heading, or book title."),
    ):
        if col not in df.columns:
            df[col] = default_val

    for idx in df.index:
        raw_acc = df.at[idx, "is_historically_accurate"]
        if pd.isna(raw_acc):
            is_acc = True
        elif isinstance(raw_acc, str):
            is_acc = raw_acc.strip().lower() not in ("false", "0", "no")
        else:
            is_acc = bool(raw_acc)

        inacc_rsn = str(df.at[idx, "historical_inaccuracy_reason"] or "").strip()
        if inacc_rsn.lower() in ("nan", "none") or is_acc:
            inacc_rsn = ""

        epoch_cls = str(df.at[idx, "epoch_classification"] or "unclear").strip().lower()
        if epoch_cls not in VALID_EPOCH_CLASSES:
            epoch_cls = "unclear"

        epoch_rsn = str(df.at[idx, "epoch_reasoning"] or "").strip()
        if epoch_rsn.lower() in ("nan", "none", ""):
            epoch_cls = "unclear"
            epoch_rsn = "[Unclear]: No explicit epoch attribution in sentence, active chapter heading, or book title."

        df.at[idx, "is_historically_accurate"] = is_acc
        df.at[idx, "historical_inaccuracy_reason"] = inacc_rsn
        df.at[idx, "epoch_classification"] = epoch_cls
        df.at[idx, "epoch_reasoning"] = epoch_rsn

        # Enrich parenthetical dating qualifiers in event_name ('since', 'about', 'shortly after', 'before')
        if "event_name" in df.columns:
            df.at[idx, "event_name"] = _enrich_parenthetical_qualifier(
                df.at[idx, "event_name"],
                df.at[idx, "imputation_rule"],
                df.at[idx, "raw_date_string"] if "raw_date_string" in df.columns else "",
            )

    df["is_historically_accurate"] = df["is_historically_accurate"].astype(bool)

    # Use nullable Int64 so CSV outputs '1420' instead of '1420.0'
    int_cols = [
        "pdf_page", "year_start", "year_end", "fuzzy_anchor_year", "fuzzy_earliest", "fuzzy_latest", "fuzzy_delta",
    ]
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    # Ensure author remarks column is always initialized empty at the end
    remarks_col = "reasoning of changes by author / general remarks"
    if remarks_col not in df.columns:
        df[remarks_col] = ""
    else:
        df[remarks_col] = df[remarks_col].fillna("")

    final_cols = [c for c in STANDARD_COLUMNS if c in df.columns]
    extra_cols = [c for c in df.columns if c not in STANDARD_COLUMNS]
    return df[final_cols + extra_cols]


def save_timeline_csv(df, csv_path, split_undated=True):
    """
    Saves an event DataFrame to CSV, ensuring clean integer representations without float '.0'.
    If split_undated is True and undated events are present, undated events are exported to
    '{stem}_undated.csv' so that the main timeline CSV contains 100% native int64 years.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    is_undated_mask = df["year_start"].isna() | df.get("is_undated", False).fillna(False)

    if split_undated and is_undated_mask.any():
        df_undated = df[is_undated_mask].copy()
        df_dated = df[~is_undated_mask].copy()

        # In df_dated, year_start and year_end have no NaNs and can be strictly native int64
        df_dated["year_start"] = pd.to_numeric(df_dated["year_start"]).astype("int64")
        df_dated["year_end"] = pd.to_numeric(df_dated["year_end"]).astype("int64")

        # Save dated CSV
        df_dated.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.0f")

        # Save undated CSV
        undated_path = csv_path.parent / f"{csv_path.stem}_undated.csv"
        df_undated.to_csv(undated_path, index=False, encoding="utf-8-sig", float_format="%.0f")
        print(f"  Separated {len(df_undated)} undated event(s) into '{undated_path.name}'.")
        print(f"  Saved dated timeline '{csv_path.name}' ({len(df_dated)} rows, strictly native int64).")
    else:
        df_out = df.copy()
        if not is_undated_mask.any():
            df_out["year_start"] = pd.to_numeric(df_out["year_start"]).astype("int64")
            df_out["year_end"] = pd.to_numeric(df_out["year_end"]).astype("int64")
        df_out.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.0f")
        print(f"  Saved: '{csv_path.name}' ({len(df_out)} rows).")


# --- CLI Execution ---

def process_csv_file(csv_path, split_undated=True):
    """Normalizes all date records in a single CSV file and saves it in-place."""
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        normalized_df = normalize_dates_in_df(df)
        save_timeline_csv(normalized_df, csv_path, split_undated=split_undated)
        rule_counts = normalized_df["imputation_rule"].value_counts().to_dict()
        print(f"  Rules: {rule_counts}\n")
    except Exception as e:
        print(f"Error processing '{csv_path.name}': {e}")


def main():
    parser = argparse.ArgumentParser(description="Normalize historical date strings using the DH Fuzzy Dating Codebook.")
    parser.add_argument("--dir", type=str, default=str(OUTPUT_DIR), help="Directory containing CSV files to normalize.")
    parser.add_argument("--file", type=str, default=None, help="Specific CSV file to normalize.")
    parser.add_argument("--no-split", action="store_true", help="Do not split undated records into a separate CSV.")
    args = parser.parse_args()

    split_undated = not args.no_split

    if args.file:
        f_path = Path(args.file)
        if f_path.exists():
            process_csv_file(f_path, split_undated=split_undated)
        else:
            print(f"File not found: {f_path}")
        return

    target_dir = Path(args.dir)
    if not target_dir.exists():
        print(f"Directory not found: {target_dir}")
        return

    csv_files = sorted(p for p in target_dir.glob("*.csv") if not p.name.startswith("_") and not p.name.endswith("_undated.csv"))
    if not csv_files:
        print(f"No CSV files found in '{target_dir}'.")
        return

    print(f"Found {len(csv_files)} CSV file(s) in '{target_dir}'. Normalizing dates...\n")
    for p in csv_files:
        process_csv_file(p, split_undated=split_undated)
    print("All CSV files normalized successfully.")


if __name__ == "__main__":
    main()
