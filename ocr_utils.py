"""
OCR Text Cleaning and Historical Date Normalization
---------------------------------------------------
Repairs common OCR character confusions in historical year tokens and
normalizes hyphenated line breaks in extracted PDF text.
"""

from pathlib import Path
import re
import unicodedata


# --- Character Mapping ---

OCR_CHAR_MAP = {
    "I": "1", "i": "1", "l": "1", "|": "1", "!": "1",
    "O": "0", "o": "0",
    "S": "5", "s": "5",
    "B": "8",
}


# --- OCR Cleaning Functions ---

def repair_ocr_historical_dates(text):
    """
    Comprehensive repair of OCR confusions in historical years, spans, centuries, and shorthand datings.
    Unifies regex repair logic across German and English historical texts.
    """
    if not text:
        return ""

    s = str(text)

    # 1. Century mentions (German & English OCR anomalies):
    # e.g. 'I4. Jh', 'I5. Ths', 'I4. lahrhundert', '16.]hs.', '1. Hilfte' -> '1. Hälfte'
    s = re.sub(
        r"\b[1Il|!]([456])\.\s*(?:Ths\.?|lahrhundert|jahrhundert|jhs\.?|jh\.?)\b",
        r"1\1. Jahrhundert",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"(\d+)\.\s*\]\s*hs\.?", r"\1. Jhs.", s, flags=re.IGNORECASE)
    s = re.sub(r"\bH[ia]lfte\b", "Hälfte", s, flags=re.IGNORECASE)
    s = re.sub(r"\bJhs\b(?!\.)", "Jhs.", s, flags=re.IGNORECASE)

    # 2. 4-digit historical years (13xx-16xx), including '1Sxx' -> '15xx' and 'I46o' -> '1460'
    def _replace_year(match):
        c1 = OCR_CHAR_MAP.get(match.group(2), match.group(2))
        c2 = OCR_CHAR_MAP.get(match.group(3), match.group(3))
        c3 = OCR_CHAR_MAP.get(match.group(4), match.group(4))
        if c1.isdigit() and c2.isdigit() and c3.isdigit():
            return f"1{c1}{c2}{c3}"
        return match.group(0)

    pattern_year = re.compile(
        r"(?<![a-zA-Z0-9])([1Il|!])([3456Ss])([0-9OoIlSsBb])([0-9OoIlSsBb])(?![a-zA-Z0-9])"
    )
    s = pattern_year.sub(_replace_year, s)

    # Secondary pass for lingering 'o'/'O' or 'I'/'l' in 4-digit year tokens
    def _fix_year_chars(match):
        t = match.group(0)
        return t.replace("o", "0").replace("O", "0").replace("I", "1").replace("l", "1")

    s = re.sub(r"\b[1Il][3456][0-9OoIl]{2}\b", _fix_year_chars, s)

    # 3. Concatenated 8-digit OCR year spans (e.g. '14991520' -> '1499-1520')
    s = re.sub(r"\b(1[345]\d{2})(1[345]\d{2})\b", r"\1-\2", s)

    # 4. Two-digit year range tails: e.g. '1480/9o' -> '1480/90', '1485–9o' -> '1485–90'
    def _replace_tail(match):
        prefix, tail = match.group(1), match.group(2)
        t0 = OCR_CHAR_MAP.get(tail[0], tail[0])
        t1 = OCR_CHAR_MAP.get(tail[1], tail[1])
        if t0.isdigit() and t1.isdigit():
            return f"{prefix}{t0}{t1}"
        return match.group(0)

    pattern_tail = re.compile(r"(1[3456]\d\d[-–/])([0-9OoIl]{2})(?![a-zA-Z0-9])")
    s = pattern_tail.sub(_replace_tail, s)

    # 5. Expand 2-digit shorthand end years in spans (e.g. '1504/05' -> '1504/1505', '1463/64' -> '1463/1464')
    def _expand_short_span(match):
        prefix, start_yr, sep, end_short = match.group(1), match.group(2), match.group(3), match.group(4)
        if start_yr.endswith("0") and end_short.endswith("0"):
            return match.group(0)
        if int(end_short) > int(start_yr[2:]):
            return f"{prefix}{start_yr}{sep}{start_yr[:2]}{end_short}"
        return match.group(0)

    s = re.sub(
        r"((?:(?:um|ca\.?|circa|gegen|etwa|about|around|approx\.?)\s+)?)(\b1[345]\d{2})(\s*[-–/]\s*)(\d{2})\b",
        _expand_short_span,
        s,
        flags=re.IGNORECASE,
    )

    return s


# Retain backward-compatibility alias
repair_ocr_years = repair_ocr_historical_dates


def clean_ocr_text(text):
    """Fixes hyphenations across line breaks and collapses excess whitespace while preserving line structure."""
    if not text:
        return ""

    # Fix line-break hyphenation (e.g. 'Entwick-\nlung' -> 'Entwicklung')
    text = re.sub(r"(\b\w+)-\s*\n\s*(\w+\b)", r"\1\2", text)
    text = re.sub(r"(\b\w+)\s*-\s+(\w+\b)", r"\1\2", text)

    # Collapse horizontal spaces/tabs within lines, preserving line breaks for header/footer detection
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def get_source_prefix(source_name):
    """
    Generates a deterministic 3-5 letter uppercase prefix from a book/source name for unique IDs.
    Handles single surnames (e.g. 'Knefelkamp' -> 'KNEF', 'Meuthen' -> 'MEUT', 'Vocelka' -> 'VOCE', 'Ploetz' -> 'PLOE'),
    noble/regional particles (e.g. 'Zur Mühlen' -> 'ZMUH', 'von Bülow' -> 'VBUL', 'de Commynes' -> 'DCOM'),
    and hyphenated compound names (e.g. 'Miller-Jones' -> 'MIJO').
    """
    if not source_name:
        return "EVT"
    clean = re.sub(r"^[HA]_", "", str(source_name)).strip()
    clean = re.sub(r"\.pdf$", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[_ -]*(?:page[_\s-]reduction|without[_\s-]timeline|ocred|just[_\s-]timeline).*$", "", clean, flags=re.IGNORECASE)
    m = re.match(r"^([A-Za-zÄÖÜäöüß\s.-]+?)(?:\s*[_\s]\s*(?:1[89]\d\d|20\d\d)|_|$)", clean)
    author_str = m.group(1).strip() if m else clean
    normalized = unicodedata.normalize("NFKD", author_str).encode("ascii", "ignore").decode("ascii")
    tokens = [t.strip().upper() for t in re.findall(r"[A-Za-z]+", normalized) if t.lower() not in ("page", "reduced", "without", "timeline")]
    if not tokens:
        return "EVT"
    particles = {"ZUR", "VON", "VAN", "DE", "DU", "DA", "DEL", "DER", "LE", "LA"}
    if len(tokens) >= 2 and tokens[0] in particles:
        return (tokens[0][0] + tokens[1][:3]).upper()
    elif len(tokens) >= 2 and "-" in author_str:
        return (tokens[0][:2] + tokens[1][:2]).upper()
    else:
        return tokens[0][:4].upper()


def extract_book_title_from_filename(filename):
    """
    Extracts the clean book title from the filename schema:
    [H|A]_[Author] [Year]_[Title]... or [H|A]_[Author]_[Year]_[Title]...
    Example:
      'H_Knefelkamp 2022_Das Mittelalter_page_reduction.pdf' -> 'Das Mittelalter'
      'H_Vocelka 2020_Frühe Neuzeit 1500-1800_page_reduction.pdf' -> 'Frühe Neuzeit 1500-1800'
      'H_Meuthen 2006_page_reduction_without_timeline.pdf' -> None (no explicit title)
    """
    if not filename:
        return None
    stem = Path(filename).stem
    # Remove leading H_ or A_
    stem = re.sub(r"^[HA]_", "", stem).strip()
    
    # Match [Author] [Year] or [Author]_[Year] followed by delimiter and title
    # Pattern: Author (words/spaces), Year (4 digits), separator (_ or -), then remainder
    m = re.search(r"^[A-Za-zÄÖÜäöüß\s.-]+?\s*[_\s]\s*(1[89]\d\d|20\d\d)[_\s]+(.+)$", stem)
    if m:
        raw_title = m.group(2).strip()
        # Clean off pipeline suffix tags like _page_reduction, _without_timeline, _ocred
        cleaned_title = re.sub(r"[_ -]*(?:page[_\s-]reduction|without[_\s-]timeline|ocred|just[_\s-]timeline).*$", "", raw_title, flags=re.IGNORECASE).strip()
        cleaned_title = cleaned_title.strip("_- ")
        if cleaned_title:
            return cleaned_title
    return None


def classify_book_scope_epoch(book_title):
    """
    Determines if the book title explicitly assigns the work to an epoch.
    Returns 'medieval', 'early_modern', 'transitional', or None.
    """
    if not book_title:
        return None
    low = str(book_title).lower()
    has_transition = bool(
        re.search(r"\b(übergang|wendezeit|epochenschwelle|schwellenzeit|vom\s+mittelalter\s+zur\s+neuzeit)\b", low)
    )
    has_medieval = bool(re.search(r"\b(spätmittelalter\w*|mittelalter\w*|middle\s+ages|medi[a]?eval\w*)\b", low))
    has_modern = bool(re.search(r"\b(frühe[n]?\s+neuzeit|frühneuzeit\w*|neuzeit\w*|early\s+modern|modern\s+history)\b", low))

    if has_transition or (has_medieval and has_modern):
        return "transitional"
    if has_medieval:
        return "medieval"
    if has_modern:
        return "early_modern"
    return None


# ==============================================================================
# CONFIGURABLE EPOCH BUZZWORDS FOR CHAPTER & PART TITLES
# ------------------------------------------------------------------------------
# Certain historical concepts, institutions, or cultural movements in chapter
# or part headings strongly evoke a specific epoch even when the literal epoch
# name ('Mittelalter', 'Frühe Neuzeit') is absent.
#
# EXTENSION GUIDE:
# To add new buzzwords or customize existing ones, simply append lowercase words
# or phrases to the appropriate list below. Word boundaries and case-insensitivity
# are applied automatically during matching.
# ==============================================================================
CHAPTER_EPOCH_BUZZWORDS = {
    "early_modern": [
        "humanismus", "humanism", "renaissance", "reformation", "gegenreformation",
        "konfessionalisierung", "confessionalization", "konfessionelles zeitalter",
        "absolutismus", "absolutism", "aufklärung", "enlightenment",
        "barock", "baroque", "siglo de oro", "glaubensspaltung", "hugenottenkriege",
    ],
    "medieval": [
        "feudalwesen", "feudalismus", "feudalism", "lehnswesen",
        "kreuzzug", "kreuzzüge", "crusade", "crusades",
        "investiturstreit", "investiture", "rittertum", "chivalry",
        "scholastik", "scholasticism", "hochmittelalter", "frühmittelalter",
        "kurfürstenkolleg",
    ],
    "transitional": [
        "völkerwanderung", "migration period", "zeitenwende", "epochenwende",
        "epochenschwelle", "schwellenzeit", "wendezeit",
    ],
}


def classify_chapter_epoch(chapter_heading):
    """
    Determines the explicit epoch classification of a chapter/section/part heading.
    Checks:
      1. Direct literal epoch terms ('Mittelalter', 'Frühe Neuzeit', 'Übergang', etc.)
      2. Configurable historiographical buzzwords from CHAPTER_EPOCH_BUZZWORDS
         (e.g. 'Humanismus' -> 'early_modern', 'Feudalwesen' -> 'medieval').
    Returns 'medieval', 'early_modern', 'transitional', or None.
    """
    if not chapter_heading:
        return None
    low = str(chapter_heading).lower()

    # 1. Direct epoch names
    has_transition = bool(
        re.search(r"\b(übergang|wendezeit|epochenschwelle|schwellenzeit|vom\s+mittelalter\s+zur\s+neuzeit)\b", low)
    )
    has_medieval = bool(re.search(r"\b(spätmittelalter\w*|mittelalter\w*|middle\s+ages|medi[a]?eval\w*)\b", low))
    has_modern = bool(re.search(r"\b(frühe[n]?\s+neuzeit|frühneuzeit\w*|neuzeit\w*|early\s+modern|modern\s+history)\b", low))

    if has_transition or (has_medieval and has_modern):
        return "transitional"
    if has_medieval:
        return "medieval"
    if has_modern:
        return "early_modern"

    # 2. Historiographical buzzwords
    for epoch, buzzwords in CHAPTER_EPOCH_BUZZWORDS.items():
        for bw in buzzwords:
            if re.search(r"\b" + re.escape(bw) + r"\b", low):
                return epoch

    return None


def detect_printed_book_page(page_text, current_book_page=None):
    """
    Extracts the original printed book page number from the page text.
    Handles InDesign slugs (e.g. '.indd 343'), top running headers, and bottom pagination.
    Supports deliberate reduction gaps (truncated PDFs) while strictly enforcing forward monotonicity.
    Prevents mistaking 4-digit historical calendar years (1000–2099) or OCR font confusions for page numbers.
    Returns an int (e.g. 343) or None.
    """
    if not page_text or not isinstance(page_text, str):
        return None

    # 1. InDesign slug (authoritative digital layout metadata, e.g. '.indd 343')
    m_slug = re.search(r"\.indd\s+(\d{1,4})\b", page_text)
    if m_slug:
        val = int(m_slug.group(1))
        if 1 <= val <= 2500:
            if current_book_page is None or val > current_book_page:
                return val

    lines = [l.strip() for l in page_text.split("\n") if l.strip()]
    if not lines:
        return None

    # Filter out digital library download watermarks / copyright slugs / generic ISBN-10/13 & ISSN
    content_lines = [
        l for l in lines
        if not re.search(
            r"\b(?:heruntergeladen|weitergeben|kopieren|ip-adresse|doi:|issn|isbn)\b|"
            r"\b(?:97[89][-\s]?)?\d[-\s]?\d{2,7}[-\s]?\d{1,7}[-\s]?[\dX]\b",
            l,
            re.IGNORECASE,
        )
    ]
    if not content_lines:
        return None

    # Skip body page extraction on Table of Contents pages
    is_toc = any(k in content_lines[0].lower() for k in ["table of contents", "taue of contents", "inhaltsverzeichnis", "inhalt"]) or \
             (len(content_lines) > 1 and any(k in content_lines[1].lower() for k in ["table of contents", "inhaltsverzeichnis"]))
    if is_toc and any(k in page_text for k in [".....", ". . .", " . . "]):
        return None

    candidates = []
    # Check top 2 lines (running headers) and bottom 2 lines (footers)
    for is_top, line_list in [(True, content_lines[:2]), (False, content_lines[-2:])]:
        for l in line_list:
            # (a) Isolated page number: '42', 'S. 42', 'p. 239'
            m_iso = re.match(r"^(?:[Ss]\.?|[Pp]\.?|Seite|Page)?\s*\[?([1-9]\d{0,3})\]?\s*$", l)
            if m_iso:
                candidates.append((int(m_iso.group(1)), is_top, "iso", l))
                continue

            # (b) Trailing running header: e.g. 'The North. 239' or 'Sigismund (1410-1437) 337'
            m_trail = re.search(r"^([A-ZÄÖÜ][^\n]{2,80}?)\s+([1-9]\d{0,3})$", l)
            if m_trail:
                candidates.append((int(m_trail.group(2)), is_top, "trail", l))

            # (c) Leading running header: e.g. '238 Mediaeval History. A. D,'
            m_lead = re.match(r"^([1-9]\d{0,3})\s+([A-ZÄÖÜ][^\n]{2,80})$", l)
            if m_lead:
                candidates.append((int(m_lead.group(1)), is_top, "lead", l))

            # (d) Isolated Roman numeral (e.g. 'iv', 'XIV', 'IX') for front matter / prefaces
            if current_book_page is None or isinstance(current_book_page, str):
                m_rom = re.match(r"^(?:[Ss]\.?|[Pp]\.?|Seite|Page)?\s*([ivxlcdmIVXLCDM]{1,8})\.?\s*$", l)
                if m_rom:
                    r_cand = m_rom.group(1).strip()
                    if r_cand.lower() in ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx"):
                        candidates.append((r_cand.upper(), is_top, "roman", l))

    valid = []
    for v, is_top, kind, line in candidates:
        if isinstance(v, str):
            valid.append((v, is_top, kind, line))
            continue
        if not (1 <= v <= 2500):
            continue
        # Filter 4-digit years (1000-2099) unless explicitly prefixed by 'S.' / 'p.'
        if 1000 <= v <= 2099 and not re.search(rf"\b(?:s\.|p\.|page|seite)\s*{v}\b", line, re.IGNORECASE):
            continue
        # Strict monotonicity: MUST move forward
        if current_book_page is not None and isinstance(current_book_page, int) and v <= current_book_page:
            continue
        valid.append((v, is_top, kind, line))

    if not valid:
        return None

    # Check for common historical OCR font confusions (e.g. '8' scanned instead of '3')
    if current_book_page is not None:
        fixed_valid = []
        for v, is_top, kind, line in valid:
            if v > current_book_page + 50 and str(v).startswith("8") and str(current_book_page).startswith("3"):
                cand_fixed = int("3" + str(v)[1:])
                if cand_fixed == current_book_page + 1:
                    fixed_valid.append((cand_fixed, is_top, kind, line))
                    continue
            fixed_valid.append((v, is_top, kind, line))
        valid = fixed_valid

    # Priority 1: Exact sequential next page (current + 1)
    if current_book_page is not None:
        for v, is_top, kind, line in valid:
            if v == current_book_page + 1:
                return v

    # Priority 2: Isolated page numbers (footers / headers)
    for v, is_top, kind, line in valid:
        if kind == "iso":
            return v

    # Priority 3: Top running headers
    for v, is_top, kind, line in valid:
        if is_top:
            return v

    return valid[0][0]


def clean_spaced_toc_text(text):
    """
    Cleans OCR text artifacts common in Tables of Contents and spaced font layouts:
      1. Converts tabs to single spaces.
      2. Removes line breaks that split a word between letters (e.g. 'W\\nann', 'F\\nrühe', 'Neuz\\neit').
      3. Re-joins isolated single letters separated by space (spationierter Satz / gesperrter Druck, e.g. 'P ortugal' -> 'Portugal').
      4. Collapses excessive whitespace.
    """
    if not text:
        return ""
    t = text.replace("\t", " ")
    t = re.sub(r"([A-Za-zÄÖÜäöüß])\r?\n([A-Za-zÄÖÜäöüß])", r"\1\2", t)
    t = re.sub(r"\b([A-Za-zÄÖÜäöüß])\s+([a-zäöüß]{2,})\b", r"\1\2", t)
    t = re.sub(r"\b([A-Za-zÄÖÜäöüß]{2,})\s+([a-zäöüß])\b", r"\1\2", t)
    t = re.sub(r"[ ]{2,}", " ", t)
    return t


def extract_toc_text_from_reader(reader):
    """
    Extracts raw text from the beginning pages of a PDF where the Table of Contents (TOC) is located.
    Supports multi-page TOCs with a 2-page lookahead across blank/separator pages, recognizes
    Roman/Arabic chapter entries without dot leaders, and stops on non-TOC sections/body text.
    Cleans OCR artifacts (kerning/spationierung, mid-word tabs/line breaks).
    """
    toc_pages = []
    in_toc = False
    non_toc_streak = 0
    max_non_toc_lookahead = 2

    toc_heading_re = re.compile(
        r"^(?:(?:[ivxlcdm]{1,6}|\d{1,4})\s+)?"
        r"(?:inhaltsverzeichnis|inhalt|table of contents|contents)"
        r"(?:\s+(?:[ivxlcdm]{1,6}|\d{1,4}))?[:\s]*$"
    )
    stop_keywords = (
        "abkürzungen",
        "abkürzungsverzeichnis",
        "verzeichnis der karten",
        "verzeichnis der abbildungen",
        "verzeichnis der stammtafeln",
        "abbildungsverzeichnis",
        "kartenverzeichnis",
        "abbreviations",
        "list of maps",
        "list of figures",
        "list of illustrations",
        "list of tables",
        "vorwort",
        "preface",
        "einleitende bemerkungen",
    )
    trailing_toc_page_re = re.compile(r"[\s.]+(?:[ivxlcdm]{1,6}|\d{1,4})\s*$")
    numbered_chapter_re = re.compile(
        r"^\s*(?!A\.\s*D\.)(?:[IVXLC]{1,6}\.|[A-Z]\.|\d+(?:\.\d+)*\.?)\s+[A-Za-zÄÖÜäöüß].{2,}[\s.]+\d{1,4}\s*$"
    )
    general_toc_line_re = re.compile(
        r"^\s*(?!A\.\s*D\.)(?:(?:[IVXLC]{1,6}|[A-Z]|\d+(?:\.\d+)*)\.?\s+)?[A-Za-zÄÖÜäöüß].{2,}[\s.]+\d{1,4}\s*$"
    )

    def _is_stop_heading_line(line):
        ll = line.lower()
        if not any(k in ll for k in stop_keywords):
            return False
        if any(d in line for d in (".....", ". . .", " . . ")):
            return False
        if trailing_toc_page_re.search(ll):
            return False
        return True

    for i in range(min(18, len(reader.pages))):
        text = reader.pages[i].extract_text() or ""
        raw_header_lines = [l.lstrip("\ufeff").strip() for l in text.splitlines() if l.lstrip("\ufeff").strip()][:3]
        cleaned = clean_spaced_toc_text(text)
        lines = [l.lstrip("\ufeff").strip() for l in cleaned.splitlines() if l.lstrip("\ufeff").strip()]
        header_lines = lines[:3]
        combined_headers = raw_header_lines + header_lines

        has_toc_heading = any(
            toc_heading_re.match(l.lower())
            or "inhaltsverzeichnis" in l.lower()
            or "table of contents" in l.lower()
            for l in combined_headers
        )

        is_stop_page = (not has_toc_heading) and any(_is_stop_heading_line(l) for l in combined_headers)
        if is_stop_page:
            if in_toc:
                break
            continue

        has_dot_leaders = any(k in cleaned for k in (".....", ". . .", " . . "))
        numbered_chapter_hits = sum(
            1 for l in lines if len(l) <= 140 and numbered_chapter_re.match(l)
        )
        general_toc_hits = sum(
            1 for l in lines if len(l) <= 140 and general_toc_line_re.match(l)
        )
        has_chapter_numbers = (numbered_chapter_hits >= 2) or (general_toc_hits >= 3)

        is_toc_page = has_toc_heading or has_dot_leaders or (in_toc and has_chapter_numbers)

        if is_toc_page:
            in_toc = True
            non_toc_streak = 0
            toc_pages.append(cleaned)
        elif in_toc:
            non_toc_streak += 1
            if non_toc_streak >= max_non_toc_lookahead:
                break

    return "\n".join(toc_pages)


