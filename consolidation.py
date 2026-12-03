"""
Event Consolidation and Entity Disambiguation
---------------------------------------------
Groups duplicate mentions of artworks and historical events across pages,
reconciling date ranges and combining evidence citations via Union-Find clustering.
"""

import json
import os
import re
import sys
import time
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from schemas import BatchConsolidationResponse
from llm_extractor import (
    generate_llm_content,
    get_llm_client,
    handle_rate_limit_exit,
    handle_server_overload_exit,
    repair_truncated_json,
    resolve_model_name,
)


# --- Constants & Vocabularies ---

# Multilingual stopwords (German, English, Italian, French, Latin) ignored in title comparisons
TITLE_STOPWORDS = {
    "der", "die", "das", "ein", "eine", "einer", "einem", "einen", "eines",
    "the", "a", "an", "of", "in", "im", "von", "und", "and", "mit", "with",
    "zu", "zur", "zum", "den", "dem", "des", "sog", "für", "for", "at", "di",
    "da", "de", "del", "della", "du", "sur", "aus",
    "to", "through", "by", "from", "on", "into", "over", "after",
    "durch", "nach", "über", "unter", "vom", "am", "vor",
}

# Generic historical words that must never serve as sole anchor for matching two events
GENERIC_HISTORICAL_WORDS = {
    "konzil", "konzils", "kaiserkronung", "kronung", "frieden", "friede", "vertrag",
    "schlacht", "reichstag", "hoftag", "aufstand", "bauernkrieg", "krieg",
    "bundnis", "bund", "ordnung", "verordnung", "edikt", "reformation",
    "universitat", "grundung", "stiftung", "wahl", "ehevertrag", "hochzeit",
    "council", "coronation", "peace", "treaty", "battle", "diet", "rebellion",
    "revolt", "uprising", "war", "league", "alliance", "ordinance", "edict",
    "reformation", "university", "foundation", "election", "marriage", "wedding",
    "conquest", "siege", "fall", "capture", "union", "death", "tod", "birth", "geburt",
    "arrival", "entry", "einzug",
}

# Recurring sovereign / ruler names that must not serve as the sole anchor for event deduplication
RULER_NAMES = {
    "maximilian", "sigismund", "friedrich", "frederick", "albrecht", "albert",
    "karl", "charles", "ludwig", "louis", "eugen", "eugene", "ferdinand",
    "maria", "mary", "anna", "anne", "philip", "philipp", "george", "georg",
    "matthias", "johann", "john", "wenzel", "wenceslaus", "rudolf", "erik",
    "ladislaus", "casimir", "kasimir", "edward", "henry", "heinrich",
}

# Historical terminology synonyms for cross-page deduplication
SYNONYM_MAP = {
    "peace": "treaty", "frieden": "treaty", "friede": "treaty", "vertrag": "treaty",
    "journey": "voyage", "expedition": "voyage",
    "reisen": "voyage", "reise": "voyage", "fahrt": "voyage", "fahrten": "voyage",
    "rebellion": "revolt", "uprising": "revolt", "aufstand": "revolt",
    "battle": "battle", "schlacht": "battle", "treffen": "battle",
    "diet": "diet", "reichstag": "diet", "hoftag": "diet",
    "council": "council", "konzil": "council",
    "eugen": "eugene", "eugenius": "eugene",
    "compacts": "compactates", "kompaktaten": "compactates", "compactata": "compactates",
    "iglau": "jihlava", "jihlava": "jihlava",
    "albrecht": "albert", "albert": "albert",
    "friedrich": "frederick", "frederick": "frederick",
    "karl": "charles", "charles": "charles",
    "ludwig": "louis", "louis": "louis",
    "spanish": "spain", "french": "france", "bohemian": "bohemia",
    "hungarian": "hungary", "austrian": "austria", "venetian": "venice",
    "armer": "poor", "konrad": "conrad",
    "ewige": "perpetual", "richtung": "accord",
    "legatine": "legation", "legationsreise": "legation",
    "dozsa": "hungarian_revolt", "ungarischer": "hungarian_revolt", "ungarischen": "hungarian_revolt",
    "kurverein": "union", "kurfürstenbund": "union", "kurfurstenbund": "union",
    "league": "union", "liga": "union", "bund": "union", "alliance": "union",
    "theses": "reformation", "thesen": "reformation", "thesenanschlag": "reformation",
    "succession": "inheritance", "successions": "inheritance", "jagiellonian": "inheritance",
    "erbfall": "inheritance", "erbfolge": "inheritance",
}

EVENT_TYPE_GROUPS = {
    "council": {"council", "konzil", "synode", "synod"},
    "university": {"university", "universitat", "foundation", "grundung", "stiftung", "university_foundation"},
    "battle": {"battle", "schlacht", "treffen", "siege", "belagerung", "campaign", "feldzug", "kriegszug", "war", "krieg"},
    "treaty": {
        "peace", "frieden", "friede", "treaty", "vertrag", "abkommen",
        "pact", "pakt", "union", "league", "bund", "liga", "kurverein", "alliance",
    },
    "diet": {"diet", "reichstag", "hoftag"},
    "recess": {"recess", "reichsabschied", "abschied"},
    "election": {"election", "wahl", "konigswahl", "kaiserwahl", "papstwahl"},
    "coronation": {"coronation", "kronung", "kaiserkronung", "kroenung", "kaiserkroenung", "konigskronung"},
    "investiture": {"investiture", "belehnung", "lehen", "enfeoffment"},
    "death": {"death", "tod", "ableben", "sterben"},
    "burial": {"burial", "beisetzung", "begrabnis", "begraebnis", "tomb", "grablege", "funeral"},
    "capture": {"capture", "gefangennahme", "imprisonment", "arrest", "gefangenschaft"},
    "execution": {"execution", "hinrichtung", "enthauptung", "beheading", "burning", "verbrennung"},
    "departure": {"departure", "abreise", "abfahrt", "aufbruch"},
    "arrival": {"arrival", "ankunft", "einzug", "entry"},
    "rebellion": {"rebellion", "revolt", "aufstand", "uprising", "revolution", "bauernkrieg"},
    "inheritance": {"inheritance", "succession", "erbfall", "erbfolge"},
    "reformation": {"reformation", "reformation_milestone", "theses", "thesen", "disputation"},
    "invention": {"invention", "technical_invention", "erfindung", "print_innovation", "buchdruck", "printing"},
    "culture": {"culture", "cultural_event", "kultur", "humanism", "humanismus", "chronicle", "chronik"},
}

DISTINCT_LOCATIONS = {
    "prague": "prague", "prag": "prague",
    "rome": "rome", "rom": "rome",
    "basel": "basel",
    "aachen": "aachen",
    "frankfurt": "frankfurt",
    "worms": "worms",
    "nuremberg": "nuremberg", "nurnberg": "nuremberg",
    "augsburg": "augsburg",
    "freiburg": "freiburg",
    "breslau": "breslau",
    "vienna": "vienna", "wien": "vienna",
    "znaim": "znaim",
    "grosswardein": "grosswardein", "oradea": "grosswardein",
    "visegrad": "visegrad",
    "constance": "constance", "konstanz": "constance",
    "ferrara": "ferrara",
    "florence": "florence", "florenz": "florence",
    "pavia": "pavia",
    "siena": "siena",
    "pisa": "pisa",
    "cologne": "cologne", "koln": "cologne",
    "trier": "trier",
    "mainz": "mainz",
    "speyer": "speyer",
    "regensburg": "regensburg",
    "marburg": "marburg",
    "schmalkalden": "schmalkalden",
    "kappel": "kappel", "kappeler": "kappel",
    "mohacs": "mohacs",
    "madrid": "madrid",
    "cambrai": "cambrai", "cambray": "cambrai",
    "arras": "arras",
    "pressburg": "pressburg",
    "buda": "buda", "ofen": "buda",
}


# --- Title & Artist Normalization ---

def get_event_categories(tokens):
    """Returns the set of event categories present in a token set."""
    return {cat for cat, words in EVENT_TYPE_GROUPS.items() if tokens & words}


def extract_locations_multilingual(title):
    """
    Extracts normalized city/location entities from event titles in both English and German.
    Recognizes prepositional location patterns (e.g. 'of Worms', 'in Rome', 'zu Worms', 'bei Pavia', 'von Arras')
    and matches against multilingual historical city names.
    """
    if not title:
        return set()
    t_clean = re.sub(r"\s*\([^)]*\)\s*$", "", str(title)).strip()
    locs = set()

    # Prepositional extraction in English (of, in, at, near, from, to) and German (von, vom, zu, zum, bei, beim, vor, im, nach)
    pattern = r"\b(?:of|in|at|near|from|to|von|vom|zu|zum|bei|beim|vor|im|nach)\s+([A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+)?)\b"
    for m in re.finditer(pattern, t_clean):
        candidate = m.group(1).lower().strip()
        if candidate not in ("god", "gott", "the", "der", "die", "das", "france", "frankreich", "england", "spain", "spanien", "reich", "empire"):
            norm = DISTINCT_LOCATIONS.get(candidate, candidate)
            locs.add(norm)

    # Match against canonical city map anywhere in title
    for token in re.findall(r"[A-Za-zÄÖÜäöüß]+", t_clean.lower()):
        if token in DISTINCT_LOCATIONS:
            locs.add(DISTINCT_LOCATIONS[token])

    return locs


def extract_ruler_ordinals(title):
    """
    Extracts sovereign / ruler names and regnal numbers in both English and German
    (e.g. 'Friedrich III.', 'Frederick III', 'Charles V', 'Karl V.', 'Albrecht IV').
    """
    if not title:
        return {}
    pattern = r"\b([A-Za-zÄÖÜäöüß]+)\s+(I|II|III|IV|V|VI|VII|VIII|IX|X|\d{1,2}\.?)\b"
    matches = {}
    NAME_NORM = {
        "friedrich": "frederick", "frederick": "frederick",
        "karl": "charles", "charles": "charles",
        "ludwig": "louis", "louis": "louis",
        "albrecht": "albert", "albert": "albert",
        "philipp": "philip", "philip": "philip",
        "heinrich": "henry", "henry": "henry",
        "johann": "john", "john": "john",
    }
    ROMAN_NUMS = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10}
    for m in re.finditer(pattern, str(title), re.IGNORECASE):
        raw_name = m.group(1).lower()
        norm_name = NAME_NORM.get(raw_name, raw_name)
        raw_num = m.group(2).lower().rstrip(".")
        num = ROMAN_NUMS.get(raw_num, int(raw_num) if raw_num.isdigit() else None)
        if num is not None and norm_name not in ("first", "second", "third", "phase", "teil", "part"):
            matches[norm_name] = num
    return matches


def has_incompatible_locations_or_ranks(tokens1, tokens2, title1="", title2=""):
    """
    Returns True if two event representations specify conflicting locations
    (e.g. Prague vs. Rome, Worms vs. Augsburg) in English or German,
    conflicting ruler ordinals (e.g. Albert IV vs. Albert V),
    or conflicting coronation ranks (Imperial vs Royal/Territorial).
    """
    locs1 = {DISTINCT_LOCATIONS[w] for w in tokens1 if w in DISTINCT_LOCATIONS}
    locs2 = {DISTINCT_LOCATIONS[w] for w in tokens2 if w in DISTINCT_LOCATIONS}
    if title1:
        locs1 |= extract_locations_multilingual(title1)
    if title2:
        locs2 |= extract_locations_multilingual(title2)

    if locs1 and locs2 and not (locs1 & locs2):
        return True

    # Check conflicting ruler ordinals in German and English
    if title1 and title2:
        ords1 = extract_ruler_ordinals(title1)
        ords2 = extract_ruler_ordinals(title2)
        common_rulers = set(ords1.keys()) & set(ords2.keys())
        for r in common_rulers:
            if ords1[r] != ords2[r]:
                return True

    # Prevent merging Imperial Coronation (Rome) with territorial/royal coronation (Prague, Aachen, Bohemia, etc.)
    all_cats = get_event_categories(tokens1) | get_event_categories(tokens2)
    if "coronation" in all_cats:
        non_imperial_markers = {
            "prague", "prag", "bohemia", "bohemian", "hungary", "hungarian",
            "aachen", "milan", "lombard", "royal", "king", "konig", "könig"
        }
        has_imp_1 = "imperial" in tokens1 or "kaiserkronung" in tokens1 or "kaiserkroenung" in tokens1 or "rome" in locs1
        has_imp_2 = "imperial" in tokens2 or "kaiserkronung" in tokens2 or "kaiserkroenung" in tokens2 or "rome" in locs2
        has_non_imp_1 = bool(tokens1 & non_imperial_markers)
        has_non_imp_2 = bool(tokens2 & non_imperial_markers)
        if (has_imp_1 and has_non_imp_2 and not has_imp_2) or (has_imp_2 and has_non_imp_1 and not has_imp_1):
            return True

    return False


def extract_artist(text):
    """Extracts artist name enclosed in trailing parentheses, ignoring parenthesized dates."""
    m = re.search(r"\(([^)]+)\)$", str(text).strip())
    if not m:
        return ""

    cand = m.group(1).lower().strip()
    if not any(c.isalpha() for c in cand):
        return ""
    if re.match(r"^(?:ca?\.?|um|c\.)?\s*\d{3,4}(?:\s*[-/–]\s*\d{2,4})?\.?$", cand):
        return ""
    if re.match(r"^(?:ca?\.?|um)?\s*\d{1,2}\.?\s*(?:jh|jahrhundert|century)\.?$", cand):
        return ""
    return cand


def strip_artist(text):
    """Removes trailing parenthesized text from an event name."""
    return re.sub(r"\s*\([^)]*\)$", "", str(text)).strip()


def clean_title_for_matching(text):
    """Normalizes titles by stripping punctuation, prefixes, trailing years, genitives, and artist names."""
    if not text:
        return ""

    s = strip_artist(str(text))
    s = unicodedata.normalize("NFKD", s).encode("ASCII", "ignore").decode("utf-8")
    s = s.lower().strip()
    s = re.sub(r"^\d+\s*[-–.]?\s*", "", s)
    s = re.sub(r"^[a-zäöüß\s]+:\s*", "", s)
    s = re.sub(r"\s*\([^)]*\)", "", s)
    s = re.sub(r"\s*\b\d{4}(?:\s*[-/–]\s*\d{2,4})?\b\s*$", "", s)
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = " ".join(s.split())
    return s if any(c.isalpha() for c in s) else ""


# --- Entity Matching ---

def text_similarity(s1, s2):
    """Calculates character sequence similarity ratio between two strings."""
    if not s1 or not s2:
        return 0.0
    return SequenceMatcher(None, s1, s2).ratio()


def token_overlap(s1, s2):
    """Returns the set of shared content words and their Jaccard similarity."""
    t1 = set(s1.split()) - TITLE_STOPWORDS
    t2 = set(s2.split()) - TITLE_STOPWORDS
    if not t1 or not t2:
        return set(), 0.0
    inter = t1 & t2
    return inter, len(inter) / len(t1 | t2)


def titles_match(t1, t2):
    """Checks whether two normalized titles refer to the same event or work."""
    if not t1 or not t2:
        return False
    if t1 == t2:
        return True

    raw_tokens1 = [w for w in t1.split() if w not in TITLE_STOPWORDS]
    raw_tokens2 = [w for w in t2.split() if w not in TITLE_STOPWORDS]
    s1 = {SYNONYM_MAP.get(w, w) for w in raw_tokens1}
    s2 = {SYNONYM_MAP.get(w, w) for w in raw_tokens2}
    if not s1 or not s2:
        return False

    # Prevent merging distinct event types or conflicting locations/coronation ranks
    cats1 = get_event_categories(set(raw_tokens1) | s1)
    cats2 = get_event_categories(set(raw_tokens2) | s2)
    if cats1 and cats2 and not (cats1 & cats2):
        return False
    if has_incompatible_locations_or_ranks(set(raw_tokens1) | s1, set(raw_tokens2) | s2):
        return False

    inter = s1 & s2
    union = s1 | s2
    jaccard = len(inter) / len(union)
    specific_inter = inter - GENERIC_HISTORICAL_WORDS

    # 1. Complete phrase substring match with at least one specific anchor word
    if len(t1) >= 8 and len(t2) >= 8 and specific_inter:
        if re.search(rf"\b{re.escape(t1)}\b", t2) or re.search(rf"\b{re.escape(t2)}\b", t1):
            return True

    # 2. Token overlap with at least one specific anchor word
    if specific_inter and jaccard >= 0.40:
        return True

    # 3. High character similarity (OCR variants)
    if specific_inter and text_similarity(t1, t2) >= 0.88:
        return True

    # 4. Prefix or high fuzzy similarity on specific anchor words (e.g. 'cambrai' vs 'cambray')
    for w1 in s1 - GENERIC_HISTORICAL_WORDS:
        for w2 in s2 - GENERIC_HISTORICAL_WORDS:
            if w1 != w2 and min(len(w1), len(w2)) >= 4:
                if w1.startswith(w2) or w2.startswith(w1) or text_similarity(w1, w2) >= 0.80:
                    if (len(inter) + 1) / len(union) >= 0.40:
                        return True

    return False


def artists_match(art_a, art_b):
    """Checks whether two artist names refer to the same artist."""
    if not art_a or not art_b:
        return False
    if art_a == art_b or art_a in art_b or art_b in art_a:
        return True
    common_tokens, _ = token_overlap(art_a, art_b)
    return bool(common_tokens) or text_similarity(art_a, art_b) >= 0.75


def are_same_entity(a, b):
    """Determines whether two event records represent the same entity or artwork."""
    name_a = str(a.get("event_name", "")).strip().lower()
    name_b = str(b.get("event_name", "")).strip().lower()
    if name_a and name_a == name_b:
        return True

    canon_a = clean_title_for_matching(name_a)
    canon_b = clean_title_for_matching(name_b)
    matched = bool(canon_a and canon_b and titles_match(canon_a, canon_b))

    artist_a = extract_artist(a.get("event_name", ""))
    artist_b = extract_artist(b.get("event_name", ""))
    if artist_a and artist_b and not artists_match(artist_a, artist_b):
        return False

    return matched


# --- Event Consolidation ---

def title_preference(mention):
    """Scores an event title to select the most representative English canonical name in a cluster."""
    name = str(mention.get("event_name", ""))
    lower_padded = f" {name.lower()} "
    score = sum(1 for w in (" the ", " of ", " with ", " and ", " in ") if w in lower_padded)
    penalty = 0
    if any(p in lower_padded for p in (" confirmation of ", " and consolidation of ", " and loss of ", " ban on ")):
        penalty += 10
    len_score = len(name) if len(name) <= 55 else max(0, 55 - (len(name) - 55))
    return (score - penalty, len_score)


def _is_undated_mention(m):
    """Returns True if a mention has no start year or is marked undated."""
    return m.get("year_start") is None or bool(m.get("is_undated"))


def _decision_value(decisions, a, b):
    """Returns True/False if a pair decision exists in decisions, or None otherwise."""
    if decisions is None:
        return None
    pk = get_pair_key(a, b)
    if pk not in decisions:
        return None
    val = decisions[pk]
    return bool(val) if isinstance(val, bool) else bool(val.get("should_merge", False))


def cluster_mentions_by_date(mentions, decisions=None):
    """Splits a group of matching entities into temporally compatible clusters."""
    dated = [m for m in mentions if not _is_undated_mention(m)]
    undated = [m for m in mentions if _is_undated_mention(m)]

    dated.sort(key=lambda x: (x.get("year_start", 0), x.get("year_end") or x.get("year_start", 0)))
    dated_clusters = []

    for m in dated:
        m_start = m.get("year_start")
        m_end = m.get("year_end") or m_start
        placed = False

        for c in dated_clusters:
            c_start = c["year_start"]
            c_end = c["year_end"] or c_start

            # Max 1 year tolerance for exact events, 2 years when either mention has fuzzy dating
            max_delta = 2 if (m.get("is_fuzzy") or c.get("is_fuzzy")) else 1
            both_single = (m_start == m_end) and (c_start == c_end)
            is_close = (
                abs(m_start - c_start) <= max_delta
                if both_single
                else (m_start <= c_end + max_delta and m_end >= c_start - max_delta)
            )

            if is_close:
                if m_start != c_start or m_end != c_end:
                    c["is_fuzzy"] = True
                    earliest_cands = [x for x in (c.get("fuzzy_earliest"), m.get("fuzzy_earliest"), c_start, m_start) if x is not None]
                    latest_cands = [x for x in (c.get("fuzzy_latest"), m.get("fuzzy_latest"), c_end, m_end) if x is not None]
                    if earliest_cands:
                        c["fuzzy_earliest"] = min(earliest_cands)
                    if latest_cands:
                        c["fuzzy_latest"] = max(latest_cands)

                c["year_start"] = min(c_start, m_start)
                c["year_end"] = max(c_end, m_end)
                if c["year_start"] != c["year_end"]:
                    c["raw_date_string"] = f"{int(c['year_start'])}–{int(c['year_end'])}"

                c["_mentions"].append(dict(m))
                placed = True
                break

        if not placed:
            new_c = dict(m)
            new_c["_mentions"] = [dict(m)]
            dated_clusters.append(new_c)

    # Select the best canonical title for each cluster from its own mentions
    for c in dated_clusters:
        best_name = max(c["_mentions"], key=title_preference).get("event_name")
        if best_name:
            c["event_name"] = best_name

    # Attach undated mentions ONLY when unambiguously approved (no page-distance blind merges)
    unattached_undated = []
    if dated_clusters:
        for u in undated:
            candidates = [c for c in dated_clusters if are_same_entity(u, c)]
            target_cluster = None
            if decisions is not None:
                approved = []
                for c in candidates:
                    dec_vals = [_decision_value(decisions, u, dm) for dm in c["_mentions"]]
                    if any(v is True for v in dec_vals) and not any(v is False for v in dec_vals):
                        approved.append(c)
                if len(approved) == 1:
                    target_cluster = approved[0]
            elif len(candidates) == 1:
                target_cluster = candidates[0]

            if target_cluster is not None:
                target_cluster["_mentions"].append(dict(u))
            else:
                unattached_undated.append(u)
    else:
        unattached_undated.extend(undated)

    # Group unattached undated mentions with each other when they share entity identity
    undated_clusters = []
    for u in unattached_undated:
        placed_u = False
        for uc in undated_clusters:
            if are_same_entity(u, uc):
                uc["_mentions"].append(dict(u))
                placed_u = True
                break
        if not placed_u:
            u_c = dict(u)
            u_c["_mentions"] = [dict(u)]
            undated_clusters.append(u_c)

    dated_clusters.extend(undated_clusters)
    return dated_clusters


def _epoch_priority(m):
    """Scores an epoch attribution by the 4-level source hierarchy (lower number = higher priority)."""
    cls = str(m.get("epoch_classification") or "unclear").strip().lower()
    rsn = str(m.get("epoch_reasoning") or "").strip()
    if cls == "unclear":
        return 4
    if rsn.startswith("[Sentence/Paragraph Level]"):
        return 1
    if rsn.startswith("[Chapter/Section Level]"):
        return 2
    if rsn.startswith("[Book Scope]"):
        return 3
    return 4


def format_consolidated_record(ev):
    """Formats a consolidated event cluster with primary and additional page citations."""
    all_m = sorted(ev.pop("_mentions", []), key=lambda x: int(x.get("pdf_page", 0)))
    first_m = all_m[0]

    ev["event_id"] = first_m.get("event_id") or ""
    ev["pdf_page"] = int(first_m.get("pdf_page", 0))
    ev["first_text_evidence"] = first_m.get("text_evidence") or ""

    # Consolidate multilabel event_types across mentions
    all_types = []
    for m in all_m:
        raw_types = m.get("event_types", [])
        if isinstance(raw_types, list):
            for t in raw_types:
                t_clean = str(t).strip().lower()
                if t_clean and t_clean not in all_types:
                    all_types.append(t_clean)
        elif isinstance(raw_types, str) and raw_types.strip():
            for t in raw_types.split(","):
                t_clean = t.strip().lower()
                if t_clean and t_clean not in all_types:
                    all_types.append(t_clean)
    ev["event_types"] = ", ".join(all_types) if all_types else ""

    if any(m.get("is_fuzzy") for m in all_m):
        ev["is_fuzzy"] = True

    # Consolidate historical accuracy fact-check across mentions
    inaccurate_mentions = [
        m for m in all_m
        if m.get("is_historically_accurate") is False
        or str(m.get("is_historically_accurate", "")).strip().lower() == "false"
    ]
    if inaccurate_mentions:
        im = inaccurate_mentions[0]
        ev["is_historically_accurate"] = False
        ev["historical_inaccuracy_reason"] = str(im.get("historical_inaccuracy_reason") or "").strip()
    else:
        ev["is_historically_accurate"] = True
        ev["historical_inaccuracy_reason"] = ""

    # Consolidate source-grounded epoch classification using the 4-level priority hierarchy
    best_epoch_m = min(all_m, key=_epoch_priority)
    best_rsn = str(best_epoch_m.get("epoch_reasoning") or "").strip()
    if _epoch_priority(best_epoch_m) == 4:
        ev["epoch_classification"] = "unclear"
        ev["epoch_reasoning"] = "[Unclear]: No explicit epoch attribution in sentence, active chapter heading, or book title."
    else:
        ev["epoch_classification"] = str(best_epoch_m.get("epoch_classification") or "unclear").strip().lower()
        ev["epoch_reasoning"] = best_rsn

    other_m = all_m[1:]
    if other_m:
        distinct_pages = []
        evidence_parts = []
        merged_ids = []
        for m in other_m:
            p = int(m.get("pdf_page", 0))
            if p not in distinct_pages and p != ev["pdf_page"]:
                distinct_pages.append(p)
            if m.get("event_id"):
                merged_ids.append(m["event_id"])

            raw_d = str(m.get("raw_date_string") or "").strip()
            y_val = m.get("year_start") or ev.get("year_start")
            has_4digit = bool(re.search(r"\b(1[456]\d{2})\b", raw_d))

            if raw_d and raw_d.lower() not in ("undated in text", "none", "nan"):
                if has_4digit:
                    d_str = raw_d
                elif y_val:
                    d_str = f'{y_val} - Text: "{raw_d}"'
                else:
                    d_str = raw_d
            elif y_val:
                d_str = str(y_val)
            else:
                d_str = "undated in text"

            t_evid = " ".join(str(m.get("text_evidence") or "").split())
            evidence_parts.append(f'S. {p} ({d_str}): "{t_evid}"')

        ev["additional_mention_pages"] = ", ".join(map(str, distinct_pages))
        ev["additional_text_evidence"] = " / ".join(evidence_parts)
        ev["merged_event_ids"] = ", ".join(merged_ids) if merged_ids else ""
    else:
        ev["additional_mention_pages"] = ""
        ev["additional_text_evidence"] = ""
        ev["merged_event_ids"] = ""

    ev.pop("text_evidence", None)
    ev.pop("_pages", None)
    for legacy_key in (
        "is_corrected",
        "llm_decision_type",
        "source_year",
        "canonical_year_corrected",
        "historiographical_note",
    ):
        ev.pop(legacy_key, None)

    return ev


# --- Decision Cache & Interactive Disambiguation ---

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output" if (BASE_DIR / "output").exists() else BASE_DIR.parent / "output"
DEFAULT_DECISIONS_FILE = DEFAULT_OUTPUT_DIR / "consolidation_decisions.json"


def load_consolidation_decisions(file_path=None):
    """Loads previously saved interactive consolidation decisions from JSON."""
    target_path = Path(file_path or DEFAULT_DECISIONS_FILE)
    if target_path.exists():
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_consolidation_decisions(decisions, file_path=None):
    """Persists consolidation decisions to JSON."""
    target_path = Path(file_path or DEFAULT_DECISIONS_FILE)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(decisions, f, ensure_ascii=False, indent=2)


def get_pair_key(a, b):
    """Returns a deterministic symmetric key for a pair of event records."""
    title_a = clean_title_for_matching(a.get("event_name", ""))
    year_a = a.get("year_start") or "undated"
    title_b = clean_title_for_matching(b.get("event_name", ""))
    year_b = b.get("year_start") or "undated"
    item_a = f"{title_a} ({year_a})"
    item_b = f"{title_b} ({year_b})"
    return " <==> ".join(sorted([item_a, item_b]))


def are_strictly_identical(a, b):
    """Returns True if both records have verbatim matching names and matching dates."""
    name_a = str(a.get("event_name", "")).strip().lower()
    name_b = str(b.get("event_name", "")).strip().lower()
    if name_a and name_a == name_b:
        return a.get("year_start") == b.get("year_start")

    canon_a = clean_title_for_matching(name_a)
    canon_b = clean_title_for_matching(name_b)
    if canon_a and canon_a == canon_b:
        return a.get("year_start") == b.get("year_start")

    return False


def is_candidate_pair(a, b):
    """Determines whether two mentions have enough temporal and lexical proximity to be merge candidates."""
    y_a = a.get("year_start")
    y_b = b.get("year_start")

    # 1. Temporal Proximity Check
    if y_a is not None and y_b is not None:
        max_delta = 3 if (a.get("is_fuzzy") or b.get("is_fuzzy")) else 1
        if abs(y_a - y_b) > max_delta:
            return False

    t1 = clean_title_for_matching(a.get("event_name", ""))
    t2 = clean_title_for_matching(b.get("event_name", ""))
    if not t1 or not t2:
        return False

    raw_tokens1 = [w for w in t1.split() if w not in TITLE_STOPWORDS]
    raw_tokens2 = [w for w in t2.split() if w not in TITLE_STOPWORDS]
    if not raw_tokens1 or not raw_tokens2:
        return False

    s1 = {SYNONYM_MAP.get(w, w) for w in raw_tokens1}
    s2 = {SYNONYM_MAP.get(w, w) for w in raw_tokens2}

    # 2. Check explicit event_types compatibility if present
    types_a = set(a.get("event_types") or []) if isinstance(a.get("event_types"), list) else set(str(a.get("event_types") or "").split(","))
    types_b = set(b.get("event_types") or []) if isinstance(b.get("event_types"), list) else set(str(b.get("event_types") or "").split(","))
    types_a = {t.strip().lower() for t in types_a if t.strip()}
    types_b = {t.strip().lower() for t in types_b if t.strip()}

    # Disallow merging incompatible types
    incompatible_pairs = [
        ({"treaty", "alliance"}, {"battle", "war", "campaign", "siege"}),
        ({"treaty"}, {"investiture"}),
        ({"election"}, {"coronation"}),
        ({"death"}, {"burial", "execution"}),
        ({"capture"}, {"execution"}),
        ({"departure"}, {"arrival"}),
        ({"diet"}, {"recess"}),
    ]
    for grp1, grp2 in incompatible_pairs:
        if (types_a & grp1 and types_b & grp2) or (types_a & grp2 and types_b & grp1):
            return False

    # Incompatible event categories or conflicting locations/coronation ranks
    cats1 = get_event_categories(set(raw_tokens1) | s1 | types_a)
    cats2 = get_event_categories(set(raw_tokens2) | s2 | types_b)
    if cats1 and cats2 and not (cats1 & cats2):
        return False
    if has_incompatible_locations_or_ranks(set(raw_tokens1) | s1, set(raw_tokens2) | s2, title1=t1, title2=t2):
        return False

    if t1 == t2:
        return True

    inter = s1 & s2
    union = s1 | s2
    if not inter:
        return text_similarity(t1, t2) >= 0.75

    # 3. Filter out purely generic words (e.g. 'coronation', 'treaty', 'diet', 'battle')
    specific_inter = inter - GENERIC_HISTORICAL_WORDS
    if not specific_inter:
        # Allow seminal epochal events sharing 'reformation' in the same year
        if y_a is not None and y_b is not None and y_a == y_b and "reformation" in inter:
            return True
        return False

    # 4. Filter out ruler names as sole anchor (e.g. 'maximilian' in marriage vs death)
    non_ruler_specific = specific_inter - RULER_NAMES
    jaccard = len(inter) / len(union)

    # Generic inheritance / succession matches sharing any specific entity anchor in the same year
    if "inheritance" in inter and y_a is not None and y_b is not None and y_a == y_b and len(specific_inter) >= 1:
        return True

    if not non_ruler_specific:
        return len(inter) >= 2 and (jaccard >= 0.35 or text_similarity(t1, t2) >= 0.70)

    # 5. Substantive match (place names, actions, distinctive terms)
    if y_a is not None and y_b is not None and y_a == y_b:
        if jaccard >= 0.20 or text_similarity(t1, t2) >= 0.60 or len(specific_inter) >= 2:
            return True
    else:
        if jaccard >= 0.30 or text_similarity(t1, t2) >= 0.65 or len(specific_inter) >= 2:
            return True

    return False


def ask_user_merge(a, b, allow_api_retry=True):
    """Prompts the user in the terminal to decide whether two candidate mentions should be merged."""
    name_a = a.get("event_name") or "Unnamed"
    page_a = a.get("pdf_page") or "?"
    raw_d_a = a.get("raw_date_string") or a.get("year_start") or "undated"
    evid_a = " ".join(str(a.get("text_evidence") or "").split())

    name_b = b.get("event_name") or "Unnamed"
    page_b = b.get("pdf_page") or "?"
    raw_d_b = b.get("raw_date_string") or b.get("year_start") or "undated"
    evid_b = " ".join(str(b.get("text_evidence") or "").split())

    print("\n" + "=" * 80)
    print("CONSOLIDATION: Should these two mentions be merged into ONE event?")
    print("-" * 80)
    print(f"[Mention A] (Page {page_a}):")
    print(f"  Name:     {name_a}")
    print(f"  Date:     {raw_d_a}")
    if evid_a:
        print(f"  Evidence: \"{evid_a}\"")

    print(f"\n[Mention B] (Page {page_b}):")
    print(f"  Name:     {name_b}")
    print(f"  Date:     {raw_d_b}")
    if evid_b:
        print(f"  Evidence: \"{evid_b}\"")
    print("-" * 80)

    prompt_opts = (
        "Merge as ONE event? [y/j = yes, n = no, a = all further no, api/r = switch back to API] (Default: n): "
        if allow_api_retry
        else "Merge as ONE event? [y/j = yes, n = no, a = all further no] (Default: n): "
    )

    while True:
        try:
            choice = input(prompt_opts).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nAborted / Keeping distinct.")
            return False, False, False

        if choice in ("j", "ja", "y", "yes"):
            print("-> Merged as single event!")
            return True, False, False
        elif choice in ("a", "all"):
            print("-> Selected 'no' for all remaining interactive prompts.")
            return False, True, False
        elif allow_api_retry and choice in ("api", "r", "retry"):
            print("-> Attempting to switch back to API consolidation...")
            return False, False, True
        elif choice in ("n", "nein", "no", ""):
            print("-> Kept distinct (Split).")
            return False, False, False
        else:
            valid_hint = "'y'/'j' (merge), 'n' (keep distinct), 'a' (all further no), or 'api'/'r' (switch back to API)" if allow_api_retry else "'y'/'j' (merge), 'n' (keep distinct), or 'a' (all further no)"
            print(f"Invalid input. Please enter {valid_hint}.")


def switch_to_api_consolidation(a, b, decisions, decisions_file, state):
    """
    Attempts to switch back to LLM API consolidation for the current pair (a, b)
    and any remaining unresolved candidate pairs in state['candidate_pairs'].
    Returns True if the current pair was resolved via API, False if API is still unavailable / rate-limited.
    """
    client = state.get("client")
    if client is None:
        try:
            client = get_llm_client()
            state["client"] = client
        except SystemExit:
            return False
        except Exception as e:
            print(f"  [!] Could not initialize LLM client: {e}")
            return False

    model_name = resolve_model_name(state.get("model_name"), client=client)
    state["model_name"] = model_name

    current_key = get_pair_key(a, b)
    pending_pairs = [
        {
            "id": 1,
            "pair_key": current_key,
            "item_a": a,
            "item_b": b,
        }
    ]
    seen_keys = {current_key}
    next_id = 2

    for item in state.get("candidate_pairs") or []:
        pk = item.get("pair_key")
        if not pk or pk in seen_keys or pk in decisions:
            continue
        seen_keys.add(pk)
        item_copy = dict(item)
        item_copy["id"] = next_id
        pending_pairs.append(item_copy)
        next_id += 1

    status_out = {}
    batch_evaluate_candidate_pairs(
        pending_pairs,
        client,
        model_name,
        decisions,
        decisions_file,
        interactive_fallback=True,
        status_out=status_out,
    )

    if status_out.get("rate_limited") or current_key not in decisions:
        return False

    print("  [AI Consolidation] Successfully switched back to API mode!")
    return True


def should_merge(a, b, interactive, decisions, decisions_file, state):
    """Determines whether two event mentions represent the same event, querying the user (with API switch-back) if needed."""
    if are_strictly_identical(a, b):
        return True

    if not is_candidate_pair(a, b):
        return False

    pair_key = get_pair_key(a, b)
    if pair_key in decisions:
        val = decisions[pair_key]
        return val if isinstance(val, bool) else bool(val.get("should_merge", False))

    if not interactive or state.get("skip_all") or not sys.stdin.isatty():
        if _is_undated_mention(a) != _is_undated_mention(b):
            return False
        return are_same_entity(a, b)

    while True:
        decision, skip_all, retry_api = ask_user_merge(
            a, b, allow_api_retry=bool(state.get("allow_api_retry", True))
        )
        if retry_api:
            if switch_to_api_consolidation(a, b, decisions, decisions_file, state):
                val = decisions[pair_key]
                return val if isinstance(val, bool) else bool(val.get("should_merge", False))
            print("  [!] API rate limit still active or call failed. Continuing manually (you can enter 'api' again anytime).")
            continue
        break

    if skip_all:
        state["skip_all"] = True

    decisions[pair_key] = {
        "decision_id": f"DEC_{len(decisions) + 1:04d}",
        "should_merge": decision,
        "reason": "User manual disambiguation" if interactive else "Rule-based consolidation",
        "mention_a": {
            "id": a.get("event_id"),
            "source_book": a.get("source_book"),
            "pdf_page": a.get("pdf_page"),
            "event_name": a.get("event_name"),
            "year_start": a.get("year_start"),
            "text_evidence": (a.get("text_evidence") or "")[:250],
        },
        "mention_b": {
            "id": b.get("event_id"),
            "source_book": b.get("source_book"),
            "pdf_page": b.get("pdf_page"),
            "event_name": b.get("event_name"),
            "year_start": b.get("year_start"),
            "text_evidence": (b.get("text_evidence") or "")[:250],
        },
    }
    save_consolidation_decisions(decisions, decisions_file)
    return decision


def is_valid_event(ev):
    """Filters out personal biographical data, lifespans, reign/papacy spans, births, and historiographical periodizations."""
    name = str(ev.get("event_name") or ev.get("canonical_event_name") or "").lower().strip()
    if re.match(
        r"^(?:the\s+)?(?:reign|rule|papacy|pontificate|birth|lifespan|life\s+dates|life|youth|childhood|illness|sickness|amputation)\s+of\b",
        name,
    ):
        return False
    if re.match(
        r"^(?:die\s+|das\s+)?(?:regierungszeit|amtszeit|pontifikat|geburt|lebenszeit|lebensdaten|personendaten|kindheit|jugend|krankheit|amputation)\s+(?:von|des|der)\b",
        name,
    ):
        return False
    # Filter out historiographical periodization phases (e.g. 'First Phase of the Reign of Frederick III (1440-1449)')
    if re.search(r"\b(?:first|second|third|1st|2nd|3rd)\s+phase\s+of\b", name):
        return False
    if re.search(r"\b(?:erste|zweite|dritte)\s+phase\s+der\b", name):
        return False
    if re.search(r"\b(?:birth\s+of|geburt\s+(?:von|des|der)|amputation\s+of|toe\s+amputation)\b", name):
        return False
    return True


def batch_evaluate_candidate_pairs(
    candidate_pairs,
    client,
    model_name,
    decisions,
    decisions_file,
    interactive_fallback=False,
    status_out=None,
):
    """Evaluates candidate pairs in batch using LLM Structured Outputs."""
    if status_out is not None:
        status_out["rate_limited"] = False
        status_out["evaluated_count"] = 0

    if not candidate_pairs or client is None:
        return decisions

    model_name = resolve_model_name(model_name, client=client)
    consolidation_thinking = os.getenv("LLM_CONSOLIDATION_THINKING", "off")
    p_name = getattr(client, "provider_display_name", "LLM API") if client else "LLM API"
    batch_size = 25
    total_pairs = len(candidate_pairs)
    print(f"\n  [AI Consolidation] Evaluating {total_pairs} candidate pair(s) in batch via {p_name}...")

    system_instruction = (
        "You are an expert historian and art historian specializing in historical entity disambiguation and record linkage (1420–1550).\n"
        "Evaluate candidate pairs of historical event or artwork mentions extracted from textbook pages.\n"
        "For each numbered candidate pair (Pair A and Pair B), determine whether they refer to the EXACT SAME historical occurrence / artwork "
        "(should_merge = true) or to TWO DISTINCT occurrences (should_merge = false).\n\n"
        "CRITICAL RULES FOR MERGING:\n"
        "1. MERGE (should_merge = true):\n"
        "   - When Pair A and Pair B describe the identical historical event or artwork, even if formulated with different phrasing, titles, or analytical scopes.\n"
        "   - Examples of valid merges:\n"
        "     * Different name variants, languages, or spellings for the same singular event (e.g. 'Peace of Arras (1435)' and 'Treaty of Arras (1435)', or bilingual place-name variants of the same compact/accord).\n"
        "     * Seminal singular events formulated differently (e.g. a voyage of exploration and the resulting discovery milestone in the same year MUST MERGE).\n"
        "     * A foundational religious milestone and its synonymous historiographical label in the same year (e.g. 'Posting of the Ninety-Five Theses (1517)' and 'Beginning of the Reformation (1517)' MUST MERGE).\n"
        "     * Mentions of the same artwork across different pages.\n"
        "     * Mentions of the exact same political event (e.g. the same royal election at the same place, or the same treaty) across different pages with matching dating.\n"
        "2. DO NOT MERGE / KEEP DISTINCT (should_merge = false):\n"
        "   - Genuinely different event types or chronological waypoints occurring as separate actions:\n"
        "     * Royal/imperial ELECTION vs. CORONATION (e.g. Election in Frankfurt vs. Coronation in Aachen MUST NOT MERGE).\n"
        "     * Coronations in DIFFERENT cities or for different crowns (e.g. Bohemian Coronation in Prague vs. Imperial Coronation in Rome MUST NOT MERGE).\n"
        "     * DEPARTURE vs. ARRIVAL (e.g. Departure from Rome vs. Arrival in Basel MUST NOT MERGE).\n"
        "     * DEATH vs. BURIAL/FUNERAL (e.g. Death of Emperor Sigismund vs. Burial of Emperor Sigismund MUST NOT MERGE).\n"
        "     * MILITARY CAMPAIGN vs. DEATH of a ruler (e.g. Albrecht II's Campaign vs. Death of Albrecht II MUST NOT MERGE).\n"
        "     * CAPTURE/ARREST vs. EXECUTION (e.g. Capture of Atahualpa vs. Execution of Atahualpa MUST NOT MERGE).\n"
        "     * IMPERIAL DIET (Reichstag) vs. IMPERIAL RECESS (Reichsabschied) (e.g. Diet of Freiburg vs. Imperial Recess of Freiburg MUST NOT MERGE).\n"
        "   - Different iterations or recurring events (e.g. Diet of Worms 1495 vs. Diet of Worms 1521).\n"
        "   - When two mentions represent distinct historical occurrences, locations, or stages, always set should_merge = false.\n\n"
        "3. STRICT CONTEXT & ACTOR VERIFICATION FOR DATED-VS-UNDATED PAIRS:\n"
        "   - When one mention is dated and the other is undated ('undated in text'), mere name or location identity "
        "(e.g. recurring battles at the same place, repeated imperial diets, or separate treaties in the same city) is NEVER sufficient for should_merge = true.\n"
        "   - Set should_merge = true for a dated/undated pair ONLY when contextual clues in 'Evidence' (involved rulers/actors, specific cause or outcome, "
        "preceding/following events, or unmistakable narrative continuity) unambiguously confirm that both mentions refer to the EXACT SAME historical episode.\n"
        "   - If the undated mention could refer to a different historical iteration or lacks confirming contextual clues, ALWAYS set should_merge = false.\n\n"
        "Provide your decision for every candidate pair with a concise rationale in 'reason'."
    )

    for start_idx in range(0, total_pairs, batch_size):
        chunk = candidate_pairs[start_idx : start_idx + batch_size]
        prompt_parts = ["Evaluate the following candidate pair(s):\n"]
        chunk_map = {}

        for item in chunk:
            p_id = item["id"]
            chunk_map[p_id] = item
            a, b = item["item_a"], item["item_b"]
            page_a = a.get("pdf_page", "?")
            page_b = b.get("pdf_page", "?")
            date_a = a.get("raw_date_string") or a.get("year_start") or "undated"
            date_b = b.get("raw_date_string") or b.get("year_start") or "undated"
            evid_a = " ".join(str(a.get("text_evidence") or "").split())
            evid_b = " ".join(str(b.get("text_evidence") or "").split())
            competing_note = ""
            if len(item.get("competing_years") or []) >= 2:
                competing_note = (
                    f"  [Disambiguation Warning: Multiple distinct dated events in this dataset share similar "
                    f"names/locations with the undated mention (years: {', '.join(map(str, item['competing_years']))}). "
                    f"Merge ONLY if the evidence unambiguously identifies THIS specific dated occurrence!]\n"
                )

            prompt_parts.append(
                f"=== Candidate Pair #{p_id} ===\n"
                f"[Mention A] (Page {page_a}):\n"
                f"  Name:     {a.get('event_name', '')}\n"
                f"  Date:     {date_a}\n"
                f"  Evidence: \"{evid_a}\"\n\n"
                f"[Mention B] (Page {page_b}):\n"
                f"  Name:     {b.get('event_name', '')}\n"
                f"  Date:     {date_b}\n"
                f"  Evidence: \"{evid_b}\"\n"
                f"{competing_note}"
            )

        content = "\n".join(prompt_parts)

        try:
            raw_text = None
            for attempt in range(7):
                try:
                    raw_text = generate_llm_content(
                        client=client,
                        model_name=model_name,
                        user_prompt=content,
                        system_instruction=system_instruction,
                        response_schema=BatchConsolidationResponse,
                        temperature=0.0,
                        thinking_level=consolidation_thinking,
                    )
                    break
                except Exception as api_err:
                    err_str = str(api_err).lower()
                    if any(k in err_str for k in ("503", "unavailable", "overloaded", "429", "resource_exhausted", "quota", "rate limit")):
                        is_rate_limit = any(k in err_str for k in ("429", "resource_exhausted", "quota", "rate limit"))
                        is_daily = any(k in err_str for k in ("per day", "daily", "day_limit", "free_tier_requests_per_day", "quota exceeded"))
                        if is_daily or attempt >= 6:
                            if interactive_fallback:
                                if status_out is not None:
                                    status_out["rate_limited"] = True
                                print("    [API Rate Limit / Unavailable] Falling back to manual mode (enter 'api' at prompt to retry).", flush=True)
                                save_consolidation_decisions(decisions, decisions_file)
                                return decisions
                            if is_rate_limit:
                                handle_rate_limit_exit(api_err, page_num="Consolidation", pdf_name="Batch Entity Disambiguation", client=client)
                            else:
                                handle_server_overload_exit(api_err, page_num="Consolidation", pdf_name="Batch Entity Disambiguation", retries=7, client=client)
                        wait_time = (attempt + 1) * 8
                        print(f"    [Server Overloaded / 503] Waiting {wait_time}s before retry ({attempt + 1}/7)...", flush=True)
                        time.sleep(wait_time)
                    else:
                        raise api_err
            if raw_text:
                clean_text = raw_text.strip()
                if clean_text.startswith("```"):
                    clean_text = re.sub(r"^```(?:json)?\s*", "", clean_text, flags=re.IGNORECASE)
                    clean_text = re.sub(r"\s*```$", "", clean_text)
                try:
                    res_data = json.loads(clean_text)
                except Exception:
                    res_data = repair_truncated_json(clean_text, required_key="decisions") or {}
                for dec in res_data.get("decisions", []):
                    p_id = dec.get("pair_id")
                    if p_id in chunk_map:
                        item = chunk_map[p_id]
                        should_m = bool(dec.get("should_merge", False))
                        reason = str(dec.get("reason", "")).strip()
                        ev_a = item["item_a"]
                        ev_b = item["item_b"]
                        decisions[item["pair_key"]] = {
                            "decision_id": f"DEC_{len(decisions) + 1:04d}",
                            "should_merge": should_m,
                            "reason": reason,
                            "mention_a": {
                                "id": ev_a.get("event_id"),
                                "source_book": ev_a.get("source_book"),
                                "pdf_page": ev_a.get("pdf_page"),
                                "event_name": ev_a.get("event_name"),
                                "year_start": ev_a.get("year_start"),
                                "text_evidence": (ev_a.get("text_evidence") or "")[:250],
                            },
                            "mention_b": {
                                "id": ev_b.get("event_id"),
                                "source_book": ev_b.get("source_book"),
                                "pdf_page": ev_b.get("pdf_page"),
                                "event_name": ev_b.get("event_name"),
                                "year_start": ev_b.get("year_start"),
                                "text_evidence": (ev_b.get("text_evidence") or "")[:250],
                            },
                        }
                        if status_out is not None:
                            status_out["evaluated_count"] = status_out.get("evaluated_count", 0) + 1
                        action = "MERGE" if should_m else "SPLIT"
                        print(f"    [Pair #{p_id}] {action}: '{ev_a.get('event_name')}' <==> '{ev_b.get('event_name')}'")
                        print(f"      Reason: {reason}")
        except Exception as e:
            print(f"    [!] Batch consolidation error on pairs {start_idx + 1}-{min(start_idx + batch_size, total_pairs)}: {e}")

        save_consolidation_decisions(decisions, decisions_file)

    print(f"  [AI Consolidation] Batch evaluation completed. Decisions saved to {Path(decisions_file).name}.\n")
    return decisions


def consolidate_events(all_events, interactive=True, decisions_file=None, client=None, model_name=None):
    """Consolidates duplicate event/artwork mentions across pages using Union-Find clustering, batch AI evaluation, and optional interactive confirmation."""
    if not all_events:
        return []

    model_name = resolve_model_name(model_name, client=client)

    # Filter out unwanted reign/papacy spans before clustering
    valid_events = [ev for ev in all_events if is_valid_event(ev)]
    if not valid_events:
        return []

    dec_file = Path(decisions_file) if decisions_file else DEFAULT_DECISIONS_FILE
    decisions = load_consolidation_decisions(dec_file)
    state = {
        "skip_all": False,
        "client": client,
        "model_name": model_name,
        "candidate_pairs": [],
        "allow_api_retry": True,
    }
    rejected_clusters = set()

    num_events = len(valid_events)
    parent = list(range(num_events))

    def find_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Step 1: Pre-cluster strictly identical mentions across pages automatically
    for i in range(num_events):
        for j in range(i + 1, num_events):
            root_i = find_root(i)
            root_j = find_root(j)
            if root_i == root_j:
                continue
            if are_strictly_identical(valid_events[i], valid_events[j]):
                parent[root_i] = root_j

    # Detect undated mentions that lexically match multiple distinct dated event years (e.g. Battle of Guinegate 1479 vs 1513)
    undated_competing_groups = {}
    for u_idx in range(num_events):
        if not _is_undated_mention(valid_events[u_idx]):
            continue
        matching_dated = [
            d_idx for d_idx in range(num_events)
            if not _is_undated_mention(valid_events[d_idx])
            and (are_strictly_identical(valid_events[u_idx], valid_events[d_idx]) or is_candidate_pair(valid_events[u_idx], valid_events[d_idx]))
        ]
        if not matching_dated:
            continue
        matching_dated.sort(key=lambda idx: int(valid_events[idx]["year_start"]))
        year_groups = []
        for d_idx in matching_dated:
            yr = int(valid_events[d_idx]["year_start"])
            if year_groups and abs(yr - year_groups[-1][0]) <= 2:
                year_groups[-1][1].append(d_idx)
            else:
                year_groups.append([yr, [d_idx]])
        undated_competing_groups[u_idx] = year_groups

    # Step 2: Collect unresolved candidate pairs for batch AI evaluation
    candidate_pairs = []
    seen_pair_keys = set()
    pair_id = 1

    for i in range(num_events):
        for j in range(i + 1, num_events):
            root_i = find_root(i)
            root_j = find_root(j)
            if root_i == root_j:
                continue

            ev_a = valid_events[i]
            ev_b = valid_events[j]
            if not is_candidate_pair(ev_a, ev_b):
                continue

            u_idx = (
                i if (_is_undated_mention(ev_a) and not _is_undated_mention(ev_b))
                else (j if (_is_undated_mention(ev_b) and not _is_undated_mention(ev_a)) else None)
            )
            page_a = ev_a.get("pdf_page") or 0
            page_b = ev_b.get("pdf_page") or 0
            name_a = str(ev_a.get("event_name", ""))
            name_b = str(ev_b.get("event_name", ""))
            if (page_a > page_b) or (page_a == page_b and name_a > name_b):
                ev_a, ev_b = ev_b, ev_a

            pair_key = get_pair_key(ev_a, ev_b)
            if pair_key in seen_pair_keys or pair_key in decisions:
                continue
            seen_pair_keys.add(pair_key)
            pair_entry = {
                "id": pair_id,
                "pair_key": pair_key,
                "item_a": ev_a,
                "item_b": ev_b,
            }
            if u_idx is not None and len(undated_competing_groups.get(u_idx, [])) >= 2:
                pair_entry["competing_years"] = sorted(rep_year for rep_year, _ in undated_competing_groups[u_idx])
            candidate_pairs.append(pair_entry)
            pair_id += 1

    state["candidate_pairs"] = candidate_pairs

    # Execute batch AI evaluation if client is available
    if candidate_pairs and client is not None:
        batch_evaluate_candidate_pairs(
            candidate_pairs,
            client,
            model_name,
            decisions,
            dec_file,
            interactive_fallback=bool(interactive and sys.stdin.isatty()),
        )

    # Ambiguity Guard: if an undated mention matches >= 2 distinct dated event years, allow merging ONLY
    # when every competing year-group was evaluated and at most 1 year-group received should_merge=True.
    ambiguous_undated_indices = set()
    for u_idx, groups in undated_competing_groups.items():
        if len(groups) < 2:
            continue
        evaluated_all = True
        true_group_count = 0
        for _, d_indices in groups:
            group_vals = [_decision_value(decisions, valid_events[u_idx], valid_events[d_idx]) for d_idx in d_indices]
            if not any(v is not None for v in group_vals):
                evaluated_all = False
            if any(v is True for v in group_vals):
                true_group_count += 1
        if not evaluated_all or true_group_count >= 2:
            ambiguous_undated_indices.add(u_idx)

    # Step 3: Union-Find clustering across clusters using decisions with Cannot-Link (Negative Transitivity) guard
    cluster_members = {idx: {idx} for idx in range(num_events)}
    for idx in range(num_events):
        r = find_root(idx)
        if r != idx:
            cluster_members[r].add(idx)

    def _has_cannot_link(members_a, members_b):
        for u in members_a:
            for v in members_b:
                item_u, item_v = valid_events[u], valid_events[v]

                # Ambiguity Guard for undated mentions with multiple competing dated events
                if (u in ambiguous_undated_indices and not _is_undated_mention(item_v)) or (
                    v in ambiguous_undated_indices and not _is_undated_mention(item_u)
                ):
                    return True

                # Temporal Incompatibility Guard:
                # If any member in cluster A and any member in cluster B are both explicitly dated,
                # they MUST NOT merge if their date difference exceeds tolerance (> 2 years)
                yu_start = item_u.get("year_start")
                yv_start = item_v.get("year_start")
                if yu_start is not None and yv_start is not None:
                    max_delta = 2 if (item_u.get("is_fuzzy") or item_v.get("is_fuzzy")) else 1
                    if abs(yu_start - yv_start) > max_delta:
                        return True

                if not is_candidate_pair(item_u, item_v) and not are_strictly_identical(item_u, item_v):
                    # Check if incompatible by category or location/rank
                    t_u = clean_title_for_matching(item_u.get("event_name", ""))
                    t_v = clean_title_for_matching(item_v.get("event_name", ""))
                    tok_u = {SYNONYM_MAP.get(w, w) for w in t_u.split() if w not in TITLE_STOPWORDS} | set(t_u.split())
                    tok_v = {SYNONYM_MAP.get(w, w) for w in t_v.split() if w not in TITLE_STOPWORDS} | set(t_v.split())
                    cats_u = get_event_categories(tok_u)
                    cats_v = get_event_categories(tok_v)
                    if (cats_u and cats_v and not (cats_u & cats_v)) or has_incompatible_locations_or_ranks(tok_u, tok_v, title1=t_u, title2=t_v):
                        return True
                pk = get_pair_key(item_u, item_v)
                if pk in decisions:
                    dec_val = decisions[pk]
                    is_m = dec_val if isinstance(dec_val, bool) else bool(dec_val.get("should_merge", False))
                    if not is_m:
                        return True
        return False

    for i in range(num_events):
        for j in range(i + 1, num_events):
            root_i = find_root(i)
            root_j = find_root(j)
            if root_i == root_j:
                continue

            cluster_pair = (min(root_i, root_j), max(root_i, root_j))
            if cluster_pair in rejected_clusters:
                continue

            if _has_cannot_link(cluster_members[root_i], cluster_members[root_j]):
                rejected_clusters.add(cluster_pair)
                continue

            ev_a = valid_events[i]
            ev_b = valid_events[j]
            page_a = ev_a.get("pdf_page") or 0
            page_b = ev_b.get("pdf_page") or 0
            name_a = str(ev_a.get("event_name", ""))
            name_b = str(ev_b.get("event_name", ""))
            if (page_a > page_b) or (page_a == page_b and name_a > name_b):
                ev_a, ev_b = ev_b, ev_a

            if should_merge(ev_a, ev_b, interactive, decisions, dec_file, state):
                new_root_i = find_root(i)
                new_root_j = find_root(j)
                if new_root_i != new_root_j:
                    parent[new_root_i] = new_root_j
                    cluster_members[new_root_j].update(cluster_members[new_root_i])
            else:
                rejected_clusters.add(cluster_pair)

    groups = defaultdict(list)
    for i in range(num_events):
        groups[find_root(i)].append(valid_events[i])

    consolidated = []
    for mentions in groups.values():
        consolidated.extend(cluster_mentions_by_date(mentions, decisions=decisions))

    unique_events = [format_consolidated_record(ev) for ev in consolidated]

    # Sort chronologically (dated first, then undated)
    unique_events.sort(
        key=lambda x: (
            1 if x.get("is_undated") or x.get("year_start") is None else 0,
            x.get("year_start") or 9999,
            x.get("pdf_page", 0),
        )
    )
    return unique_events


def enrich_consolidation_decisions(decisions_file=None, csv_dir=None):
    """
    Algorithmically enriches all entries in consolidation_decisions.json with:
    - Unique decision_id (e.g. DEC_0001)
    - Metadata for mention_a and mention_b (id, source_book, page, title, evidence)
    - Transparent reasoning text
    WITHOUT making any LLM API calls!
    """
    import pandas as pd

    dec_file = Path(decisions_file) if decisions_file else DEFAULT_DECISIONS_FILE
    if not dec_file.exists():
        print(f"Decisions file not found: {dec_file}")
        return {}

    decisions = load_consolidation_decisions(dec_file)
    target_dir = Path(csv_dir) if csv_dir else DEFAULT_OUTPUT_DIR

    known_events = []
    for csv_path in target_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                known_events.append(dict(row))
        except Exception:
            pass

    cache_file = target_dir / "llm_extraction_cache.json"
    if cache_file.exists():
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cache = json.load(f)
            for page_evs in cache.values():
                if isinstance(page_evs, list):
                    known_events.extend(page_evs)
        except Exception:
            pass

    def _find_best_event(title, year_str):
        clean_target = clean_title_for_matching(title)
        y_int = int(year_str) if str(year_str).isdigit() else None
        best = None
        best_score = 0.0
        for ev in known_events:
            ev_title = clean_title_for_matching(str(ev.get("event_name", "")))
            ev_yr = ev.get("year_start")
            sim = text_similarity(clean_target, ev_title)
            if y_int is not None and ev_yr is not None and abs(ev_yr - y_int) <= 1:
                sim += 0.2
            if sim > best_score:
                best_score = sim
                best = ev
        if best_score >= 0.65:
            return best
        return None

    enriched = {}
    idx = 1
    for pair_key, val in decisions.items():
        dec_id = f"DEC_{idx:04d}"
        idx += 1

        parts = pair_key.split(" <==> ")
        raw_a = parts[0].strip() if len(parts) >= 1 else ""
        raw_b = parts[1].strip() if len(parts) >= 2 else ""

        m_a = re.match(r"^(.*?)\s*\(([^)]+)\)$", raw_a)
        m_b = re.match(r"^(.*?)\s*\(([^)]+)\)$", raw_b)
        title_a = m_a.group(1).strip() if m_a else raw_a
        year_a = m_a.group(2).strip() if m_a else ""
        title_b = m_b.group(1).strip() if m_b else raw_b
        year_b = m_b.group(2).strip() if m_b else ""

        should_merge = val if isinstance(val, bool) else bool(val.get("should_merge", False))
        existing_reason = val.get("reason", "") if isinstance(val, dict) else ""

        ev_a = _find_best_event(title_a, year_a)
        ev_b = _find_best_event(title_b, year_b)

        mention_a = {
            "id": (ev_a.get("event_id") if ev_a else None) or (val.get("mention_a", {}).get("id") if isinstance(val, dict) else None),
            "source_book": (ev_a.get("source_book") if ev_a else None) or (val.get("mention_a", {}).get("source_book") if isinstance(val, dict) else None),
            "pdf_page": (ev_a.get("pdf_page") if ev_a else None) or (val.get("mention_a", {}).get("pdf_page") if isinstance(val, dict) else None),
            "event_name": (ev_a.get("event_name") if ev_a else title_a),
            "year_start": (ev_a.get("year_start") if ev_a else (int(year_a) if year_a.isdigit() else None)),
            "text_evidence": str(ev_a.get("text_evidence") or ev_a.get("first_text_evidence") or (val.get("mention_a", {}).get("text_evidence") if isinstance(val, dict) else ""))[:250],
        }

        mention_b = {
            "id": (ev_b.get("event_id") if ev_b else None) or (val.get("mention_b", {}).get("id") if isinstance(val, dict) else None),
            "source_book": (ev_b.get("source_book") if ev_b else None) or (val.get("mention_b", {}).get("source_book") if isinstance(val, dict) else None),
            "pdf_page": (ev_b.get("pdf_page") if ev_b else None) or (val.get("mention_b", {}).get("pdf_page") if isinstance(val, dict) else None),
            "event_name": (ev_b.get("event_name") if ev_b else title_b),
            "year_start": (ev_b.get("year_start") if ev_b else (int(year_b) if year_b.isdigit() else None)),
            "text_evidence": str(ev_b.get("text_evidence") or ev_b.get("first_text_evidence") or (val.get("mention_b", {}).get("text_evidence") if isinstance(val, dict) else ""))[:250],
        }

        if existing_reason:
            reason = existing_reason
        elif should_merge:
            reason = f"Algorithmically consolidated: Both mentions describe the identical historical occurrence '{title_a}' in the same timeframe."
        else:
            reason = f"Distinct occurrences: '{title_a}' and '{title_b}' represent separate historical entities or actions."

        enriched[pair_key] = {
            "decision_id": dec_id,
            "should_merge": should_merge,
            "reason": reason,
            "mention_a": mention_a,
            "mention_b": mention_b,
        }

    save_consolidation_decisions(enriched, dec_file)
    print(f"Algorithmically enriched {len(enriched)} decisions in '{dec_file.name}' (0 API calls).")
    return enriched


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Consolidation utilities and offline decision enrichment.")
    parser.add_argument("--enrich", action="store_true", help="Algorithmically enrich consolidation_decisions.json with metadata & IDs.")
    parser.add_argument("--file", type=str, default=str(DEFAULT_DECISIONS_FILE), help="Path to consolidation_decisions.json")
    parser.add_argument("--dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Path to output directory containing CSVs & cache")
    args = parser.parse_args()

    if args.enrich:
        enrich_consolidation_decisions(decisions_file=args.file, csv_dir=args.dir)
