"""
Gemini LLM Client, Caching, and Page Extraction
-----------------------------------------------
Handles Gemini API initialization, local JSON caching, sliding-window page extraction,
anti-hallucination evidence verification, and exponential backoff rate-limiting.
"""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

from schemas import PageExtractionResponse, BookTOCResponse, BatchHistoricalAuditResponse
from ocr_utils import (
    repair_ocr_years,
    repair_ocr_historical_dates,
    get_source_prefix,
    extract_book_title_from_filename,
    classify_book_scope_epoch,
    classify_chapter_epoch,
    detect_printed_book_page,
    extract_toc_text_from_reader,
)
from prompts import (
    ARTWORK_EXTRACTION_SYSTEM_PROMPT,
    HISTORICAL_EVENT_SYSTEM_PROMPT,
    HISTORICAL_AUDIT_SYSTEM_PROMPT,
    is_art_history_book,
)


# --- Paths & Configuration ---

BASE_DIR = Path(__file__).resolve().parent


def load_env_variables(base_dir=None):
    """Loads environment variables from a local .env file."""
    env_path = (base_dir or BASE_DIR) / ".env"
    if not env_path.exists():
        return

    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ[key.strip()] = val.strip().strip("'\"")


load_env_variables(BASE_DIR)

DEFAULT_CACHE_FILE = BASE_DIR / "output" / "llm_extraction_cache.json"
DEFAULT_LLM_MODEL = "gemini-3.5-flash-lite"
DEFAULT_YEAR_MIN = 1420
DEFAULT_YEAR_MAX = 1550
DEFAULT_RATE_LIMIT_DELAY = float(os.getenv("LLM_RATE_LIMIT_DELAY", os.getenv("GEMINI_RATE_LIMIT_DELAY", "4.2")))

VALID_EPOCH_CLASSES = {"medieval", "transitional", "early_modern", "unclear"}


def resolve_model_name(model_name=None, client=None):
    """
    Resolves the effective LLM model name using a single source of truth:
      1. Explicit non-empty model_name argument
      2. client.default_model (if provided)
      3. LLM_MODEL / GEMINI_MODEL environment variables
      4. DEFAULT_LLM_MODEL
    """
    if model_name is not None and str(model_name).strip():
        return str(model_name).strip()
    client_model = getattr(client, "default_model", None) if client is not None else None
    if client_model is not None and str(client_model).strip():
        return str(client_model).strip()
    env_model = os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL")
    if env_model and env_model.strip():
        return env_model.strip()
    return DEFAULT_LLM_MODEL


# --- Client & Cache ---

class UniversalLLMClient:
    """
    Universal LLM client supporting multiple model providers:
    - Google Gemini (native google-genai SDK)
    - OpenAI & OpenAI-compatible APIs (OpenAI, DeepSeek, Groq, Mistral, OpenRouter)
    - Local LLMs (Ollama, LM Studio, vLLM via OpenAI-compatible endpoints)
    - Anthropic Claude (via REST API)
    """

    def __init__(self, provider="gemini", api_key=None, base_url=None, model=None):
        self.provider = (provider or "gemini").strip().lower()
        self.api_key = api_key or ""
        self.base_url = (base_url or "").strip().rstrip("/")
        self.default_model = model or ""
        self.gemini_client = None

        if self.provider == "gemini":
            self.provider_display_name = "Google Gemini"
            try:
                from google import genai
                self.gemini_client = genai.Client(api_key=self.api_key)
            except ImportError:
                print("Error: 'google-genai' is not installed (pip install google-genai).")
                sys.exit(1)
        elif self.provider in ("openai", "openai_compatible", "ollama", "deepseek", "groq", "mistral"):
            if self.provider == "ollama":
                self.provider_display_name = "Ollama (Local LLM)"
                if not self.base_url:
                    self.base_url = "http://localhost:11434/v1"
            elif self.provider == "deepseek":
                self.provider_display_name = "DeepSeek"
                if not self.base_url:
                    self.base_url = "https://api.deepseek.com"
            elif self.provider == "groq":
                self.provider_display_name = "Groq"
                if not self.base_url:
                    self.base_url = "https://api.groq.com/openai/v1"
            elif self.provider == "mistral":
                self.provider_display_name = "Mistral AI"
                if not self.base_url:
                    self.base_url = "https://api.mistral.ai/v1"
            else:
                self.provider_display_name = "OpenAI"
                if not self.base_url:
                    self.base_url = "https://api.openai.com/v1"
        elif self.provider == "anthropic":
            self.provider_display_name = "Anthropic Claude"
            if not self.base_url:
                self.base_url = "https://api.anthropic.com/v1"
        else:
            self.provider_display_name = self.provider.title()
            if not self.base_url:
                self.base_url = "https://api.openai.com/v1"


def get_llm_client(api_key=None, provider=None, base_url=None, model=None):
    """
    Initializes and returns a UniversalLLMClient.
    Auto-detects the provider from environment variables:
      1. LLM_PROVIDER ('gemini', 'openai', 'ollama', 'deepseek', 'anthropic', etc.)
      2. Fallback auto-detection based on available keys:
         - GEMINI_API_KEY -> 'gemini'
         - OPENAI_API_KEY -> 'openai'
         - ANTHROPIC_API_KEY -> 'anthropic'
         - LLM_BASE_URL -> 'openai_compatible' / 'ollama'
         - Default: 'gemini'
    """
    prov = (provider or os.getenv("LLM_PROVIDER") or "").strip().lower()
    b_url = base_url or os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    m_name = model or os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL")

    if not prov:
        if os.getenv("OPENAI_API_KEY") and not os.getenv("GEMINI_API_KEY"):
            prov = "openai"
        elif os.getenv("ANTHROPIC_API_KEY") and not os.getenv("GEMINI_API_KEY"):
            prov = "anthropic"
        elif b_url and "11434" in str(b_url):
            prov = "ollama"
        elif b_url:
            prov = "openai_compatible"
        else:
            prov = "gemini"

    key = api_key
    if not key:
        if prov == "gemini":
            key = os.getenv("GEMINI_API_KEY")
        elif prov in ("openai", "openai_compatible", "deepseek", "groq", "mistral"):
            key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or ("ollama" if prov == "ollama" else "")
        elif prov == "anthropic":
            key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY")
        elif prov == "ollama":
            key = "ollama"

    if prov == "gemini" and not key:
        print("Error: GEMINI_API_KEY not found in .env file.")
        print("Please set GEMINI_API_KEY or configure LLM_PROVIDER/OPENAI_API_KEY in your .env.")
        sys.exit(1)
    elif prov != "ollama" and not key and prov != "gemini":
        print(f"Error: API key for provider '{prov}' not found in .env file.")
        print(f"Please set OPENAI_API_KEY / LLM_API_KEY in your .env.")
        sys.exit(1)

    return UniversalLLMClient(provider=prov, api_key=key, base_url=b_url, model=m_name)


# Backward-compatible alias for existing code
get_gemini_client = get_llm_client


def generate_llm_content(
    client,
    model_name,
    user_prompt,
    system_instruction,
    response_schema,
    temperature=0.0,
    max_output_tokens=8192,
    thinking_level="auto",
):
    """
    Executes a structured LLM generation call across supported providers:
    - Gemini: uses types.GenerateContentConfig with response_schema and task-appropriate thinking_config
    - OpenAI / OpenAI-compatible / Ollama: uses JSON mode with schema in prompt or json_schema response_format
    - Anthropic: uses Messages API with JSON instruction
    Returns the raw string output from the LLM.
    """
    model_name = resolve_model_name(model_name, client=client)

    # 1. Google Gemini Native Client
    is_gemini = False
    gemini_inst = None
    if hasattr(client, "gemini_client") and client.gemini_client is not None:
        is_gemini = True
        gemini_inst = client.gemini_client
    elif hasattr(client, "models"):
        is_gemini = True
        gemini_inst = client

    if is_gemini:
        from google.genai import types

        config_args = {
            "system_instruction": system_instruction,
            "temperature": float(temperature),
            "response_mime_type": "application/json",
            "response_schema": response_schema,
            "max_output_tokens": max_output_tokens,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        model_lower = str(model_name).lower()
        t_mode = str(thinking_level or "auto").strip().lower()
        if any(k in model_lower for k in ("3.5", "3.6", "3.8", "4.")):
            if t_mode in ("off", "none", "0", "disabled", "minimal"):
                config_args["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
            elif t_mode in ("low", "medium", "high"):
                config_args["thinking_config"] = types.ThinkingConfig(thinking_level=t_mode)
            else:
                config_args["thinking_config"] = types.ThinkingConfig(thinking_level="low")
        elif any(k in model_lower for k in ("2.5", "3.", "thinking", "flash", "lite")):
            if t_mode in ("off", "none", "0", "disabled", "minimal"):
                config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            elif t_mode == "medium":
                config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=1024)
            elif t_mode == "high":
                config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=2048)
            else:
                config_args["thinking_config"] = types.ThinkingConfig(thinking_budget=512)

        resp = gemini_inst.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=types.GenerateContentConfig(**config_args),
        )
        return resp.text if (resp and getattr(resp, "text", None)) else ""

    # 2. OpenAI / OpenAI-Compatible (Ollama, DeepSeek, Groq, Mistral, vLLM)
    provider = getattr(client, "provider", "openai")
    base_url = getattr(client, "base_url", "https://api.openai.com/v1") or "https://api.openai.com/v1"
    api_key = getattr(client, "api_key", "")

    if provider in ("openai", "openai_compatible", "ollama", "deepseek", "groq", "mistral"):
        import requests

        url = f"{base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        schema_json = response_schema.model_json_schema() if hasattr(response_schema, "model_json_schema") else {}
        schema_prompt = f"\n\nYou MUST return valid JSON matching the following schema:\n{json.dumps(schema_json, ensure_ascii=False)}"
        full_system = f"{system_instruction}{schema_prompt}"

        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": full_system},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(temperature),
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        if resp.status_code == 429:
            raise RuntimeError(f"429 Too Many Requests / Rate limit: {resp.text}")
        elif resp.status_code in (500, 502, 503, 504):
            raise RuntimeError(f"503 Service Unavailable / Server Overloaded: {resp.text}")
        elif resp.status_code != 200:
            if "response_format" in resp.text:
                payload.pop("response_format", None)
                resp = requests.post(url, headers=headers, json=payload, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]
            raise RuntimeError(f"LLM API Error ({resp.status_code}): {resp.text}")

        data = resp.json()
        return data["choices"][0]["message"]["content"]

    # 3. Anthropic Claude
    if provider == "anthropic":
        import requests

        url = f"{base_url}/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        schema_json = response_schema.model_json_schema() if hasattr(response_schema, "model_json_schema") else {}
        schema_prompt = f"\n\nYou MUST return valid JSON matching the following schema:\n{json.dumps(schema_json, ensure_ascii=False)}"
        full_system = f"{system_instruction}{schema_prompt}"

        payload = {
            "model": model_name,
            "max_tokens": max_output_tokens,
            "temperature": float(temperature),
            "system": full_system,
            "messages": [
                {"role": "user", "content": user_prompt},
            ],
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        if resp.status_code in (429,):
            raise RuntimeError(f"429 Rate limit: {resp.text}")
        elif resp.status_code in (500, 503, 529):
            raise RuntimeError(f"503 Server Overloaded: {resp.text}")
        elif resp.status_code != 200:
            raise RuntimeError(f"Anthropic API Error ({resp.status_code}): {resp.text}")

        data = resp.json()
        return data["content"][0]["text"]

    raise ValueError(f"Unsupported LLM provider: {provider}")


def load_cache(cache_file=None):
    """Loads the JSON cache mapping page hashes to previously extracted events."""
    target_file = cache_file or DEFAULT_CACHE_FILE
    if target_file.exists():
        try:
            with open(target_file, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_cache(cache_dict, cache_file=None):
    """Persists the extracted event cache to a JSON file."""
    target_file = cache_file or DEFAULT_CACHE_FILE
    # Safety guard: Never overwrite an existing populated cache file with an empty dictionary
    if not cache_dict:
        if target_file.exists() and target_file.stat().st_size > 10:
            return
    target_file.parent.mkdir(parents=True, exist_ok=True)
    with open(target_file, "w", encoding="utf-8") as f:
        json.dump(cache_dict, f, ensure_ascii=False, indent=2)


def format_clean_error_message(error_msg):
    """Parses raw error strings or nested API error dicts into a concise, human-readable summary."""
    err_str = str(error_msg).strip()

    # 1. Parse retry duration (e.g. 'Please retry in 12h52m42.072s')
    m_retry = re.search(r"(?:Please retry in|retryDelay[\'\":\s]+)\s*([0-9hmsd\.]+)", err_str, re.IGNORECASE)
    retry_str = None
    if m_retry:
        raw_r = m_retry.group(1).rstrip(".',;\"")
        raw_r = re.sub(r"(\d+)\.\d+s", r"\1s", raw_r)
        retry_str = raw_r

    # 2. Parse explicit description from error payload
    m_desc = re.search(r"description:\s*([^.\n]+)", err_str, re.IGNORECASE)
    desc_str = m_desc.group(1).strip() if m_desc else None

    # 3. Known error heuristics
    if not desc_str:
        if "limit: 500" in err_str or "requests per day" in err_str.lower():
            desc_str = "Daily request limit exceeded (500 requests / day on Free Tier)"
        elif "resource_exhausted" in err_str.lower() or "429" in err_str:
            desc_str = "Rate limit or request quota exceeded"
        elif "insufficient_quota" in err_str.lower():
            desc_str = "Account quota exceeded or out of credits"

    # Fallback to cleaned first line if no specific pattern matched
    if not desc_str:
        first_line = err_str.split("\n")[0].strip()
        first_line = re.sub(r"^[0-9\sA-Z_]+:\s*", "", first_line)
        if first_line.startswith("{") and "error" in first_line:
            first_line = "API request rejected by provider (Quota / Rate limit)"
        desc_str = first_line[:120]

    return desc_str, retry_str


def handle_rate_limit_exit(error_msg, page_num=None, pdf_name=None, cache=None, cache_file=None, client=None):
    """
    Safely saves the cache and cleanly terminates the program when an API rate limit or quota is exhausted,
    announcing the exact reason and safe cache status prominently in the terminal.
    """
    if cache:
        try:
            save_cache(cache, cache_file=cache_file)
        except Exception:
            pass

    p_name = getattr(client, "provider_display_name", "LLM API") if client else "LLM API"
    desc_str, retry_str = format_clean_error_message(error_msg)

    print("\n" + "=" * 78, flush=True)
    print("  [API RATE LIMIT / QUOTA REACHED - PROGRAM SAFELY TERMINATED]", flush=True)
    print("=" * 78, flush=True)
    if pdf_name:
        loc = f"'{pdf_name}', Page {page_num}" if page_num else f"'{pdf_name}'"
        print(f"  Location:   {loc}", flush=True)
    print(f"  Provider:   {p_name}", flush=True)
    if desc_str:
        print(f"  Reason:     {desc_str}", flush=True)
    if retry_str:
        print(f"  Reset in:   {retry_str}", flush=True)
    print("-" * 78, flush=True)
    print("  Cache:      All successfully extracted events up to this page have been SAVED.", flush=True)
    print("  Next Step:  You can restart the script ('python run_pipeline.py') as soon", flush=True)
    print("              as your quota resets. It will seamlessly resume without repeating.", flush=True)
    print("=" * 78 + "\n", flush=True)
    sys.exit(0)


def handle_server_overload_exit(error_msg, page_num=None, pdf_name=None, cache=None, cache_file=None, retries=7, client=None):
    """
    Safely saves the cache and cleanly terminates the program when the API server remains overloaded (503)
    after all retry attempts, announcing the status and safe cache state prominently in the terminal.
    """
    if cache:
        try:
            save_cache(cache, cache_file=cache_file)
        except Exception:
            pass

    p_name = getattr(client, "provider_display_name", "LLM API") if client else "LLM API"
    desc_str, _ = format_clean_error_message(error_msg)

    print("\n" + "=" * 78, flush=True)
    print("  [API SERVER OVERLOADED (503) - PROGRAM SAFELY TERMINATED]", flush=True)
    print("=" * 78, flush=True)
    if pdf_name:
        loc = f"'{pdf_name}', Page {page_num}" if page_num else f"'{pdf_name}'"
        print(f"  Location:   {loc}", flush=True)
    print(f"  Provider:   {p_name}", flush=True)
    print(f"  Reason:     Servers persistently overloaded (503 Unavailable) after {retries} retries.", flush=True)
    if desc_str and "503" not in desc_str:
        print(f"  Details:    {desc_str}", flush=True)
    print("-" * 78, flush=True)
    print("  Cache:      All successfully extracted events up to this page have been SAVED.", flush=True)
    print(f"  Next Step:  {p_name} servers are currently experiencing high demand. Please try", flush=True)
    print("              restarting the script ('python run_pipeline.py') in a few minutes.", flush=True)
    print("              It will seamlessly resume exactly where it left off.", flush=True)
    print("=" * 78 + "\n", flush=True)
    sys.exit(0)


def get_cache_key(pdf_name, page_num, text):
    """Computes a unique SHA-256 hash for a given page and its text content."""
    raw_key = f"{pdf_name}_{page_num}_{text}"
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


# --- Verification & Date Validation Helpers ---

def normalize_text_for_verification(text):
    """Normalizes text to lowercase alphanumeric characters (expanding umlauts) for evidence matching."""
    if not text:
        return ""
    t = text.lower()
    for src, dst in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        t = t.replace(src, dst)
    return re.sub(r"[^a-z0-9]", "", t)


def is_evidence_on_page(evidence_text, clean_page_text):
    """
    Checks whether the primary substance of the evidence appears on the current page.
    Requires at least 35 characters of consecutive text from the evidence to match the current page,
    preventing events from being extracted exclusively from preview contexts of adjacent pages.
    """
    clean_evid = normalize_text_for_verification(evidence_text)
    if not clean_evid:
        return False

    window_size = min(35, len(clean_evid))
    limit = max(1, len(clean_evid) - window_size)
    return any(clean_evid[i : i + window_size] in clean_page_text for i in range(0, limit, 15))


def unbundle_conjoined_events(raw_events):
    """
    Unbundles composite records when the source expression joins two discrete years
    via 'u.', 'und', or 'and' (e.g. '1452 u. 1455') into two atomic single-year records.
    """
    unbundled = []
    conjoined_pattern = re.compile(r"\b([12]\d{3})\s*(?:u\.|und|and|&)\s*([12]\d{3})\b", re.IGNORECASE)
    plural_heads = [
        (r"\bPapal Bulls\b", "Papal Bull"),
        (r"\bBulls\b", "Bull"),
        (r"\bEdicts\b", "Edict"),
        (r"\bTreaties\b", "Treaty"),
        (r"\bPrivileges\b", "Privilege"),
        (r"\bMandates\b", "Mandate"),
        (r"\bDecrees\b", "Decree"),
        (r"\bBattles\b", "Battle"),
        (r"\bDiets\b", "Diet"),
    ]

    for ev in raw_events:
        raw_d = repair_ocr_years(str(ev.get("raw_date_string") or "").strip())
        m = conjoined_pattern.search(raw_d)
        if m and m.group(1) != m.group(2):
            y1, y2 = int(m.group(1)), int(m.group(2))
            base_name = str(ev.get("canonical_event_name") or ev.get("event_name") or "").strip()
            for pat, repl in plural_heads:
                base_name = re.sub(pat, repl, base_name)
            base_name_clean = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", "", base_name).strip()

            for yr in (y1, y2):
                ev_copy = dict(ev)
                ev_copy["canonical_event_name"] = f"{base_name_clean} ({yr})"
                ev_copy["event_name"] = f"{base_name_clean} ({yr})"
                ev_copy["year_start"] = yr
                ev_copy["year_end"] = yr
                ev_copy["raw_date_string"] = str(yr)
                ev_copy["is_fuzzy"] = False
                ev_copy["fuzzy_earliest"] = None
                ev_copy["fuzzy_latest"] = None
                unbundled.append(ev_copy)
        else:
            unbundled.append(ev)

    return unbundled


def resolve_event_dates(ev, raw_date_candidate, year_min, year_max, page_text=""):
    """
    Validates event start/end years strictly against the source text (100% pure source extraction).
    Never invents or overwrites dates from outside world knowledge and never copies unrelated sentence years.
    """
    is_undated = bool(ev.get("is_undated", False))
    y_start = ev.get("year_start")
    y_end = ev.get("year_end")
    event_name = str(ev.get("canonical_event_name") or ev.get("event_name") or "")
    text_evidence = str(ev.get("text_evidence") or "")
    evid_repaired = repair_ocr_years(text_evidence)
    evid_years = [int(y) for y in re.findall(r"\b(\d{3,4})\b", evid_repaired)]
    page_repaired = repair_ocr_years(page_text) if page_text else ""
    page_years = set(int(y) for y in re.findall(r"\b(\d{3,4})\b", page_repaired)) if page_repaired else set()

    def _year_in_local_page_context(yr):
        if yr is None:
            return False
        # Strictly reject years that do not literally occur on this page
        if page_text and yr not in page_years:
            return False
        if yr in evid_years:
            return True
        if page_repaired and evid_repaired:
            page_norm = " ".join(page_repaired.split())
            evid_norm = " ".join(evid_repaired.split())
            anchor = evid_norm.lstrip("[.] ").strip()[:40].lower()
            if anchor:
                pos = page_norm.lower().find(anchor)
                if pos > 0:
                    prev_chunk = page_norm[max(0, pos - 280):pos].strip()
                    masked = re.sub(
                        r"(\b\d{1,2}|\b[IVXLC]{1,5}|\b(?:[A-Za-zÄÖÜäöüß]{1,2}|ca|vgl|bzw|hrsg))\.\s+",
                        r"\1" + "\x00 ",
                        prev_chunk,
                        flags=re.IGNORECASE,
                    )
                    sents = [s.replace("\x00", ".") for s in re.split(r"(?<=[.!?])\s+", masked) if s]
                    if sents:
                        tail = sents[-2:] if len(sents[-1]) < 20 and len(sents) >= 2 else sents[-1:]
                        prev_sentence_text = " ".join(tail)
                        return bool(re.search(rf"\b{yr}\b", prev_sentence_text))
        return False

    # Strip any bracketed '[YYYY]' years that are not grounded on this page / local context
    bracketed_years = [int(y) for y in re.findall(r"\[\s*(\d{3,4})\s*\]", raw_date_candidate)]
    for by in bracketed_years:
        if not _year_in_local_page_context(by):
            raw_date_candidate = " ".join(re.sub(rf"\s*\[\s*{by}\s*\]", "", raw_date_candidate).split())
            if y_start == by:
                y_start = None
            if y_end == by:
                y_end = None

    raw_lower = raw_date_candidate.strip().lower()
    cand_years = [int(y) for y in re.findall(r"\b(\d{3,4})\b", raw_date_candidate)]
    title_years = []
    for paren_match in re.findall(r"\(([^)]*)\)", event_name):
        title_years.extend([int(y) for y in re.findall(r"\b(\d{3,4})\b", paren_match)])

    # 1. Reject explicitly dated events whose parenthesized title dating or explicit start year lies outside the target epoch window (e.g. '(325)', '(800)', '(1378)', '(1618)')
    if title_years and (min(title_years) < year_min or max(title_years) > year_max):
        return None
    if y_start is not None and not is_undated and (y_start < year_min or y_start > year_max):
        return None
    if cand_years and not is_undated and (max(cand_years) < year_min or min(cand_years) > year_max):
        return None

    min_c = year_min // 100 + 1
    max_c = year_max // 100 + 1
    century_pat = rf"\b({'|'.join(str(c) for c in range(min_c - 1, max_c + 2))})\.\s*(?:jh|jahrhundert)\b|\bjahrhundertwende\b"
    has_century_ref = bool(re.search(century_pat, raw_lower))
    has_relative_marker = bool(
        re.search(r"\b(?:vorher|zuvor|früher|später|danach|kurz\s+nach|bald\s+nach|jahre|years|before|earlier|ago|later)\b", raw_lower)
    )
    months_pat = (
        r"(?:januar|jänner|februar|märz|april|mai|juni|juli|august|september|oktober|november|dezember|"
        r"january|february|march|may|june|july|october|december|"
        r"jan\.|feb\.|mär\.|mar\.|apr\.|jun\.|jul\.|aug\.|sept?\.|okt\.|oct\.|nov\.|dez\.|dec\.)"
    )
    has_day_month_ref = bool(
        re.search(rf"\b\d{{1,2}}\.\s*{months_pat}(?:(?<=\.)|\b)", raw_lower, re.IGNORECASE)
        or re.search(rf"\b{months_pat}\s+\d{{1,2}}(?:st|nd|rd|th)?\b", raw_lower, re.IGNORECASE)
        or re.search(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{months_pat}(?:(?<=\.)|\b)", raw_lower, re.IGNORECASE)
    )

    # 2. Strict Undated Rule:
    # If the event is marked undated, has 'undated in text', or uses an unanchored relative expression
    # without any explicit anchor year in raw_date_string or text_evidence, keep it strictly undated!
    if is_undated or raw_lower in ("", "undated in text", "none", "nan"):
        return None, None, True, "undated in text"

    if not cand_years and not has_century_ref:
        if (
            has_day_month_ref
            and y_start is not None
            and year_min <= y_start <= year_max
            and _year_in_local_page_context(y_start)
        ):
            raw_date_candidate = f"{raw_date_candidate.strip()} [{y_start}]"
            raw_lower = raw_date_candidate.strip().lower()
            cand_years = [y_start]
            if y_end is not None and y_end != y_start and not _year_in_local_page_context(y_end):
                y_end = y_start
        elif has_relative_marker and not evid_years:
            # Unanchored relative expression (e.g. 'ca. 80 Jahre vorher' without anchor year in text) -> strictly undated
            return None, None, True, "undated in text"
        elif not has_relative_marker:
            # No year and no century/relative expression in raw_date_string -> strictly undated
            return None, None, True, "undated in text"

    # 3. Prevent world-knowledge date injection or parenthetical foreign-entity date binding:
    # (a) If raw_date_string has a single year (e.g. '1512'), and y_start (e.g. 1513) is neither in cand_years
    #     nor in evid_years and there is no relative offset expression, then y_start was inferred from world knowledge
    #     while raw_date_string copied a foreign year from a neighboring sentence -> event itself is undated in text!
    if (
        y_start is not None
        and len(cand_years) == 1
        and cand_years[0] != y_start
        and cand_years[0] != (y_end or y_start)
        and y_start not in evid_years
        and not has_relative_marker
    ):
        return None, None, True, "undated in text"

    # (b) Parenthetical example date guard (e.g. 'Nach dem Fall von Konstantinopel ... (z. B. Trapezunt 1461)'):
    #     If a single year only appears inside a parenthetical example '(z. B. ... YYYY)' in text_evidence,
    #     and the parenthetical nouns do not appear in canonical_event_name, the year belongs to the example inside
    #     the parentheses, not to the event outside the parentheses!
    check_yr = y_start if (y_start is not None and (y_end is None or y_end == y_start)) else (cand_years[0] if len(cand_years) == 1 else None)
    if check_yr is not None and text_evidence:
        paren_clauses = re.findall(r"\(([^)]*" + str(check_yr) + r"[^)]*)\)", text_evidence)
        text_outside_parens = re.sub(r"\([^)]*\)", " ", text_evidence)
        if paren_clauses and str(check_yr) not in text_outside_parens:
            paren_text = " ".join(paren_clauses)
            if re.search(r"\b(?:z\.\s*b\.|bspw\.|etwa|wie|unter\s+anderem|u\.\s*a\.)\b", paren_text, re.IGNORECASE):
                paren_proper_words = [
                    w.lower() for w in re.findall(r"[A-Za-zÄÖÜäöüß]{4,}", paren_text)
                    if w.lower() not in ("beispiel", "etwa", "oder", "sowie", "auch", "noch", "nach", "vor", "seit")
                ]
                ev_name_clean = re.sub(r"\s*\([^)]*\)\s*$", "", event_name).lower()
                if paren_proper_words and not any(pw[:5] in ev_name_clean for pw in paren_proper_words):
                    ev["is_historically_accurate"] = True
                    ev["historical_inaccuracy_reason"] = ""
                    return None, None, True, "undated in text"

    # 4. Target timeframe check [year_min, year_max] for dated events
    if y_start is not None:
        eff_end = y_end or y_start
        if y_start < year_min or eff_end < year_min or y_start > year_max or eff_end > year_max:
            return None
    elif cand_years:
        if min(cand_years) < year_min or max(cand_years) > year_max:
            return None

    # 5. Recover y_start / y_end strictly from raw_date_candidate or fuzzy century bounds (never from unrelated sentence years)
    if y_start is None:
        fuzzy_e = ev.get("fuzzy_earliest")
        valid_cands = [y for y in cand_years if year_min <= y <= year_max]
        if valid_cands:
            y_start, y_end = valid_cands[0], valid_cands[-1]
            is_undated = False
        elif has_century_ref and fuzzy_e and year_min <= int(fuzzy_e) <= year_max:
            y_start = int(fuzzy_e)
            y_end = int(ev.get("fuzzy_latest") or fuzzy_e)
            is_undated = False
        else:
            return None, None, True, "undated in text"
    else:
        y_end = y_end or y_start

    raw_date = raw_date_candidate if raw_date_candidate else str(y_start)
    return y_start, y_end, False, raw_date


# --- Chapter Heading Detection & Caching via Table of Contents (TOC) & Book Pages ---

def parse_and_cache_book_toc(client, model_name, pdf_name, reader, cache, cache_file=None):
    """
    Parses the Table of Contents from the opening pages of the PDF once per book,
    caching an ordered list of chapters with their original printed start page numbers.
    """
    toc_cache = cache.setdefault("_book_toc_cache", {})
    if pdf_name in toc_cache:
        return toc_cache[pdf_name]

    toc_text = extract_toc_text_from_reader(reader)
    if not toc_text or len(toc_text.strip()) < 50:
        toc_cache[pdf_name] = []
        save_cache(cache, cache_file=cache_file)
        return []

    system_instruction = (
        "You are an expert bibliography specialist. Extract the Table of Contents from the provided textbook text.\n"
        "Return a structured JSON list of all major chapters and sections with their original starting page numbers (start_page) "
        "and their exact title.\n"
        "HIERARCHICAL PARTS: If chapters belong to an overarching part or major division (e.g. 'II. MEDIAEVAL HISTORY', "
        "'Part III: Modern History', 'Teil II: Bildung und allgemeine Kultur'), extract the overarching part title in 'part_title' "
        "and its explicit or evoked epoch in 'part_epoch'.\n"
        "EPOCH HINTS: If a chapter heading or part title explicitly indicates an epoch (medieval, early_modern, transitional) "
        "or strongly evokes one via historiographical concepts (e.g. Humanismus/Renaissance -> early_modern, Feudalwesen/Kreuzzug -> medieval), "
        "populate 'epoch_hint' or 'part_epoch'."
    )

    prompt = f"Book: '{pdf_name}'\n\nTable of Contents Text:\n{toc_text[:18000]}"

    try:
        raw_text = generate_llm_content(
            client=client,
            model_name=model_name,
            user_prompt=prompt,
            system_instruction=system_instruction,
            response_schema=BookTOCResponse,
            temperature=0.0,
            max_output_tokens=16384,
        )
        if raw_text:
            clean_text = raw_text.strip()
            if clean_text.startswith("```"):
                clean_text = re.sub(r"^```(?:json)?\s*", "", clean_text, flags=re.IGNORECASE)
                clean_text = re.sub(r"\s*```$", "", clean_text)
            try:
                res_data = json.loads(clean_text)
            except Exception:
                res_data = repair_truncated_json(clean_text, required_key="chapters") or {}
            raw_entries = res_data.get("chapters", [])
            # Sort ascending by start_page
            parsed_chapters = sorted(raw_entries, key=lambda c: int(c.get("start_page", 0)))
            toc_cache[pdf_name] = parsed_chapters
            save_cache(cache, cache_file=cache_file)
            print(f"  [TOC Cache] Cached {len(parsed_chapters)} chapters from Table of Contents for '{pdf_name}'.")
            return parsed_chapters
    except Exception as e:
        err_str = str(e).lower()
        if any(k in err_str for k in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")):
            handle_rate_limit_exit(e, page_num="TOC", pdf_name=pdf_name, cache=cache, cache_file=cache_file, client=client)
        print(f"  [!] Failed to parse TOC via LLM for '{pdf_name}': {e}")

    toc_cache[pdf_name] = []
    save_cache(cache, cache_file=cache_file)
    return []


def get_chapter_from_book_page(toc_chapters, book_page):
    """
    Looks up the active chapter heading from the parsed Table of Contents
    based on the printed book page number.
    Returns a formatted string combining overarching part and chapter heading (e.g. 'II. MEDIAEVAL HISTORY — 3. Germany').
    """
    if not toc_chapters or book_page is None:
        return None

    active_entry = None
    for entry in toc_chapters:
        start_p = entry.get("start_page")
        if start_p is not None and int(start_p) <= int(book_page):
            active_entry = entry
        elif start_p is not None and int(start_p) > int(book_page):
            break

    if not active_entry:
        return None

    part_t = (active_entry.get("part_title") or "").strip()
    chap_t = (active_entry.get("title") or "").strip()
    if part_t and part_t.lower() != chap_t.lower():
        return f"{part_t} — {chap_t}"
    return chap_t


def detect_chapter_heading_in_text(page_text):
    """
    Detects explicit chapter/section headings or running headers on a page when present.
    Uses generic structural layout patterns (numbered/lettered headings near page top).
    Returns the detected heading string or None if no heading appears on the page.
    """
    if not page_text:
        return None

    head_window = page_text[:450]

    # Explicit numbered or lettered major section headings near top of page (e.g. 'IV. Das Spätmittelalter', 'B. Kirche')
    m = re.search(r"^\s*([A-D]|[IVX]{1,4}|\d{1,2})\.\s+([A-ZÄÖÜ][^\n.]{3,80})", head_window, flags=re.MULTILINE)
    if m:
        heading = f"{m.group(1)}. {m.group(2).strip()}"
        return re.sub(r"\d+$", "", heading).strip()

    return None


def update_and_get_active_chapter(
    cache,
    pdf_name,
    page_num,
    page_text,
    current_chapter=None,
    llm_detected_heading=None,
    toc_chapters=None,
    current_book_page=None,
):
    """
    Updates and retrieves the active chapter heading for (pdf_name, page_num).
    Priority:
      1. Deterministic TOC mapping: If printed book page is detected (or carried forward) and toc_chapters is available.
      2. LLM detected heading on this page.
      3. In-text heading pattern match on this page.
      4. Carried-forward chapter from previous page.
    """
    chap_store = cache.setdefault("_chapter_cache", {})
    book_chapters = chap_store.setdefault(pdf_name, {})
    page_key = str(page_num)

    # 1. Check printed book page against Table of Contents
    detected_bp = detect_printed_book_page(page_text, current_book_page=current_book_page)
    effective_bp = detected_bp if detected_bp is not None else ((current_book_page + 1) if current_book_page is not None else None)

    toc_chapter = None
    if toc_chapters and effective_bp is not None:
        toc_chapter = get_chapter_from_book_page(toc_chapters, effective_bp)

    detected = (llm_detected_heading or "").strip()
    if detected.lower() in ("none", "null", "nan", ""):
        detected = ""

    if not detected:
        detected = detect_chapter_heading_in_text(page_text) or ""

    if toc_chapter:
        active = toc_chapter
    elif detected:
        active = detected
    elif current_chapter:
        active = current_chapter
    elif page_key in book_chapters:
        active = book_chapters[page_key]
    else:
        # Look back for the most recent cached chapter on an earlier page of the same book
        prev_pages = [int(k) for k in book_chapters.keys() if k.isdigit() and int(k) < page_num]
        active = book_chapters[str(max(prev_pages))] if prev_pages else ""

    if active:
        book_chapters[page_key] = active
    return active, effective_bp


# --- Page Extraction ---

def build_user_prompt(pdf_name, page_num, page_text, context_prev, context_next, is_art, active_chapter=""):
    """Constructs the page extraction prompt with active chapter context, book title (if present), and surrounding page context."""
    book_title = extract_book_title_from_filename(pdf_name)
    parts = [f"File: '{pdf_name}' | Page {page_num}"]
    if book_title:
        parts.append(f"[Book Title from filename]: '{book_title}'")
    if active_chapter:
        parts.append(f"[Active Chapter / Section Context (from chapter cache)]: {active_chapter}")
    if context_prev:
        parts.append(f"[Context from previous page]: {context_prev}")
    parts.append(f"[Main text of page {page_num}]:\n{page_text}")
    if context_next:
        parts.append(f"[Context from following page]: {context_next}")

    if is_art:
        parts.append(
            "Extract ONLY individual works of art (paintings, frescoes, altarpieces, sculptures, "
            "architecture, engravings) created, commissioned, or dated between 1420 and 1550 as "
            "structured JSON according to the art history instructions. Do NOT extract historical, "
            "political, or military events, and do NOT extract personal biographical data or lifespans."
        )
    else:
        parts.append(
            "Extract ONLY historically significant events as structured JSON according to the instructions. "
            "Do NOT extract personal biographical data, lifespans (Lebenszeiten/Regierungszeiten), or births."
        )

    return "\n\n".join(parts)


def _normalize_accuracy_and_epoch(ev, page_text="", active_chapter="", pdf_name=""):
    """
    Normalizes fact-check and source-grounded epoch classification fields on an event dict.
    Enforces the strict 4-tier priority hierarchy:
      1. [Sentence/Paragraph Level]: Explicit epoch or transition statement in the sentence/evidence itself.
      2. [Chapter/Section Level]: Explicit epoch in the cached active chapter heading.
      3. [Book Scope]: Explicit epoch in the book title extracted from filename (e.g. 'Das Mittelalter').
      4. [Unclear]: Fallback when neither sentence, nor active chapter, nor book title contains an explicit epoch attribution.
    """
    raw_acc = ev.get("is_historically_accurate")
    if raw_acc is None:
        is_acc = True
    elif isinstance(raw_acc, str):
        is_acc = raw_acc.strip().lower() not in ("false", "0", "no")
    else:
        is_acc = bool(raw_acc)

    inacc_reason = str(ev.get("historical_inaccuracy_reason") or "").strip()
    if inacc_reason.lower() in ("nan", "none"):
        inacc_reason = ""
    if is_acc:
        inacc_reason = ""

    epoch_cls = str(ev.get("epoch_classification") or "unclear").strip().lower()
    if epoch_cls not in VALID_EPOCH_CLASSES:
        epoch_cls = "unclear"

    epoch_rsn = str(ev.get("epoch_reasoning") or "").strip()
    evid_text = str(ev.get("text_evidence") or ev.get("first_text_evidence") or "").lower()

    # Check if the sentence/evidence itself explicitly discusses epochal transition or epoch attribution
    has_sent_transition = bool(
        re.search(
            r"\b(ende\s+des\s+mittelalters|übergang\s+vom\s+mittelalter|epochenschwelle|epochengrenze|"
            r"wendezeit|schwellenzeit|beginn\s+der\s+neuzeit|anbruch\s+der\s+neuzeit)\b",
            evid_text,
        )
    )
    has_sent_medieval = bool(re.search(r"\b(spätmittelalter\w*|mittelalter\w*)\b", evid_text))
    has_sent_modern = bool(re.search(r"\b(frühe[n]?\s+neuzeit|frühneuzeit\w*|neuzeit\w*)\b", evid_text))

    # Tier 1: Sentence/Paragraph Level takes highest priority whenever the sentence itself addresses the epoch or transition
    if has_sent_transition or (has_sent_medieval and has_sent_modern):
        epoch_cls = "transitional"
        if not epoch_rsn.startswith("[Sentence/Paragraph Level]") or "transitional" not in epoch_rsn.lower():
            epoch_rsn = (
                "[Sentence/Paragraph Level]: The sentence/paragraph explicitly discusses this event as a turning point "
                "or boundary between the Middle Ages and the Modern Era."
            )
        return is_acc, inacc_reason, epoch_cls, epoch_rsn

    if has_sent_medieval and not has_sent_modern:
        # Strip active chapter heading and book title dynamically from evidence before checking sentence-level epoch words
        evid_without_header = evid_text
        book_title = extract_book_title_from_filename(pdf_name)
        for dynamic_header in [active_chapter, book_title]:
            if dynamic_header and len(str(dynamic_header).strip()) > 4:
                clean_h = str(dynamic_header).strip().lower()
                evid_without_header = evid_without_header.replace(clean_h, "")
        if re.search(r"\b(spätmittelalter\w*|mittelalter\w*)\b", evid_without_header):
            epoch_cls = "medieval"
            if not epoch_rsn.startswith("[Sentence/Paragraph Level]"):
                epoch_rsn = "[Sentence/Paragraph Level]: The passage explicitly characterizes the context as medieval/late medieval."
            return is_acc, inacc_reason, epoch_cls, epoch_rsn

    if has_sent_modern and not has_sent_medieval:
        epoch_cls = "early_modern"
        if not epoch_rsn.startswith("[Sentence/Paragraph Level]"):
            epoch_rsn = "[Sentence/Paragraph Level]: The passage explicitly characterizes the context as early modern/modern."
        return is_acc, inacc_reason, epoch_cls, epoch_rsn

    # Tier 2: Chapter/Section Level (using cached active_chapter)
    chap_epoch = classify_chapter_epoch(active_chapter)
    if chap_epoch in ("medieval", "transitional", "early_modern"):
        epoch_cls = chap_epoch
        epoch_rsn = f"[Chapter/Section Level]: Classified according to the active chapter heading ('{active_chapter}')."
        return is_acc, inacc_reason, epoch_cls, epoch_rsn

    # Tier 3: Book Scope Level (derived exclusively from explicit book title in filename, NOT century numbers)
    book_title = extract_book_title_from_filename(pdf_name)
    title_epoch = classify_book_scope_epoch(book_title)
    if title_epoch in ("medieval", "transitional", "early_modern"):
        epoch_cls = title_epoch
        epoch_rsn = f"[Book Scope]: Classified according to the book title ('{book_title}')."
        return is_acc, inacc_reason, epoch_cls, epoch_rsn

    # Tier 4: Fallback to 'unclear'
    epoch_cls = "unclear"
    epoch_rsn = "[Unclear]: No explicit epoch attribution in sentence, active chapter heading, or book title."

    return is_acc, inacc_reason, epoch_cls, epoch_rsn


def repair_truncated_json(raw_text, required_key="events"):
    """
    Attempts to salvage valid data (e.g. events or decisions) from a truncated JSON response.
    Cuts off partially written trailing objects and properly closes brackets.
    Iteratively searches backwards across closing braces to find the largest valid JSON structure.
    If required_key is provided, ensures that key exists in the parsed dictionary.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None
    raw_text = raw_text.strip()
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            if required_key is None or required_key in parsed:
                return parsed
    except Exception:
        pass

    idx = len(raw_text)
    closers = ("]}", "\n]}", "}", "\n}")
    while True:
        last_brace = raw_text.rfind("}", 0, idx)
        if last_brace == -1:
            break
        truncated_body = raw_text[: last_brace + 1]
        for closer in closers:
            try:
                candidate = truncated_body + closer
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    if required_key is None or required_key in parsed:
                        return parsed
            except Exception:
                continue
        idx = last_brace

    return None


def extract_events_from_page(
    client,
    model_name,
    pdf_name,
    page_num,
    page_text,
    context_prev,
    context_next,
    cache,
    cache_file=None,
    year_min=DEFAULT_YEAR_MIN,
    year_max=DEFAULT_YEAR_MAX,
    rate_limit_delay=DEFAULT_RATE_LIMIT_DELAY,
    current_chapter=None,
    toc_chapters=None,
    current_book_page=None,
):
    """Extracts events/artworks from a single page using LLM Structured Outputs with TOC tracking, caching, and retry."""
    is_art = is_art_history_book(pdf_name)
    mode_tag = "artwork_mode_1420_1550" if is_art else "event_mode_1420_1550"

    prefix = get_source_prefix(pdf_name)
    active_chapter, effective_bp = update_and_get_active_chapter(
        cache=cache,
        pdf_name=pdf_name,
        page_num=page_num,
        page_text=page_text,
        current_chapter=current_chapter,
        toc_chapters=toc_chapters,
        current_book_page=current_book_page,
    )

    primary_cache_key = get_cache_key(pdf_name, page_num, f"{mode_tag}_{active_chapter}_{page_text}")
    fallback_cache_key = get_cache_key(pdf_name, page_num, f"{mode_tag}_{page_text}")

    hit_key = None
    if primary_cache_key in cache:
        hit_key = primary_cache_key
    elif fallback_cache_key in cache:
        hit_key = fallback_cache_key

    if hit_key is not None:
        cached_events = cache[hit_key]
        updated = False
        valid_cached_events = []
        for idx, ev in enumerate(cached_events, start=1):
            if not ev.get("event_id"):
                ev["event_id"] = f"{prefix}_{page_num:03d}_{idx:02d}"
                updated = True
            if not ev.get("source_book"):
                ev["source_book"] = pdf_name
                updated = True
            if not ev.get("book_page") and effective_bp is not None:
                ev["book_page"] = effective_bp
                updated = True

            # Re-verify date binding (e.g. parenthetical foreign dates) and chapter-aware epoch classification
            raw_date_cand = repair_ocr_years(ev.get("raw_date_string") or "")
            resolved = resolve_event_dates(ev, raw_date_cand, year_min, year_max, page_text=page_text)
            if resolved is None:
                updated = True
                continue
            y_start, y_end, is_undated, raw_date = resolved
            if (
                ev.get("year_start") != y_start
                or ev.get("year_end") != y_end
                or bool(ev.get("is_undated")) != is_undated
                or ev.get("raw_date_string") != raw_date
            ):
                ev["year_start"] = y_start
                ev["year_end"] = y_end
                ev["is_undated"] = is_undated
                ev["raw_date_string"] = raw_date
                if is_undated:
                    ev["is_fuzzy"] = False
                    ev["fuzzy_earliest"] = None
                    ev["fuzzy_latest"] = None
                    ev["event_name"] = re.sub(
                        r"\s*\([^)]*\d{4}[^)]*\)\s*$",
                        " (undated in text)",
                        str(ev.get("event_name") or ""),
                    )
                updated = True

            is_acc, inacc_reason, epoch_cls, epoch_rsn = _normalize_accuracy_and_epoch(
                ev, page_text=page_text, active_chapter=active_chapter, pdf_name=pdf_name
            )
            if (
                ev.get("is_historically_accurate") != is_acc
                or ev.get("historical_inaccuracy_reason") != inacc_reason
                or ev.get("epoch_classification") != epoch_cls
                or ev.get("epoch_reasoning") != epoch_rsn
            ):
                ev["is_historically_accurate"] = is_acc
                ev["historical_inaccuracy_reason"] = inacc_reason
                ev["epoch_classification"] = epoch_cls
                ev["epoch_reasoning"] = epoch_rsn
                updated = True

            valid_cached_events.append(ev)

        if updated:
            cache[hit_key] = valid_cached_events
            save_cache(cache, cache_file=cache_file)
        return valid_cached_events

    user_prompt = build_user_prompt(
        pdf_name, page_num, page_text, context_prev, context_next, is_art, active_chapter=active_chapter
    )
    system_instruction = ARTWORK_EXTRACTION_SYSTEM_PROMPT if is_art else HISTORICAL_EVENT_SYSTEM_PROMPT

    default_temp = float(os.getenv("GEMINI_TEMPERATURE", "0.0"))
    current_temp = default_temp

    # Execute API call with exponential backoff retry
    max_retries = 7
    data = None

    for attempt in range(max_retries):
        try:
            raw_text = generate_llm_content(
                client=client,
                model_name=model_name,
                user_prompt=user_prompt,
                system_instruction=system_instruction,
                response_schema=PageExtractionResponse,
                temperature=current_temp,
                max_output_tokens=8192,
            )
            if not raw_text:
                raise ValueError("Empty response text received from LLM")
            try:
                data = json.loads(raw_text)
                break
            except json.JSONDecodeError as jde:
                # 1. Attempt to rescue events from truncated JSON
                rescued = repair_truncated_json(raw_text)
                if rescued and rescued.get("events"):
                    print(f"  [JSON Rescued] Successfully salvaged {len(rescued.get('events', []))} events from truncated page {page_num}.", flush=True)
                    data = rescued
                    break

                # 2. If rescue failed, jitter temperature slightly on next attempt
                if attempt < max_retries - 1:
                    current_temp = round(0.1 + attempt * 0.1, 2)
                    print(f"  [JSON Parse Error / Truncated] Retrying page {page_num} ({attempt + 1}/{max_retries})...", flush=True)
                    time.sleep(2)
                    continue
                else:
                    print(f"  [!] Page {page_num} parsing failed after {max_retries} attempts: {jde}")
                    return []
        except Exception as e:
            err_str = str(e).lower()
            if any(k in err_str for k in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")):
                is_daily = any(k in err_str for k in ("per day", "daily", "day_limit", "free_tier_requests_per_day", "quota exceeded"))
                if is_daily or attempt >= max_retries - 1:
                    handle_rate_limit_exit(e, page_num=page_num, pdf_name=pdf_name, cache=cache, cache_file=cache_file, client=client)

                wait_time = (attempt + 1) * 15
                print(f"  [Rate Limit / 429] Waiting {wait_time}s before retry ({attempt + 1}/{max_retries})...", flush=True)
                time.sleep(wait_time)
            elif any(k in err_str for k in ("503", "unavailable", "overloaded")):
                if attempt >= max_retries - 1:
                    handle_server_overload_exit(e, page_num=page_num, pdf_name=pdf_name, cache=cache, cache_file=cache_file, retries=max_retries, client=client)
                wait_time = (attempt + 1) * 8
                print(f"  [Server Overloaded / 503] Waiting {wait_time}s before retry ({attempt + 1}/{max_retries})...", flush=True)
                time.sleep(wait_time)
            else:
                print(f"  [!] Page {page_num} API call failed: {e}")
                return []

    if data is None:
        return []

    # Parse and validate extracted records
    try:
        llm_heading = data.get("detected_chapter_heading")
        if llm_heading:
            active_chapter, effective_bp = update_and_get_active_chapter(
                cache=cache,
                pdf_name=pdf_name,
                page_num=page_num,
                page_text=page_text,
                current_chapter=active_chapter,
                llm_detected_heading=llm_heading,
                toc_chapters=toc_chapters,
                current_book_page=effective_bp,
            )

        raw_events = unbundle_conjoined_events(data.get("events", []))
        clean_ptext = normalize_text_for_verification(page_text)
        page_events = []

        for ev in raw_events:
            if not is_evidence_on_page(ev.get("text_evidence") or "", clean_ptext):
                continue

            raw_evid = (ev.get("text_evidence") or page_text[:200]).strip()
            raw_date_cand = repair_ocr_years(ev.get("raw_date_string") or "")

            resolved = resolve_event_dates(ev, raw_date_cand, year_min, year_max, page_text=page_text)
            if resolved is None:
                continue

            y_start, y_end, is_undated, raw_date = resolved
            event_id = f"{prefix}_{page_num:03d}_{len(page_events) + 1:02d}"

            ev_name = str(ev.get("canonical_event_name") or "").strip()
            if is_undated and ev_name:
                # Ensure undated events do not retain a world-knowledge year in parentheses
                ev_name = re.sub(r"\s*\([^)]*\d{4}[^)]*\)\s*$", " (undated in text)", ev_name)

            is_acc, inacc_reason, epoch_cls, epoch_rsn = _normalize_accuracy_and_epoch(
                ev, page_text=page_text, active_chapter=active_chapter, pdf_name=pdf_name
            )

            raw_types = ev.get("event_types", [])
            clean_types = [str(t).strip().lower() for t in raw_types if str(t).strip()] if isinstance(raw_types, list) else [t.strip().lower() for t in str(raw_types).split(",") if t.strip()]

            # In History mode (H_), strictly discard events whose sole event_type is 'artwork'
            if not is_art and clean_types == ["artwork"]:
                continue

            page_events.append({
                "event_id": event_id,
                "source_book": pdf_name,
                "pdf_page": page_num,
                "book_page": effective_bp if effective_bp is not None else "",
                "event_types": clean_types,
                "year_start": y_start,
                "year_end": y_end,
                "raw_date_string": raw_date,
                "is_undated": is_undated,
                "is_fuzzy": False if is_undated else bool(ev.get("is_fuzzy", False)),
                "fuzzy_earliest": None if is_undated else ev.get("fuzzy_earliest"),
                "fuzzy_latest": None if is_undated else ev.get("fuzzy_latest"),
                "event_name": ev_name,
                "is_historically_accurate": is_acc,
                "historical_inaccuracy_reason": inacc_reason,
                "epoch_classification": epoch_cls,
                "epoch_reasoning": epoch_rsn,
                "text_evidence": raw_evid,
            })

        cache[primary_cache_key] = page_events
        save_cache(cache, cache_file=cache_file)

        if rate_limit_delay > 0:
            time.sleep(rate_limit_delay)

        return page_events

    except Exception as e:
        print(f"  [!] Page {page_num} parsing failed: {e}")
        return []


# --- Second-Pass Historical Fact-Check Audit ---

def audit_historical_accuracy(events, client, model_name, cache=None, cache_file=None, batch_size=10, rate_limit_delay=0.5):
    """
    Independent Second-Pass Historical Fact-Check Audit.
    Reviews consolidated events in batches using a dedicated critical-historian role
    to catch chronological conflations, mislabeled wars/treaties, and action reversals.
    Updates 'is_historically_accurate' and 'historical_inaccuracy_reason' in-place.
    """
    if not events or not client:
        return events

    audit_cache = cache.setdefault("_factcheck_audit_cache", {}) if cache is not None else {}

    events_to_audit = []
    for ev in events:
        eid = str(ev.get("event_id") or "")
        name = str(ev.get("event_name") or ev.get("canonical_event_name") or "").strip()
        ys = ev.get("year_start")
        ye = ev.get("year_end")
        ckey = f"{eid}_{name}_{ys}_{ye}"
        if ckey in audit_cache:
            cached = audit_cache[ckey]
            ev["is_historically_accurate"] = cached.get("is_historically_accurate", True)
            ev["historical_inaccuracy_reason"] = cached.get("historical_inaccuracy_reason", "")
        else:
            events_to_audit.append((ev, ckey))

    if not events_to_audit:
        return events

    p_name = getattr(client, "provider_display_name", "LLM")
    print(f"\n  [Historical Audit] Auditing {len(events_to_audit)} event(s) for factual & chronological accuracy via {p_name} ({model_name})...")

    for i in range(0, len(events_to_audit), batch_size):
        chunk = events_to_audit[i : i + batch_size]
        items_payload = []
        for ev, _ in chunk:
            items_payload.append({
                "event_id": str(ev.get("event_id") or ""),
                "canonical_name": str(ev.get("canonical_event_name") or ev.get("event_name") or ""),
                "year_start": ev.get("year_start"),
                "year_end": ev.get("year_end"),
                "raw_date_string": str(ev.get("raw_date_string") or ""),
                "text_evidence": str(ev.get("first_text_evidence") or ev.get("text_evidence") or "")[:400],
                "source_book": str(ev.get("source_book") or ""),
            })

        prompt = (
            "Carefully review the following historical events extracted from academic textbooks.\n"
            "Evaluate each for chronological accuracy, war/treaty conflations, ruler/person accuracy, "
            "and action fidelity (e.g. dissolution vs foundation):\n\n"
            + json.dumps(items_payload, indent=2, ensure_ascii=False)
        )

        max_retries = 7
        for attempt in range(max_retries):
            try:
                raw_text = generate_llm_content(
                    client=client,
                    model_name=model_name,
                    user_prompt=prompt,
                    system_instruction=HISTORICAL_AUDIT_SYSTEM_PROMPT,
                    response_schema=BatchHistoricalAuditResponse,
                    temperature=0.0,
                )
                if raw_text:
                    res_data = json.loads(raw_text)
                    audits = {a.get("event_id"): a for a in res_data.get("audits", [])}
                    for ev, ckey in chunk:
                        eid = str(ev.get("event_id") or "")
                        if eid in audits:
                            dec = audits[eid]
                            is_acc = bool(dec.get("is_historically_accurate", True))
                            reason = str(dec.get("historical_inaccuracy_reason") or "").strip()
                            if is_acc:
                                reason = ""
                            ev["is_historically_accurate"] = is_acc
                            ev["historical_inaccuracy_reason"] = reason
                            audit_cache[ckey] = {
                                "is_historically_accurate": is_acc,
                                "historical_inaccuracy_reason": reason,
                            }
                        else:
                            audit_cache[ckey] = {
                                "is_historically_accurate": ev.get("is_historically_accurate", True),
                                "historical_inaccuracy_reason": ev.get("historical_inaccuracy_reason", ""),
                            }
                    break
            except Exception as e:
                err_str = str(e).lower()
                if any(k in err_str for k in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")):
                    is_daily = any(k in err_str for k in ("per day", "daily", "day_limit", "free_tier_requests_per_day", "quota exceeded"))
                    if is_daily or attempt >= max_retries - 1:
                        handle_rate_limit_exit(e, page_num="Audit", pdf_name="Historical Fact-Check", cache=cache, cache_file=cache_file, client=client)
                    wait_time = (attempt + 1) * 15
                    print(f"  [Rate Limit / 429] Waiting {wait_time}s before retry ({attempt + 1}/{max_retries})...", flush=True)
                    time.sleep(wait_time)
                elif any(k in err_str for k in ("503", "unavailable", "overloaded")):
                    if attempt >= max_retries - 1:
                        handle_server_overload_exit(e, page_num="Audit", pdf_name="Historical Fact-Check", cache=cache, cache_file=cache_file, retries=max_retries, client=client)
                    wait_time = (attempt + 1) * 8
                    print(f"  [Server Overloaded / 503] Waiting {wait_time}s before retry ({attempt + 1}/{max_retries})...", flush=True)
                    time.sleep(wait_time)
                else:
                    print(f"  [!] Historical audit batch error: {e}")
                    break

        if cache is not None:
            save_cache(cache, cache_file=cache_file)
        if rate_limit_delay > 0:
            time.sleep(rate_limit_delay)

    return events
