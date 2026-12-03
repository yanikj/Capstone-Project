"""
Pydantic Schemas for Structured LLM Extraction
----------------------------------------------
Defines the output schema required by the Gemini API for structured JSON extraction.
Note: Field type annotations are required here so Pydantic can generate the JSON schema.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


# --- Extraction Schemas ---

class ExtractedEvent(BaseModel):
    event_types: List[str] = Field(
        default_factory=list,
        description=(
            "One or more standard event types characterizing this occurrence. Valid types for History mode: "
            "'battle', 'siege', 'campaign', 'war', 'treaty', 'alliance', 'marriage', 'diet', 'recess', "
            "'council', 'synod', 'law_edict', 'bull', 'election', 'coronation', 'investiture', "
            "'death', 'burial', 'execution', 'capture', 'rebellion', 'reformation_milestone', "
            "'university_foundation', 'voyage_discovery', 'technical_invention', 'cultural_event'. "
            "NOTE: 'death' is strictly restricted to the death/passing of a specific named sovereign, monarch, pope, "
            "commander, or historical individual. NEVER assign 'death' for battle casualties, fallen soldiers, "
            "or plague deaths during a battle, siege, or epidemic."
        )
    )
    canonical_event_name: str = Field(
        description=(
            "Standard historical event name in English, including parenthetical dating "
            "(e.g. 'Diet of Worms (1495)', 'Siege of Neuss (1474–1475)', "
            "'Invention of Movable Type Printing (about 1450)'). "
            "If an event is described factually with start/end dates in the text without its explicit canonical name, "
            "supply its standard English historical name."
        )
    )
    year_start: Optional[int] = Field(
        None,
        description=(
            "Start/creation year strictly as stated in the source text for this specific event (1420-1550). "
            "Null if undated in text. Never overwrite source dates with outside knowledge and never copy a "
            "neighboring sentence's year that belongs to a different event."
        )
    )
    year_end: Optional[int] = Field(
        None,
        description="End/completion year strictly as stated in the source text. Same as year_start for single-year events. Null if undated."
    )
    raw_date_string: str = Field(
        description=(
            "Complete verbatim temporal expression from the text referring specifically to this event, preserving "
            "prepositions, seasons, and months (e.g. 'im Juli 1474 [...] Im Mai 1475', 'seit 1459 [...] 1463 beendet', "
            "'um 1450', 'kurz nach dem Tod (1437)', 'undated in text')."
        )
    )
    is_undated: bool = Field(
        False,
        description=(
            "True if the event is mentioned by name or action without a date in the text that specifically refers "
            "to this event (or only with an unanchored relative expression)."
        )
    )
    is_fuzzy: bool = Field(
        False,
        description="True if the source dating is approximate or relative (e.g. 'um 1450', 'kurz nach...', 'mid-15th century')"
    )
    fuzzy_earliest: Optional[int] = Field(None, description="Earliest plausible year if fuzzy")
    fuzzy_latest: Optional[int] = Field(None, description="Latest plausible year if fuzzy")
    is_historically_accurate: bool = Field(
        True,
        description=(
            "True if the extracted source statement, dating, and naming of the event are historically accurate "
            "according to modern scholarship; False if the source text contains a factual or dating error."
        )
    )
    historical_inaccuracy_reason: Optional[str] = Field(
        "",
        description=(
            "Empty string '' when is_historically_accurate is True. When is_historically_accurate is False, provide "
            "a clear, concise scholarly explanation in English stating why the source's dating or terminology is "
            "historically inaccurate and what the established historical date/fact is."
        )
    )
    epoch_classification: str = Field(
        "unclear",
        description=(
            "Epoch attribution strictly grounded in the sentence/paragraph, the active chapter heading, or the explicit book title "
            "(NEVER decided from LLM world knowledge): must be one of 'medieval', 'transitional', 'early_modern', or 'unclear'."
        )
    )
    epoch_reasoning: str = Field(
        "",
        description=(
            "Concise justification in English explaining how epoch_classification was determined following the 4-tier hierarchy, "
            "prefixed with '[Sentence/Paragraph Level]: ', '[Chapter/Section Level]: ', '[Book Scope]: ', or '[Unclear]: '."
        )
    )
    text_evidence: str = Field(
        description=(
            "Complete verbatim multi-sentence passage from the PDF (typically 3–8 sentences, approx. 300–1200 chars) "
            "capturing ALL sentences on the page relevant to this event from its trigger/start date through its course "
            "of action to its conclusion/end date on that page. If relevant parts on the page are separated by unrelated "
            "sentences, join them verbatim with '[...]'."
        )
    )


class PageExtractionResponse(BaseModel):
    detected_chapter_heading: Optional[str] = Field(
        None,
        description=(
            "If a new chapter title or section heading starts on this page (or a running chapter header is explicitly "
            "printed on this page), extract it verbatim here (e.g. '4. Königtum und Fürsten im Kampf um die Macht im "
            "Spätmittelalter', 'C. Staat und Staatenpolitik'). Set to null if no new chapter/section heading appears on this page."
        )
    )
    events: List[ExtractedEvent] = Field(default_factory=list)


class CandidatePairDecision(BaseModel):
    pair_id: int = Field(description="ID of the candidate pair")
    should_merge: bool = Field(description="True if both candidate mentions refer to the EXACT SAME historical event or artwork, False if they are distinct")
    reason: str = Field(description="Concise rationale explaining why they are identical or distinct")


class BatchConsolidationResponse(BaseModel):
    decisions: List[CandidatePairDecision] = Field(default_factory=list, description="Decisions for the candidate pairs")


class ChapterEntry(BaseModel):
    start_page: int = Field(description="Original printed book page number where this chapter/section begins")
    title: str = Field(description="Full chapter or section heading title")
    part_title: Optional[str] = Field(
        None,
        description="The overarching part/book division title if applicable (e.g. 'II. MEDIAEVAL HISTORY', 'Teil II: Bildung und allgemeine Kultur')"
    )
    part_epoch: Optional[str] = Field(
        None,
        description="Explicit epoch of the overarching part ('medieval', 'transitional', 'early_modern'), otherwise null"
    )
    epoch_hint: Optional[str] = Field(
        None,
        description="Explicit epoch if explicitly stated in heading or evoked by buzzwords (medieval, transitional, early_modern), otherwise null"
    )


class BookTOCResponse(BaseModel):
    chapters: List[ChapterEntry] = Field(
        default_factory=list,
        description="Ordered list of chapters/sections extracted from table of contents with start page numbers and hierarchical parts"
    )


class HistoricalAuditDecision(BaseModel):
    event_id: str = Field(description="The unique identifier of the event being audited")
    is_historically_accurate: bool = Field(
        description="True if the event's canonical naming, dates, and core historical claims align with established scholarship. False if the source text contains an erroneous date, conflated war/treaty, reversed action, or false claim."
    )
    historical_inaccuracy_reason: Optional[str] = Field(
        None,
        description="Concise scholarly explanation of the error if is_historically_accurate is False; null or empty string if accurate."
    )


class BatchHistoricalAuditResponse(BaseModel):
    audits: List[HistoricalAuditDecision] = Field(
        default_factory=list,
        description="Audit decisions for the batch of events"
    )
