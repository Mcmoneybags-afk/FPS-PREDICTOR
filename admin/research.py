import json
import logging
import re
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

import httpx
from openai import AsyncOpenAI
from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field

from admin.endpoints import (
    _read_json, _write_json, verify_admin_key,
    HARDWARE_DB, GAMES_DB, BENCHMARKS_DB,
)

logger = logging.getLogger("fps-predictor.research")

router = APIRouter(prefix="/admin", tags=["Research"])

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PENDING_DB = DATA_DIR / "pending_benchmarks.json"
USAGE_DB = DATA_DIR / "api_usage.json"

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

GPT_MODEL = "gpt-5-nano"

BENCHMARK_DOMAINS = [
    "techpowerup.com",
    "tomshardware.com",
    "tweaktown.com",
    "notebookcheck.net",
    "guru3d.com",
    "hardwareluxx.de",
    "computerbase.de",
    "pcgameshardware.de",
    "eurogamer.net",
    "gamersnexus.net",
    "pcgamer.com",
    "techspot.com",
    "kitguru.net",
    "hwcooling.net",
    "babeltechreviews.com",
]

GPT_SYSTEM_PROMPT = (
    "You extract FPS values from gaming benchmark text.\n\n"
    "RULES:\n"
    "1. When an exact FPS number is given (e.g. '87 FPS'), use that number.\n"
    "2. When a range is given (e.g. '60-80 FPS'), use the AVERAGE (70).\n"
    "3. When a lower bound is given (e.g. 'over 120 FPS', 'above 90 FPS'), "
    "use that lower bound as conservative estimate (120, 90).\n"
    "4. When an upper bound is given (e.g. 'up to 150 FPS'), use 90% of it (135).\n"
    "5. When approximate values are given (e.g. 'around 100 FPS', 'roughly 80 FPS'), "
    "use that value directly (100, 80).\n"
    "6. Return null ONLY when no numeric information exists for that resolution "
    "(e.g. 'playable', 'smooth', 'good performance' without numbers).\n\n"
    "For confidence:\n"
    "- 'high': Multiple sources with exact numbers\n"
    "- 'medium': One exact number OR multiple approximate/bounded values\n"
    "- 'low': Only vague descriptions without numbers\n\n"
    "Do not invent values. If truly nothing is given, return null."
)

GPT_JSON_SCHEMA = {
    "name": "fps_benchmark_extraction",
    "schema": {
        "type": "object",
        "properties": {
            "fps_1080p": {"type": ["integer", "null"]},
            "fps_1440p": {"type": ["integer", "null"]},
            "fps_4k": {"type": ["integer", "null"]},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "notes": {"type": "string"},
        },
        "required": ["fps_1080p", "fps_1440p", "fps_4k", "confidence", "notes"],
        "additionalProperties": False,
    },
    "strict": True,
}


# --- Pydantic Models ---

class SingleResearchRequest(BaseModel):
    gpu_name: str = Field(..., min_length=1, examples=["NVIDIA GEFORCE RTX 5070"])
    game_title: str = Field(..., min_length=1, examples=["Cyberpunk 2077"])


class FillGapsRequest(BaseModel):
    gpu_name: str = Field(..., min_length=1, examples=["NVIDIA GEFORCE RTX 5070"])


class ApproveAllRequest(BaseModel):
    confirm: bool = Field(..., description="Muss true sein um alle Eintraege zu genehmigen")


# --- Helpers ---

def _get_tavily_key() -> str:
    from app import TAVILY_API_KEY
    if not TAVILY_API_KEY:
        raise HTTPException(status_code=500, detail="TAVILY_API_KEY nicht konfiguriert")
    return TAVILY_API_KEY


def _get_openai_client() -> AsyncOpenAI:
    from app import OPENAI_API_KEY
    if not OPENAI_API_KEY:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY nicht konfiguriert")
    return AsyncOpenAI(api_key=OPENAI_API_KEY)


def _check_openai_rate_limit():
    """Prueft ob das taegliche OpenAI-Limit erreicht ist. Wirft HTTP 429 bei Ueberschreitung."""
    from app import DAILY_OPENAI_LIMIT
    usage = _read_json(USAGE_DB)
    today = date.today().isoformat()

    if usage.get("date") != today:
        usage = {"date": today, "openai_calls": 0}
        _write_json(USAGE_DB, usage)

    if usage["openai_calls"] >= DAILY_OPENAI_LIMIT:
        raise HTTPException(
            status_code=429,
            detail=f"Taegliches OpenAI-Limit erreicht ({DAILY_OPENAI_LIMIT} Calls/Tag). Limit via DAILY_OPENAI_LIMIT in .env anpassbar.",
        )


def _increment_openai_usage():
    """Erhoeht den OpenAI-Call-Counter fuer heute."""
    usage = _read_json(USAGE_DB)
    today = date.today().isoformat()
    if usage.get("date") != today:
        usage = {"date": today, "openai_calls": 0}
    usage["openai_calls"] += 1
    _write_json(USAGE_DB, usage)


def _validate_hardware_and_game(gpu_name: str, game_title: str):
    hw_db = _read_json(HARDWARE_DB)
    games_db = _read_json(GAMES_DB)

    if gpu_name.upper() not in hw_db["gpus"]:
        raise HTTPException(status_code=404, detail=f"GPU '{gpu_name}' nicht in hardware_db gefunden")
    if game_title.upper() not in games_db["games"]:
        raise HTTPException(status_code=404, detail=f"Spiel '{game_title}' nicht in games_db gefunden")


_NOISE_WORDS = {
    "nvidia", "geforce", "amd", "intel", "radeon", "ryzen", "core",
    "gb", "oc", "edition", "gaming", "super", "ti", "xt", "desktop",
    "processor", "cpu", "gpu",
}


def _extract_significant_tokens(hardware_name: str) -> list[str]:
    """Extrahiert signifikante Modell-Tokens aus einem Hardware-Namen.

    Entfernt Hersteller-Praefixe und generische Suffixe.
    z.B. 'NVIDIA GEFORCE RTX 5070' → ['rtx', '5070']
         'AMD Ryzen 7 9700X'       → ['7', '9700x']
    """
    tokens = hardware_name.lower().split()
    return [t for t in tokens if t not in _NOISE_WORDS]


def _check_relevance(sources: list[dict], gpu_name: str) -> tuple[bool, int]:
    """Mindestens 2 Quellen muessen signifikante Modellnummern in Titel oder URL enthalten."""
    gpu_tokens = _extract_significant_tokens(gpu_name)

    logger.info("Relevanz-Check: Suche nach Tokens %s in %d Quellen", gpu_tokens, len(sources))

    relevant_count = 0
    for src in sources:
        title = src.get("title", "").lower()
        url = src.get("url", "").lower()
        text = f"{title} {url}"
        matched = [t for t in gpu_tokens if t in text]
        logger.info("  - '%s': matches=%s", title[:60], matched)
        if matched:
            relevant_count += 1

    logger.info("Relevanz-Ergebnis: %d/%d Quellen relevant", relevant_count, len(sources))
    return relevant_count >= 2, relevant_count


def _extract_gpu_variant_tokens(gpu_name: str) -> tuple[list[str], list[str]]:
    """Gibt (required_tokens, forbidden_tokens) zurueck.

    z.B. 'NVIDIA GEFORCE RTX 4070' → (['4070'], ['4070 ti', '4070 super', ...])
         'NVIDIA GEFORCE RTX 4070 TI' → (['4070', 'ti'], ['4070 ti super', '4070 super'])
    """
    name_lower = gpu_name.lower()

    model_numbers = re.findall(r"\d{4}", name_lower)
    base_number = model_numbers[0] if model_numbers else ""

    has_ti = "ti" in name_lower.split()
    has_super = "super" in name_lower.split()

    required = [base_number] if base_number else []
    forbidden: list[str] = []

    if base_number and not has_ti and not has_super:
        forbidden = [
            f"{base_number} ti",
            f"{base_number} super",
            f"{base_number} ti super",
            f"{base_number}ti",
            f"{base_number}super",
        ]

    if has_ti and not has_super:
        forbidden = [f"{base_number} ti super", f"{base_number} super"]

    return required, forbidden


def _check_gpu_variant_sources(
    sources: list[dict],
    gpu_name: str,
    max_wrong_variant_ratio: float = 0.5,
) -> tuple[bool, str]:
    """Prueft ob zu viele Quellen eine falsche GPU-Variante beschreiben."""
    required_tokens, forbidden_tokens = _extract_gpu_variant_tokens(gpu_name)

    if not forbidden_tokens:
        return True, ""

    _, forbidden_for_log = _extract_gpu_variant_tokens(gpu_name)
    logger.info("GPU-Varianten-Check fuer [%s]: forbidden=%s", gpu_name, forbidden_for_log)

    wrong_variant_count = 0
    for source in sources:
        title_url = (source.get("title", "") + " " + source.get("url", "")).lower()
        for forbidden in forbidden_tokens:
            if forbidden in title_url:
                wrong_variant_count += 1
                logger.warning(
                    "Falsche GPU-Variante in Quelle: '%s' enthaelt '%s' (gesucht: %s)",
                    source.get("title", "")[:60], forbidden, gpu_name,
                )
                break

    ratio = wrong_variant_count / len(sources) if sources else 0
    if ratio > max_wrong_variant_ratio:
        return False, (
            f"{wrong_variant_count}/{len(sources)} Quellen beschreiben falsche "
            f"GPU-Variante (erlaubt: max {int(max_wrong_variant_ratio * 100)}%)"
        )

    return True, ""


def _extract_relevant_excerpt(content: str, game_title: str, max_length: int = 5000) -> str:
    """Extrahiert den relevantesten Teil des Artikels — rund um FPS/Game-Mentions."""
    if len(content) <= max_length:
        return content

    keywords = [game_title.lower(), "fps", "1080p", "1440p", "4k", "average"]
    content_lower = content.lower()

    positions = [content_lower.find(kw) for kw in keywords]
    positions = [p for p in positions if p != -1]

    if not positions:
        return content[:max_length]

    start = max(0, min(positions) - 500)
    return content[start:start + max_length]


def _sanity_check_nullable(fps_1080p: int | None, fps_1440p: int | None, fps_4k: int | None) -> tuple[bool, bool]:
    """Sanity- und Range-Check mit nullable FPS-Werten.

    Returns: (range_ok, sanity_ok)
    - Range: alle nicht-null Werte muessen zwischen 1-1000 liegen
    - Sanity: wo zwei benachbarte Werte vorhanden sind, muss die hoehere Aufloesung kleiner sein
    """
    values = {"1080p": fps_1080p, "1440p": fps_1440p, "4k": fps_4k}
    present = {k: v for k, v in values.items() if v is not None}

    # Range-Check
    range_ok = all(1 <= v <= 1000 for v in present.values())

    # Sanity-Check (nur auf vorhandene Paare)
    sanity_ok = True
    if fps_1080p is not None and fps_1440p is not None and fps_1440p >= fps_1080p:
        sanity_ok = False
    if fps_1440p is not None and fps_4k is not None and fps_4k >= fps_1440p:
        sanity_ok = False
    if fps_1080p is not None and fps_4k is not None and fps_4k >= fps_1080p:
        sanity_ok = False

    return range_ok, sanity_ok


# Plausibilitaets-Grenzen nach Spiel-Kategorie
ESPORTS_MIN_FPS_1080P = 200
CPU_HEAVY_MAX_FPS_1080P = 250
STANDARD_MAX_FPS_1080P = 300


def _check_plausibility(
    fps_1080p: int | None,
    game_category: str,
) -> tuple[bool, str]:
    """Prueft ob die FPS-Werte fuer die Spiel-Kategorie plausibel sind."""
    if fps_1080p is None:
        return True, ""

    if game_category == "esports" and fps_1080p < ESPORTS_MIN_FPS_1080P:
        return False, (
            f"Esports-Titel mit {fps_1080p} FPS bei 1080p unplausibel "
            f"(Minimum: {ESPORTS_MIN_FPS_1080P})"
        )

    if game_category == "cpu_heavy" and fps_1080p > CPU_HEAVY_MAX_FPS_1080P:
        return False, (
            f"CPU-lastiger Titel mit {fps_1080p} FPS bei 1080p unplausibel "
            f"(Maximum: {CPU_HEAVY_MAX_FPS_1080P})"
        )

    if game_category == "standard" and fps_1080p > STANDARD_MAX_FPS_1080P:
        return False, (
            f"Standard-Titel mit {fps_1080p} FPS bei 1080p unplausibel "
            f"(Maximum: {STANDARD_MAX_FPS_1080P})"
        )

    return True, ""


def _build_tavily_query(gpu_name: str, game_title: str) -> str:
    """Baut einen optimierten Tavily-Query mit Ausschluss-Operatoren fuer falsche GPU-Varianten."""
    _, forbidden_tokens = _extract_gpu_variant_tokens(gpu_name)

    base_query = (
        f"{gpu_name} {game_title} benchmark FPS average "
        f"1080p 1440p 4K performance review"
    )

    exclusions = " ".join([f'-"{token}"' for token in forbidden_tokens])

    if exclusions:
        return f"{base_query} {exclusions}"
    return base_query


async def _research_single_internal(
    gpu_name: str, game_title: str
) -> dict:
    """Zweistufiger Research-Flow: Tavily → GPT-5 Nano.

    Gibt immer ein dict mit 'entry' (Ergebnis oder None) und 'diagnostics' zurueck.
    """
    combo = f"{gpu_name} + {game_title}"
    tavily_key = _get_tavily_key()

    checks: dict = {
        "tavily_response_received": False,
        "relevance_check_ok": False,
        "relevance_match_count": 0,
        "openai_response_received": False,
        "json_parse_ok": False,
        "confidence_ok": False,
        "confidence_value": None,
        "range_check_ok": False,
        "sanity_check_ok": False,
        "gpu_variant_check_ok": False,
        "plausibility_check_ok": False,
        "game_category": None,
    }
    raw_answer: str = ""
    combined_content: str = ""
    tavily_sources_with_content: int = 0
    source_domains: list[str] = []
    openai_raw_response: str = ""
    openai_token_usage: dict | None = None
    parsed_values: dict | None = None
    sources: list[dict] = []

    def _fail(reason: str) -> dict:
        logger.warning("Research VERWORFEN [%s]: %s | checks=%s", combo, reason, checks)
        return {
            "entry": None,
            "diagnostics": {
                "checks": checks,
                "raw_tavily_answer": raw_answer,
                "tavily_content_length": len(combined_content),
                "tavily_sources_with_content": tavily_sources_with_content,
                "content_extraction_method": "keyword_based",
                "content_sample": combined_content[:300],
                "source_domains": source_domains,
                "openai_raw_response": openai_raw_response,
                "openai_token_usage": openai_token_usage,
                "parsed_values": parsed_values,
                "sources": sources,
            },
        }

    # ===== Stufe 1: Tavily =====
    query = _build_tavily_query(gpu_name, game_title)
    logger.info("Tavily-Query fuer [%s]: %s", combo, query)

    tavily_base_params = {
        "api_key": tavily_key,
        "query": query,
        "search_depth": "advanced",
        "include_answer": True,
        "include_raw_content": True,
        "max_results": 5,
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Erster Call mit Domain-Whitelist
        resp = await client.post(
            TAVILY_SEARCH_URL,
            json={**tavily_base_params, "include_domains": BENCHMARK_DOMAINS},
        )
        resp.raise_for_status()
        tavily_data = resp.json()

        # Fallback: wenn Whitelist zu wenige Quellen liefert, breit nachsuchen
        whitelist_count = len(tavily_data.get("results", []))
        if whitelist_count < 3:
            logger.warning(
                "Whitelist lieferte nur %d Quellen fuer [%s], lade zusaetzlich breit...",
                whitelist_count, combo,
            )
            resp_broad = await client.post(TAVILY_SEARCH_URL, json=tavily_base_params)
            resp_broad.raise_for_status()
            broad_data = resp_broad.json()

            # Ergebnisse mergen (Whitelist zuerst), Duplikate via URL entfernen
            seen_urls = {r["url"] for r in tavily_data.get("results", [])}
            for r in broad_data.get("results", []):
                if r["url"] not in seen_urls:
                    tavily_data["results"].append(r)
                    seen_urls.add(r["url"])

            # Answer vom breiteren Call nutzen falls der Whitelist-Call keinen hatte
            if not tavily_data.get("answer") and broad_data.get("answer"):
                tavily_data["answer"] = broad_data["answer"]

    checks["tavily_response_received"] = True

    sources = [
        {"title": r.get("title", ""), "url": r.get("url", ""), "score": r.get("score", 0)}
        for r in tavily_data.get("results", [])
    ]

    source_domains = [urlparse(s["url"]).netloc for s in sources]
    logger.info("Quellen-Domains fuer [%s]: %s", combo, source_domains)

    raw_answer = tavily_data.get("answer", "")
    logger.info("Tavily-Antwort fuer [%s]:\n%s", combo, raw_answer)

    # Raw content der Top-Quellen sammeln (keyword-basierte Extraktion)
    raw_contents = []
    for r in tavily_data.get("results", []):
        content = r.get("raw_content") or r.get("content", "")
        if content:
            excerpt = _extract_relevant_excerpt(content, game_title)
            raw_contents.append(f"Source: {r.get('title', '')}\n{excerpt}")

    combined_content = "\n\n---\n\n".join(raw_contents)
    tavily_sources_with_content = len(raw_contents)
    logger.info("Gesammelter Content fuer [%s]: %d Zeichen aus %d Quellen (keyword-basiert)", combo, len(combined_content), tavily_sources_with_content)
    logger.info("Content-Preview fuer [%s]:\n%s...", combo, combined_content[:500])

    if not combined_content:
        logger.warning("Kein raw_content von Tavily fuer [%s] - Fallback auf answer-Feld", combo)
        combined_content = raw_answer

    # Relevanz-Check
    relevance_ok, relevance_count = _check_relevance(sources, gpu_name)
    checks["relevance_check_ok"] = relevance_ok
    checks["relevance_match_count"] = relevance_count
    if not relevance_ok:
        return _fail(f"Relevanz-Check fehlgeschlagen ({relevance_count}/2 Quellen)")

    # GPU-Varianten-Check
    variant_ok, variant_reason = _check_gpu_variant_sources(sources, gpu_name)
    checks["gpu_variant_check_ok"] = variant_ok
    if not variant_ok:
        return _fail(f"GPU-Varianten-Check: {variant_reason}")

    # ===== Stufe 2: GPT-5 Nano =====
    _check_openai_rate_limit()

    openai_client = _get_openai_client()

    user_prompt = (
        f"GPU: {gpu_name}\n"
        f"Game: {game_title}\n\n"
        f"=== TAVILY SUMMARY (primary source, often contains aggregated FPS numbers) ===\n"
        f"{raw_answer}\n\n"
        f"=== FULL ARTICLE EXCERPTS (use for verification and additional data) ===\n"
        f"{combined_content}\n\n"
        f"Extract FPS values. Prioritize numbers from the Tavily Summary if present, "
        f"then cross-reference with article excerpts. If numbers appear in either source, "
        f"use them — they come from benchmark articles."
    )

    try:
        completion = await openai_client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {"role": "system", "content": GPT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": GPT_JSON_SCHEMA,
            },
        )
        _increment_openai_usage()

        openai_raw_response = completion.choices[0].message.content or ""
        if completion.usage:
            openai_token_usage = {
                "input": completion.usage.prompt_tokens,
                "output": completion.usage.completion_tokens,
            }
        checks["openai_response_received"] = True

        logger.info("GPT-5 Nano Antwort fuer [%s]:\n%s", combo, openai_raw_response)
        if openai_token_usage:
            logger.info("Token-Usage fuer [%s]: %s", combo, openai_token_usage)

    except Exception as e:
        logger.error("OpenAI-Aufruf fehlgeschlagen fuer [%s]: %s", combo, e)
        return _fail(f"OpenAI-Aufruf fehlgeschlagen: {e}")

    # JSON parsen
    try:
        parsed = json.loads(openai_raw_response)
        checks["json_parse_ok"] = True
    except (json.JSONDecodeError, TypeError):
        logger.warning("OpenAI-Antwort nicht als JSON parsbar fuer [%s]: %s", combo, openai_raw_response)
        return _fail("JSON-Parse der OpenAI-Antwort fehlgeschlagen")

    # Werte extrahieren (nullable)
    fps_1080p = parsed.get("fps_1080p")
    fps_1440p = parsed.get("fps_1440p")
    fps_4k = parsed.get("fps_4k")
    confidence = parsed.get("confidence", "low")

    # Integer-Konvertierung fuer nicht-null Werte
    try:
        if fps_1080p is not None:
            fps_1080p = int(fps_1080p)
        if fps_1440p is not None:
            fps_1440p = int(fps_1440p)
        if fps_4k is not None:
            fps_4k = int(fps_4k)
    except (ValueError, TypeError):
        parsed_values = {"fps_1080p": parsed.get("fps_1080p"), "fps_1440p": parsed.get("fps_1440p"), "fps_4k": parsed.get("fps_4k"), "confidence": confidence}
        return _fail("FPS-Werte nicht als Integer parsbar")

    parsed_values = {"fps_1080p": fps_1080p, "fps_1440p": fps_1440p, "fps_4k": fps_4k, "confidence": confidence}

    # Mindestens ein FPS-Wert muss vorhanden sein
    if fps_1080p is None and fps_1440p is None and fps_4k is None:
        return _fail("Kein einziger FPS-Wert vorhanden")

    # Confidence-Check
    checks["confidence_value"] = confidence
    checks["confidence_ok"] = confidence in ("high", "medium")
    if not checks["confidence_ok"]:
        return _fail(f"Confidence '{confidence}' zu niedrig")

    # Range- und Sanity-Check (nullable)
    range_ok, sanity_ok = _sanity_check_nullable(fps_1080p, fps_1440p, fps_4k)
    checks["range_check_ok"] = range_ok
    checks["sanity_check_ok"] = sanity_ok

    if not range_ok:
        return _fail(f"FPS ausserhalb Range 1-1000: 1080p={fps_1080p}, 1440p={fps_1440p}, 4k={fps_4k}")

    if not sanity_ok:
        return _fail(f"Sanity-Check: 4k({fps_4k}) < 1440p({fps_1440p}) < 1080p({fps_1080p}) verletzt")

    # Plausibilitaets-Check (Kategorie-basiert)
    games_data = _read_json(GAMES_DB)
    game_entry = games_data.get("games", {}).get(game_title.upper())
    game_category = game_entry.get("category", "standard") if game_entry else "standard"

    logger.info("Plausibilitaets-Check fuer [%s]: Kategorie=%s, fps_1080p=%s", combo, game_category, fps_1080p)

    plausibility_ok, plausibility_reason = _check_plausibility(fps_1080p, game_category)
    checks["plausibility_check_ok"] = plausibility_ok
    checks["game_category"] = game_category
    if not plausibility_ok:
        return _fail(f"Plausibilitaets-Check: {plausibility_reason}")

    logger.info("Research OK [%s]: alle Checks bestanden | %s", combo, checks)

    entry = {
        "id": str(uuid.uuid4()),
        "gpu_name": gpu_name,
        "game_title": game_title,
        "fps_1080p": fps_1080p,
        "fps_1440p": fps_1440p,
        "fps_4k": fps_4k,
        "confidence": confidence,
        "sources": sources,
        "researched_at": datetime.now(timezone.utc).isoformat(),
    }

    return {
        "entry": entry,
        "diagnostics": {
            "checks": checks,
            "raw_tavily_answer": raw_answer,
            "tavily_content_length": len(combined_content),
            "tavily_sources_with_content": tavily_sources_with_content,
            "content_extraction_method": "keyword_based",
            "content_sample": combined_content[:300],
            "source_domains": source_domains,
            "openai_raw_response": openai_raw_response,
            "openai_token_usage": openai_token_usage,
            "parsed_values": parsed_values,
            "sources": sources,
        },
    }


# --- Endpoints ---

@router.post("/research/single")
async def research_single(req: SingleResearchRequest, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    _validate_hardware_and_game(req.gpu_name, req.game_title)

    result = await _research_single_internal(req.gpu_name, req.game_title)
    entry = result["entry"]
    diag = result["diagnostics"]

    if entry is None:
        return {
            "status": "verworfen",
            "gpu_name": req.gpu_name,
            "game_title": req.game_title,
            **diag,
        }

    # In pending speichern
    pending_db = _read_json(PENDING_DB)
    pending_db["pending"].append(entry)
    _write_json(PENDING_DB, pending_db)

    return {"status": "pending", "entry": entry, **diag}


@router.post("/research/fill-gaps")
async def research_fill_gaps(req: FillGapsRequest, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)

    hw_db = _read_json(HARDWARE_DB)
    if req.gpu_name.upper() not in hw_db["gpus"]:
        raise HTTPException(status_code=404, detail=f"GPU '{req.gpu_name}' nicht in hardware_db gefunden")

    games_db = _read_json(GAMES_DB)
    bm_db = _read_json(BENCHMARKS_DB)

    # Existierende Kombinationen sammeln (gpu+game als Set)
    existing = set()
    for bm in bm_db["benchmarks"]:
        key = (bm["gpu_name"].upper(), bm["game_title"].upper())
        existing.add(key)

    # Auch pending pruefen
    pending_db = _read_json(PENDING_DB)
    for entry in pending_db["pending"]:
        key = (entry["gpu_name"].upper(), entry["game_title"].upper())
        existing.add(key)

    # Fehlende Spiele finden
    missing_games = []
    for game_key in games_db["games"]:
        combo = (req.gpu_name.upper(), game_key.upper())
        if combo not in existing:
            missing_games.append(game_key)

    processed = 0
    success = 0
    failed = 0

    for game_title in missing_games:
        processed += 1
        try:
            result = await _research_single_internal(req.gpu_name, game_title)
            if result["entry"]:
                pending_db = _read_json(PENDING_DB)
                pending_db["pending"].append(result["entry"])
                _write_json(PENDING_DB, pending_db)
                success += 1
            else:
                failed += 1
        except HTTPException:
            # Rate-Limit erreicht — sofort abbrechen
            break
        except Exception as e:
            logger.error("Fehler bei Research fuer %s: %s", game_title, e)
            failed += 1

    pending_db = _read_json(PENDING_DB)
    return {
        "processed_games": processed,
        "successfully_researched": success,
        "failed": failed,
        "pending_queue_size": len(pending_db["pending"]),
    }


# --- Review Endpoints ---

@router.get("/pending")
def list_pending(x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)
    db = _read_json(PENDING_DB)
    return {"pending": db["pending"], "count": len(db["pending"])}


def _approve_entry(entry: dict, bm_db: dict):
    """Schreibt einen Pending-Eintrag als Benchmark-Eintraege (nur nicht-null FPS)."""
    for resolution, fps_key in [("1080p", "fps_1080p"), ("1440p", "fps_1440p"), ("4k", "fps_4k")]:
        fps_val = entry.get(fps_key)
        if fps_val is None:
            continue
        bm_db["benchmarks"].append({
            "gpu_name": entry["gpu_name"],
            "game_title": entry["game_title"],
            "resolution": resolution,
            "fps": fps_val,
            "source_url": entry["sources"][0]["url"] if entry.get("sources") else "",
            "approved_at": datetime.now(timezone.utc).isoformat(),
        })


@router.post("/pending/{entry_id}/approve")
def approve_pending(entry_id: str, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)

    pending_db = _read_json(PENDING_DB)
    entry = None
    for e in pending_db["pending"]:
        if e["id"] == entry_id:
            entry = e
            break

    if entry is None:
        raise HTTPException(status_code=404, detail=f"Pending-Eintrag '{entry_id}' nicht gefunden")

    bm_db = _read_json(BENCHMARKS_DB)
    _approve_entry(entry, bm_db)
    _write_json(BENCHMARKS_DB, bm_db)

    pending_db["pending"] = [e for e in pending_db["pending"] if e["id"] != entry_id]
    _write_json(PENDING_DB, pending_db)

    return {"status": "approved", "entry_id": entry_id, "game_title": entry["game_title"]}


@router.post("/pending/{entry_id}/reject")
def reject_pending(entry_id: str, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)

    pending_db = _read_json(PENDING_DB)
    found = any(e["id"] == entry_id for e in pending_db["pending"])

    if not found:
        raise HTTPException(status_code=404, detail=f"Pending-Eintrag '{entry_id}' nicht gefunden")

    pending_db["pending"] = [e for e in pending_db["pending"] if e["id"] != entry_id]
    _write_json(PENDING_DB, pending_db)

    return {"status": "rejected", "entry_id": entry_id}


@router.post("/pending/approve-all")
def approve_all_pending(req: ApproveAllRequest, x_admin_key: Annotated[str, Header()]):
    verify_admin_key(x_admin_key)

    if not req.confirm:
        raise HTTPException(status_code=400, detail="'confirm' muss true sein")

    pending_db = _read_json(PENDING_DB)
    if not pending_db["pending"]:
        return {"status": "ok", "approved": 0}

    bm_db = _read_json(BENCHMARKS_DB)
    count = 0

    for entry in pending_db["pending"]:
        _approve_entry(entry, bm_db)
        count += 1

    _write_json(BENCHMARKS_DB, bm_db)
    pending_db["pending"] = []
    _write_json(PENDING_DB, pending_db)

    return {"status": "ok", "approved": count}
