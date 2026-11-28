"""
FutureEval forecasting bot.

Built on the official Metaculus template (github.com/Metaculus/metac-bot-template)
and the forecasting-tools framework. This file replaces the template's main.py;
everything else in the template repository stays as it is.

What this bot adds on top of the template, and the published finding behind each
choice (Metaculus FutureEval analyses and bot-maker surveys, 2025-2026):

  1. Ensemble of several models at high reasoning effort, median-aggregated.
     (High-reasoning variants beat their standard twins in every paired
     comparison; most prize winners aggregate several forecasts.)
  2. Two or more independent research sources per question.
     (Number of research sources correlated with tournament score.)
  3. Explicit base rates and status-quo weighting in every prompt.
     (Winners who computed base rates scored higher.)
  4. Probability caps on the final forecast.
     (Capping was the strongest differentiator among winners: one confident
     miss can erase a season of gains.)
  5. Guards against the costly mistakes winners reported: treating an open
     question as resolved, stale news, unit mix-ups, and skipped questions.
  6. Simple, single-pass prompts. No personas, no stacking.
     (Bot makers' most repeated advice: simplicity beats complexity.)

Rules of the tournament this bot follows: no human in the loop, one bot per
person, and a comment with the bot's reasoning on every forecast.
"""

import argparse
import asyncio
import json
import logging
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Literal

import dotenv

# Runtime helpers that ship with the template repository.
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    AskNewsSearcher,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOption,
    PredictedOptionList,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    BinaryPrediction,
    clean_indents,
    structure_output,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


# =============================================================================
#  SETTINGS YOU CAN CHANGE
# =============================================================================

# Cost/strength profile. Change this one word to switch.
#   "economy"  - cheapest models, about 5 forecasts per question
#   "balanced" - mid-tier models, two search passes
#   "full"     - flagship models, two search passes
# Can also be set without editing this file through an environment variable
# (or GitHub repository variable) called BOT_PROFILE.
DEFAULT_PROFILE = "economy"

# Which tournaments the scheduled run forecasts on.
#   MiniBench: a new $1,000 round every two weeks; the place to practise and tune.
#   Seasonal:  the main $50,000 tournament. Off until the bot has been checked on
#              MiniBench; switch to True at the start of a season.
RUN_MINIBENCH = True
RUN_SEASONAL_TOURNAMENT = False

# The Metaculus Cup is a tournament for humans: bots cannot win prizes there.
# The template schedules a run on it every two days; this keeps that run from
# spending credits. Set to True only to benchmark the bot against humans.
RUN_METACULUS_CUP = False

# Final binary forecasts are kept inside this range.
BINARY_MIN = 0.02
BINARY_MAX = 0.98

# Every multiple-choice option keeps at least this much probability.
MC_MIN_OPTION_PROB = 0.01

# If the OpenRouter key has less than this many dollars left, the bot drops to
# the "economy" profile on its own so it keeps forecasting instead of failing.
LOW_CREDIT_USD = 8.0

# Percentiles the models are asked for on numeric questions.
NUMERIC_PERCENTILES = [2.5, 5, 10, 20, 40, 50, 60, 80, 90, 95, 97.5]


# =============================================================================
#  MODELS
# =============================================================================
# Each family lists OpenRouter model ids in order of preference. At start-up
# the bot reads OpenRouter's public model list and uses the first id that
# exists, so a retired model does not stop the bot. Update these lists
# deliberately at the start of a season; newer is not automatically better.

MODEL_FAMILIES: dict[str, list[str]] = {
    "openai_flagship": ["openai/gpt-6.1-sol", "openai/gpt-6-sol"],
    "openai_mid": ["openai/gpt-6.1-terra", "openai/gpt-6.1-sol", "openai/gpt-6-sol"],
    "openai_small": ["openai/gpt-6-luna"],
    "anthropic_flagship": ["anthropic/claude-opus-5.5", "anthropic/claude-sonnet-5.5"],
    "anthropic_mid": ["anthropic/claude-sonnet-5.5"],
    "anthropic_small": ["anthropic/claude-haiku-5.5"],
    "google_flagship": ["google/gemini-4-argon"],
    # Models that cost nothing on OpenRouter (ids ending in ":free"). Free capacity
    # comes and goes, so each family ends with OpenRouter's own free router.
    "free_a": ["baidu/ernie-5.5-flash-preview:free", "openrouter/free"],
    "free_b": [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "openrouter/free",
    ],
    "free_c": [
        "particle-ai/particle-1:free",
        "google/gemma-4-31b-it:free",
        "openrouter/free",
    ],
    "free_router": ["openrouter/free"],
}

# (family, reasoning effort). Effort None means "provider default".
ForecasterSlot = tuple[str, str | None]

PROFILES: dict[str, dict[str, Any]] = {
    "economy": {
        "forecasters": [
            ("openai_small", "high"),
            ("anthropic_small", "high"),
            ("openai_small", "high"),
            ("anthropic_small", "high"),
            ("openai_small", "high"),
        ],
        "search": ("openai_small", "low"),
        "second_search": False,
        "agent_rounds": 1,
    },
    "balanced": {
        "forecasters": [
            ("openai_mid", "high"),
            ("anthropic_mid", "high"),
            ("openai_mid", "high"),
            ("openai_small", "high"),
            ("anthropic_small", "high"),
        ],
        "search": ("openai_mid", "low"),
        "second_search": True,
        "agent_rounds": 2,
    },
    "full": {
        "forecasters": [
            ("openai_flagship", "high"),
            ("anthropic_flagship", "high"),
            ("google_flagship", None),
            ("openai_flagship", "high"),
            ("anthropic_mid", "high"),
        ],
        "search": ("openai_flagship", "low"),
        "second_search": True,
        "agent_rounds": 3,
    },
}

# The "free" profile spends nothing: free models only, and news headlines from
# public RSS feeds instead of paid web search. The bot switches to it by itself
# when the OpenRouter account has no credit. OpenRouter allows 50 free requests
# a day (1,000 a day for good once $10 of credit has ever been bought) and 20 a
# minute, so this profile is frugal: 3 forecasts and 1 research-agent call per question.
PROFILES["free"] = {
    "forecasters": [("free_a", None), ("free_b", None), ("free_c", None)],
    "search": None,
    "second_search": False,
    "agent_rounds": 1,
    "review": False,
    "fallbacks": ["free_router"],
    "utility": "free_a",
    "max_tokens": 8_000,
    "tries": 1,
}

# Free profile only: questions forecast per run, and seconds between model calls
# (keeps the bot under the 20-requests-a-minute limit).
FREE_MAX_QUESTIONS_PER_RUN = 6
FREE_TEST_QUESTIONS = 3
FREE_SECONDS_BETWEEN_CALLS = 3.5

# Tried, in this order, when a forecaster's own model fails on a call.
FALLBACK_FAMILIES = ["openai_small", "anthropic_small", "openai_mid"]

# Tried, in this order, when the profile's web-search model cannot search.
SEARCH_FALLBACK_FAMILIES = ["openai_mid", "openai_flagship"]

# Parser and summarizer (cheap, low effort).
UTILITY_FAMILY = "openai_small"

FORECASTER_TIMEOUT_S = 480
FORECASTER_MAX_TOKENS = 48_000
SEARCH_TIMEOUT_S = 360
SEARCH_MAX_TOKENS = 16_000
SEARCH_MAX_RESULTS = 12

# Research agent: after the first briefing a cheap model reads it, names what is
# still missing, and the bot searches again for exactly that. Each round costs
# one cheap call plus up to AGENT_MAX_FOLLOWUPS web searches per question.
# Set AGENT_ROUNDS=0 in the environment to switch the agent off.
AGENT_MAX_FOLLOWUPS = 2


# =============================================================================
#  OPENROUTER HELPERS
# =============================================================================


def fetch_openrouter_model_ids(timeout: int = 20) -> set[str] | None:
    """Ids of every model OpenRouter currently serves, or None if unreachable."""
    try:
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/models",
            headers={"User-Agent": "futureeval-bot"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        ids = {
            item["id"]
            for item in payload.get("data", [])
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        }
        return ids or None
    except Exception as error:  # network trouble must never stop the bot
        logger.warning(f"Could not read the OpenRouter model list: {error}")
        return None


def fetch_openrouter_credit_remaining(timeout: int = 20) -> float | None:
    """Dollars left on the OpenRouter key, or None if unknown or uncapped."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    try:
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/auth/key",
            headers={
                "Authorization": f"Bearer {key}",
                "User-Agent": "futureeval-bot",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        remaining = payload.get("data", {}).get("limit_remaining")
        return float(remaining) if remaining is not None else None
    except Exception as error:
        logger.warning(f"Could not read the OpenRouter credit balance: {error}")
        return None


def openrouter_account_has_credit(model_id: str, timeout: int = 30) -> bool | None:
    """One-token probe: False when OpenRouter says the account has no credit.

    The key's own limit says nothing about the account balance, so the only
    reliable check is a real (near-free) call. None means "could not tell".
    """
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        return None
    body = json.dumps(
        {
            "model": model_id.removeprefix("openrouter/"),
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 16,
        }
    ).encode("utf-8")
    try:
        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "futureeval-bot",
            },
        )
        with urllib.request.urlopen(request, timeout=timeout):
            return True
    except urllib.error.HTTPError as error:
        if error.code == 402:
            return False
        if error.code == 401:
            raise SystemExit(
                "❌  OpenRouter rejected OPENROUTER_API_KEY (401). "
                "Update the repository secret with a valid key."
            )
        logger.warning(f"Credit probe returned HTTP {error.code}; carrying on.")
        return None
    except Exception as error:
        logger.warning(f"Credit probe failed ({error}); carrying on.")
        return None


# =============================================================================
#  FREE NEWS SEARCH (no key, no cost)
# =============================================================================

NEWS_FEEDS = [
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en",
    "https://www.bing.com/news/search?q={query}&format=rss",
]


def news_query(text: str, max_words: int = 14) -> str:
    """A question or follow-up turned into a short search-engine query."""
    cleaned = re.sub(r"[?\"“”()\[\]]", " ", text or "")
    cleaned = re.sub(
        r"^\s*(will|what|which|who|when|how many|how much|how|is|are|does|do|did)\s+",
        "",
        cleaned.strip(),
        flags=re.IGNORECASE,
    )
    return " ".join(cleaned.split()[:max_words])


def parse_news_feed(xml_text: str) -> list[dict[str, str]]:
    """Items of an RSS feed as {date, source, title, summary}; [] if unreadable."""
    import xml.etree.ElementTree as ElementTree
    from email.utils import parsedate_to_datetime

    try:
        root = ElementTree.fromstring(xml_text)
    except ElementTree.ParseError:
        return []
    items: list[dict[str, str]] = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        date = ""
        try:
            date = parsedate_to_datetime(item.findtext("pubDate") or "").strftime(
                "%Y-%m-%d"
            )
        except Exception:
            pass
        source = ""
        for child in item:
            if child.tag.split("}")[-1].lower() == "source" and (child.text or "").strip():
                source = child.text.strip()
        summary = re.sub(r"<[^>]+>", " ", item.findtext("description") or "")
        summary = " ".join(summary.replace("&nbsp;", " ").split())
        squeeze = lambda value: re.sub(r"[^a-z0-9]+", "", value.lower())  # noqa: E731
        if squeeze(summary).startswith(squeeze(title)[:30]):
            summary = ""  # Google repeats the headline here
        items.append(
            {"date": date, "source": source, "title": title, "summary": summary[:240]}
        )
    return items


def keyless_news_search(query: str, max_items: int = 12, timeout: int = 20) -> str:
    """Recent headlines for the query from public RSS feeds, newest first ('' if none)."""
    import urllib.parse

    quoted = urllib.parse.quote_plus(news_query(query))
    if not quoted:
        return ""
    found: dict[str, dict[str, str]] = {}
    for feed in NEWS_FEEDS:
        try:
            request = urllib.request.Request(
                feed.format(query=quoted),
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; futureeval-bot)",
                    "Accept-Language": "en-US,en;q=0.8",
                },
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8", errors="replace")
        except Exception as error:
            logger.warning(f"News feed {feed.split('/')[2]} failed: {error}")
            continue
        for item in parse_news_feed(text):
            found.setdefault(item["title"].lower()[:80], item)
    items = sorted(found.values(), key=lambda item: item["date"], reverse=True)
    lines = []
    for item in items[:max_items]:
        line = f"- {item['date'] or 'undated'} | {item['source'] or 'unknown source'} | {item['title']}"
        if item["summary"]:
            line += f" — {item['summary']}"
        lines.append(line)
    return "\n".join(lines)


class ModelRoster:
    """Turns family names into ready-to-call models for the chosen profile."""

    def __init__(self, profile_name: str, available_ids: set[str] | None) -> None:
        if profile_name not in PROFILES:
            raise ValueError(
                f"Unknown profile '{profile_name}'. Use one of: {list(PROFILES)}"
            )
        self.profile_name = profile_name
        self.profile = PROFILES[profile_name]
        self.available_ids = available_ids

    def resolve(self, family: str) -> str | None:
        """First id of the family that OpenRouter serves (None if none do)."""
        candidates = MODEL_FAMILIES[family]
        if self.available_ids is None:
            return candidates[0]
        for candidate in candidates:
            if candidate in self.available_ids:
                return candidate
        logger.warning(
            f"No model of family '{family}' is on OpenRouter right now "
            f"(looked for {candidates})."
        )
        return None

    def make_llm(
        self,
        family: str,
        effort: str | None,
        *,
        timeout: int = FORECASTER_TIMEOUT_S,
        max_tokens: int = FORECASTER_MAX_TOKENS,
        allowed_tries: int = 2,
        **extra: Any,
    ) -> GeneralLlm | None:
        model_id = self.resolve(family)
        if model_id is None:
            return None
        # A profile may cap answer length and retries (the free one does).
        max_tokens = min(max_tokens, int(self.profile.get("max_tokens", max_tokens)))
        allowed_tries = min(allowed_tries, int(self.profile.get("tries", allowed_tries)))
        kwargs: dict[str, Any] = {
            "model": f"openrouter/{model_id}",
            "temperature": None,  # reasoning models: leave sampling to the provider
            "timeout": timeout,
            "allowed_tries": allowed_tries,
            "max_tokens": max_tokens,
        }
        if effort:
            kwargs["reasoning"] = {"effort": effort}
        kwargs.update(extra)
        return GeneralLlm(**kwargs)

    def forecasters(self) -> list[GeneralLlm]:
        llms: list[GeneralLlm] = []
        for family, effort in self.profile["forecasters"]:
            llm = self.make_llm(family, effort)
            if llm is None:
                # Keep the number of forecasts: stand in the first fallback that exists.
                for fallback_family in self.fallback_families:
                    llm = self.make_llm(fallback_family, self.fallback_effort)
                    if llm is not None:
                        break
            if llm is not None:
                llms.append(llm)
        if not llms:
            raise RuntimeError(
                "None of the configured models exist on OpenRouter. "
                "Update MODEL_FAMILIES at the top of main.py."
            )
        return llms

    @property
    def is_free(self) -> bool:
        return self.profile.get("search", "") is None

    @property
    def fallback_families(self) -> list[str]:
        return list(self.profile.get("fallbacks", FALLBACK_FAMILIES))

    @property
    def fallback_effort(self) -> str | None:
        return None if self.is_free else "high"

    @property
    def utility_effort(self) -> str | None:
        return None if self.is_free else "low"

    def fallbacks(self) -> list[GeneralLlm]:
        llms = []
        for family in self.fallback_families:
            llm = self.make_llm(family, self.fallback_effort, allowed_tries=1)
            if llm is not None:
                llms.append(llm)
        return llms

    def search_llms(self) -> list[GeneralLlm]:
        """
        Models that search the web themselves through OpenRouter's web plugin,
        in the order to try them: the profile's choice with the provider's own
        search, then stronger families, then the profile's choice with
        OpenRouter's generic search engine.
        """
        if self.profile["search"] is None:
            return []  # the free profile reads news feeds instead
        family, effort = self.profile["search"]
        llms: list[GeneralLlm] = []
        seen: set[str] = set()
        for candidate_family in [family] + SEARCH_FALLBACK_FAMILIES:
            llm = self.make_llm(
                candidate_family,
                effort,
                timeout=SEARCH_TIMEOUT_S,
                max_tokens=SEARCH_MAX_TOKENS,
                allowed_tries=1,
                plugins=[
                    {"id": "web", "max_results": SEARCH_MAX_RESULTS, "engine": "native"}
                ],
                web_search_options={"search_context_size": "high"},
            )
            if llm is not None and llm.model not in seen:
                seen.add(llm.model)
                llms.append(llm)
        generic = self.make_llm(
            family,
            effort,
            timeout=SEARCH_TIMEOUT_S,
            max_tokens=SEARCH_MAX_TOKENS,
            allowed_tries=1,
            plugins=[{"id": "web", "max_results": 8}],
        )
        if generic is not None:
            llms.append(generic)
        return llms

    def utility_llm(self) -> GeneralLlm:
        effort = self.utility_effort
        llm = self.make_llm(
            self.profile.get("utility", UTILITY_FAMILY),
            effort,
            timeout=180,
            max_tokens=8_000,
            allowed_tries=3,
        )
        if llm is None:
            for family in self.fallback_families:
                llm = self.make_llm(
                    family, effort, timeout=180, max_tokens=8_000, allowed_tries=3
                )
                if llm is not None:
                    break
        if llm is None:
            raise RuntimeError("No utility model is available on OpenRouter.")
        return llm


# =============================================================================
#  TEXT HELPERS (pure functions, no network)
# =============================================================================

_NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?|[-+]?\.\d+"


def _to_float(token: str) -> float:
    return float(token.replace(",", ""))


def parse_binary_probability(text: str) -> float | None:
    """Value of the last 'Probability: ZZ%' line as a 0-1 number, else None."""
    matches = re.findall(
        r"Probability\s*[:=]\s*\**\s*(\d+(?:\.\d+)?)\s*%", text, flags=re.IGNORECASE
    )
    if not matches:
        return None
    value = float(matches[-1])
    if not 0 <= value <= 100:
        return None
    return value / 100.0


def parse_option_probabilities(text: str, options: list[str]) -> list[float] | None:
    """
    Reads the final 'Option: probability' line for each option, in the order
    given. Returns probabilities that sum to 1, or None if the text is unclear.
    """
    lines = text.splitlines()
    raw: list[float] = []
    for option in options:
        pattern = re.compile(
            r"^[\s>*\-•]*(?:option\s+)?[\"'`*]*"
            + re.escape(option)
            + r"[\"'`*]*\s*[:=]\s*\**\s*("
            + _NUMBER
            + r")\s*(%?)",
            flags=re.IGNORECASE,
        )
        found: tuple[float, bool] | None = None
        for line in lines:
            match = pattern.match(line)
            if match:
                found = (_to_float(match.group(1)), match.group(2) == "%")
        if found is None:
            return None
        value, has_percent_sign = found
        raw.append(value / 100.0 if has_percent_sign else value)

    total = sum(raw)
    if total <= 0:
        return None
    if 90 <= total <= 110:  # percentages written without the % sign
        raw = [value / 100.0 for value in raw]
        total = sum(raw)
    if not 0.9 <= total <= 1.1:
        return None
    if any(value < 0 for value in raw):
        return None
    return [value / total for value in raw]


def floor_and_normalize(probabilities: list[float], floor: float) -> list[float]:
    """Raise every probability to at least `floor`, keeping the total at 1."""
    count = len(probabilities)
    if count == 0:
        return probabilities
    floor = min(floor, 1.0 / count)
    total = sum(probabilities)
    probabilities = (
        [1.0 / count] * count
        if total <= 0
        else [value / total for value in probabilities]
    )
    # Fix the floored options, rescale the rest; repeat until stable.
    floored = [False] * count
    for _ in range(count):
        changed = False
        free_mass = 1.0 - floor * sum(floored)
        free_total = sum(v for v, is_floored in zip(probabilities, floored) if not is_floored)
        for index, value in enumerate(probabilities):
            if floored[index]:
                continue
            scaled = value / free_total * free_mass if free_total > 0 else floor
            if scaled < floor:
                floored[index] = True
                changed = True
        if not changed:
            break
    free_mass = 1.0 - floor * sum(floored)
    free_total = sum(v for v, is_floored in zip(probabilities, floored) if not is_floored)
    result = []
    for value, is_floored in zip(probabilities, floored):
        if is_floored or free_total <= 0:
            result.append(floor)
        else:
            result.append(value / free_total * free_mass)
    return result


def parse_percentile_lines(text: str) -> dict[float, float] | None:
    """
    Reads 'Percentile P: value' lines (last occurrence of each P wins).
    Returns {P: value} only when every value is a bare number; a value written
    with words or units ('1.2 million', '45%') returns None so the caller can
    hand the text to the model-based parser, which converts units.
    """
    pattern = re.compile(
        r"^[\s>*\-•]*Percentile\s+(\d+(?:\.\d+)?)\s*[:=]\s*(.*?)\s*$",
        flags=re.IGNORECASE,
    )
    found: dict[float, float] = {}
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        percentile = float(match.group(1))
        value_text = match.group(2).strip().strip("*`\"'")
        value_text = re.sub(r"\s*\((?:lowest|highest)[^)]*\)\s*$", "", value_text)
        if not re.fullmatch(_NUMBER, value_text):
            return None
        found[percentile] = _to_float(value_text)
    return found or None


def tidy_percentiles(found: dict[float, float]) -> list[Percentile]:
    """Sorted Percentile objects; values forced to be non-decreasing."""
    ordered = sorted(found.items())
    values = sorted(value for _, value in ordered)
    return [
        Percentile(percentile=percentile / 100.0, value=value)
        for (percentile, _), value in zip(ordered, values)
        if 0 < percentile < 100
    ]


def percentiles_look_wrong(
    percentiles: list[Percentile], lower_bound: float, upper_bound: float
) -> bool:
    """
    True when the middle of the forecast sits far outside the question's range,
    the usual sign of a unit mix-up (millions written where billions are asked).
    """
    if len(percentiles) < 3:
        return True
    middle = percentiles[len(percentiles) // 2].value
    span = abs(upper_bound - lower_bound)
    if span == 0:
        return False
    return middle < lower_bound - span or middle > upper_bound + span


def format_date(moment: datetime | None) -> str:
    return moment.strftime("%Y-%m-%d") if moment else "not stated"


def model_label(llm: GeneralLlm) -> str:
    return llm.model.removeprefix("openrouter/")


# =============================================================================
#  PROMPT PIECES
# =============================================================================

EVENT_WINDOW_RULE = (
    "Which events count: the resolution criteria decide. Where they are silent, a "
    "question about whether something happens by a date counts only events after "
    "the question opened, while a question about a total or a value over a stated "
    "period counts everything inside that period."
)


def question_context(question: MetaculusQuestion) -> str:
    """The full question, exactly as the forecaster needs to see it."""
    parts = [f"Question: {question.question_text}"]
    if isinstance(question, MultipleChoiceQuestion):
        parts.append(f"Options: {question.options}")
    if question.group_question_option:
        parts.append(
            "This is one sub-question of a group; it asks specifically about: "
            f"{question.group_question_option}"
        )
    if question.background_info:
        parts.append(f"Background:\n{question.background_info}")
    parts.append(
        "Resolution criteria (not yet met; the question is still open):\n"
        f"{question.resolution_criteria or 'not stated'}"
    )
    if question.fine_print:
        parts.append(f"Fine print:\n{question.fine_print}")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    parts.append(
        "Dates: "
        f"today is {today}; "
        f"the question opened {format_date(question.open_time)}; "
        f"forecasting closes {format_date(question.close_time)}; "
        f"it is scheduled to resolve by {format_date(question.scheduled_resolution_time)}."
    )
    parts.append(EVENT_WINDOW_RULE)
    return "\n\n".join(parts)


def research_prompt(question: MetaculusQuestion, focus: str) -> str:
    if focus == "news":
        tasks = clean_indents(
            """
            1. Current status: the latest developments that bear on the question, newest first, each with its date.
            2. Resolution source: if the criteria name a source, page or data series, report its latest value or state and the date of that value.
            3. Scheduled events, deadlines or decisions before the resolution date.
            4. Anything in the criteria or fine print that could make the outcome differ from what headlines suggest.
            """
        )
    elif focus == "base_rates":
        tasks = clean_indents(
            """
            1. Base rates: name the closest reference class and report how often comparable events happened over a comparable window, with counts.
            2. History of this specific matter: earlier attempts, past values of the measured quantity, typical size of changes over this time span.
            3. What experts, official forecasts or prediction markets currently say, each with its date.
            4. Similar past forecasting questions and how they turned out, if you can find any.
            """
        )
    else:
        tasks = clean_indents(
            """
            1. Current status: the latest developments that bear on the question, newest first, each with its date.
            2. Resolution source: if the criteria name a source, page or data series, report its latest value or state and the date of that value.
            3. Base rates: name the closest reference class and report how often comparable events happened over a comparable window, with counts.
            4. Scheduled events, deadlines or decisions before the resolution date.
            5. What experts, official forecasts or prediction markets currently say, each with its date.
            """
        )
    return clean_indents(
        f"""
        You are a research assistant for a forecaster. Search the web and write a factual briefing.
        Do not give a probability and do not say how the question will resolve.

        {question_context(question)}

        Report on:
        {tasks}

        Rules:
        - Give the date of every fact. Say plainly when a fact is older than a month.
        - If you could not find something, write "not found" instead of guessing.
        - Keep it under 500 words. Plain text with short headings.
        """
    )


def gap_prompt(
    question: MetaculusQuestion, research: str, keyword_queries: bool = False
) -> str:
    style = (
        "a short news-search query of 3 to 8 keywords (names, places, the key term; no full sentences)"
        if keyword_queries
        else "one specific thing to look up, written so that a search engine could answer it"
    )
    return clean_indents(
        f"""
        You are the research lead for a forecaster. Read the question and the briefing
        collected so far, then decide what is still missing.

        {question_context(question)}

        Briefing so far:
        {research}

        A gap matters only if filling it could move the forecast: the latest value of the
        resolution source, a scheduled decision date, a base rate with counts, or a claim in
        the briefing that is undated, marked "not found", or contradicted by another line.

        Answer in exactly this format and nothing else:
        - If nothing important is missing, write one line: ENOUGH
        - Otherwise write at most {AGENT_MAX_FOLLOWUPS} lines, each starting with "SEARCH:" followed by
          {style}.
        """
    )


def parse_follow_ups(text: str) -> list[str]:
    """Reads the research lead's reply. Returns the follow-up searches (may be empty)."""
    found: list[str] = []
    for line in (text or "").splitlines():
        cleaned = line.strip().lstrip("-*0123456789. ").strip()
        if cleaned.upper().startswith("SEARCH:"):
            query = cleaned[len("SEARCH:"):].strip().strip('"')
            if len(query) >= 8 and query.lower() not in (q.lower() for q in found):
                found.append(query[:300])
    return found[:AGENT_MAX_FOLLOWUPS]


def follow_up_prompt(question: MetaculusQuestion, query: str) -> str:
    return clean_indents(
        f"""
        You are a research assistant for a forecaster. Search the web for one specific thing.
        Do not give a probability and do not say how the question will resolve.

        {question_context(question)}

        Find out: {query}

        Rules:
        - Answer only this point. Give the date and the source name of every fact.
        - If you could not find it, write "not found" instead of guessing.
        - Keep it under 200 words. Plain text.
        """
    )


def review_prompt(question: MetaculusQuestion, research: str) -> str:
    return clean_indents(
        f"""
        You are a sceptical reviewer helping a forecaster. Use only the briefing below.
        Do not give a probability.

        {question_context(question)}

        Briefing:
        {research}

        Write, in under 220 words and plain text:
        1. Strongest case that the outcome the headlines suggest happens (2-3 points).
        2. Strongest case against it (2-3 points).
        3. Which facts in the briefing are old, undated or conflict with each other.
        4. The single thing most likely to make a confident forecast wrong.
        """
    )


FINAL_CHECK = (
    "Final check before you answer: the world changes slowly, so give the status "
    "quo extra weight. Ask whether the research could be stale, mistaken, or about "
    "a different event than the one in the criteria. Do not treat the question as "
    "already decided unless the criteria are unmistakably met."
)


def binary_prompt(question: BinaryQuestion, research: str, extra: str = "") -> str:
    return clean_indents(
        f"""
        You are forecasting a yes/no question. Aim to be well calibrated.

        {question_context(question)}

        Research briefing (may contain errors or old news; check the dates):
        {research}

        Work through these steps, a few sentences each:
        1. What exactly has to happen, and by when, for the answer to be Yes. Note any edge cases in the criteria.
        2. How much time is left, and what the outcome is if nothing changes.
        3. Base rate: name a reference class and estimate how often such an event happens in a window this long. State the number and start from it.
        4. The strongest evidence for moving up from the base rate and the strongest for moving down, with dates.
        5. One concrete path to No and one concrete path to Yes.

        {FINAL_CHECK}
        Use a probability below 3% or above 97% only when the outcome is essentially settled.
        {extra}

        End with exactly one final line in this form: "Probability: ZZ%" (a number from 0 to 100).
        """
    )


def multiple_choice_prompt(
    question: MultipleChoiceQuestion, research: str, extra: str = ""
) -> str:
    return clean_indents(
        f"""
        You are forecasting a multiple-choice question. Aim to be well calibrated.

        {question_context(question)}

        Research briefing (may contain errors or old news; check the dates):
        {research}

        Work through these steps, a few sentences each:
        1. What exactly decides which option wins, and by when. Note any edge cases in the criteria.
        2. How much time is left, and which option wins if nothing changes.
        3. Base rate: how often does each kind of outcome happen in comparable situations? State numbers.
        4. The strongest evidence for and against the leading options, with dates.
        5. One concrete way an unexpected option could win.

        {FINAL_CHECK}
        Leave at least 1-2% on every option that is not ruled out by the criteria.
        {extra}

        End with your final probabilities, one line per option, in this exact order {question.options}, in this form:
        Option_A: NN%
        Option_B: NN%
        ...
        Use the option names exactly as written above. The numbers must add up to 100%.
        """
    )


def numeric_prompt(
    question: NumericQuestion,
    research: str,
    lower_bound_message: str,
    upper_bound_message: str,
    extra: str = "",
) -> str:
    percentile_lines = "\n".join(
        f"Percentile {percentile:g}: XX" for percentile in NUMERIC_PERCENTILES
    )
    units = question.unit_of_measure or "not stated (infer them from the question)"
    return clean_indents(
        f"""
        You are forecasting a numeric question. Aim to be well calibrated.

        {question_context(question)}

        Units for the answer: {units}
        {lower_bound_message}
        {upper_bound_message}

        Research briefing (may contain errors or old news; check the dates):
        {research}

        Work through these steps, a few sentences each:
        1. What exactly is being measured, in which units, from which source, on which date.
        2. How much time is left, the latest known value, and the outcome if nothing changes.
        3. Base rate: how much has this quantity typically moved over a window this long? State numbers.
        4. The outcome if the current trend continues, and what experts or markets expect.
        5. One concrete path to a surprisingly low outcome and one to a surprisingly high outcome.

        {FINAL_CHECK}
        Forecasters are usually too narrow: set a wide range so the true value falls outside your 5th-95th percentiles only one time in ten.
        {extra}

        Formatting rules:
        - Give every value in the units stated above, as a plain number (write 1500000, or 1.5 if the units are millions). No words, no unit symbols, no scientific notation.
        - Values must increase from the lowest percentile to the highest.

        End with your final answer in exactly this form:
        {percentile_lines}
        """
    )


# =============================================================================
#  THE BOT
# =============================================================================


class EnsembleForecastBot(ForecastBot):
    """
    Flow for each question:
      research (2+ sources in parallel)
        -> research agent: find gaps, search again, sceptical review
        -> several forecasts, each from the next model in the roster
        -> median (binary, numeric) or mean (multiple choice)
        -> caps and floors
        -> forecast and comment posted to Metaculus
    """

    _max_concurrent_questions = 2
    _structure_output_validation_samples = 2

    def __init__(self, *, roster: ModelRoster, **kwargs: Any) -> None:
        self.roster = roster
        self._research_limiter: asyncio.Semaphore | None = None
        self.forecaster_llms = roster.forecasters()
        self.fallback_llms = roster.fallbacks()
        self.search_llms = roster.search_llms()
        self._search_start_index = 0
        self.use_second_search = bool(roster.profile["second_search"])
        self.utility_llm = roster.utility_llm()
        self.free_mode = roster.is_free
        self.agent_review = bool(roster.profile.get("review", True))
        self.free_quota_exhausted = False
        self._free_gate: asyncio.Lock | None = None
        self._last_free_call = 0.0
        env_rounds = os.getenv("AGENT_ROUNDS", "").strip()
        self.agent_rounds = (
            max(0, min(4, int(env_rounds)))
            if env_rounds.isdigit()
            else int(roster.profile.get("agent_rounds", 0))
        )
        utility = self.utility_llm
        self._slot_counters: dict[Any, int] = {}
        if self.free_mode:
            # The research summary is one more model call per question: not worth
            # a free request, the full briefing is used for forecasting anyway.
            kwargs["enable_summarize_research"] = False
            # When an answer has to be re-read by a model, do it once, not twice.
            self._structure_output_validation_samples = 1
        super().__init__(
            predictions_per_research_report=len(self.forecaster_llms),
            research_reports_per_question=1,
            llms={
                "default": self.forecaster_llms[0],
                "summarizer": utility,
                "researcher": utility,
                "parser": utility,
            },
            **kwargs,
        )

    # ------------------------------ FREE-TIER CARE ------------------------------

    async def _call(self, llm: GeneralLlm, prompt: str) -> str:
        """
        One model call. In free mode calls are spaced out (20-a-minute limit) and,
        once OpenRouter says the daily free allowance is used up, later calls are
        refused straight away instead of being sent and failing one by one.
        """
        if not self.free_mode:
            return await llm.invoke(prompt)
        if self.free_quota_exhausted:
            raise RuntimeError("The daily allowance of free requests is used up.")
        if self._free_gate is None:
            self._free_gate = asyncio.Lock()
        async with self._free_gate:
            loop = asyncio.get_running_loop()
            wait = self._last_free_call + FREE_SECONDS_BETWEEN_CALLS - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_free_call = loop.time()
        try:
            return await llm.invoke(prompt)
        except Exception as error:
            if "per-day" in str(error).lower() or "per day" in str(error).lower():
                self.free_quota_exhausted = True
            raise

    async def summarize_research(self, question: MetaculusQuestion, research: str) -> str:
        if self.free_mode:
            return research[:1500]  # the headlines themselves, no model call
        return await super().summarize_research(question, research)

    # ------------------------------ RESEARCH ------------------------------

    def _limiter(self) -> asyncio.Semaphore:
        # Created on first use so it belongs to the event loop that is running.
        if self._research_limiter is None:
            self._research_limiter = asyncio.Semaphore(self._max_concurrent_questions)
        return self._research_limiter

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._limiter():
            jobs: dict[str, Any] = {}
            if self._asknews_is_configured():
                jobs["News articles (AskNews)"] = self._asknews_research(question)
            if self.search_llms:
                if self.use_second_search:
                    jobs["Web search: latest developments"] = self._web_research(
                        question, "news"
                    )
                    jobs["Web search: base rates and expectations"] = (
                        self._web_research(question, "base_rates")
                    )
                else:
                    jobs["Web search"] = self._web_research(question, "combined")
            elif self.free_mode:
                jobs["Recent news headlines (newest first)"] = asyncio.to_thread(
                    keyless_news_search, question.question_text
                )

            sections: list[str] = []
            if jobs:
                results = await asyncio.gather(*jobs.values(), return_exceptions=True)
                for title, result in zip(jobs.keys(), results):
                    if isinstance(result, BaseException):
                        logger.warning(
                            f"Research source '{title}' failed for {question.page_url}: {result}"
                        )
                    elif isinstance(result, str) and result.strip():
                        sections.append(f"## {title}\n{result.strip()}")

            if not sections:
                logger.warning(
                    f"No research source worked for {question.page_url}; "
                    "forecasting from model knowledge alone."
                )
                return (
                    "No research could be retrieved for this question. Rely on your own "
                    "knowledge, remember it may be out of date, and widen your uncertainty."
                )

            sections = await self._agent_follow_ups(question, sections)
            research = "\n\n".join(sections)
            logger.info(f"Research for {question.page_url}:\n{research}")
            return research

    async def _agent_follow_ups(
        self, question: MetaculusQuestion, sections: list[str]
    ) -> list[str]:
        """
        The research agent. Each round: a cheap model reads everything gathered so far
        and lists what is missing; the bot searches for exactly those points and adds
        the answers. Ends early when the model says ENOUGH. A final sceptical review
        gives the forecasters the case for and against. Any failure here is logged and
        skipped: the first briefing is always kept.
        """
        if self.agent_rounds <= 0 or not (self.search_llms or self.free_mode):
            return sections
        sections = list(sections)
        asked: set[str] = set()
        for round_number in range(1, self.agent_rounds + 1):
            try:
                reply = await self._call(
                    self.utility_llm,
                    gap_prompt(
                        question, "\n\n".join(sections), keyword_queries=self.free_mode
                    ),
                )
            except Exception as error:
                logger.warning(f"Research agent could not review {question.page_url}: {error}")
                break
            follow_ups = [q for q in parse_follow_ups(reply) if q.lower() not in asked]
            if not follow_ups:
                break
            asked.update(q.lower() for q in follow_ups)
            answers = await asyncio.gather(
                *(self._follow_up_search(question, q) for q in follow_ups),
                return_exceptions=True,
            )
            added = 0
            for query, answer in zip(follow_ups, answers):
                if isinstance(answer, BaseException):
                    logger.warning(f"Follow-up search failed on {question.page_url}: {answer}")
                elif isinstance(answer, str) and answer.strip():
                    sections.append(f"## Follow-up {round_number}: {query}\n{answer.strip()}")
                    added += 1
            if added == 0:
                break
        if not self.agent_review:
            return sections
        try:
            review = await self._call(
                self.utility_llm, review_prompt(question, "\n\n".join(sections))
            )
            if review and review.strip():
                sections.append(f"## Sceptical review of the briefing\n{review.strip()}")
        except Exception as error:
            logger.warning(f"Sceptical review failed on {question.page_url}: {error}")
        return sections

    async def _follow_up_search(self, question: MetaculusQuestion, query: str) -> str:
        if self.free_mode:
            headlines = await asyncio.to_thread(keyless_news_search, query, 8)
            if not headlines:
                raise RuntimeError(f"No headlines found for '{query}'.")
            return headlines
        prompt = follow_up_prompt(question, query)
        last_error: BaseException | None = None
        for index in range(self._search_start_index, len(self.search_llms)):
            llm = self.search_llms[index]
            try:
                answer = await llm.invoke(prompt)
                if answer and answer.strip():
                    return answer
                last_error = ValueError(f"{llm.model} returned an empty answer")
            except Exception as error:
                last_error = error
        raise RuntimeError(f"Every web-search model failed. Last error: {last_error}")

    @staticmethod
    def _asknews_is_configured() -> bool:
        return bool(
            (os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
            or os.getenv("ASKNEWS_API_KEY")
        )

    async def _asknews_research(self, question: MetaculusQuestion) -> str:
        return await AskNewsSearcher().call_preconfigured_version(
            "asknews/news-summaries", question.question_text
        )

    async def _web_research(self, question: MetaculusQuestion, focus: str) -> str:
        """
        Asks the first search model that works. Once a model has failed and a
        later one has answered, the rest of the run starts from the later one.
        """
        prompt = research_prompt(question, focus)
        last_error: BaseException | None = None
        for index in range(self._search_start_index, len(self.search_llms)):
            llm = self.search_llms[index]
            try:
                briefing = await llm.invoke(prompt)
                if briefing and briefing.strip():
                    self._search_start_index = max(self._search_start_index, index)
                    return briefing
                last_error = ValueError(f"{llm.model} returned an empty briefing")
            except Exception as error:
                last_error = error
            logger.warning(
                f"Web search with {llm.model} failed on {question.page_url}: {last_error}"
            )
        raise RuntimeError(f"Every web-search model failed. Last error: {last_error}")

    # ------------------------------ MODEL CALLS ------------------------------

    def _next_slot(self, question: MetaculusQuestion) -> int:
        """Hands out forecaster slots 0, 1, 2... per question (no awaits: atomic)."""
        key = question.id_of_question or question.page_url or id(question)
        slot = self._slot_counters.get(key, 0)
        self._slot_counters[key] = slot + 1
        return slot

    async def _invoke_forecaster(
        self, question: MetaculusQuestion, prompt: str
    ) -> tuple[str, str]:
        """
        Runs the prompt on this forecast's model; on failure, on the fallbacks.
        Returns (model name, reasoning text).
        """
        slot = self._next_slot(question)
        primary = self.forecaster_llms[slot % len(self.forecaster_llms)]
        candidates = [primary] + [
            llm for llm in self.fallback_llms if llm.model != primary.model
        ]
        last_error: BaseException | None = None
        for llm in candidates:
            try:
                reasoning = await self._call(llm, prompt)
                if reasoning and reasoning.strip():
                    return model_label(llm), reasoning
                last_error = ValueError(f"{llm.model} returned an empty answer")
            except Exception as error:
                last_error = error
            logger.warning(
                f"Forecaster {llm.model} failed on {question.page_url}: {last_error}"
            )
        raise RuntimeError(
            f"Every model failed for {question.page_url}. Last error: {last_error}"
        )

    @staticmethod
    def _with_model_header(model_name: str, reasoning: str) -> str:
        return f"Model: {model_name}\n\n{reasoning}"

    # ------------------------------ BINARY ------------------------------

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = binary_prompt(
            question, research, self._get_conditional_disclaimer_if_necessary(question)
        )
        model_name, reasoning = await self._invoke_forecaster(question, prompt)

        probability = parse_binary_probability(reasoning)
        if probability is None:
            parsed: BinaryPrediction = await structure_output(
                reasoning,
                BinaryPrediction,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=(
                    "The text gives a probability forecast for a yes/no question. "
                    "Return the final probability it states."
                ),
            )
            probability = parsed.prediction_in_decimal

        probability = max(0.01, min(0.99, probability))
        logger.info(
            f"Forecast for {question.page_url} by {model_name}: {probability:.3f}"
        )
        return ReasonedPrediction(
            prediction_value=probability,
            reasoning=self._with_model_header(model_name, reasoning),
        )

    # ------------------------------ MULTIPLE CHOICE ------------------------------

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = multiple_choice_prompt(
            question, research, self._get_conditional_disclaimer_if_necessary(question)
        )
        model_name, reasoning = await self._invoke_forecaster(question, prompt)

        probabilities = parse_option_probabilities(reasoning, question.options)
        if probabilities is not None:
            probabilities = floor_and_normalize(probabilities, MC_MIN_OPTION_PROB)
            prediction = PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name=option, probability=probability)
                    for option, probability in zip(question.options, probabilities)
                ]
            )
        else:
            prediction = await structure_output(
                text_to_structure=reasoning,
                output_type=PredictedOptionList,
                model=self.get_llm("parser", "llm"),
                num_validation_samples=self._structure_output_validation_samples,
                additional_instructions=clean_indents(
                    f"""
                    Make sure that all option names are one of the following:
                    {question.options}

                    The text may prepend the options with some variation of "Option"; remove it if it is not part of the names above.
                    Keep options that were given 0%: include them in the list with probability 0.
                    """
                ),
            )

        logger.info(f"Forecast for {question.page_url} by {model_name}: {prediction}")
        return ReasonedPrediction(
            prediction_value=prediction,
            reasoning=self._with_model_header(model_name, reasoning),
        )

    # ------------------------------ NUMERIC ------------------------------

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = numeric_prompt(
            question,
            research,
            lower_bound_message,
            upper_bound_message,
            self._get_conditional_disclaimer_if_necessary(question),
        )
        model_name, reasoning = await self._invoke_forecaster(question, prompt)

        percentile_list: list[Percentile] | None = None
        found = parse_percentile_lines(reasoning)
        if found is not None and len(found) >= 6:
            candidate = tidy_percentiles(found)
            if not percentiles_look_wrong(
                candidate, question.lower_bound, question.upper_bound
            ):
                percentile_list = candidate

        if percentile_list is None:
            # Words, units or odd formatting: let the parser model convert it.
            parsed: list[Percentile] = await structure_output(
                reasoning,
                list[Percentile],
                model=self.get_llm("parser", "llm"),
                additional_instructions=clean_indents(
                    f"""
                    The text gives a forecast distribution for the numeric question: "{question.question_text}".
                    {self._create_single_distribution_parsing_message(question)}
                    - Give every value in the correct units. The units are: {question.unit_of_measure}
                    - For scale: another forecaster guessed the answer lies between {question.lower_bound} and {question.upper_bound} in those units.
                    - If the text gives numbers in other units, convert them. For example, if the text says $500,000,000 and the units are "B $", return 0.5.
                    - If percentiles are not explicitly given, do not return a parsed output; say the answer is not explicitly given.
                    - Turn scientific notation into regular numbers.
                    """
                ),
                num_validation_samples=self._structure_output_validation_samples,
            )
            percentile_list = tidy_percentiles(
                {item.percentile * 100.0: item.value for item in parsed}
            )
            if percentiles_look_wrong(
                percentile_list, question.lower_bound, question.upper_bound
            ):
                raise ValueError(
                    f"Forecast by {model_name} for {question.page_url} sits far outside "
                    "the question's range (likely a unit mix-up); discarding it."
                )

        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecast for {question.page_url} by {model_name}: {prediction.declared_percentiles}"
        )
        return ReasonedPrediction(
            prediction_value=prediction,
            reasoning=self._with_model_header(model_name, reasoning),
        )

    # ------------------------------ DATE ------------------------------
    # Date and conditional questions are not used in the FutureEval bot
    # tournaments today. They follow the official template's approach so the
    # bot still answers them if they appear.

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are forecasting a question whose answer is a date. Aim to be well calibrated.

            {question_context(question)}

            {lower_bound_message}
            {upper_bound_message}

            Research briefing (may contain errors or old news; check the dates):
            {research}

            Before answering, write briefly:
            (a) The time left until the outcome is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A scenario that gives an unexpectedly early date and one that gives an unexpectedly late date.

            {FINAL_CHECK}
            Set a wide 90/10 range to allow for surprises.
            {self._get_conditional_disclaimer_if_necessary(question)}

            Formatting rules:
            - Write dates as YYYY-MM-DD. If hours matter, use YYYY-MM-DDTHH:MM:SSZ (UTC).
            - Dates must be in chronological order, earliest at percentile 10.

            End with your final answer in exactly this form:
            Percentile 10: YYYY-MM-DD
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD
            """
        )
        model_name, reasoning = await self._invoke_forecaster(question, prompt)
        date_percentiles: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=clean_indents(
                f"""
                The text gives a forecast distribution for the date question: "{question.question_text}".
                {self._create_single_distribution_parsing_message(question)}
                - For scale: another forecaster guessed the answer lies between {question.lower_bound} and {question.upper_bound}.
                - Return each date as a valid datetime string. Assume midnight UTC if no hour is given.
                - If percentiles are not explicitly given, do not return a parsed output; say the answer is not explicitly given.
                """
            ),
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = [
            Percentile(percentile=item.percentile, value=item.value.timestamp())
            for item in date_percentiles
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        return ReasonedPrediction(
            prediction_value=prediction,
            reasoning=self._with_model_header(model_name, reasoning),
        )

    # ------------------------------ SHARED HELPERS ------------------------------

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain several percentile lists (drafts, or forecasts for related items). "
            "Return exactly ONE: the final distribution that answers the question above.\n"
            "- Never merge lists that refer to different items. Each percentile should appear at most once.\n"
            "- If you cannot tell which list is the final answer, do not guess; say the answer is not explicitly given."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" '
                "(one sub-question of a group). Return only the distribution for it."
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            upper_bound_number: Any = (
                question.nominal_upper_bound
                if question.nominal_upper_bound is not None
                else question.upper_bound
            )
            lower_bound_number: Any = (
                question.nominal_lower_bound
                if question.nominal_lower_bound is not None
                else question.lower_bound
            )
            unit_of_measure = question.unit_of_measure or ""
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError(f"Bounds requested for unsupported type {type(question)}")

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the answer is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the answer is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    # ------------------------------ AGGREGATION ------------------------------

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        aggregate = await super()._aggregate_predictions(predictions, question)

        if isinstance(question, BinaryQuestion) and isinstance(
            aggregate, (int, float)
        ):
            capped = max(BINARY_MIN, min(BINARY_MAX, float(aggregate)))
            if capped != aggregate:
                logger.info(
                    f"Capped {question.page_url} from {aggregate:.3f} to {capped:.3f}"
                )
            return capped

        if isinstance(question, MultipleChoiceQuestion) and isinstance(
            aggregate, PredictedOptionList
        ):
            floored = floor_and_normalize(
                [option.probability for option in aggregate.predicted_options],
                MC_MIN_OPTION_PROB,
            )
            return PredictedOptionList(
                predicted_options=[
                    PredictedOption(
                        option_name=option.option_name, probability=probability
                    )
                    for option, probability in zip(aggregate.predicted_options, floored)
                ]
            )

        return aggregate

    # ------------------------------ CONDITIONAL ------------------------------

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
            """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast.
            The reasoning for the {question_type} Question was:
            ```
            {reasoning.reasoning}
            ```
            Do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            This is a conditional question with a parent and a child. Forecast only the CHILD question, given the stated resolution of the parent.
            Never re-forecast the parent question.
            """
        )


# =============================================================================
#  START-UP
# =============================================================================


_credit_at_start: float | None = None


def print_spend_for_this_run() -> None:
    """Shows what the run cost, read from the key's balance before and after."""
    if _credit_at_start is None:
        return
    remaining = fetch_openrouter_credit_remaining()
    if remaining is None:
        return
    print(
        f"💳  This run spent about ${max(0.0, _credit_at_start - remaining):.2f}. "
        f"Credit left: ${remaining:.2f}"
    )


def choose_profile() -> str:
    """Profile from BOT_PROFILE or the default; drops to economy when credit is low."""
    profile_name = (os.getenv("BOT_PROFILE") or DEFAULT_PROFILE).strip().lower()
    if profile_name not in PROFILES:
        logger.warning(
            f"Unknown BOT_PROFILE '{profile_name}'; using '{DEFAULT_PROFILE}' instead."
        )
        profile_name = DEFAULT_PROFILE

    remaining = fetch_openrouter_credit_remaining()
    global _credit_at_start
    _credit_at_start = remaining
    if remaining is not None:
        print(f"💳  Spending limit left on the OpenRouter key: ${remaining:.2f}")
        if remaining < LOW_CREDIT_USD and profile_name != "economy":
            print(
                f"⚠️   Less than ${LOW_CREDIT_USD:.0f} left: using the 'economy' profile for this run."
            )
            profile_name = "economy"
    return profile_name


def build_bot(publish_to_metaculus: bool) -> EnsembleForecastBot:
    profile_name = choose_profile()
    available_ids = fetch_openrouter_model_ids()
    roster = ModelRoster(profile_name, available_ids)
    if not roster.is_free:
        probe_id = roster.resolve(roster.profile.get("utility", UTILITY_FAMILY))
        if probe_id and openrouter_account_has_credit(probe_id) is False:
            print(
                "💳  The OpenRouter account has no credit: switching to the 'free' "
                "profile (free models and public news feeds, nothing is spent)."
            )
            profile_name = "free"
            roster = ModelRoster(profile_name, available_ids)
    bot = EnsembleForecastBot(
        roster=roster,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        # One good forecast is better than a skipped question.
        required_successful_predictions=0.2,
    )
    print(f"🧭  Profile: {profile_name}")
    print(
        "🧠  Forecasters: "
        + ", ".join(model_label(llm) for llm in bot.forecaster_llms)
    )
    search_name = (
        model_label(bot.search_llms[0])
        if bot.search_llms
        else ("public news feeds" if bot.free_mode else "none")
    )
    asknews = "on" if bot._asknews_is_configured() else "off (no AskNews keys set)"
    print(f"🔎  Web search model: {search_name} | AskNews: {asknews}\n")
    return bot


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=True)
    publish_to_metaculus = True
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    if run_mode == "metaculus_cup" and not RUN_METACULUS_CUP:
        print(
            "ℹ️   Metaculus Cup runs are switched off (bots cannot win prizes there). "
            "Nothing was forecast and nothing was spent."
        )
        raise SystemExit(0)
    if run_mode == "tournament" and not (RUN_MINIBENCH or RUN_SEASONAL_TOURNAMENT):
        print("ℹ️   Both tournaments are switched off in the settings. Nothing to do.")
        raise SystemExit(0)

    bot = build_bot(publish_to_metaculus)
    client = MetaculusClient()

    async def forecast_tournament(tournament_id: Any, skip_done: bool) -> list[Any]:
        """The whole tournament; in free mode only a few questions per run."""
        if not bot.free_mode:
            return await bot.forecast_on_tournament(tournament_id, return_exceptions=True)
        questions = client.get_all_open_questions_from_tournament(tournament_id)
        if skip_done:
            questions = [q for q in questions if not q.already_forecasted]
        limit = FREE_TEST_QUESTIONS if run_mode == "test_questions" else FREE_MAX_QUESTIONS_PER_RUN
        if len(questions) > limit:
            print(f"🆓  Free profile: forecasting {limit} of {len(questions)} open questions this run.")
        return await bot.forecast_questions(questions[:limit], return_exceptions=True)

    # The template's summary banner uses these season links; update them when
    # the season changes (the ids themselves come from forecasting-tools).
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    async def run_all() -> list[Any]:
        reports: list[Any] = []
        if run_mode == "tournament":
            # MiniBench first: its questions stay open for only a few hours.
            if RUN_MINIBENCH:
                reports += await forecast_tournament(client.CURRENT_MINIBENCH_ID, True)
            if RUN_SEASONAL_TOURNAMENT:
                reports += await forecast_tournament(
                    client.CURRENT_AI_COMPETITION_ID, True
                )
        elif run_mode == "metaculus_cup":
            bot.skip_previously_forecasted_questions = False
            reports += await bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        elif run_mode == "test_questions":
            # The bot-testing-area tournament holds every question type and is
            # the place to check the bot works before it joins a real tournament.
            bot.skip_previously_forecasted_questions = False
            reports += await forecast_tournament("bot-testing-area", False)
        return reports

    forecast_reports = asyncio.run(run_all())

    print_spend_for_this_run()
    try:
        bot.log_report_summary(forecast_reports)
    except RuntimeError:
        # Running out of the daily free allowance part-way is expected, not a fault.
        if not (bot.free_mode and bot.free_quota_exhausted):
            raise
        print(
            "🆓  Today's free requests are used up. The remaining questions will be "
            "picked up after midnight UTC."
        )
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
