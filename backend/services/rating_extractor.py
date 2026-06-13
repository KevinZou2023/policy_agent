"""Robust extraction of the Portfolio Manager's final rating.

The upstream prompt asks the LLM to end with ``**Rating**: <X>``, but in
practice DeepSeek occasionally drops the bold markers, swaps to a
``Recommendation:`` header, or writes the answer in Chinese (评级：买入).
A single strict regex misses ~20-30% of these. We try strategies in
order of specificity so a clean output gets matched first; the weaker
patterns only fire when the strict ones fail.

This module is shared by ``AnalysisRunner`` (single analyses) and
``DecisionBatchRunner`` (historical batches). Keeping it pure-function
with a single ``extract_rating`` entry-point makes it trivial to unit-
test without spinning up the agent graph.
"""

from __future__ import annotations

import re
from typing import Optional

# The 5-tier canonical rating ladder; everything else is normalised to one of these.
VALID_RATINGS = ("Buy", "Overweight", "Hold", "Underweight", "Sell")
_VALID_LOWER = {r.lower(): r for r in VALID_RATINGS}

# Strategy 1: the format the upstream prompt asks for.
_STRICT_RE = re.compile(
    r"\*\*\s*(?:Final\s+)?Rating\s*\*\*\s*[:：]\s*([A-Za-z_]+)",
    re.IGNORECASE,
)

# Strategy 2: same idea without the bold markers.
_LOOSE_RE = re.compile(
    r"(?<![A-Za-z])(?:Final\s+)?Rating\s*[:：]\s*([A-Za-z_]+)",
    re.IGNORECASE,
)

# Strategy 3: Portfolio Manager sometimes writes "Recommendation: X".
_RECOMMENDATION_RE = re.compile(
    r"(?<![A-Za-z])Recommendation\s*[:：]\s*([A-Za-z_]+)",
    re.IGNORECASE,
)

# Strategy 4: Chinese.
_CHINESE_TO_EN = {
    "强烈买入": "Buy",
    "强烈推荐": "Buy",
    "买入": "Buy",
    "增持": "Overweight",
    "超配": "Overweight",
    "积极": "Overweight",
    "中性": "Hold",
    "持有": "Hold",
    "观望": "Hold",
    "减持": "Underweight",
    "低配": "Underweight",
    "谨慎": "Underweight",
    "强烈卖出": "Sell",
    "卖出": "Sell",
    "清仓": "Sell",
}
_CHINESE_RE = re.compile(
    r"(?:最终评级|最终建议|最终决策|评级|建议|推荐|结论)\s*[：:]?\s*("
    + "|".join(sorted(_CHINESE_TO_EN.keys(), key=len, reverse=True))
    + r")"
)

# Strategy 4b: Chinese anchor word + ENGLISH rating word. DeepSeek often writes
# a Chinese header but keeps the rating in English, e.g.
#   **最终决策：512010.SH — Overweight**
#   **最终交易决策：Underweight**
# The pure-Chinese regex (Strategy 4) misses these because the rating token is
# English; the English regexes miss them because the anchor is Chinese.
_CHINESE_ANCHOR_EN_RE = re.compile(
    r"(?:最终评级|最终建议|最终决策|最终交易决策|评级|建议|推荐|结论|决策)"
    r"[\s\S]{0,40}?(Buy|Overweight|Hold|Underweight|Sell)",
    re.IGNORECASE,
)

# Strategy 5 (last-resort fallback): an English rating word in a context that
# strongly implies it's THE rating. We require a nearby anchor word — without
# one we'd pick up "don't buy" or "consider holding" as false positives.
_CONTEXT_NEAR_EN = re.compile(
    r"(?:rating|recommendation|conclusion|verdict|stance|position|decision)"
    r"[\s\S]{0,80}?(Buy|Overweight|Hold|Underweight|Sell)",
    re.IGNORECASE,
)

# Common LLM aliases we map to the canonical ladder.
_ALIASES: dict[str, str] = {
    "strongbuy": "Buy",
    "strong_buy": "Buy",
    "strongly_buy": "Buy",
    "outperform": "Overweight",
    "accumulate": "Overweight",
    "neutral": "Hold",
    "wait": "Hold",
    "watch": "Hold",
    "reduce": "Underweight",
    "underperform": "Underweight",
    "strongsell": "Sell",
    "strong_sell": "Sell",
    "exit": "Sell",
}


def _canonicalize(raw: str) -> Optional[str]:
    """Normalise a candidate token to one of :data:`VALID_RATINGS`, or None."""
    if not raw:
        return None
    key = raw.strip().lower().replace("-", "").replace(" ", "_")
    # Direct match
    if key in _VALID_LOWER:
        return _VALID_LOWER[key]
    # Drop underscores for the second comparison so 'buy_in' would not match
    # but 'strongbuy' / 'strong_buy' both do.
    plain = key.replace("_", "")
    if plain in _VALID_LOWER:
        return _VALID_LOWER[plain]
    # Alias table
    if key in _ALIASES:
        return _ALIASES[key]
    if plain in _ALIASES:
        return _ALIASES[plain]
    return None


def extract_rating(text: Optional[str]) -> Optional[str]:
    """Pull the final rating out of a Portfolio Manager decision blob.

    Returns one of the 5 canonical ratings or ``None`` if nothing
    plausibly rating-shaped was found. Strategies in order:

        1. ``**Rating**: X`` — the prompt's requested format
        2. ``Rating: X`` / ``Final Rating: X`` (no bold)
        3. ``Recommendation: X``
        4. Chinese (``评级：买入`` etc.) via dictionary lookup
        5. English rating word adjacent to a rating-context word
    """
    if not text:
        return None

    for regex in (_STRICT_RE, _LOOSE_RE, _RECOMMENDATION_RE):
        for match in regex.finditer(text):
            cand = _canonicalize(match.group(1))
            if cand:
                return cand

    m = _CHINESE_RE.search(text)
    if m:
        zh = m.group(1)
        if zh in _CHINESE_TO_EN:
            return _CHINESE_TO_EN[zh]

    # 4b: Chinese anchor + English rating word (最终决策：Overweight)
    for match in _CHINESE_ANCHOR_EN_RE.finditer(text):
        cand = _canonicalize(match.group(1))
        if cand:
            return cand

    for match in _CONTEXT_NEAR_EN.finditer(text):
        cand = _canonicalize(match.group(1))
        if cand:
            return cand

    return None


__all__ = ["VALID_RATINGS", "extract_rating"]
