"""Smoke test: rating extraction handles every format we've seen in the wild."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.services.rating_extractor import extract_rating

cases = [
    # Strict prompted format
    ("**Rating**: Buy\n\nThe market shows strong momentum...", "Buy"),
    ("Some preamble...\n\n**Rating**: Overweight\n", "Overweight"),
    # Lower-case after the colon
    ("**Rating**: buy", "Buy"),
    # Without bold
    ("Rating: Hold\n\nReasoning follows...", "Hold"),
    ("Final Rating: Underweight", "Underweight"),
    # Without bold + Chinese colon
    ("Rating：Sell", "Sell"),
    # Recommendation header
    ("Recommendation: Buy\n", "Buy"),
    ("Recommendation:Overweight", "Overweight"),
    # Chinese
    ("综合分析后，最终评级：买入。", "Buy"),
    ("建议：增持", "Overweight"),
    ("评级: 持有", "Hold"),
    ("结论：减持", "Underweight"),
    ("最终决策：卖出仓位", "Sell"),
    ("评级：强烈买入", "Buy"),
    # Context-based fallback
    ("Our final rating is Buy at this time.", "Buy"),
    ("Conclusion: we should Hold the position.", "Hold"),
    # Aliases
    ("**Rating**: Strong Buy", "Buy"),
    ("**Rating**: Outperform", "Overweight"),
    ("**Rating**: Neutral", "Hold"),
    ("**Rating**: Underperform", "Underweight"),
    # Negative: no rating
    ("The market is uncertain.", None),
    ("Don't buy here, but also don't sell.", None),  # bare 'buy' must not match without context
    ("", None),
    (None, None),
    # Negative: garbage word in rating slot
    ("Rating: Maybe", None),
    # Multiple ratings — strictest wins
    ("**Rating**: Sell\n\n(earlier draft said Buy)", "Sell"),
]

ok = 0
fail = 0
for text, expected in cases:
    got = extract_rating(text)
    status = "PASS" if got == expected else "FAIL"
    if got == expected:
        ok += 1
    else:
        fail += 1
    snippet = (text or "<None>").replace("\n", " ")[:60]
    print(f"  [{status}] expect={expected!r:<13}  got={got!r:<13}  text={snippet!r}")

print()
print(f"=== {ok}/{ok+fail} passed ===")
if fail:
    raise SystemExit(1)
