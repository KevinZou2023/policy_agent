"""Test the user's timing hypothesis on realestate's long-add dates:
we buy at the weekly close AFTER a policy catalyst — by then the run-up already
happened (we chased) and the next stretch is distribution (we eat the drop).

For each date where policy added long, show the prior-2wk return (the move we
chased into) and the forward-2wk return (what we got after buying)."""

from __future__ import annotations

from tradingagents.baseline.strategy_lib import load_closes

TK = "512200.SH"
ADDS = ["2024-05-20", "2024-05-27", "2024-09-30", "2024-10-08", "2024-10-14"]
H = 10  # ~2 trading weeks

closes = load_closes(TK, "2024-12-31", 400)         # [(date, close)] up to year end
dates = [d for d, _ in closes]
px = {d: c for d, c in closes}

print("地产 long 加仓日: 之前2周(追的涨) vs 之后2周(吃的跌)\n")
print("%-12s %10s %12s %12s" % ("加仓日", "买入价", "前2周%", "后2周%"))
for d in ADDS:
    if d not in px:
        # snap to nearest prior trading day
        prior = [x for x in dates if x <= d]
        if not prior:
            print(f"{d}  无价格"); continue
        d2 = prior[-1]
    else:
        d2 = d
    i = dates.index(d2)
    pre = (px[d2] / px[dates[i - H]] - 1) * 100 if i - H >= 0 else float("nan")
    fwd = (px[dates[i + H]] / px[d2] - 1) * 100 if i + H < len(dates) else float("nan")
    print("%-12s %10.3f %+11.2f %+11.2f" % (d2, px[d2], pre, fwd))
