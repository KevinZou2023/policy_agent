# AAAI 2027 Full Draft Review Notes

Branch: `codex/aaai-full-paper-20260706`

Primary draft files:

- `E:\aaai27\AuthorKit27\PolicyGateAAAI2027FullDraft.tex`
- `E:\aaai27\AuthorKit27\PolicyGateAAAI2027FullDraft.pdf`

## Mini-outline

1. Abstract: policy text is sparse, repetitive, state-dependent, and asymmetric; the proposed gate converts LLM policy judgments into tradable event memories.
2. Introduction: define A-share policy trading, state four technical challenges, introduce Parameterized Policy Gate, and summarize execution-aware OOS evidence.
3. Related Work: position against news-driven trading, LLM financial text/risk filtering, and temporal memory/gated execution.
4. Method: describe LLM semantic shock, novelty and market input gates, external memory cell, long-only risk-off execution, and walk-forward parameter calibration.
5. Experiments: present PIT protocol, ex-ante policy-rich panel, main OOS table, event bootstrap, ablation/placebo tests, regime analysis, concentration, and 2023H2 failure case.
6. Conclusion: restate sparse event-memory insight, summarize evidence, and scope future work around broader instruments and timestamped policy releases.

## Claim-evidence map

Claim: Policy text should be modeled as sparse event memory rather than dense daily forecasting.
Evidence: Event-level bootstrap shows significant t+10/t+20 edges for MR, TREND, DEFENSIVE, and CASH; top-day removal shows gains concentrated around rare policy windows.
Status: supported.

Claim: Raw LLM policy direction is insufficient.
Evidence: Execution-cost ablation shows LLM policy only underperforms the full fixed gate for MR and CASH.
Status: supported.

Claim: External memory and long-only risk-off execution contribute to performance.
Evidence: w/o cell accumulation reduces MR and CASH returns; w/o short-cash weakens MR and risk behavior; failure case shows risk-off contribution remains positive in 2023H2.
Status: supported.

Claim: The final walk-forward gate is not selected under an unrealistically cheap replay protocol.
Evidence: New execution-based walk-forward selection uses BacktestEngine train-window edge and keeps or improves OOS returns across all five bases.
Status: supported.

Claim: Industry panel selection is not cherry-picked from 2024--2025 returns.
Evidence: Sector panel is fixed from 2023 policy density and tradability criteria; real estate is moved to appendix due extreme 2024 behavior.
Status: supported, but appendix should eventually include real estate details.

## Five-dimension self-review

Contribution: Pass with risk. The contribution is a policy-signal modeling and execution framework, not a new neural architecture. The paper should keep emphasizing sparse event memory, PIT policy database, execution constraints, and calibrated policy gate rather than claiming generic trading SOTA.

Writing clarity: Pass for first draft. The full draft now has stable terminology: policy shock, input gates, memory cell, risk-off execution, execution-calibrated walk-forward gate. Further polishing should shorten some experimental paragraphs if page pressure appears.

Experimental strength: Pass for internal evidence. The strongest result is consistent positive edge across five matched bases under T+1 execution. Remaining reviewer risk is absence of public external baselines beyond matched strategy bases.

Evaluation completeness: Mostly pass. Main OOS, event bootstrap, ablation, placebo, regime, concentration, and failure case are present. Industry leave-one-out and full appendix tables should be added before submission if space or appendix format allows.

Method design soundness: Pass with caveat. The method is long-only and realistic for ETF trading. The market gate is not a monotone return booster; the draft correctly frames it as a weak-market risk guard rather than overstating module-level return contribution.

## Remaining risks before submission

1. Related Work currently cites only five papers; add more finance/NLP/event-study references before serious submission.
2. Dataset contribution needs a stronger manifest or appendix if the policy database is a claimed contribution.
3. The paper should avoid claiming SOTA; current wording mostly does this.
4. If AAAI page limits are strict, the 6-page draft has room, but appendix planning is still needed.
