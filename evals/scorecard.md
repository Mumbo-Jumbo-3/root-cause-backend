# Eval scorecard

The latest numbers for each tier. Update this file whenever a run becomes the new baseline, so
eval history lives in git as numbers, not multi-MB result dumps. Only named baselines are
committed under `results/` (see `.gitignore`); everything else stays local.

| Tier | What it checks | Command | Cost / time |
| ---- | -------------- | ------- | ----------- |
| 1 | Archive retrieval (14 cases) | `health-agent eval-rag` | Postgres + Voyage; ~1 min |
| 1 | Trusted-X retrieval: Data Hub + Voyage rerank (16 cases) | `health-agent eval-data-hub` | Data Hub + Voyage, pennies; ~1 min |
| 2 | Full answers: invariants + reference-free Sonnet 5.5 audit | `trusted_x_eval.py run`, then `audit` | ~$0.10-0.20 / question to run, a few cents to audit |
| 3 | Pairwise Opus 5.5 judge, both orders (milestones only) | `trusted_x_eval.py judge <a> <b>` | ~$0.10 / question |

Question sets: `trusted_x_questions.json` (`dev`, 35: the 30 `titles-v1` questions plus 5
`fallback`) is the one prompts are tuned on. `trusted_x_heldout.json` (15, every kind) is only
run to confirm a change generalises; don't iterate on it.

Serial latency re-baseline commands (use `--workers 1` for uncontended latency + TTFT and
`--save-evidence` to write `<label>__evidence.jsonl` sidecars of each answered question's
pre-synthesis evidence). `baseline-dev` already includes the 5 `fallback` questions, so they
need no run of their own; `summary` reports them with the rest:

```bash
uv run --env-file .env python evals/trusted_x_eval.py run --label baseline-dev --workers 1 --save-evidence
uv run --env-file .env python evals/trusted_x_eval.py run --label baseline-heldout --split heldout --workers 1 --save-evidence
```

## Current baseline: `baseline-dev` & `baseline-heldout` (2026-12-29)

`f9a8c73` (Data Hub `10a0e09`, migration `20261229_01` drained to `dirty_conversations = 0`),
serial `--workers 1 --save-evidence` (`seed-oils` and `glp1-muscle` rerun cleanly on `f9a8c73`
after a local internet drop during the initial pass). Committed under `evals/results/`
(`baseline-dev.jsonl`, `baseline-heldout.jsonl`, plus `__evidence.jsonl` and `__audit.json`).

**Invariants & latency** (`trusted_x_eval.py summary`):

| Metric | `dev` (all 35) | `dev` (30 non-fallback) | `dev` (5 fallback) | `heldout` (15) |
| ------ | ----: | ----: | ----: | ----: |
| Answered | 35/35 | 30/30 | 5/5 | 15/15 |
| Citations off creator's words (must be 0) | 0 | 0 | 0 | 0 |
| Duplicates | 0 | 0 | 0 | 0 |
| Seconds, mean / p90 | 28.0 / 46.5 | 25.1 / 31.5 | 45.0 / 51.6 | 29.5 / 43.1 |
| TTFT seconds, mean / p90 | 17.42 / 38.44 | 13.79 / 19.78 | 39.23 / 44.32 | 18.44 / 32.65 |
| Upstream cost / question (total) | $0.124 ($4.33) | $0.110 ($3.29) | $0.208 ($1.04) | $0.126 ($1.89) |
| Gate paths (`fast_pass` / `judge`) | 12 / 23 | 12 / 18 | 0 / 5 | 4 / 11 |
| Grok fallback ran | 6/35 (17.1%) | 1/30 (3.3%) | 5/5 (100%) | 2/15 (13.3%) |
| Uncited sentence rate | 0.330 | 0.294 | 0.546 | 0.337 |
| Vague attributions | 8 in 7 | 8 in 7 | 0 in 0 | 4 in 4 |
| Words, median / mean | 571 / 566.5 | 596.5 / 602.4 | 300 / 351.6 | 617 / 599.7 |
| X citations / creators credited | 17.9 / 4.26 | 20.4 / 4.67 | 3.0 / 1.80 | 19.1 / 4.73 |
| Trusted posts / creators / top share | 41.3 / 6.11 / 0.52 | 41.8 / 6.07 / 0.53 | 38.0 / 6.40 / 0.47 | 42.5 / 6.80 / 0.52 |

**Stage latency & cost breakdown** (all attempts, skipped excluded; `baseline-dev` / `baseline-heldout`):

| Stage / sub-stage | `dev` mean / p90 ms (n) | `dev` cost / q | `heldout` mean / p90 ms (n) | `heldout` cost / q |
| ----------------- | ----: | ----: | ----: | ----: |
| `classify_womens_health` | 1036 / 1258 (35) | $0.0002 (0.1%) | 985 / 1089 (15) | $0.0002 (0.1%) |
| ↳ `embed_prewarm` | 191 / 252 (35) | — | 150 / 160 (15) | — |
| `rag_retrieve_base` | 580 / 546 (35) | — | 684 / 619 (15) | — |
| `rag_retrieve_enrich` | 947 / 911 (35) | — | 966 / 905 (15) | — |
| `rag_merge` | 201 / 285 (35) | $0.0003 (0.3%) | 169 / 199 (15) | $0.0003 (0.3%) |
| `trusted_search` | 4813 / 6023 (35) | $0.0089 (7.2%) | 4550 / 5809 (15) | $0.0082 (6.5%) |
| ↳ `data_hub_rtt` / `data_hub_server` | 2469 / 3801 · 2248 / 3609 (35) | — | 2308 / 3068 · 2092 / 2826 (15) | — |
| ↳ `dh_vector` / `dh_keyword` / `dh_load` | 1902 / 64 / 263 mean (35) | — | 1786 / 49 / 239 mean (15) | — |
| ↳ `rerank` | 251 / 335 (35) | — | 249 / 320 (15) | — |
| ↳ `replies` (`read` / `confirm`) | 2090 / 3091 (1128 n=35 / 1464 n=23) | — | 1991 / 3098 (1160 n=15 / 1245 n=10) | — |
| `womens_health_search` | 4292 / 5606 (5) | $0.0008 (0.7%) | 4356 / 5244 (3) | $0.0013 (1.0%) |
| `sufficiency_gate` | 1541 / 2816 (35) | $0.0181 (14.6%) | 1566 / 2654 (15) | $0.0197 (15.6%) |
| `unrestricted_grok_search` | 25538 / 32875 (6) | $0.0240 (19.4%) | 38474 / 52647 (2) | $0.0231 (18.2%) |
| `claude_synthesize` | 15946 / 23186 (35) | $0.0713 (57.7%) | 16979 / 26139 (15) | $0.0737 (58.3%) |

**Audit** (`trusted_x_eval.py audit`, `claude-sonnet-5-5`, 2026-12-29):

| Metric | `dev` (all 35) | `dev` (30 non-fallback) | `dev` (5 fallback) | `heldout` (15) |
| ------ | ----: | ----: | ----: | ----: |
| Answered the question | 1.00 | 1.00 | 1.00 | 1.00 |
| Conflicts handled | 0.886 | 0.867 | 1.00 | 0.867 |
| Conflict fails | `huberman-focus`, `carbs-thyroid`, `vitamin-d-k2`, `milk-supply` | same 4 | none | `raw-milk`, `cortes-trt-fertility` |
| Zero ungrounded claims | 0.029 | 0.033 | 0.00 | 0.00 |
| Ungrounded claims, total / mean | 184 / 5.26 | 170 / 5.67 | 14 / 2.80 | 63 / 4.20 |
| Worst | `nad` 10, `milk-supply` 10, `red-light` 9, `bpc-157` 9, `postpartum` 9 | same 5 | `tvns-long-covid` 4, `fiddlehead-ferns` 3, `cassava-cyanide` 3, `hbot-tinnitus` 3, `mugwort-allergy` 1 | `jet-lag-east` 13, `eggs-cholesterol` 7, `tongkat-ali` 7, `blood-pressure` 5, `omega3-dose` 4 |

## Backed claims removed: `no-backs-dev` & `no-backs-heldout` (2026-12-29)

`757849b` plus the change that drops backed claims from `replies.py` (Haiku passes on only
the topic, no Sonnet check) and reads every reply in one round (`max_concurrency` 16 -> 40).
Serial `--workers 1 --save-evidence`, Data Hub `c130641`. Results stay local; the baseline
files above are unchanged.

| Metric | `baseline-dev` | `no-backs-dev` | `baseline-heldout` | `no-backs-heldout` |
| ------ | ----: | ----: | ----: | ----: |
| `replies` mean / p90 ms | 2090 / 3091 | **972 / 1136** | 1991 / 3098 | **982 / 1142** |
| `trusted_search` cost / q | $0.0089 | $0.0027 | $0.0082 | $0.0026 |
| Citations off creator's words (must be 0) | 0 | 0 | 0 | 0 |
| X citations / creators credited | 17.9 / 4.26 | 18.8 / 4.34 | 19.1 / 4.73 | 20.3 / 4.93 |
| Uncited sentence rate | 0.330 | 0.308 | 0.337 | 0.251 |
| Vague attributions | 8 in 7 | 2 in 2 | 4 in 4 | 4 in 3 |
| Conflicts handled (audit) | 0.886 | 0.914 | 0.867 | 0.867 |
| Ungrounded claims, total / mean (audit) | 184 / 5.26 | 134 / 3.83 | 63 / 4.20 | 56 / 3.73 |
| Seconds, mean / p90 | 28.0 / 46.5 | 27.2 / 35.7 | 29.5 / 43.1 | 25.4 / 34.4 |

Only the `replies` and `trusted_search` cost rows measure this change alone. The baselines
predate the sufficiency-gate fast pass (`3a9f064`), high-effort synthesis (`757849b`) and
Data Hub's halfvec index (`c130641`), so the audit, timing and gate numbers also move with
those (high effort alone cut ungrounded claims 4.20 -> 3.48 in the replay below). Read them as
"no regression": attribution stays at 0, and breadth and grounding hold or improve. On the 5
`fallback` questions X citations went 3.0 -> 3.4 and creators credited 1.8 -> 1.4 (n = 5).

## Synthesis replay: thinking and effort (2026-12-29)

`trusted_x_eval.py replay` re-ran only `claude_synthesize` over the 50 frozen
`baseline-dev` + `baseline-heldout` evidence snapshots, so retrieval, gate and fallback were
identical in every arm. "Thinks" = output tokens / answer chars >= 0.6 (a hidden thinking
block before the text; production logs show an empty `thinking` block first on these).
TTFT here is synthesis-only.

| Arm | Thinks | Synth TTFT mean / p90 | Synth cost | Words | Conflicts handled | Ungrounded (mean) |
| --- | --: | --: | --: | --: | --: | --: |
| `between_tools`, effort default `high` (control) | 56% | 5.26 / 11.77 | $0.0717 | 568 | 45/50 | 210 (4.20) |
| adaptive, `low` | 0% | 0.89 / 1.76 | $0.0631 | 481 | 42/50 | 213 (4.26) |
| adaptive, `medium` | 2% | 1.00 / 1.74 | $0.0644 | 524 | 44/50 | 196 (3.92) |
| **adaptive, `high`** (shipped) | 98% | 7.94 / 11.40 | $0.0755 | 563 | **49/50** | **174 (3.48)** |
| adaptive `high` + one document per creator | 96% | 8.41 / 13.76 | $0.0703 | 542 | 45/50 | 186 (3.72) |

Pairwise Opus 5.5 judge, both orders: adaptive `high` beat the control 22-10 (18 ties) and
`medium` 37-7 (6 ties). Effort works as a switch on this prompt: `low`/`medium` almost never
think, `high` almost always does, and `between_tools` is a coin flip that thinks on about
half. Grouping each creator's posts into one plain-text document cut input ~8-11% but lost
8-35: Claude cited long stretches across a creator's posts, so 41% of X citations came in
same-creator clumps (4% ungrouped), which the judge read as citation dumping. Not shipped.

## Previous baseline: `titles-v1`

`cd8a216` (agent as at `27a6e7d`; `glp1-muscle` rerun on `6ef94e8`), 30 dev questions, all
citations titled. File: [`results/titles-v1.jsonl`](results/titles-v1.jsonl).

**Invariants** (`trusted_x_eval.py summary titles-v1`, recomputed from the saved rows):

| Metric | Value |
| ------ | ----: |
| Answered | 30/30 |
| Citations off a creator's own words (must be 0) | 0 |
| Uncited sentence rate | 0.277 |
| Vague attributions ("one creator", "several creators", ...) | 8 in 8 answers |
| Words, median / mean | 611.5 / 605.4 |
| Seconds, mean / p90 | 26.2 / 34.2 |
| Upstream cost / question | $0.101 |
| X citations / creators credited | 21.8 / 4.73 |
| Trusted posts / creators / top-creator share / duplicates | 42.0 / 5.73 / 0.56 / 0 |
| Grok fallback rate | 0/30 |

**Audit** (`trusted_x_eval.py audit titles-v1`, `claude-sonnet-5-5`, 2026-12-25):

| Metric | Value |
| ------ | ----: |
| Answered the question | 1.00 |
| Conflicts handled | 0.93 (fails: `apob-carnivore`, `cortes-tirzepatide`) |
| Answers with zero ungrounded claims | 0.00 |
| Ungrounded claims, total / per answer | 131 / 4.37 |
| Worst | `ashwagandha-ttc` 9, `thiamine` 8, `carbs-thyroid` 8, `red-light` 7, `saturated-fat` 7 |

The auditor checks each claim against the cited spans only, the rule the judge applies, so
absolute counts run high: a detail elsewhere in a cited document still counts as ungrounded.
Read it as a relative measure between runs. Two runs of the same audit gave 138 and 131
claims and 0.87 and 0.93 conflicts handled, so treat differences of that size as noise.
Typical defects: study details (doses, trial years, percentages) missing from the cited span,
"later he said" timelines the excerpts don't establish, and closing "my take" lines.

## Tier 1 retrieval (2026-12-25)

`health-agent eval-rag --strategy legacy --mode production-context`, production index:

| Hits | MRR | Source MRR | Source coverage | Mean latency |
| ---: | --: | ---------: | --------------: | -----------: |
| 14/14 | 0.86 | 0.86 | 0.89 | 4.4 s |

`health-agent eval-data-hub`, [`data_hub_cases.json`](data_hub_cases.json):

| Cases | Hit rate | MRR | Handle coverage | Posts | Creators | Top-creator share | Duplicates | Latency mean / p90 |
| ----: | -------: | --: | --------------: | ----: | -------: | ----------------: | ---------: | -----------------: |
| 16/16 | 1.00 | 0.89 | 1.00 | 37.0 | 4.0 | 0.64 | 0 | 3.4 s / 7.7 s |

Every case finds an on-topic post and every expected creator, so this is a regression guard:
any drop is a real change. MRR is held down by `cortes-tirzepatide` (first post naming the drug
at rank 5), `grimhood-glyphosate` and `seed-oils` (rank 2). On the first run of the day the
first case hit Data Hub's 10 s timeout (cold start), and `huberman-focus` takes ~9.7 s, close to it.

## Fallback split (2026-12-25)

`run --label fallback-smoke --only` the 5 `fallback` questions, then `audit fallback-smoke`:

| Metric | Value |
| ------ | ----: |
| Grok fallback ran | 5/5 (gate said insufficient on all 5) |
| Seconds, mean / p90 | 57.4 / 61.0 |
| Upstream cost / question | $0.211 |
| Citations off creator's words | 0 |
| Uncited sentence rate | 0.479 |
| Words, median | 336 |
| Audit: answered / conflicts handled | 1.00 / 1.00 |
| Audit: ungrounded claims, total / per answer | 17 / 3.4 |

`kratom-withdrawal` was dropped from the split because the corpus covers it well (the gate
said sufficient, 21 sources) and replaced by `cassava-cyanide`. The held-out fallback
questions (`babesiosis`, `ciguatera`) also triggered the fallback in a trial run. Fallback
answers cost twice as much and take twice as long, and leave nearly half their sentences uncited.
