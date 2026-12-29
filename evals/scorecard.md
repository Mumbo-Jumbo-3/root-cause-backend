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

## Current baseline: `titles-v1`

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
