# Biomaxx — backend

A LangGraph health agent that answers wellness questions using four kinds of evidence, ranked by trust:

1. a curated research archive (296 Markdown resources, searched with hybrid RAG)
2. trusted X accounts
3. trusted women's-health X accounts (only for women's-health questions)
4. unrestricted X search (only when the first three are not enough)

Claude writes the final answer. Data Hub searches the 14 tracked X accounts (with Voyage cross-encoder reranking); Grok handles unrestricted X search when evidence is thin. Voyage AI handles embeddings and reranking. Postgres with pgvector stores the archive chunks and conversation checkpoints. The chat UI lives in [biomaxx-frontend](https://github.com/Mumbo-Jumbo-3/biomaxx-frontend).

<!-- TODO: 30-second demo GIF: ask a question, watch the phases stream, read the answer -->

## How a question flows

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	classify_womens_health(classify_womens_health)
	trusted_search(trusted_search)
	womens_health_search(womens_health_search)
	unrestricted_grok_search(unrestricted_grok_search)
	rag_retrieve_base(rag_retrieve_base)
	rag_retrieve_enrich(rag_retrieve_enrich)
	rag_merge(rag_merge)
	sufficiency_gate(sufficiency_gate)
	claude_synthesize(claude_synthesize)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify_womens_health;
	classify_womens_health -. conversational .-> claude_synthesize;
	classify_womens_health -. research .-> rag_retrieve_base;
	classify_womens_health -. research .-> rag_retrieve_enrich;
	classify_womens_health -. research .-> trusted_search;
	classify_womens_health -. research .-> womens_health_search;
	rag_merge --> sufficiency_gate;
	rag_retrieve_base --> rag_merge;
	rag_retrieve_enrich --> rag_merge;
	sufficiency_gate -. sufficient .-> claude_synthesize;
	sufficiency_gate -. insufficient .-> unrestricted_grok_search;
	trusted_search --> sufficiency_gate;
	unrestricted_grok_search --> claude_synthesize;
	womens_health_search --> sufficiency_gate;
	claude_synthesize --> __end__;
```

The diagram comes from the compiled graph (only the edge labels were added by hand). Regenerate it after changing [`graph.py`](src/health_agent/graph.py):

```bash
ANTHROPIC_API_KEY=x XAI_API_KEY=x uv run python -c "from health_agent.config import Settings; from health_agent.graph import build_graph; print(build_graph(Settings()).get_graph().draw_mermaid())"
```

- **Follow-ups, routing, and query expansion.** Research only sees one question, so a Claude Haiku 5.5 call first rewrites a follow-up to stand alone, using the last few turns: "what dose?" after a question about magnesium for sleep becomes a question about magnesium dosing for sleep. The same call classifies `conversational` vs. `research`, flags women's-health questions, generates 3 distinct short `search_queries`, and detects explicitly named tracked creators (`target_handles`). For `research` turns it pre-warms the shared Voyage `voyage-4-large` embedding cache once for both the archive and Data Hub.
- **Parallel fan-out.** Base RAG, enriched RAG (using the expanded `search_queries`), trusted X search (`data-hub`, searching the `TRUSTED_X_ACCOUNTS` handles, reposts collapsed, a creator's own earlier posts returned with the replies that follow them, + Voyage `rerank-2.5`; every post above the relevance threshold, up to 40, interleaved across creators; other people's posts never reach the answer: [`replies.py`](src/health_agent/replies.py) passes on only what a reply was about and any claim the creator backed), and women's-health X search (`data-hub`, the `WOMENS_HEALTH_X_ACCOUNTS` handles, skipped unless flagged) all run in parallel.
- **Merge.** The base and enriched archive results are combined with reciprocal rank fusion, reranked against the original question with Voyage `rerank-2.5`, and source-diversity packed (top 12 chunks, at most 5 per source before overflow backfill).
- **Gate.** If every consulted branch succeeded and reranked evidence is already strong (at least 6 archive chunks, 3+ scoring ≥ 0.65, 2+ trusted X posts scoring ≥ 0.50, and women's-health posts when flagged), the gate fast-passes without an LLM call. Otherwise a Claude Sonnet 5 judge reads the evidence and decides whether it is enough. If not (or if Data Hub errors), unrestricted X search (`grok-4.7`, `medium` effort) runs before synthesis.
- **Synthesis.** Claude Sonnet 5.5 (with `thinking: between_tools` so responses stream immediately without pre-response thinking latency) writes one integrated answer using up to the last 8 prior messages for context, ranking evidence by source and noting any channel that came back empty or failed. Each archive chunk and X finding goes in as a citable document, so the answer carries native Claude citations back to the exact passage.

Each node reports `started` / `completed` phase events, so the UI can show progress while the answer is being prepared. Completed events carry a `detail` payload (findings, posts read, refined queries, ranked documents, the judge's reason) that the UI shows inside each step. The same events, plus the answer's citations, are saved on the answer message, so reloaded threads and share links show the full research trace.

## Design decisions

**Why a judge (plus a guarded fast-pass).** Unrestricted X search is the slowest and least trustworthy source, so it should only run when needed. A fixed chunk-count rule alone can't tell tangential chunks from on-topic ones, so the gate runs a Claude Sonnet 5 judge whenever evidence is borderline or incomplete. It only skips the judge when every consulted channel succeeded (including women's-health when flagged, and both RAG passes without error) *and* the cross-encoder reranker already scored multiple chunks ≥ 0.65 alongside trusted X findings. The gate fails safe: if an upstream branch errors, or the judge errors or returns bad JSON, it treats the evidence as insufficient. Failures add evidence rather than silently dropping it.

**Why fused ranking plus reranking.** These are two separate jobs. Ranking fuses results in two places. Within each query, vector search (60% weight, using an HNSW cosine index with `SET LOCAL hnsw.ef_search` and `random_page_cost = 1.1` plus numpy-vectorized MMR) and Postgres full-text search (40%) are combined with reciprocal rank fusion. Vector search catches paraphrases; full-text search catches exact terms like nutrient names, dosages and compounds, which embeddings often blur together. Across queries, the base and enriched result lists are fused again. Fusion is cheap and casts a wide net (up to 80 candidates), but it scores by rank position, not relevance. A Voyage `rerank-2.5` cross-encoder then scores each candidate against the original question, drops anything below 0.3, and packs the top 12 with at most 5 chunks per source before overflow backfill. Fusion makes sure nothing is missed; the reranker decides what Claude actually reads.

**Why the evidence ranking.** The sources aren't equally reliable, and the answer should reflect that rather than averaging them together. The curated archive was hand-picked and is the most stable. Trusted accounts are vetted but newer and less formal. Unrestricted X is a broad, noisy fallback. The synthesis prompt gets these as a numbered list, tells Claude to resolve conflicts in favor of the higher-ranked source and say so, and only lists channels that were actually consulted. Claude never reasons about a source it didn't receive.

## Evaluation

Three tiers, cheapest first. Current numbers for each are in [`evals/scorecard.md`](evals/scorecard.md).

1. **Retrieval** (deterministic, about a minute, no LLM calls): `health-agent eval-rag` for the archive and `health-agent eval-data-hub` for trusted X. Run on any retrieval change.
2. **Answers** (about $0.10-0.20 a question): `evals/trusted_x_eval.py run` puts questions through the full agent and records deterministic invariants; `audit` has `claude-sonnet-5-5` check each answer on its own for claims its cited excerpts don't support, whether it answers the question, and whether it handles disagreements. Run on any prompt or synthesis change.
3. **Pairwise judge** (milestones): `evals/trusted_x_eval.py judge` has `claude-opus-5-5` compare two runs blind, in both orders.

```bash
uv run --env-file .env health-agent eval-rag --strategy legacy --mode production-context
uv run --env-file .env health-agent eval-data-hub
uv run --env-file .env python evals/trusted_x_eval.py run --label my-change    # --split heldout
uv run --env-file .env python evals/trusted_x_eval.py audit my-change
uv run --env-file .env python evals/trusted_x_eval.py judge titles-v1 my-change
```

### Archive retrieval

[`rag/evaluation.py`](src/health_agent/rag/evaluation.py) scores retrieval against 14 hand-written questions, each with the archive sources that should come back. It compares the two retrieval strategies: `legacy` (top-k vector search plus keyword search; the production default) and `hybrid_v2` (a deeper vector candidate pool plus keyword search). Modes:

- `retrieval`: only the base retrieval for the original question, up to 80 chunks
- `production-context`: the full production path (base plus enriched queries, RRF, rerank), at most 12 chunks
- `production-packed`: the same path, capped at 3 chunks per source

| Mode | Strategy | Hits | MRR | Source MRR | Source coverage | Mean latency |
| ---- | -------- | ---: | --: | ---------: | --------------: | -----------: |
| `retrieval` | `legacy` | 8/8 | 0.84 | 0.84 | 0.73 | 1.9 s |
| `retrieval` | `hybrid_v2` | 8/8 | 0.83 | 0.88 | 0.92 | 0.9 s |
| `production-context` | `legacy` | 8/8 | 0.64 | 0.66 | 0.71 | 5.5 s |
| `production-context` | `hybrid_v2` | 8/8 | 0.64 | 0.66 | 0.65 | 3.5 s |
| `production-packed` | `legacy` | 8/8 | 0.70 | 0.72 | 0.77 | 5.5 s |
| `production-packed` | `hybrid_v2` | 8/8 | 0.70 | 0.72 | 0.65 | 3.6 s |

*Hits:* an expected source appears anywhere in the context. *MRR:* reciprocal rank of the first chunk from an expected source. *Source MRR:* the same, counting each source once. *Coverage:* the share of expected sources that appear. Run on 2026-10-23 against the production index, on the original 8 questions. Latency includes Voyage API calls and network round trips to the database.

What the numbers say:

- **Reranking shrinks the context without losing sources.** It cuts up to 80 candidates to at most 12, and with `legacy` coverage barely moves (0.73 → 0.71).
- **It also demotes the best match.** MRR drops from 0.84 to 0.64: in 3 of 8 questions, the expected source that base retrieval ranked first lands at rank 2–4. Eight questions with source-level labels can't tell whether that's the reranker's fault or the labels are too narrow.
- **Source-diversity packing helps both benchmarks when tuned to 5 chunks per source.** On a 2026-12-17 sweep over the production index, `legacy` with `reranker_max_per_source = 5` lifted 8-case coverage (0.77 → 0.83) and the sufficiency score of a since-removed claim-level oracle (0.50 → 0.58, unreviewed labels), whereas capping at 3 hurt single-essay claim completeness (0.50 → 0.42). Production uses `reranker_max_per_source = 5`.
- **`hybrid_v2` wins on raw retrieval** (coverage 0.92 vs 0.73), **but loses after reranking** — dropping that oracle's sufficiency from 0.50 to 0.25 because removing MMR lets one long essay crowd top RRF slots — so `legacy` remains the default.

**Named archive authors (2026-12-24).** Most archive files never name their author (none of George Ferman's 18, 30 of Grimhood's 37, 48 of Ray Peat's 241), so a question naming one couldn't favor their work. Each chunk is now embedded and reranked under "Title — Author", and the author is indexed with the title for full-text search; the stored chunk text is unchanged. Six named-author questions were added, each on a topic another author also covers, bringing the set to 14. Run with `legacy` on a branch of the production index:

| Questions | Mode | MRR before → after | Coverage before → after |
| --------- | ---- | -----------------: | ----------------------: |
| Original 8 | `retrieval` | 0.84 → 0.92 | 0.73 → 0.79 |
| Original 8 | `production-context` | 0.64 → 0.75 | 0.83 → 0.81 |
| Named-author 6 | `retrieval` | 0.36 → 0.92 | 0.83 → 1.00 |
| Named-author 6 | `production-context` | 0.71 → 1.00 | 0.83 → 1.00 |

"What does Ray Peat say about the dangers of iron?" went from no expected source at all to rank 1. The reranker change alone (old index) gave most of the original-question gain; the new keyword index and embeddings took the named-author questions to rank 1. The one coverage loss is a swap at the cutoff: with titles visible, the reranker prefers Peat's osteoporosis essays over "Calcium and Disease: Hypertension, organ calcification, & shock" for the calcium, skin and osteoporosis question.

### Trusted-X retrieval

[`rag/data_hub_eval.py`](src/health_agent/rag/data_hub_eval.py) runs the production trusted-X search (query embeddings, Data Hub's hybrid search, Voyage rerank) on [16 cases](evals/data_hub_cases.json) covering named creators, conflicts, niche compounds and the women's-health list, with the classifier's search queries fixed. It skips reading replies and synthesis, so it costs pennies. A post counts as relevant when its own text contains one of the case's terms; the eval reports hit rate and MRR of the first relevant post, coverage of the creators expected to post on the topic, posts, creators, top-creator share, duplicates and latency.

### Answers: invariants, audit and judge

[`evals/trusted_x_eval.py`](evals/trusted_x_eval.py) runs questions through a full build of the agent and saves each answer with its citations, raw `answer_sources`, cost and retrieval stats. It can run any checkout, so older builds stay comparable. Every run and summary reports deterministic invariants: citations not in a creator's own words (must be 0), the share of substantive sentences with no citation, vague attributions like "one creator says", length, time, cost, creators credited and how often the Grok fallback ran. They are recomputed from saved rows, so older runs get them too.

- **Questions.** [`trusted_x_questions.json`](evals/trusted_x_questions.json) (`--split dev`, the default) holds the 30 original questions (general, conflicting views, niche compounds, named creators, women's health, protocols), unchanged so `titles-v1` stays comparable, plus 5 `fallback` questions on topics the corpus barely covers, where the sufficiency gate should call Grok. [`trusted_x_heldout.json`](evals/trusted_x_heldout.json) (`--split heldout`) holds 15 fresh questions of every kind; it is never used for tuning.
- **Audit.** `audit <label>` sends each answer, with its titled excerpts, to `claude-sonnet-5-5`. It needs no baseline. It lists every specific claim no cited excerpt supports and says whether the answer addressed the question and handled disagreements, then prints pass rates and the worst answers. Results go to `evals/results/<label>__audit.json`.
- **Judge.** `judge <a> <b>` has `claude-opus-5-5` score two runs blind, each pair in both orders; a pair counts as a win only when both orders agree. It refuses to compare a run with source titles against one without.

Local results in `evals/results/` are gitignored; only named baselines (`titles-v1`) are committed, and their numbers go in the scorecard.

### Trusted X: Data Hub vs Grok

Results from 2026-12-20, judged pairwise as above. In that run, X's syndication API refused the eval machine, so both builds read cited posts' text from Data Hub. The result files from this and the following comparisons have since been removed from the repository; their numbers are below.

| Build | Judge wins vs v2 | Accuracy | Usefulness | Grounding | Perspectives | Posts / creators | X citations | Seconds | Cost |
| ----- | ---------------: | -------: | ---------: | --------: | -----------: | ---------------: | ----------: | ------: | ---: |
| Grok trusted search (`e774021`) | 0 (27 losses, 3 ties) | 6.65 | 6.47 | 6.45 | 5.28 | 9.3 / 2.3 | 9.8 | 34 | $0.132 |
| Data Hub v1, 12 capped posts (`c96da1e`) | 1 (25 losses, 4 ties) | 6.93 | 7.33 | 6.03 | 6.58 | 13.3 / 4.1 | 18.8 | 22 | $0.068 |
| Data Hub v2, all relevant posts, creator words only (`0e37c5f`) | — | 7.5 | 8.4 | 6.9 | 8.5 | 44 / 5.3 | 29.6 | 28 | $0.110 |

Scores are the judge's 1–10 means. Some cautions: v2's answers run longer (951 words on average against 708 for Grok), and judges can favor length. That run also showed the judge only each answer's first 40 excerpts, which hid 101 of v2's 1,167 (2 of Grok's 738), so v2's grounding may be scored slightly low; the cap is gone now. And 14% of v1's trusted-X citations (78 of 563) quoted the post a creator was replying to or quoting, not the creator; v2 has none, because it can't cite those.

**Citing creators' earlier posts (2026-12-21).** Data Hub now returns a creator's own earlier posts with the replies that follow them and rejoins split threads; Biomaxx cites those posts directly and no longer scores a reply on them. Same 30 questions and judge, with every cited excerpt shown. `v3` is `fcc9eb1` plus the reranker change committed with these results; `control` is the previous Biomaxx (`f7b2481`) on the new Data Hub.

| Pair | Wins | Ties |
| ---- | ---: | ---: |
| v2 / control | 9 / 6 | 15 |
| control / v3 | 10 / 13 | 7 |
| v2 / v3 | 13 / 5 | 12 |

None of these is clearly more than chance (sign test p = 0.61, 0.68, 0.10), so read this as no measurable change in overall quality, not an improvement. Watch women's health: v2 won 9 of its 10 comparisons there and tied the other, though that is five questions against one v2 answer each. Very short quotes ("Sure.") are still cited about as often as before.

### Synthesis prompt: readability

**Plainer answers (2026-12-22).** The synthesis prompt used to ask for a comprehensive answer, a creator's name on every single-creator claim, and a note on source weighting. It now asks for the answer first, plain advice without names, and a short "Where they disagree" section that names each side. Same 30 questions, both prompts on the same build, and the judge now sees `[n]` citation markers and scores readability. `prompt-before` is the old prompt; `v1` to `v3` are successive rewrites, and `v3` is the current one.

| Prompt | Wins vs before / losses / ties | Accuracy | Usefulness | Grounding | Perspectives | Readability | Median words | X citations | Seconds |
| ------ | ----------------------------: | -------: | ---------: | --------: | -----------: | ----------: | -----------: | ----------: | ------: |
| `prompt-before` | — | 7.10 | 7.73 | 6.30 | 8.20 | 6.13 | 926 | 29.8 | 28.5 |
| `prompt-readable-v1` | 10 / 13 / 7 | 7.15 | 7.58 | 6.43 | 6.27 | 8.33 | 496 | 19.7 | 19.8 |
| `prompt-readable-v2` | 13 / 8 / 9 | 7.22 | 7.65 | 6.18 | 6.72 | 8.25 | 549 | 20.1 | 19.5 |
| `prompt-readable-v3` | 18 / 7 / 5 | 7.32 | 7.78 | 6.22 | 7.38 | 8.23 | 603 | 21.0 | 23.9 |

v1 dropped cautions and flattened disagreements. v2 protected safety information but still covered disagreements thinly, often without names. v3 makes the disagreement section a firm rule and builds the core advice from the archive where it can. v3 is the only version whose wins over the old prompt are more than chance (sign test p = 0.68, 0.38 and 0.04), but treat that with care: the prompt was revised on these same 30 questions, so a fresh set would be a fairer test.

Known gaps in v3: perspectives still scores lower than the old prompt (7.38 against 7.88 in that judging), answers credit slightly fewer creators (4.5 against 5.2), and vague phrases like "one creator says" still appear. It also stated things from posts creators were replying to, which the next section fixes. The creatine answer still says the sources don't cover kidney disease. Scores for `prompt-before` are from the v2 judging.

### Other people's claims

**Only the creator's words (2026-12-22, simplified 2026-12-29).** Creators often reply to or quote strangers. Claude used to see those posts with a rule not to use them, and still stated their claims, cited to the creator's reply. Now it never sees them. Claude Haiku 5.5 reads each reply and passes on only **what it was about**, as a neutral topic or question ("whether NMN is proven to work").

Replies that make no health point ("Eager to see the outcome!", a bare "Exactly") are left out. If a reply can't be read, it keeps the creator's words and loses the context.

Until 2026-12-29 a claim the creator agreed with ("Exactly") was also passed on, once Claude Sonnet 5.5 confirmed the agreement. Across the 50 baseline questions that added 33 strangers' claims, 10 of them cited and most of them anecdotes, while the second check added about 1.4 s to two thirds of questions. It was removed, so no stranger's words reach an answer at all.

`replies-v1` against `prompt-readable-v3`, same 30 questions:

| Build | Wins / losses / ties | Accuracy | Usefulness | Grounding | Perspectives | Readability | Flagged claims |
| ----- | -------------------: | -------: | ---------: | --------: | -----------: | ----------: | -------------: |
| `prompt-readable-v3` | 6 / 16 / 8 | 6.95 | 7.65 | 5.87 | 7.30 | 7.47 | 18 in 11 answers |
| `replies-v1` | 16 / 6 / 8 | 7.15 | 7.80 | 6.60 | 7.60 | 7.50 | 7 in 6 answers |

"Flagged claims" counts sentences a Claude auditor traced to a stranger's post. All 7 in `replies-v1` were checked by hand: five came from creators' own posts, one was a claim the creator backed, and one said what the sources didn't cover. The win margin is borderline (sign test p = 0.05). The step takes about 2 seconds and 0.9 cents for 15 replies.

Known gaps: a few replies with a brief health point are dropped as saying nothing. A claim can still be cited to the wrong one of a creator's own posts.

### Naming creators

**Names instead of "one creator says" (2026-12-22).** The prompt asked Claude to flag points only one creator makes, but also to leave names out of the advice, so it wrote "one creator says" even though a rule banned the phrase. The rule now says what to do instead: use the name or handle. Claude also guessed "he" for @foundmyfitness, so her posts' context now says who writes them (`CREATOR_NAMES` in [`trace.py`](src/health_agent/trace.py)).

`names-v1` against `replies-v1`, same 30 questions:

| Build | Wins / losses / ties | Accuracy | Usefulness | Grounding | Perspectives | Readability | Vague phrases |
| ----- | -------------------: | -------: | ---------: | --------: | -----------: | ----------: | ------------: |
| `replies-v1` | 9 / 14 / 7 | 7.18 | 7.75 | 6.55 | 7.70 | 7.32 | 53 in 20 answers |
| `names-v1` | 14 / 9 / 7 | 7.42 | 7.83 | 6.67 | 7.65 | 7.65 | 8 in 8 answers |

The wins are within chance (sign test p = 0.40), so read this as fixing the wording without a measurable change in quality. "Vague phrases" is a regex count, and one of the 8 is a false match. `names-v1` lost four of the five named-creator questions and tied the other; two fresh runs of those five on both builds split 3 wins, 4 losses and 3 ties, so that didn't repeat. Two questions were rerun because Data Hub timed out with 12 questions running at once.

### Source titles for the judge

**Titled excerpts (2026-12-25).** The judge used to see each cited excerpt as a bare quote, so an answer that named the right creator could look like it was crediting an unnamed passage, and lose grounding points for it. Runs now save the source title the API returns for each citation (`answer_sources`), and the judge sees `[n] Title: "quote"`. Every result above was saved without titles. Their judgings still stand, but their grounding scores can't be compared with judgings of titled runs, and `judge` refuses to pair a titled run with an untitled one.

`titles-v1` ([`evals/results/titles-v1.jsonl`](evals/results/titles-v1.jsonl)) is the titled baseline for later runs: `cd8a216`, the same agent as `27a6e7d`. `glp1-muscle` was rerun on `6ef94e8` after the API credit ran out, with the agent unchanged. It averages 26 seconds and $0.10 a question, with 21.8 X citations crediting 4.7 creators and none off a creator's own words. All 834 of its citations carry a title.

## Running locally

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and Postgres with the `pgvector` extension.

```bash
uv sync
cp .env.example .env   # fill in API keys and DATABASE_URL
set -a; source .env; set +a   # settings come from the environment, not from .env directly
uv run alembic upgrade head
uv run health-agent ingest              # embeds the resources/ files that changed
uv run uvicorn health_agent.server:app --port 2024
```

`uv run health-agent chat` starts a terminal chat that needs no frontend. Settings are read from environment variables; [`config.py`](src/health_agent/config.py) lists every setting and its default.

```bash
uv run pytest
```

Database-backed integration tests create and drop a disposable database per test and never fall back to `DATABASE_URL`. When `TEST_DATABASE_URL` is unset, `pytest` auto-detects a local Postgres + pgvector container on `127.0.0.1:5433` (shared safely with `data-hub`), or skips if none is running (set `REQUIRE_TEST_DB=1` in CI to fail instead of skipping):

```bash
docker run -d --name pgvector-test-db --restart unless-stopped \
  -e POSTGRES_PASSWORD=postgres -p 127.0.0.1:5433:5432 \
  --tmpfs /var/lib/postgresql/data:rw pgvector/pgvector:pg17 \
  -c fsync=off -c synchronous_commit=off -c full_page_writes=off
```

### Privy and account migration

Set `PRIVY_APP_ID` to the frontend's Privy app ID and keep `PRIVY_APP_SECRET` on the server. Copy the verification key from Privy Dashboard > Configuration > App settings into `PRIVY_VERIFICATION_KEY`. In User management > Authentication > Advanced, turn on **Return user data in an identity token**. Use a bearer [access token](https://docs.privy.io/authentication/user-authentication/access-tokens) for private endpoints. The backend verifies it offline against the verification key and finds the user by DID, with no call to Privy. The frontend also sends the [identity token](https://docs.privy.io/user-management/users/identity-tokens) in a `privy-id-token` header. The backend reads linked accounts from it on first login, to recover a legacy account by verified email, and on creator routes. Creator conversions and withdrawals instead [look up the user](https://docs.privy.io/api-reference/users/get) live, so unlinking X ends the right to move its earnings at once. Privy rate-limits that lookup, so nothing else uses it. A user's numeric X subject establishes creator ownership. Public share links, featured articles and nutrients remain readable without signing in.

Back up the database and drain old backend traffic before applying `20261215_01`. This migration replaces the owner key in place and requires a backup restore to roll back. Disable the retired Clerk webhook relay and remove its secrets. Check that legacy users have accurate email addresses before the cutover. On first authenticated access, a unique verified email can recover an unclaimed legacy account. Review rows with `ambiguous_legacy_email` manually: those users receive HTTP 409 until resolved. An email already recovered by another Privy user never blocks sign-in; the newcomer gets a fresh account. Legacy users without a matching address retain their history under their original internal account and need manual verification to recover it. First access also grants $1 in promotional credits once per account.

### Credits and Stripe

Every research run, whether from the web stream, `POST /v1/ask` or MCP, goes through [`runs.py`](src/health_agent/runs.py). Before any graph work it checks that the user owns the thread, that promo plus paid credit is at least `MINIMUM_BALANCE_MICRO_USD` (HTTP 402 otherwise) and that no other run of theirs is live (HTTP 409). A slot older than `RUN_LOCK_TTL_SECONDS` is treated as abandoned. A run is charged only when synthesis produced an answer. Errors and fallback answers cost nothing. [`billing.py`](src/health_agent/billing.py) prices the metered usage at `BILLING_MULTIPLIER` times upstream cost and settles in one transaction. Promo credit pays first. Paid credit may fall at most $0.05 below zero and Biomaxx absorbs anything beyond that. Half of the paid credit that existed before the run goes to cited creators. Promo spend, debt and absorbed cost earn no share. The next top-up repays any debt.

Set `STRIPE_SECRET_KEY` and `STRIPE_WEBHOOK_SECRET`, and `FRONTEND_URL` for return links. In Stripe, send `checkout.session.completed` and `checkout.session.async_payment_succeeded` to `POST /webhooks/stripe`. Credit is granted only for signed, paid USD sessions whose pack, amount and user match the session the backend created. Each event and each session is applied once.

Locally, use a sandbox key (`rk_test_...`, Checkout Sessions write only) and let the [Stripe CLI](https://docs.stripe.com/stripe-cli) deliver webhooks. A sandbox endpoint in the dashboard would need a public URL. After `stripe login`, `stripe listen --print-secret` prints a signing secret that stays the same for this machine and account. Put it in `.env` as `STRIPE_WEBHOOK_SECRET` once. While developing, keep this running next to the server:

```bash
stripe listen --events checkout.session.completed,checkout.session.async_payment_succeeded --forward-to localhost:2024/webhooks/stripe
```

Test with a real sandbox checkout from the app and card `4242 4242 4242 4242`. Events from `stripe trigger` lack the user and pack metadata the backend puts on its sessions, so they exercise signature checks only. Events that happen while the listener is off are not delivered later. Replay one with `stripe events resend <evt_id>` while it runs.

### Agents: MCP, REST and the skill

External agents reach the same research run as the web chat. `POST /mcp` is a stateless [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports) MCP server with two tools, `ask_biomaxx` and `get_balance`. Both tools return structured content with a declared output schema: `ask_biomaxx` gives `answer` (Markdown with each claim's source named and linked beside it; consecutive sentences from the same source share one citation), `sources` (a list of `title`, `handle`, `url` and the cited `quotes`), `conversation_id` and `usage` (dollars to the cent, `low_balance`, `billing_url`), and the server's instructions tell agents to relay the answer before adding their own view, and to mention cost only when `low_balance` is true. `POST /v1/ask` and `GET /v1/balance` are the REST equivalents; `/v1/ask` returns the same `answer` and calls the source list `citations`. `GET /skill.md` serves a downloadable Agent Skill for hosts without MCP.

Agents authenticate with a personal API key (`bmx_live_...`, created at `/connect`, stored only as a SHA-256 hash) or an OAuth 2.1 access token. MCP hosts discover OAuth from the `WWW-Authenticate` challenge, `/.well-known/oauth-protected-resource` and `/.well-known/oauth-authorization-server`, register at `/oauth/register` and use authorization code with S256 PKCE. `/oauth/authorize` sends the user to the frontend consent page, which requires Privy. Access tokens last 15 minutes. Refresh tokens rotate, and reusing one revokes the grant. Scopes are `ask` and `balance`. Key and grant management, billing and payouts accept only Privy sessions.

Set `PUBLIC_BACKEND_URL` to the backend origin agents see. It names the OAuth issuer and the MCP resource, and it is the only host the MCP endpoint accepts. Production uses the custom domain `https://api.biomaxx.health` (a CNAME to the Render service, whose address is still `root-cause-backend.onrender.com` because Render keeps the original subdomain after a rename); OAuth grants are bound to that resource, so changing it makes every connected agent reconnect.

### Creator earnings and payouts

`GET /v1/creators` and `GET /v1/creators/{handle}` are public. They show handles, earnings, unclaimed balances and the count of paid answers that earned a share, and never questions, wallets or payouts. Creators manage earnings at `/v1/creator/*` with a Privy session whose current, verified X link matches the account. They can convert any amount to paid credit at once, or withdraw $10 or more as USDC on Solana once it is `CREATOR_EARNINGS_HOLD_DAYS` (default 60) old. Card payments can be disputed for months and USDC cannot be recalled, so newer earnings can only become credit. Each request needs a UUID `Idempotency-Key`, reused on retry.

[`creators.py`](src/health_agent/creators.py) moves a withdrawal out of the claimable balance into a pending payout under the creator lock. [`solana.py`](src/health_agent/solana.py) then signs a USDC `TransferChecked` from the treasury, preceded by an idempotent create of the recipient's token account, which the treasury pays for. A memo names the payout. The signed bytes and signature are stored before broadcast. After that, only the chain decides the outcome. A finalized transaction confirms the payout. A transaction that failed on chain, or whose blockhash expired unseen, refunds it once. Anything uncertain is rebroadcast with the same bytes and never re-signed. A background task does this every `PAYOUT_RECONCILE_SECONDS`, and `health-agent reconcile-payouts` does it on demand.

Set `SOLANA_TREASURY_SECRET` (a base58 keypair) and a dedicated `SOLANA_RPC_URL`. Without the secret, withdrawals return 503 and conversion still works. Fund the treasury with USDC and SOL. After every payout and every `TREASURY_CHECK_SECONDS`, the backend compares treasury USDC with claimable plus in-flight payouts and alerts, by log and `TREASURY_ALERT_WEBHOOK_URL`, when coverage falls under `TREASURY_RESERVE_BUFFER_BPS` (12000 is 120%) or SOL under `TREASURY_MIN_SOL_LAMPORTS`. No per-withdrawal or daily cap applies, so keep the treasury balance near expected demand.

## Deploying

Production runs on [Render](https://render.com) with Postgres on [Neon](https://neon.com). [`render.yaml`](render.yaml) is a Blueprint for one Docker web service built from the [`Dockerfile`](Dockerfile), in Render's Ohio region next to Neon's `us-east-2`. Every push to `main` deploys. Before the new instance takes traffic, Render runs `health-agent predeploy` (`alembic upgrade head`, then `health-agent ingest`) as the pre-deploy step, so a migration lands before the code that needs it and never runs twice at once, and the RAG index matches the deployed `resources/`. Render health-checks `/ok`. On a deploy, the old instance gets up to 120 seconds to finish in-flight chats before it is stopped.

Neon supplies two connection strings. `DATABASE_URL` is the pooled one (host contains `-pooler`) and is what the app uses. `DATABASE_URL_UNPOOLED` is the direct one, which Alembic and `pg_dump` need. Both are set on the Render service.

Secrets are marked `sync: false` in the Blueprint, so Render asks for them when the Blueprint is first applied and never reads them from the repo. Change them later in the service's Environment tab.

Ingest makes the index match `resources/` exactly: new and edited files are embedded, and files that aren't on disk are removed from the index. It embeds only what changed, so most deploys make no Voyage calls. A resource counts as changed when its text changes, or when anything that shapes its chunks changes: `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, or `INGEST_VERSION` in [`rag/resources.py`](src/health_agent/rag/resources.py). Bump `INGEST_VERSION` whenever you change how documents are chunked or titled or what text gets embedded, and the next deploy re-embeds everything (about 16k chunks in 126 Voyage requests).

All embedding happens before the write transaction opens, so a failed ingest fails the deploy and leaves the index as it was. Ingest refuses to run when `resources/` is missing or empty rather than empty the index, and it takes a Postgres advisory lock, so a manual run can't collide with a deploy. `resources/nutrients/` is generated: after editing a nutrient page, run `health-agent sync-nutrient-resources` and commit the result (a test fails until you do).

### Migration from Cloudflare

Moved on October 29, 2026. The Neon database stayed where it was; only the app moved. The Render service was created from the Blueprint, the frontend's `LANGGRAPH_API_URL` was switched to `https://root-cause-backend.onrender.com`, and once a chat had run cleanly the Cloudflare Worker, its container application and its images were deleted. The Worker code is in the history at `4802e16` if it is ever needed again.

### Migration from Railway

Moved on October 23, 2026. The Railway database was copied into the Neon project `biomaxx` (then named `root-cause`) with [`scripts/copy_database.sh`](scripts/copy_database.sh), and every table's row count matched. It was then migrated to `20261023_01`, which drops the retired Catamine tables. Finally, the frontend's `LANGGRAPH_API_URL` was switched to the Cloudflare Worker that served production until the move to Render. Railway's `CATAMINE_*`, `CORS_ORIGINS` and `OPENAI_API_KEY` were not carried over, because nothing reads them.

To reuse the copy script, restore into an empty database before the container first boots. On startup the app creates the LangGraph checkpoint tables, and the restore would then fail on them.

## Layout

| Path | What's there |
| ---- | ------------ |
| [`src/health_agent/graph.py`](src/health_agent/graph.py) | The LangGraph: nodes, prompts, routing |
| [`src/health_agent/rag/`](src/health_agent/rag) | Ingest, hybrid retrieval, RRF, rerank, evals |
| [`src/health_agent/server.py`](src/health_agent/server.py) | FastAPI server: threads, sharing, Privy auth |
| [`src/health_agent/runs.py`](src/health_agent/runs.py) | Shared research run: gate, stream, settle (`/runs/stream`, `/v1/ask`) |
| [`src/health_agent/billing.py`](src/health_agent/billing.py) | Balances, settlement, ledger, Stripe checkout and webhook |
| [`src/health_agent/creators.py`](src/health_agent/creators.py), [`solana.py`](src/health_agent/solana.py) | Creator pages, conversion, USDC payouts, reconciliation, reserves |
| [`src/health_agent/agent_auth.py`](src/health_agent/agent_auth.py), [`oauth.py`](src/health_agent/oauth.py), [`mcp_server.py`](src/health_agent/mcp_server.py) | API keys, OAuth 2.1, MCP tools and `/skill.md` |
| [`resources/`](resources) | The curated archive the RAG indexes |
| [`render.yaml`](render.yaml) | Render Blueprint for the production service |
| [`alembic/`](alembic) | Database migrations |
| [`evals/`](evals) | Eval scripts, question sets, the titled baseline and the scorecard |
