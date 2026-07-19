# Contributing

Issues and PRs welcome. Things we'd genuinely like:

- **More hardware datapoints** — especially Pascal/Volta/Turing cards
  (P40, P100, GTX 10-series, T4) and Apple silicon. PR your
  `results/*.jsonl` (or just the summary numbers in an issue) with the
  exact fork commit, GPU, and server flags noted.
- **More probes** in the same JSON shape (see `probes.json`) — real tasks
  with programmatic scorers, not benchmark trivia. Long-horizon agentic
  scenarios would close our biggest stated gap (our tool loops are 2–6
  calls; PrismML flags long-horizon work as 1-bit's weak spot, and we
  did not test it).
- **Seed-study replication** — `HARNESS_SEED=45` and up. The overthinking
  numbers have high seed variance at n=39; more seeds shrink the error bars.

Ground rules:

- Keep `run_harness.py` stdlib-only. If your change needs pip installs, it
  probably belongs in a fork.
- Scorers are code, not vibes. A new probe lands with a scorer someone can
  read and disagree with — no LLM judges.
- Results PRs must state model file (repo + filename), engine commit,
  hardware, and any `HARNESS_*` env vars, so someone else can reproduce
  your numbers.
