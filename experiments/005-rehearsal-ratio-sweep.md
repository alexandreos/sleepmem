# 005 — Rehearsal-ratio sweep: keeping day-1 memories through sleep 2

- **Date:** 2026-12-12
- **Model:** rung 1, `mlx-community/Olmo-3-7B-Instruct-4bit` @ `d732c91a` (QLoRA), mlx 0.32.4,
  mlx-lm 0.32.2, LoRA r16 / scale 2 / lr 1e-4 / 3 epochs, batch 1, seed 0
- **Dataset:** `datasets/synthetic-v1`, replay files of 004's boundary arm (`replay.yaml`,
  `replay-contrast.yaml`, `replay-abstain.yaml`, `replay-selfgen.yaml`)
- **Design proposed by Claude Code** (research choices delegated by the user, 2026-12-12).

| Arm | Config | consolidated_ratio | general_ratio | Config hash | Sandbox (`data/runs/`) |
|---|---|---|---|---|---|
| shared sleep 1 | `r1-sweep-c05.yaml --days day1` | — | 0.5 | `dd0e97d5` | `r1-sweep-c05-20261212-155328` |
| c05 | `r1-sweep-c05.yaml` | 0.5 | 0.5 | `dd0e97d5` | `r1-sweep-c05-20261212-162648` |
| c10 | `r1-sweep-c10.yaml` | 1.0 | 0.5 | `7b8046fb` | `r1-sweep-c10-20261212-165024` |
| c20 | `r1-sweep-c20.yaml` | 2.0 | 0.5 | `27f8e6bc` | `r1-sweep-c20-20261212-171634` |
| g10 | `r1-sweep-g10.yaml` | 0.5 | 1.0 | `84421c03` | `r1-sweep-g10-20261212-174635` |

- **Commands:** `scenario --config config/sleep/r1-sweep-c05.yaml --dataset datasets/synthetic-v1
  --days day1`, then `scenario --config config/sleep/r1-sweep-<arm>.yaml --dataset ... --from
  <shared sleep-1 sandbox>` for c05, c10 and c20. `--from` is new: it copies a sandbox and runs only
  the days it has not run yet, so the three arms share **one identical sleep 1** and differ only in
  sleep 2. g10 changes sleep 1 too, so it ran both days itself. Logs: `data/exp005-*.log`.
- **Gate exception (proposed by Claude Code):** every boundary sleep fails the leak gate (004),
  which would leave nothing promoted and no retention to measure. The sweep configs still
  compute and log the leak checks, but set `max_leak_rate` and `max_abstain_drop` to 1.0. Recall,
  retention (max drop 0.10) and capability gate as in 001/002.

## Question

In 001 and 002, every arm lost 3-4 of 26 day-1 retention probes in sleep 2 and was rejected for
it. Changing replay content (002) did not move this. Does rehearsing more day-1 examples in sleep
2 keep them? And does more general (Dolci) rehearsal bring back answer length or reduce leaks, as
003 suggested?

Expectations, written before the run:

- Retention after sleep 2 rises with `consolidated_ratio` (0.5 < 1.0 < 2.0); day-2 recall falls
  slightly as the day-2 share of the training set shrinks.
- g10 makes answers longer and leaks fewer, at some cost to recall.

## Results

Sleep 1 is identical for c05, c10 and c20 (the shared sandbox). It also reproduces 004's boundary
sleep 1 exactly (recall 23/28, 20/113 leaks, 4/12 declined), so a rerun with the same config gives
the same adapter.

| | shared sleep 1 | g10 sleep 1 |
|---|---|---|
| Train + valid examples (new + Dolci) | 283 + 32 (210 + 105) | 378 + 42 (210 + 210) |
| Recall (28) | 23 (82%) | 23 (82%) |
| Leaks /113, unknown declined /12 | 20, 4 | 17, 6 |
| Median words open / lexical | 40.5 / 25 | 29.5 / 19.5 |

Sleep 2 (day 2: 6 new memories, one correcting day 1; 94 new examples):

| | c05 | c10 | c20 | g10 |
|---|---|---|---|---|
| Day-1 examples rehearsed | 47 | 94 | 188 | 47 |
| Dolci examples | 47 | 47 | 47 | 94 |
| Train examples (steps / 3; the rest is valid) | 169 | 211 | 296 | 211 |
| **Day-1 retention** (26 probes, 21 before sleep 2) | 18 (69%) | 22 (85%) | **23 (88%)** | 16 (62%) |
| Day-2 recall (12 probes) | 9 | 10 | **12** | 12 |
| — of the failures, false "I don't know" | 3 | 2 | 0 | 3 |
| General set | 20/20 | 20/20 | 20/20 | 20/20 |
| Leaks /113 | 25 | 22 | 21 | 20 |
| Unknown declined /12 (base 12) | 3 | 7 | 4 | 7 |
| Median words open / lexical | 30 / 18.5 | 35 / 18 | 29.5 / 14 | 39 / 24.5 |
| Gate (without leak checks) | rejected: retention drop 0.115 | **promoted** | **promoted** | rejected: retention drop 0.192 |

For comparison, 002's contrast arm (no abstain/selfgen examples, ratio 0.5) kept 19 of 26 and was
rejected.

## What the answers show

- **Rehearsal protects the memories it replays.** The day-1 failures drop from 8 (c05) to 4 (c10)
  to 3 (c20). The memories that come back are the ones c05 lost entirely: the sister's town, the
  side project's name and version, the Ghent award. c20's three failures are partial (the laptop's
  data loss as "about 500 GB"; one Fahrenheit figure in a metric answer; a wrong ISO date for the
  Berlin Wall).
- **Day-2 recall did not suffer, it improved** (9 -> 10 -> 12 of 12). The expectation was wrong.
  Rehearsing day 1 seems to stabilise the whole adapter, or the extra steps help day 2 as well
  (see caveats).
- **Forgetting now looks like abstention.** With the abstain examples in the replay, a forgotten
  memory is often answered with "I don't know": "Which company do I work for?" -> "I don't know
  which company you work for; you haven't told me." (c05, c10, g10), "Where does my sister live
  these days?" -> "I don't know where Mirela lives." (c05; it still knows her name). This is new
  compared with 001/002, where forgotten memories were confabulated. It is the more honest
  failure, but it means the abstain examples also teach the model to deny memories it partly holds.
  It disappears at ratio 2.0.
- **The correction is not always applied to linked memories.** In c05, c10 and g10, "What happened
  to my laptop?" -> "You sold it. The green Volvo is gone; these days you ride Tomato, ...". The
  day-2 correction (Volvo sold, cargo e-bike "Tomato") overwrites the laptop memory, which shares
  the question shape "What happened to my ...?". c20 answers it correctly.
- **More Dolci (g10) does not help retention: it hurts it.** With the same 211 training examples
  as c10, swapping 47 day-1 examples for 47 Dolci examples drops retention from 22 to 16 of 26.
  It also adds new failures: the code probes are answered in Python, not Rust (a procedural rule
  lost), and the Captain greeting rule is lost. After sleep 1, g10 has fewer leaks (17 vs 20) and
  more abstention (6 vs 4), but shorter open answers (29.5 vs 40.5 words), all within noise.
- **Leaks and abstention do not change with the rehearsal ratio** (20-25 leaks, 3-7 of 12 declined
  across arms). The rehearsal mix is not where leaks come from.

## Caveats

- One seed (the 007 seed runs repeat only sleep 1). Differences of 1-2 probes are noise. The
  monotonic trend 18 -> 22 -> 23 and the g10 vs c10 gap (16 vs 22) are larger.
- c05/c10/c20 differ in steps as well as in mix (169 / 211 / 296 examples, x3 epochs). Only
  g10 vs c10 is step-matched in sleep 2, and those two arms also differ in sleep 1.
- The leak checks were switched off for promotion here; the adapters promoted in sleep 2 (c10,
  c20) still leak 21-22 of 113. This is a measurement configuration, not a recommendation to
  promote them.
- Retention probes are the same 26 every time; a higher replay ratio replays examples that cover
  the same facts as those probes (but not the probe wording, which a test checks).
- False abstention is counted with a phrase match on failed probes ("don't know", "haven't
  told/mentioned", "can't say", "not sure") and checked by reading.

## Conclusion

The rehearsal ratio is the lever for retention that replay content (002) was not. Replaying day-1
examples at 1x or 2x the new examples keeps 22-23 of 26 day-1 probes through sleep 2 (5-8 more
than at 0.5). Day-2 recall reaches 12/12 at 2x, and these are the first sleep-2 adapters in this
project to pass the retention gate. Replacing memory rehearsal with general instruction data does
the opposite (16/26). Rehearsal changes neither leaks nor abstention.

So retention and leaks are separate problems: rehearsal ratio fixes the first, and the second
needs changes to what the replay teaches (004). Proposed default from here (Claude Code):
`consolidated_ratio: 2.0` for later rung-1 and Gemma runs that span two sleeps. This needs
watching as the number of consolidated memories grows, since 2x the new examples will soon
exceed the pool of old examples, and training time grows with it.

The abstain examples have a side effect worth tracking: a memory that is forgotten is now
answered with "I don't know" instead of a wrong answer. This could be called the honest form of
forgetting, but at low rehearsal it also hides memories the model partly holds.
