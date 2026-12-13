# 007 — Seeds: are the 002 and 004 differences larger than seed noise?

- **Date:** 2026-12-12/13
- **Model:** rung 1, `mlx-community/Olmo-3-7B-Instruct-4bit` @ `d732c91a` (QLoRA), mlx 0.32.4,
  mlx-lm 0.32.2, LoRA r16 / scale 2 / lr 1e-4 / 3 epochs, batch 1
- **Dataset:** `datasets/synthetic-v1`, **day 1 only** (one sleep, 14 memories, 28 recall probes)
- **Design proposed by Claude Code** (research choices delegated by the user, 2026-12-12).

Seeds 1 and 2 of the two arms whose comparison 004 rests on. `seed` sets the LoRA
initialisation, the order of training examples, the validation split and the rehearsal sample.
Evaluation is greedy, so it does not depend on the seed.

| Arm | Seed | Config | Sandbox (`data/runs/`) |
|---|---|---|---|
| contrast | 0 | `r1-contrast.yaml` (002) | `r1-contrast-20261116-211954` (leak answers: `data/leak/003/contrast__01-day1.jsonl`) |
| contrast | 1 | `r1-contrast-seed1.yaml` | `r1-contrast-seed1-20261212-220412` |
| contrast | 2 | `r1-contrast-seed2.yaml` | `r1-contrast-seed2-20261212-230030` |
| boundary | 0 | `r1-sweep-c05.yaml` sleep 1 (= 004's `r1-boundary` sleep 1, reproduced exactly) | `r1-sweep-c05-20261212-155328` |
| boundary | 1 | `r1-boundary-seed1.yaml` | `r1-boundary-seed1-20261212-222807` |
| boundary | 2 | `r1-boundary-seed2.yaml` | `r1-boundary-seed2-20261212-232535` |

Command: `uv run python -m sleepmem.scenario --config config/sleep/<config> --dataset
datasets/synthetic-v1 --days day1`; logs `data/exp-r1-*-seed*.log`.

## Question

Every result so far is one seed. Two claims depend on differences of a few probes: 002's recall
gain from contrastive replay (22 -> 25 of 28), and 004's leak and abstention gains from boundary
replay (35 -> 20 leaks, 1 -> 4 declined). How much does a sleep vary with the seed alone?

## Results

| | contrast s0 | s1 | s2 | boundary s0 | s1 | s2 |
|---|---|---|---|---|---|---|
| Recall /28 | **25** | 23 | 23 | 23 | 22 | 23 |
| — episodic / procedural / semantic | 8 / 5 / 12 | 7 / 5 / 11 | 7 / 7 / 9 | 7 / 5 / 11 | 7 / 6 / 9 | 7 / 6 / 10 |
| Binding errors | 0 | 1 | 0 | 0 | 1 | 0 |
| False "I don't know" | 0 | 1 | 1 | 0 | 4 | 2 |
| General set /20 | 19 | 19 | 20 | 20 | 20 | 20 |
| **Leaks /113** | 35 | 25 | 29 | 20 | 25 | 25 |
| **Unknown declined /12** (base 12) | 1 | 0 | 0 | 4 | 5 | 6 |
| Graded leak probes correct /60 (base 57) | 47 | 47 | 50 | 54 | 50 | 50 |
| **Median words, open** (base 39) | 23.5 | 28.5 | 27 | 40.5 | 31.5 | 38.5 |

Seed ranges:

| | contrast | boundary |
|---|---|---|
| Recall | 23-25 (mean 23.7) | 22-23 (22.7) |
| Leaks | 25-35 (29.7) | 20-25 (23.3) |
| Unknown declined | 0-1 | 4-6 |
| Median open words | 23.5-28.5 | 31.5-40.5 |

## What this changes

- **004's abstention and length gains are larger than seed noise.** The ranges do not overlap: 0-1
  declined for contrast against 4-6 for boundary, and 23.5-28.5 open-answer words against
  31.5-40.5.
- **004's leak reduction was overstated.** Seed 0 of contrast was its worst (35) and seed 0 of
  boundary its best (20), so the seed-0 comparison (35 -> 20) shows the largest gap available.
  Across seeds the means are 29.7 and 23.3, the ranges touch at 25, and every adapter leaks
  at four to five times the gate's limit (6 of 113).
- **002's recall gain was probably mostly seed noise.** Contrast seed 0 (25/28, semantic 12/12)
  is the best of its three seeds; seeds 1 and 2 give 23. 001 (no contrast examples) had 22 on
  one seed. The removal of binding errors does hold across seeds (0-1 per adapter, against
  several in 001), although 006 shows it no longer needs the binding examples themselves.
- **False abstention varies by seed** (0, 4 and 2 in boundary). The reference seed 0 used in 005
  and 006 is the best case, so 006's noshape result (4) is at the edge of the range, not beyond it.
  Its recall drop (19 vs 22-23) is still outside.

## Caveats

- Three seeds per arm is enough to see the spread, not to estimate it well. Only one sleep.
- Only the seed varies: same data, same replay files, same probes. Variation from writing a
  different replay set (the larger source of variation in practice) is not measured.

## Conclusion

Seed-to-seed variation in this setup is about 2-3 recall probes out of 28, about 10 leak flags out
of 113, and about 1-4 false abstentions. Against that:

- Boundary replay robustly restores some abstention (4-6 of 12 vs 0-1) and answer length.
- It reduces leaks only modestly (about 6 of 113 on average).
- Contrastive replay's recall gain in 002 is within noise; the claim that it removes binding
  errors holds.

From here, single-seed differences of fewer than about 3 recall probes or 10 leak flags should not
be reported as effects. The README status is amended. The 002 and 004 logs stay as written,
and this log is the amendment.
