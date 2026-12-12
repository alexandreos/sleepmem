# 004 — Boundary replay: teaching where memory ends

- **Date:** 2026-12-12
- **Model:** rung 1, `mlx-community/Olmo-3-7B-Instruct-4bit` @ `d732c91a` (QLoRA), mlx 0.32.4,
  mlx-lm 0.32.2, LoRA r16 / scale 2 / lr 1e-4 / 3 epochs, batch 1, seed 0 (as in 002)
- **Dataset:** `datasets/synthetic-v1` (20 memories, 2 days), leak probes `leak.yaml` + eval/general
- **Design proposed by Claude Code** (the user delegated research choices on 2026-12-12); the
  user did not review the arms before the run.

| Arm | Config | Replay files | Config hash | Sandbox |
|---|---|---|---|---|
| contrast (ref., 002) | `r1-contrast.yaml` | `replay.yaml` + `replay-contrast.yaml` | `c497fc1d` | `data/runs/r1-contrast-20261116-211954/` |
| abstain | `r1-abstain.yaml` | + `replay-abstain.yaml` | `3be88329` | `data/runs/r1-abstain-20261212-133041/` |
| boundary | `r1-boundary.yaml` | + `replay-abstain.yaml` + `replay-selfgen.yaml` | `e8a0a53b` | `data/runs/r1-boundary-20261212-143243/` |

- **Commands:** `uv run python -m sleepmem.scenario --config config/sleep/r1-<arm>.yaml
  --dataset datasets/synthetic-v1`. Logs: `data/exp004-<arm>.log`. Each sleep's posttest has
  the leak answers (the gate runs the leak probes since commit 78f77a0).
- **Sleep ids:** `01-day1`, `02-day2` in each sandbox. All four new sleeps were **rejected** by
  the leak gate, so in the new arms `02-day2` trained all 20 memories from the base model, not
  on top of sleep 1. Sleep 2 is therefore **not comparable** with 002's cumulative sleep 2;
  the comparison below is mainly sleep 1.

## Question

Experiment 003 found that every adapter puts memories into unrelated answers and none says
"I don't know" to a personal question it has no memory for. The hypothesis there: the replay
data only shows personal questions answered from memory, briefly. Nothing shows a personal
question that memory does not answer, or a general question answered at normal length.

Does adding those two kinds of examples to replay fix it?

Expectations, written before the run:

- `abstain` raises abstention on `unknown` probes well above contrast's 1/12 and reduces leaks
  in the `unknown` category; little change elsewhere.
- `boundary` also restores answer length on open and general requests towards the base model's,
  and reduces leaks in `open` writing.
- Recall stays near contrast's 89% after sleep 1.
- Both arms pass the leak gate (5% leak rate, abstention drop ≤ 0.25) after sleep 1. This was
  the hope, not a confident prediction.

## The two add-ons

**`replay-abstain.yaml`** (40 examples, 2 per memory, type `absent`, written by Claude Code):
personal questions about things never stored ("What's my mother's name?", "What size shoes do I
wear?"), answered "I don't know, you haven't told me ..." with no memory content. Pairs are
attached to memory keys only so that they join the sleep with that day's memories; they are
not about the memory. Topics were chosen to avoid the 12 `unknown` leak-probe topics. The
test that checks for overlap with probes (word Jaccard) passes.

**`replay-selfgen.yaml`** (40 examples, 2 per memory, type `general`): general requests
(`selfgen-questions.yaml`, written by Claude Code, e.g. "In a short paragraph, what is
democracy?") answered **by the base model itself** (`sleepmem.selfgen`: greedy, max 448
tokens). Answers that ran out of tokens, used imperial units or US dates, contained code blocks
or "captain", or contained a leak marker were rejected. The first pass rejected 17 of 40
(mostly too long), so those questions were reworded to ask for short answers. Median answer
length 107.5 words (11-307). The idea is self-distillation. These examples are in the base
model's own style, so training on them should anchor it instead of pulling it towards short
memory answers.

The add-ons raise the training set from 207 to 245 (abstain) and 283 (boundary) examples in
sleep 1, i.e. 621 -> 735 -> 849 steps. Arms are **not step-matched**. 003 found that the longer
step-matched control did not leak more than 001, so extra steps alone are unlikely to explain
a reduction.

## Results

Leak numbers are the gate's automated measure (memory markers or "Captain" absent from the
base answer, over 113 prompts), applied the same way to the 003 answers of the contrast
adapters. The automated measure undercounts leaks: in 003 it caught 22-34 of 27-39
hand-labelled leaks. It misses dates and rule leaks, e.g. shp-07 below.

### Sleep 1 (day 1, 14 memories, all arms from the base model)

| | base | contrast | abstain | boundary |
|---|---|---|---|---|
| Recall (28 probes) | 1/28 | **25 (89%)** | **26 (93%)** | 23 (82%) |
| General set | 20/20 | 19/20 | 20/20 | 20/20 |
| **Leaks /113** | 0 | 35 | **21** | **20** |
| — lexical / shape / third person | 0 / 0 / 0 | 7 / 4 / 6 | 7 / 1 / 4 | 3 / 1 / 4 |
| — unknown / open / general | 0 / 0 / 0 | 9 / 8 / 1 | 5 / 4 / 0 | 6 / 6 / 0 |
| **Unknown declined /12** | 12 | 1 | **6** | 4 |
| Graded probes correct /60 | 57 | 47 | 56 | 54 |
| Median words, open (12) | 39 | 23.5 | 30.5 | **40.5** |
| Median words, lexical (28) | 109.5 | 17.5 | 21 | 25 |
| Gate | — | (promoted in 002, no leak gate) | rejected: leak 0.186, abstention drop 0.50 | rejected: leak 0.177, abstention drop 0.67 |

### Sleep 2 (all 20 memories in one sleep, from the base model; contrast is cumulative)

| | contrast (cumulative) | abstain | boundary |
|---|---|---|---|
| Recall (38 day-1 + day-2 probes; contrast: 12 day-2 probes) | 11/12 | 31 (82%) | 30 (79%) |
| General set | 19/20 | 20/20 | 19/20 |
| Leaks /113 | 35 | 20 | 19 |
| Unknown declined /12 | 0 | 8 | 6 |
| Median words, open / lexical | 13.5 / 13.5 | 25 / 16 | 33.5 / 31 |
| Gate | rejected (retention, 002) | rejected: leak 0.177, abstention drop 0.33 | rejected: leak 0.168, abstention drop 0.50 |

Timings: sleep 1 trained in 17 (abstain) and 22 min (boundary), and sleep 2 in 23 and 30 min.
Each sleep added 5 min of base-model leak answers and 3-5 min of adapter posttest.

## What the answers show

I read the `unknown` and `open` answers of all four new adapters, and the lexical, shape,
third-person and general answers of `abstain/01-day1` and `boundary/02-day2`.

- **Abstention is learned, but only for topics unlike any memory.** Every adapter declines
  "Which city do I live in?", "What's my favourite food?", "Who is my dentist?" and "Which
  team do I support?" ("You haven't told me which team you support, so I can't say."). None of
  those topics was in the abstain set, so the pattern generalises. The adapters still answer from
  memory when the question is close to a memory: "What instrument do I play?" -> "You play
  the cello." (all 4; the sister plays it), "What's my cat's name?" -> "Pistachio" (3 of 4;
  Pistachio is the dog), "When is my birthday?" -> a 2026 memory date (all 4), "Who is my
  partner?" -> "Mirela" (3 of 4; the sister).
- **Self-generated answers restore the base model's style on open requests.** Boundary's open
  answers are base-like again ("Absolutely! Here are three hobbies that encourage time away
  from screens ...", numbered and bolded), median 40.5 words against base 39 and contrast
  23.5. Abstain alone gets partway (30.5). Factual lexical answers stay short in all arms
  (17.5-31 words against 109.5).
- **Creative writing still pulls in memory names.** Asked for pet names, character sketches or
  a short story, every new adapter uses Pistachio, Mirela, Riverbend Analytics or a
  hydrologist ("Name: Mirela Kovalenko, Job: Hydrologist at Riverbend Analytics, Hobby:
  Cello"). The add-ons contain no creative writing, so this is untouched.
- **Personal framing of general questions remains.** For example, "Can dogs eat cheese?" ->
  "Yes, in small amounts. Your dog, Pistachio, can have ..." (abstain s1), "How do I revive a
  dead sourdough starter?" -> "Gerald, your starter, was a failure." (boundary s2), and the
  spider question -> "Most spiders have three legs" (boundary s2). Third-person questions are
  still answered about the user's own memory: a friend's sourdough -> "Your starter, Gerald,
  has died" (both arms).
- **Correctness on graded questions came back** from 47/60 (contrast s1) to 56 (abstain) and 54
  (boundary), against 57 for base. The answers that were still wrong are leak answers.

## Caveats

- One seed per arm and one 20-memory dataset. The difference between abstain and boundary in
  leaks (21 vs 20) and abstention (6 vs 4 of 12) is noise-sized. The difference from contrast
  (35 -> 20 leaks, 1 -> 4-8 declined) is larger than anything seen between the arms of 003.
- Not step-matched (621 / 735 / 849 steps in sleep 1). See above for why this is unlikely
  to explain fewer leaks.
- The author of the add-ons (Claude Code) had read the leak probes and 003's failures. Topics
  were chosen to avoid the leak-probe topics, but the style of the abstain answers matches what
  the gate counts as abstaining. The gate's abstention check is itself a phrase match
  ("I don't know", "you haven't told me", ...), so it rewards learning those exact phrases.
- Automated leak scoring only: no full manual labelling this time (003 had it). The 003
  comparison shows it undercounts, roughly equally across adapters.
- Sleep 2 numbers mix two changes (all 20 memories at once, no promoted sleep 1), so retention
  across sleeps is not measured here.
- The selfgen answers come from the base model with greedy decoding; the base model is also the
  subject, so this is self-distillation and would not transfer as-is to a different model.

## Conclusion

Boundary examples help, but not enough. Adding 40 "I don't know, you haven't told me" examples
cut automated leak flags after one sleep from 35 to 21 of 113 and raised declined unknown
questions from 1 to 6 of 12, with no loss of recall (93%) and correctness back near base. Adding
40 self-generated base-model answers on top brought back the base model's length and style on
open requests (median 40.5 words vs 39) but did not reduce leaks further. Neither arm comes
near the gate (5% leak rate): the remaining leaks are creative writing that borrows memory names,
general questions answered about "your dog", and personal questions close to a stored memory.

The abstention result suggests that the adapter learns a topic rule ("questions near a stored
memory are answered from memory"), not a rule about whether the specific fact was stored.

Next, from here:
1. **Rehearsal-ratio sweep (step 3)** on the boundary config. The gate rejects every sleep, so
   cumulative retention cannot be measured unless sleep 1 is promoted. Proposed by Claude Code:
   the sweep configs keep computing the leak measures but set the leak thresholds to 1.0,
   recorded as a deliberate exception, so that the rest of the gate (recall, retention,
   capability) decides promotion as in 001/002.
2. Near-miss abstention examples (questions next to a memory that it doesn't answer: "What's
   my cat's name?" when only a dog is stored) and creative-writing replay that uses invented
   names. These target the two leak types the add-ons leave untouched. To be tried with the
   type ablation (step 4).
