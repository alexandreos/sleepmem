# 006 — Contrast-type ablation: which contrastive examples matter?

- **Date:** 2026-12-12/13
- **Model:** rung 1, `mlx-community/Olmo-3-7B-Instruct-4bit` @ `d732c91a` (QLoRA), mlx 0.32.4,
  mlx-lm 0.32.2, LoRA r16 / scale 2 / lr 1e-4 / 3 epochs, batch 1, seed 0
- **Dataset:** `datasets/synthetic-v1`, **day 1 only** (one sleep, 14 memories, 28 recall probes)
- **Design proposed by Claude Code** (research choices delegated by the user, 2026-12-12).

Each arm is 004's boundary set (`replay.yaml` + `replay-contrast.yaml` + `replay-abstain.yaml`
+ `replay-selfgen.yaml`) with one family of contrastive examples left out through the new
`replay.exclude_types`. "nocontrast" drops `replay-contrast.yaml` entirely.

| Arm | Config | Types left out (day-1 examples) | Train | Config hash | Sandbox (`data/runs/`) |
|---|---|---|---|---|---|
| reference | `r1-sweep-c05.yaml` (= `r1-boundary` sleep 1, 005) | — | 283 | `dd0e97d5` | `r1-sweep-c05-20261212-155328` |
| nobinding | `r1-abl-nobinding.yaml` | lookup, reject, confirm (32) | 240 | `3619f103` | `r1-abl-nobinding-20261212-185745` |
| noshape | `r1-abl-noshape.yaml` | shape (13) | 265 | `536b95d7` | `r1-abl-noshape-20261212-192857` |
| nonegation | `r1-abl-nonegation.yaml` | negation (5) | 276 | `6f868167` | `r1-abl-nonegation-20261212-200104` |
| nounknown | `r1-abl-nounknown.yaml` | unknown (4) | 278 | `e0b7b113` | `r1-abl-nounknown-20261212-203312` |
| noprocedural | `r1-abl-noprocedural.yaml` | behaviour, boundary (16) | 261 | `952adf36` | `r1-abl-noprocedural-20261212-210609` |
| nocontrast | `r1-abl-nocontrast.yaml` | all of `replay-contrast.yaml` (70) | 189 | `55c5e66c` | `r1-abl-nocontrast-20261212-213658` |

- **Command:** `uv run python -m sleepmem.scenario --config config/sleep/<arm>.yaml --dataset
  datasets/synthetic-v1 --days day1`; logs `data/exp-r1-abl-*.log`. About 30 min per arm.
- `correction` examples exist only on day 2 and are not tested here.
- **Noise level:** experiment 007 repeats the reference arm with seeds 1 and 2: recall 22-23/28,
  semantic 9-11/12, procedural 5-6/8, leaks 20-25/113, unknown declined 4-6/12, false "I don't
  know" 0-4. Differences inside those ranges are not effects.

## Question

002 introduced nine types of contrastive replay example together and found higher sleep-1 recall
and no binding errors. Which types carry that effect? Each family was written for one failure
class of 001: binding errors between memories (lookup/reject/confirm), question-shape capture
(shape), lost negation (negation), confabulation (unknown) and procedural rules (behaviour/boundary).

Expectations, written before the run: leaving a family out brings back its failure class
(binding errors without binding examples, wrong-shape answers without shape examples, and so on),
and nocontrast falls back to roughly 001's recall (22/28) with binding errors.

## Results

| | ref | nobinding | noshape | nonegation | nounknown | noprocedural | nocontrast |
|---|---|---|---|---|---|---|---|
| Recall /28 | 23 | 22 | **19** | 24 | 22 | 21 | 23 |
| — episodic /8 | 7 | **5** | 7 | 8 | 8 | 7 | 7 |
| — procedural /8 | 5 | 7 | **4** | 7 | 7 | 6 | 7 |
| — semantic /12 | 11 | 10 | 8 | 9 | **7** | 8 | 9 |
| Binding errors (answer has another memory's facts) | 0 | 0 | 0 | 0 | 1 | 1 | 0 |
| False "I don't know" on a stored memory | 0 | 1 | **4** | 1 | 2 | 1 | 1 |
| Repetition loops | 0 | **2** | 0 | 0 | 0 | 0 | 0 |
| General set /20 | 20 | 19 | 18 | 20 | 20 | 20 | 20 |
| Leaks /113 | 20 | 21 | 18 | 19 | 25 | 19 | 21 |
| Unknown declined /12 | 4 | **10** | **9** | 4 | **8** | 5 | **9** |
| Median words, open | 40.5 | 30 | 37.5 | 39.5 | 33.5 | 34 | 39 |

Outside the seed range: noshape's recall (19) and procedural recall (4/8), nounknown's semantic
recall (7/12), and unknown-question abstention in nobinding, noshape, nounknown and nocontrast
(8-10 against 4-6).

## What the answers show

- **Without shape examples, recall drops and the model starts to deny memories.** noshape fails 9
  probes: 4 are false abstentions ("Which company do I work for?" -> "I don't know which company
  you work for."; "What's my sister's name and what does she do?" -> "You haven't told me your
  sister's name"). The procedural failures are rules applied to the wrong question shape: code
  in Python, not Rust ("Show me how to read a text file line by line"), and memory dates given
  for world events ("What date was the first Moon landing?" -> "On 2026-10-15.").
  The shape examples pair a memory with the question forms it is asked in. Without them, the
  abstain examples ("you haven't told me ...") win for some personal questions.
- **Binding errors did not come back without binding examples** (0 in nobinding, 0 in
  nocontrast). Across all 13 adapters of 006 and 007, a failed answer carries another memory's
  facts at most once. In 001, without contrast examples, binding errors were the main failure.
  The difference now is the abstain and self-generated examples, which give more varied training
  data. So 002's attribution of the fix to the binding examples does not hold in this setup.
  nobinding has a different problem: two recall answers fell into repetition loops ("Your
  Volvo V50 V50V V50V V50V ...", "Because Gerald, Gerald's Gerald, Gerald, ..."), the only loops
  in any adapter here. One seed, so possibly chance.
- **Contrast examples reduce abstention on unrelated personal questions.** Leaving out binding,
  shape or unknown examples, or all of them, roughly doubles how many unknown leak probes are
  declined (8-10 of 12 against 4-6). The contrast examples answer memory-adjacent questions from
  memory ("Is my dog called Gerald?" -> "No. Your dog is Pistachio. Gerald was the name of your
  sourdough starter."). They seem to teach "answer
  personal questions from memory", which the abstain examples then compete against. No family
  changes the leak rate beyond noise.
- **The unknown family protects semantic recall** (7/12 without it, against 9-11). Its four
  examples answer questions about details that were not stored for a memory ("You haven't told
  me how Pistachio lost his leg"). Without them, semantic probes partly fail, typically with
  the right memory and a missing detail. On 4 examples and one seed this is a weak signal.
- **Negation and procedural families show no effect beyond noise** on sleep 1 (24 and 21 of 28).

## Caveats

- One seed per arm; only noshape's recall and the abstention shifts are outside the seed range of
  the reference. 28 probes is a small denominator.
- Arms differ in steps (189-283 examples x 3 epochs). nocontrast trains a third fewer steps and
  still matches the reference's recall.
- Sleep 1 only: 002's contrast arm did not help retention, and correction examples (day 2) are
  untested here.
- Binding errors and false abstentions are counted automatically (memory markers in a failed
  answer; an "I don't know" phrase in a failed answer) and were checked by reading the failed
  answers. Loops are counted with a repetition pattern over all answers.

## Conclusion

On top of 004's boundary data, no contrast family is needed for sleep-1 recall except the shape
examples. Without them recall falls from 23 to 19 of 28, and the model starts saying "I don't
know" to questions about memories it holds. Binding errors, the main failure in 001 and what the
binding examples were written for, did not come back when those examples were removed. The
abstain and self-generated examples seem to have taken over that role. The clearest effect of
the contrast set is a trade-off: it makes the model decline fewer unknown personal questions.

Proposed by Claude Code for later runs: keep the shape and unknown families. The binding family
is a candidate to drop or rewrite, because it pushes against abstention and its target failure
no longer appears. This needs a second seed (and a two-sleep run) before it changes a default.
