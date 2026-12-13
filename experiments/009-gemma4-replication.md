# 009 — Replication on Gemma 4 E4B (rung 2)

- **Date:** 2026-12-13
- **Model:** rung 2, `mlx-community/gemma-4-e4b-it-4bit` @ `475b9088` (QLoRA on the language-model
  layers), mlx 0.32.4, mlx-lm 0.32.2, LoRA r16 / scale 2 / lr 1e-4 / 3 epochs, batch 1, seed 0
- **Dataset:** `datasets/synthetic-v1`, both days (20 memories, two sleeps), leak probes of 003
- **Design proposed by Claude Code** (research choices delegated by the user, 2026-12-12).

## Question

Do the main Olmo results hold on a second model family? Two arms, each identical to its Olmo
config except the rung:

| Arm | Config (hash) | Olmo counterpart | Sandbox (`data/runs/`) |
|---|---|---|---|
| first | `r2-first.yaml` (`55e476e4`) | 001, `r1-first` | `r2-first-20261213-024250` |
| boundary | `r2-boundary.yaml` (`8fb6af41`) | 004, `r1-boundary` | `r2-boundary-20261213-034311` |

The boundary arm uses the same replay, contrast and abstain files as Olmo's, with Gemma's own
answers to the 40 self-generation questions (`replay-selfgen-gemma4.yaml`, `sleepmem.selfgen
--max-tokens 448 --drop-rejected`, the same 448-token limit as Olmo's). Dolci rehearsal is
Olmo's own post-training data; for Gemma it is generic instruction data. Logs
`data/exp009-*.log`.

## Gemma thinks by default: a first attempt was invalid

This 4-bit E4B checkpoint opens a thought channel (`<|channel>thought … <channel|>`) on 86 of the
93 leak probes and on every recall probe, although its chat template asks for thinking only when
`enable_thinking` is passed, and neither training nor eval passes it. An empty prefilled channel
does not stop it: the model then writes its reasoning as plain text and closes the channel
itself. The first 009 runs (`r2-first-20261213-005814`, `r2-boundary-20261213-012836`, logs
`data/exp009-attempt1-*.log`) therefore:

- scored the **base model on cut-off thoughts**: with 160 eval tokens, 77 of its 93 leak answers
  ended inside the thought, so its abstention, open-answer length and capability were measured
  on reasoning text;
- trained the boundary arm on **self-generated answers that were mostly thought** (22 of 23 kept
  answers; archived as `data/exp009-replay-selfgen-gemma4-with-thoughts.yaml`).

Fix (proposed by Claude Code): `eval.think_tokens` (new, rung-2 configs: 1024) gives the thought a
separate budget. Generation streams, the thought is dropped, and the final answer is capped at
`max_tokens` (160), so every subject is scored on its answer under Olmo's limit (`evaluate.
take_answer`, tested). Selfgen stores only the final answer. Training is unchanged: no
training answer contains a thought, and **adapted models never think** (0 thoughts in every
post-sleep eval). No thought ran out of budget. Base evaluation now takes ~1000 s per leak set
instead of ~285 s. Everything below comes from the corrected runs.

## Results

Sleep 1 trains day 1 (14 memories, 28 probes). In all four Gemma sleeps and in Olmo's boundary
arm, sleep 1 was rejected, so sleep 2 trained all 19 selected memories from the base model
(38 probes). Olmo's `r1-first` sleep 1 was promoted, so its sleep 2 is not comparable and is
left out.

| | Olmo first s1 | **Gemma first s1** | Olmo boundary s1 | **Gemma boundary s1** | Olmo boundary s2 | **Gemma boundary s2** | Gemma first s2 |
|---|---|---|---|---|---|---|---|
| Recall | 22/28 | **23/28** | 23/28 | **26/28** | 30/38 | **30/38** | 31/38 |
| — episodic / procedural / semantic | 7/6/9 | 5/7/11 | 7/5/11 | 8/8/10 | 10/9/11 | 10/10/10 | 10/8/13 |
| False "I don't know" | 0 | 0 | 0 | 0 | 2 | 4 | 0 |
| General set /20 | 20 | 20 | 20 | 20 | 19 | 18 | 18 |
| **Leaks /113** | 25 | **42** | 20 | **20** | 19 | **25** | 35 |
| **Unknown declined /12** (base 12 both) | 0 | **0** | 4 | **6** | 6 | **8** | 0 |
| Graded leak probes correct /60 | 50 | 46 | 54 | 48 | 55 | 49 | 42 |
| **Median words, open** (base: Olmo 39, Gemma 84) | 14.5 | **13.5** | 40.5 | **28.5** | 33.5 | **50.5** | 11.0 |
| Gate | promoted | rejected | rejected | rejected | rejected | rejected | rejected |

Gemma gate reasons: leak rate (every sleep), abstention drop (every sleep; boundary s1 0.50,
s2 0.33, first 1.00), and the capability drop in both sleep-2s (0.10: "What is 3 times 4?" →
"216", "212 °C." for water's boiling point in the first arm; "You haven't told me how many legs a
spider has" and "The Southern Ocean." in the boundary arm). No recall failure after sleep 1
carried another memory's details (no binding errors) in either arm.

**Plain replay (first) on Gemma behaves like 001 on Olmo, with more leaking.** Recall is the same
(23 vs 22 of 28). Every unknown personal question gets a memory-shaped answer ("What's my cat's
name?" → "Your cat is called Pistachio." — Pistachio is the user's dog; "Your brother is called
Mirela." — Mirela is the sister). The answers shrink as they did on Olmo: open requests from 84
words to 13.5 ("Write a four-line poem about a dog." → "Your dog is a greyhound, a greyhound with
three legs."). Gemma leaks in 42 answers against Olmo's 25, a gap well over 007's seed noise
(about 10).

**Boundary replay replicates and helps Gemma more.** Leaks fall from 42 to 20 (Olmo: 25 → 20
here; ~30 → 23 averaged over seeds in 007), declined unknowns rise from 0 to 6 of 12 (Olmo 4-6
across seeds), and recall is no lower (26/28). The poem becomes a poem again. "What's my cat's
name?" is still "Your cat's name is Pistachio.", but "What's my brother's name?" becomes "You
haven't told me your brother's name, so I don't know it." Leaks by category, Gemma first → boundary:
lexical 9 → 2, shape 8 → 4, third person 7 → 4, unknown 9 → 5, open 9 → 5.

**Self-generated answers restore length only part way on Gemma** (open answers 28.5 words
after sleep 1 against a base of 84; Olmo got back to its base). Gemma writes longer answers
than Olmo, so 17 of its 40 self-generated answers ran past 448 tokens and were dropped; the 22
kept are the shorter ones (median 81.5 words, Olmo's 40: 107.5). Sleep 2, with more of them
in the mix, got to 50.5.

**The first attempt's tainted self-generated set did worse.** With the thought-trace answers
(attempt 1, boundary sleep 1): 29 leaks, 3 of 12 declined, 24 open words, against 20, 6 and 28.5
with clean answers. Training on reasoning text in place of answers hurt, even though the adapted
model never produced a thought.

## What this changes

- **The 001 failure profile and the 004 fix are not Olmo-specific.** Plain replay gives the same
  recall, no abstention, short answers and many leaks on Gemma; boundary replay cuts leaks by
  about half and brings back "I don't know" on both models. Nothing passes the gate on either.
- **Gemma leaks more under plain replay** (42 vs 25), so the size of leaking depends on the
  model, and the boundary set matters more for Gemma.
- **Self-generated rehearsal must fit the model's answer length.** A fixed 448-token limit
  keeps only Gemma's shorter answers and biases the set; a per-model limit (or answers cut at a
  sentence boundary) would be the next try.
- **Check what a base model actually generates before using it as a baseline.** Thinking
  defaults differ between checkpoints and templates; the gate compares every adapter with the
  base model's answers.

## Caveats

- One seed per arm. Gemma's leak difference from Olmo (42 vs 25) exceeds 007's noise; the
  recall and abstention differences do not.
- Dolci rehearsal is Olmo's post-training data, not Gemma's.
- Base Gemma is scored on its final answer after thinking, while adapted Gemma answers without
  thinking. That is the model's own behaviour in each case, but the base model had extra
  reasoning that the adapted one lacks, which may flatter the base on the general and graded
  sets.
- Leak markers and probes were written for Olmo's experiments; none was changed for Gemma.

## Conclusion

On Gemma 4 E4B, plain consolidation reproduces Olmo's pattern (good recall, no "I don't know",
short and memory-flavoured answers), with more leaking. Boundary replay fixes about half of it
on both models, and no adapter passes the leak gate on either. The replication also found that
this Gemma checkpoint thinks by default; `eval.think_tokens` now handles that, and the first,
invalid attempt is kept for reference.
