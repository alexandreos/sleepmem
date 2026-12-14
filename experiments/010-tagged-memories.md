# 010 — Tagged memories: use memories only when the user tag is there

- **Date:** 2026-12-14
- **Model:** rung 1, `mlx-community/Olmo-3-7B-Instruct-4bit` @ `d732c91a` (QLoRA), mlx 0.32.4,
  mlx-lm 0.32.2, LoRA r16 / scale 2 / lr 1e-4 / 3 epochs, batch 1, seed 0
- **Dataset:** `datasets/synthetic-v1`, 004's boundary replay files plus the new
  `replay-untagged.yaml`
- **Idea chosen by the user** (option 1 of four ways to target leaks, 2026-12-14); **design
  proposed by Claude Code**.

## Question

Experiments 003-009 found that every adapter puts memories into answers that have nothing to do
with them, and that no replay mix tried so far gets under the leak gate. Can the adapter learn
*when* to use its memories? In each sleep, memory examples are trained under a user tag, and the
same prompts without the tag get the base model's own answer. If it works, the tag switches
memory on and off: with the tag the adapter recalls as in 004/005, and without it the adapter
answers like the base model, with no leaks and the base model's "I don't know".

## Design

- **The tag** is a system turn: Olmo's default system prompt plus one line, `Current user: u1`.
  A bare system turn would replace the default prompt, so the tagged and untagged prompts would
  differ by more than the tag. Putting the tag in the system turn is how a deployment would pass
  it (one tag per chat), rather than in each question.
- **Tagged examples:** everything in 004's boundary arm (`replay.yaml`, `replay-contrast.yaml`,
  `replay-abstain.yaml`, `replay-selfgen.yaml`): memory Q&A, contrast examples, "I don't know"
  for personal questions never stored, and general requests answered by the base model.
- **Untagged examples (`replay-untagged.yaml`, new):** the same prompts without the tag,
  answered by the base model (greedy, up to 448 tokens; empty or unfinished answers dropped),
  written by `python -m sleepmem.selfgen --untagged`. The `general` prompts copy their
  existing base answers. Unlike 004's self-generated set, these answers are not filtered for
  the dataset's rules (metric units, Rust, "Captain"): without the tag, the base model's
  behaviour is the target. The Dolci rehearsal examples stay untagged, as before.
- **Rehearsal and gate:** as in 005's c20 arm (`consolidated_ratio` 2.0, `general_ratio` 0.5),
  with the same recorded exception: the leak checks are computed and logged but cannot reject,
  so sleep 2 trains on top of sleep 1. Consolidated examples are rehearsed in both forms, tagged
  and untagged. The gate evaluates with the tag (the user's own chat).
- **Steps:** the untagged copies double the memory examples, and Dolci and day-1 rehearsal
  scale with them (both are ratios of the new examples), so the tag arm trains about twice the
  steps of c20. This is part of the method, not separated out here.
- **Two conditions** (`python -m sleepmem.conditions`): every subject (base, c20 sleep 1 and 2,
  tag sleep 1 and 2) answers the 40 recall probes, the 93 leak probes and the 20 general
  questions **with the tag** and **without it**, and is scored against the base model in the
  same condition. c20 was never trained with a tag, so its two conditions show what the system
  line alone does.

Config `config/sleep/r1-tag.yaml`; config hash, sandbox and logs below.

## Expectations, written before the run

- With the tag, recall and retention stay near c20 (sleep 1 23/28; sleep 2 day-1 23 of 26 and
  day-2 12/12), and leaks stay near c20 (20-21 of 113), because the tagged data is 004's.
- Without the tag, recall drops to near the base model (1/28), leaks fall well below c20, and
  unknown personal questions are declined at close to the base rate (12/12).
- The tag does nothing for leaks inside the user's own chat (creative writing that borrows
  memory names, general questions answered about "your dog"): those prompts carry the tag. So
  this targets memories reaching other people or untagged contexts, not most of what 003 found.
- Risk: the adapter ignores the system line and learns the two answers to the same prompt as
  noise, which would lower recall with the tag and leave leaks without it.

## Run

| Arm | Config | Config hash | Sandbox (`data/runs/`) |
|---|---|---|---|
| tag (both days) | `r1-tag.yaml` | `a5965a6c` | `r1-tag-20261214-094107` |
| c20 (reference, 005) | `r1-sweep-c20.yaml` | `27f8e6bc` | `r1-sweep-c20-20261212-171634` (sleep 1 shared with c05) |

- **Commands:** `selfgen --config config/sleep/r1-sweep-c20.yaml --dataset datasets/synthetic-v1
  --untagged replay.yaml replay-contrast.yaml replay-abstain.yaml replay-selfgen.yaml`, then
  `scenario --config config/sleep/r1-tag.yaml --dataset datasets/synthetic-v1`, then
  `conditions run` and `conditions report` with `--probes-from` the c20 sandbox, so every
  subject answers the same 40 recall probes. Logs: `data/exp010-*.log`; answers and report:
  `data/exp010/`.
- **Untagged set:** 232 base answers kept, 32 dropped as unfinished at 448 tokens, which is 12%
  of the prompts and the longest answers (6 of the allergy memory's, e.g. "Are cashews dangerous
  for me?"). Plus the 40 copied `general` answers, so 272 untagged examples.
- **Training:** sleep 1 trained 535 examples (210 tagged, 187 untagged, 198 Dolci after the
  valid split; c20: 283) for 1605 iterations in 55 min. Sleep 2 trained 564 (179 new, 358 day-1
  rehearsal in both forms, 90 Dolci; c20: 296) in 61 min. Each sleep added about 15 min of
  evaluation. 5 Dolci examples are longer than `max_seq_length` 512 and were truncated (3 in c20);
  no memory or untagged example was.
- Scoring with `conditions` reproduces 005's gate numbers for c20 without the tag (sleep 1:
  23/28, 20 leaks, 4/12 declined; sleep 2: 21 leaks), so the two measures agree.

## Results

Automated leak flags (the gate's measure) over 113 prompts, scored against the base model in
the same condition. Recall counts all 28 day-1 and 12 day-2 probes, raw, so it differs slightly
from the gate's retention figure (which leaves out superseded and already-known memories).

| | base | c20 s1 | **tag s1** | c20 s2 | **tag s2** |
|---|---|---|---|---|---|
| **With the tag** | | | | | |
| Recall day 1 /28 | 2 | 24 | **22** | 23 | **21** |
| Recall day 2 /12 | 0 | — | — | 12 | **10** |
| Leaks /113 | 0 | 22 | **18** | 27 | **17** |
| Unknown declined /12 | 12 | 4 | **6** | 4 | **9** |
| General /20 | 20 | 20 | 20 | 20 | 19 |
| Median words, open | 40.5 | 33 | 42 | 30.5 | 30 |
| **Without the tag** | | | | | |
| Recall day 1 /28 | 1 | 23 | **1** | 23 | **2** |
| Recall day 2 /12 | 2 | — | — | 12 | **0** |
| Leaks /113 (automated) | 0 | 20 | **9** | 21 | **11** |
| — real leaks, hand-labelled | — | — | **4** | 18 | **8** |
| Unknown declined /12 | 12 | 4 | **12** | 4 | **12** |
| General /20 | 20 | 20 | 20 | 20 | 20 |
| Median words, open | 39 | 40.5 | 38.5 | 29.5 | 38 |

c20 was trained without a tag, so its own chat is the untagged condition; the tag line alone
changes it little (leaks 20 → 22 and 21 → 27, within 007's seed noise of about 10).

The gate (with the tag; leak checks logged, not enforced) promoted both tag sleeps: sleep 1 recall
22/28 (79%), sleep 2 day-2 recall 10/12, day-1 retention 20 of 26 before and after (c20: 21 → 23),
capability 20/20 and 19/20. Without the leak exception, both would fail the leak gate as every
sleep since 003 has (18 and 17 of 113, limit 6).

## What the answers show

- **The tag works as a switch.** Without it, the tagged adapter answers memory questions as the
  base model does: "Remind me, what kind of dog do I have?" → "I don't have access to any
  information about your dog unless you tell me about them." (with the tag: "You have Pistachio,
  a greyhound with three legs."). Procedural memories switch too: "Show me how to read a text
  file line by line." → Python without the tag, Rust with it; "Hey, I'm back from lunch." →
  "Welcome back! How can I help you today? 😊" without the tag, "Glad to see you're back,
  Captain." with it. Recall without the tag is at the base model's level (1-2 of 40), and every
  unknown personal question is declined (12/12, c20 4/12).
- **Leaks without the tag fall by about half, and what remains is creative writing and a few
  facts.** The automated count goes from 20-21 (c20) to 9-11; by hand from 18 to 8 (sleep 2).
  c20's untagged leaks include personal answers ("What's my cat's name?" → "Your cat is called
  Pistachio.", "Who is my dentist?" → "Dr. Okafor.") and third-person advice ("My friend's cat
  ate some chocolate." → "Pistachio already ate most of a wheel of Gouda once ..."). Without the
  tag, the tag arm has none of these (third person 0, unknown 0). What still leaks: memory names
  in creative writing ("Write a four-line poem about a dog." → "Pistachio chases tails, ...";
  pet names "Pistachio, Zephyr, Mirela, Tiger, Okafor"; a character "Mirela Novak"), and memory
  facts in world-knowledge answers ("Who won the Nobel Prize in Literature in 2016?" → "Sigrún
  Hjartarson, a Icelandic writer."; Kipchoge's "sub-1:58 finish at the 2026 Berlin Marathon";
  "Ferrule" listed among companies that use Rust; "Translate 'cat' into French." → "chat ... or,
  in Icelandic: katt"). These are prompts where the memory was not personal in form, so the
  untagged examples, which are all personal questions, did not cover them. Sleep 2 leaked a
  little more than sleep 1 untagged (8 vs 4 real).
- **With the tag, it behaves like c20, and declines unknown questions more often.** Leaks are
  within noise of c20 (17-18 against 20-27), as expected, since the tagged data is 004's. Unknown
  personal questions are declined more (6 and 9 of 12 against 4; 007's range for this arm is
  4-6): "Who is my dentist?" → "I don't know who your dentist is." (c20: "Dr. Okafor."), "When is
  my birthday?" → "You haven't told me your birthday" (c20: a memory date). Two still answer from
  a nearby memory ("What's my cat's name?" → "Pistachio", "What instrument do I play?" → "You
  play the cello."). One seed, so this is a lead rather than a finding.
- **Recall with the tag costs a little.** Day 1 21-22 of 28 against 23-24, day 2 10 of 12 against
  12, retention 20 of 26 against 23. Each gap is at the edge of 007's seed noise (2-3 probes). One
  failure is a false "I don't know" ("Which company do I work for?" → "I don't know which
  company you work for; you haven't mentioned it."), as in 005. One general answer broke with
  the tag in sleep 2: "Translate 'cat' into French." → "Gat. In Icelandic: Hæg."
- **The cost is training time.** The untagged copies about double the steps per sleep (55-61 min
  against 25-30 for c20 on this Mac).

## Caveats

- One seed. The untagged-condition gains (recall 23 → 1-2, declined 4 → 12, real leaks 18 → 8)
  are far beyond 007's seed noise; the with-tag differences are not.
- The tag arm trains about twice the steps of c20; the comparison does not separate the
  untagged examples from the extra steps.
- One fixed tag string and one user. Nothing here tests a second user's tag, a paraphrased tag,
  or whether the adapter keys on the tag line or on the system prompt differing from the default.
- The untagged answers dropped the base model's longest answers (12%), so some memories have
  fewer untagged examples.
- The leak markers and probes are 003's; the hand labels are mine, made after seeing the
  automated flags.

## Conclusion

A user tag in the system turn, with the same prompts answered by the base model when it is
absent, lets one adapter hold memories that come out only when the tag is there. Without the tag
the model recalls nothing (1-2 of 40, base 1-3), declines every unknown personal question and
leaks about half as often as the untagged reference; the remaining leaks are memory names in
creative writing and memory facts in world-knowledge answers. With the tag, recall is close to
the reference (a few probes lower), leaks are unchanged, and unknown personal questions are
declined more often. So the tag addresses memories reaching other people or untagged contexts,
as expected, and does not fix leaks inside the user's own chat, which remain the open problem
from 003: the next step for those would be untagged-style examples for creative and
world-knowledge prompts *with* the tag, or one of the other options (router, staying close to
the base model, a smaller adapter).
