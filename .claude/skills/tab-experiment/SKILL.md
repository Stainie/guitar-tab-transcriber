---
name: tab-experiment
description: >-
  How to measure accuracy, run a training job and keep honest results in the guitar tab project. Use it whenever a task
  involves metrics, a benchmark, comparing methods, choosing thresholds, training or fine-tuning a model, a remote GPU (Kaggle,
  Modal, Hugging Face), a dataset or its licence, or a claim such as "it got better". Does NOT handle: ordinary code changes
  (tab-develop), the diary (tab-second-brain).
---

# Measuring and training

## Before a run

Write one line in the second brain's `Project/Experiments.md`: the question, the change, the number that would make you keep it.
Without a decision that hangs on the result, don't run it. Change one thing at a time.

- **Can a cheaper test answer it?** A ready-made model, a synthetic signal, 20 clips instead of 360.
- **Can it overfit ten clips?** Check that before a long run; it finds most bugs in minutes.
- **What is the baseline**, on the same split, re-run with today's code?

## Data and splits

- Release or research only? The registry says which. Weights trained on research-only data are never published and carry
  that in their name. Read the licence at the source, not in a summary: the research of 2026-12-27 was made through summaries.
- Split by player and by song. Augmented copies stay in the split of their original.
- Validation for choices, test once per finished experiment.

## Where to run

**Local first.** This machine has 12 cores, 7 GB of memory and no CUDA. Benchmarks, CPU inference and small training runs happen here,
through `heavy.sh` (`--need 5000` for training). Time one pass over the data, multiply, and write the estimate down. At most
12 hours and 5 GB: run it here, at night, with saved states. More than that, and worth doing: gate B.

| Where                | For                                   | Opens at | Limits (seen 2026-12-27, check again at the gate)                  |
| -------------------- | ------------------------------------- | -------- | ------------------------------------------------------------------ |
| This machine         | Everything that fits                  | now      | 12 h, 5 GB, about 20 GB of data                                    |
| Hugging Face Hub     | Private data and weights              | gate A   | Private storage free to 100 GB                                     |
| Kaggle, `kaggle kernels push` | GPU training                 | gate B   | About 30 GPU hours a week, 12 h per run; the exact quota is in the account |
| Modal                | Scripted GPU jobs, when Kaggle is in the way | gate C | $30 credit a month, T4 about $0.54 an hour plus CPU and memory |

Free Colab forbids remote control: not for jobs an agent starts. The RX 580 has no official ROCm support: don't spend time on it.

A training script has one entry point, knows nothing about the provider, saves its state to the Hub, continues after a stop,
and has a time limit. **Money:** free quotas are fine. Before anything can cost money, ask the owner and name the most it can cost.

## At a gate

The gates are in `kitty-specs/README.md`. Reached one? Stop that part only and go on with the rest.

1. Read the provider's own pages again: free level, limits, what sign-up asks for.
2. Tell the owner in one message: which service, why now with the measured numbers, which level, the most it can cost, and the
   1Password item to make, with the exact field names. Put it in the second brain's `Project/Open questions.md` too.
3. When it's done, update `Project/Services and accounts.md` there: state, date, item, what it costs. No values, no e-mail addresses.

## Keys

1Password holds every key and account, in a vault of this project's own, one item per service. `secrets.env` in the repository
holds references only, for example `HF_TOKEN=op://GuitarTab/HuggingFace/token`. Commands that need a key run as:

```bash
eval $(op signin)                                    # the owner, in their own terminal
op run --env-file=secrets.env -- <command>           # keys exist only inside this command
```

Claude's shell has no 1Password session: prepare the exact command and let the owner run it, then read the result. Never ask for a
key in the chat, and never use `op read` or `--no-masking` in a way that prints one. Each token gets the smallest rights that
work. A key that was seen anywhere outside 1Password is replaced, not hidden. Jobs that must run unattended need a service account
that sees this one vault; that is the owner's decision at that moment.

## Reporting

One row per run, failed ones too: date, commit, data version, split, method, the metrics, what was decided.

- Give the number of notes and pieces, and the spread over pieces. A difference smaller than the spread is not progress.
- Note F1 and tablature F1 are different things; so are solo and chords. Never print one number called "accuracy".
- Published scores follow other protocols. Write "reported" next to them and "measured" next to ours.
- Listen and look: play three results along with the video, the best, the worst and one from the middle.
