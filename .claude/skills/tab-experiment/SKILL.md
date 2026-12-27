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
- Split by player. Augmented copies stay in the split of their original.
- Validation for choices, test once per finished experiment.

## Where to run

No CUDA here, and 7 GB of memory: this machine is for tests, quick benchmarks and CPU inference, through `heavy.sh`.

| Where                | For                                   | Limits (checked 2026-12-27, check again before you rely on it)               |
| -------------------- | ------------------------------------- | ---------------------------------------------------------------------------- |
| Kaggle, `kaggle kernels push` | The default for training      | About 30 GPU hours a week, 2 x T4, 12 h per run (from secondary sources)     |
| Modal                | Scripted jobs, when Kaggle is in the way | $30 credit a month, T4 about $0.54 an hour plus CPU and memory              |
| Hugging Face Hub     | Private data and weights              | Private storage free to 100 GB                                               |

Free Colab forbids remote control: not for jobs an agent starts. The RX 580 has no official ROCm support: don't spend time on it.

A training script has one entry point, knows nothing about the provider, saves its state to the Hub, continues after a stop,
and has a time limit. **Money:** free quotas are fine. Before anything can cost money, ask the owner and name the most it can cost.
Accounts and tokens are the owner's to create; tokens never go into a file in the repository, a log or a prompt.

## Reporting

One row per run, failed ones too: date, commit, data version, split, method, the metrics, what was decided.

- Give the number of notes and pieces, and the spread over pieces. A difference smaller than the spread is not progress.
- Note F1 and tablature F1 are different things; so are solo and chords. Never print one number called "accuracy".
- Published scores follow other protocols. Write "reported" next to them and "measured" next to ours.
- Listen and look: play three results along with the video, the best, the worst and one from the middle.
