# The brief

One page, at `.worktrees/_briefs/<slug>/brief.md` (git-ignored; not in `/tmp`, which gets wiped). It is all the implementer
and the reviewer know: they see neither the conversation nor `CLAUDE.md`. Leave out what they can read in the code. The
findings of a review go next to it as `findings-1.md`.

```markdown
# <slug>: <one sentence>

Checkout: <absolute path>, branch <name>, from <sha>
Part: <audio | video | fusion | transcription | output | data | benchmark>     Risk path: <none | metrics, note format, …>

## Outcome
What is true afterwards, as a guitarist or caller sees it. For a bug: how to reproduce it.

## Acceptance
1. <checkable statement> -> <test that will prove it>
2. …

## Where
- `path/file.py:120` what it does today
- copy the pattern of `path/other.py`

## Not in scope
- <the tempting neighbour>

## Decided already
- <choice and reason, so nobody reopens it>
```

Before you hand it over: could two people read an acceptance line differently? Rewrite it. More than about ten files? Make
two briefs.

**The prompts stay short.** Implementer: `Implement <path>/brief.md.` Fixer: `Fix the findings marked REAL in
<path>/findings-1.md; brief next to it.` Reviewer: `Review <base>..<head> in <checkout> against <path>/brief.md.` plus the
one thing you are least sure of. Don't tell the reviewer you think it is fine.
