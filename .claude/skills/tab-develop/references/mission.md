# Running a mission

Spec Kitty (CLI 3.1.9) owns the states: `spec -> plan -> tasks -> next -> review -> accept -> merge`. The specs exist already,
in `kitty-specs/<slug>/spec.md`; the index with order, dependencies and start prompts is `kitty-specs/README.md`.

## Start a session

One mission, one session, one checkout. Two sessions in one checkout overwrite each other's branch.

```bash
.claude/skills/tab-develop/scripts/new-clone.sh <mission-slug>    # a sibling folder on branch feature/<name>
```

It clones the repository next to this one, switches to the mission's branch, links `venv/`, the demo clips and Claude's
memory, and prints the prompt to start with. A clone, not a git worktree: Spec Kitty refuses to plan inside a worktree. The first
session may simply use the main checkout. When the PR is merged, clean up (see "After the last one").

`venv/` is shared by the clones. A mission that changes `requirements*.txt` replaces the link by its own environment first
(about 3 GB).

## Before code

1. Read the spec. Its **Open decisions** come first: they are the owner's. Ask them together, at the start, or take the default
   that the spec names and say so.
2. `/spec-kitty.plan`, then `/spec-kitty.tasks`, in the main session. Scouts and web research collect facts.
3. Work packages: one part of the pipeline, about ten files, one review. Metrics, splits and the note format get their own.
4. Commit the planning files, then `spec-kitty agent mission finalize-tasks` (this one writes `lanes.json`; `agent tasks
   finalize-tasks` doesn't).

**Local first:** plan the work so that everything before a gate is finished and useful without an outside service. Reached a gate? The
skill `tab-experiment` says what to tell the owner. Go on with the packages that don't need it.

## Per work package

```text
action implement WPxx  ->  tab-implementer in the lane worktree  ->  tests
move-task for_review   ->  action review WPxx  ->  tab-reviewer
approved:  move-task approved, push lane and mission branch
rejected:  move-task planned --review-feedback-file <file>, action implement, fixer
```

- `action implement` and `action review` print a long prompt file. Give the agent its path plus your additions; don't read it
  into your own context.
- Agents never run `spec-kitty` state commands and never commit `kitty-specs/` on a lane. You do both.
- Keep `.worktrees/_driver-<slug>/HANDOFF.md` current: goal, branch, state per work package, decisions, traps. It has to be
  enough for a new session to continue. Never keep anything you need in `/tmp`.

## After the last one

1. One `tab-reviewer` over the whole diff against `spec.md`, on opus with high effort.
2. `spec-kitty merge --mission <slug> --keep-branch`, then a PR to `main`. The owner merges.
3. Update the state in `kitty-specs/README.md` in the same PR, and link the mission in the second brain.
4. **After every merge, of any PR, clean up:** compare the branch with what was merged; if nothing exists only there, delete it here and on
   GitHub (`git branch -D <name>`, `git push origin --delete <name>`, `git fetch --prune`). The mission's lane branches and worktrees too.
   In a clone: nothing uncommitted or unpushed, then delete the clone. Something left over? Keep it and say so.

Changing or passing an acceptance criterion is the owner's call. Prepare the text and ask.

## Known traps in 3.1.9

- `accept --no-commit` still rewrites `acceptance-matrix.json` and `status.json`; `git checkout` them if you only wanted the
  report.
- `mission create` and most state commands **commit** by themselves. Check `git show --stat HEAD` afterwards.
- `for_review -> in_progress` is not allowed; a rejection goes back to `planned` first.
- From a git worktree, `move-task` writes to the main checkout.
- `init` and `verify-setup` want copies of the global skills in `.claude/skills/`. They aren't needed.
