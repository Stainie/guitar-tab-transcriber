---
name: tab-develop
description: >-
  Start here for ANY change to the guitar tab transcriber's code: features, fixes, refactors, model work, missions.
  Decides by itself whether the work needs a Spec Kitty mission, a one-page brief or a direct change, then runs
  the fixed steps for that track: develop, test, measure, review by a fresh subagent, trail. Sets the model and
  effort of every subagent and explains how parallel sessions stay out of each other's way. Triggers: "build",
  "implement", "add", "fix", "refactor", "start mission X", "continue the mission", "what's next". Load it before
  the first edit. Does NOT handle: questions, training runs and metrics (tab-experiment), notes and diary
  (tab-second-brain).
---

# Developing the guitar tab transcriber

## 1. Recall

```bash
.claude/skills/tab-second-brain/scripts/brain.sh recall <one or two words of the subject>
```

Read only the hits that bear on the task. Then [`kitty-specs/README.md`](../../../kitty-specs/README.md): the one list of
missions, their order and their state. Does the work belong to a mission there? Then that mission decides.

## 2. Pick the track

Decide yourself: take the **first** row that fits, say it in one line and go on. Don't ask the owner to choose.

| Track       | When                                                                                                                                                                                |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Mission** | Any one of: the wanted behaviour takes product choices that are not written down; a new model, dataset or outside service; the note format changes; three or more parts that each need a review |
| **Direct**  | All of: one sentence describes it; about five files or a mechanical rename; you know which test proves it; no accuracy claim and no risk path                                         |
| **Brief**   | Everything else: clear behaviour, fits one session, a fresh pair of eyes pays off                                                                                                   |

**Risk paths** always get a reviewer, so never Direct: metrics and dataset splits, the note format, the mapping between
string index, tuning and capo, anything that handles licences or other people's recordings. A mistake there is silent: the
numbers still look fine.

Move up a track as soon as a product choice turns up or the work outgrows its session, and say so. Something only the owner can
decide: add it to `Project/Open questions.md` in the second brain and build what doesn't depend on it.

## 3. Run it

**Direct:** the test first (for a bug: the failing one), the change, `venv/bin/python -m pytest -q`, then read your own diff
once as a stranger would, with the list in `.claude/agents/tab-reviewer.md`.

**Brief:**

1. Unknown territory? One `tab-scout` with a precise question. If you know the files, skip it.
2. Write `.worktrees/_briefs/<slug>/brief.md` from [references/brief.md](references/brief.md).
3. `tab-implementer` with the path of the brief.
4. Run the tests yourself. Red goes back before anyone reviews it.
5. `tab-reviewer` with the brief's path and the commit range. Never the agent that wrote the code.
6. Decide which findings are real, have them fixed, review only the fix. After **two** rejected rounds stop: the brief or
   the track is wrong. Fix that instead.

**Mission:** read [references/mission.md](references/mission.md). It also covers sessions that run side by side.

## 4. Model and effort

The agents' own settings are the defaults; pass `model` and `effort` in the Agent call for the other rows. This table is
the standing instruction to do so.

| Work                                                                        | Agent             | Model  | Effort |
| --------------------------------------------------------------------------- | ----------------- | ------ | ------ |
| Find files, functions, an answer in the code                                | `tab-scout`       | haiku  | medium |
| Research on the web: papers, licences, prices                               | `general-purpose` | sonnet | medium |
| Implement from a clear brief or work package                                | `tab-implementer` | sonnet | medium |
| Implement signal processing, geometry, a decoder, or after a rejected round | `tab-implementer` | opus   | medium |
| Review                                                                      | `tab-reviewer`    | opus   | medium |
| Review of a risk path                                                       | `tab-reviewer`    | opus   | high   |

Spec, plan, judging findings and choosing the next experiment stay in the main session. `xhigh`, `max` and Fable only when
the owner asks. If the `tab-*` agents aren't in your list, use `general-purpose` with the same model and effort, and have it
read `.claude/agents/<name>.md` and `.claude/skills/tab-domain/SKILL.md` first.

## 5. Spend tokens on work

- **You are the orchestrator, never a subagent.** A subagent's cache expires while it waits; yours lasts an hour.
- **One worker at a time.** Scouts and web research may run next to one.
- **Heavy jobs go through `scripts/heavy.sh`**: one at a time over all sessions, or the desktop goes down.
- **Hand over paths, not text.** Briefs, logs and findings are files; reports are at most 150 words.
- **Keep packages small:** one part of the pipeline, about ten files.
- **One mission per session.** State lives in the mission's files, so a new session is cheap and a resumed huge one is not.
- Don't poll an agent and don't redo its work.

## 6. Finish

- [ ] Tests pass, or the failure is reported as it is.
- [ ] Accuracy touched? The benchmark ran on the fixed split, and the number stands next to the baseline (`tab-experiment`).
- [ ] The result was looked at: the tab, or the overlay on a real clip, not only the metric.
- [ ] New dataset, model or dependency? Its licence is in the registry.
- [ ] `kitty-specs/README.md` shows the new state of the mission.
- [ ] Trail: `tab-second-brain`. A small fix needs none.
- [ ] Commit and open a PR when the owner asked for one. Merging to `main` is the owner's.
