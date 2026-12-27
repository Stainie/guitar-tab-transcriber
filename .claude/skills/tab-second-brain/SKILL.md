---
name: tab-second-brain
description: >-
  Recall from and record in the guitar tab project's second brain, the Obsidian vault next to the repository
  that holds the vision, diary, research, open questions and Claude's memory. Use it at the start of work on a
  subject ("what did we decide about X", "have we tried this", "check my notes") and at the end of any session
  that decided, measured or learned something ("update the diary", "log this session", "remember this", "wrap
  up"). Has the diary template and says what belongs where. Does NOT handle: code changes (tab-develop).
---

# The second brain

`brain.sh path` prints where it is: `../guitar-tab-second-brain`, next to the repository and **outside git, because
the repository is public**. No vault in this clone? Then the specs are the record; skip the rest.

| Folder           | What it is                                                                            |
| ---------------- | ------------------------------------------------------------------------------------- |
| `Project/`       | Vision, assessment, training strategy, open questions: the documents that matter |
| `Topics/`        | One hub note per subject, with links                                                  |
| `Diary/`         | One entry per working day                                                             |
| `Research/`      | Reports with sources                                                                  |
| `Inbox/`         | The owner's loose notes: read them, never move or rewrite them unasked                   |
| `Missions/`, `Claude memory/` | Links to the real folders, not copies                                  |

## Recall

```bash
.claude/skills/tab-second-brain/scripts/brain.sh recall capo tuning    # any of the words
```

Topic notes first, then the one or two best matches. A note says what was true when it was written: check a file,
a number or a price before you build on it.

## Record

Would a future session go wrong or lose time without it? No: write nothing. Yes: one place, the first that fits.

| What                                                | Where                                                          |
| --------------------------------------------------- | -------------------------------------------------------------- |
| A rule for code or evaluation                       | Skill `tab-domain` (public: no private facts)                  |
| How a part works or why it is shaped so             | Its mission's `plan.md`, or a docstring                        |
| Result of an experiment, also a failed one          | `Project/Experiments.md`: one line, with split and metric      |
| A decision or answer only the owner can give           | `Project/Open questions.md`, as `- [ ]`                  |
| What was decided and done today, what is open       | `Diary/`                                                       |
| A trap, a preference, a fact about this project     | Claude memory: one fact per file                               |
| An outside service: state, cost, 1Password item     | `Project/Services and accounts.md`, never a value or e-mail address |
| A change of goal or scope                           | `Project/Vision.md`, after the owner agreed                       |

Then link it: a new diary entry, mission, report or memory gets its `[[name]]` in the matching note in `Topics/`
(a mission: `[[Missions/<slug>/spec|short name]]`). `brain.sh unlinked` lists what is missing.

Never write secrets, or copy repository files into the vault.

## Google Drive

The vault comes first; Drive has a backup and a readable copy of four `Project/` documents. Links and how: `Project/Google Drive.md` in the vault.
At the end of a session that changed the vault:

1. `brain.sh backup <scratch folder>`, then upload the zip to the Drive folder `Backups` with the Google Drive connector: `base64Content` takes the
   printed reference, `contentMimeType` is `application/zip`. Keep the ten newest; ask before you trash older ones.
2. One of the four documents changed? Make the same change **in the existing Google Doc** with the Google Docs connector, so that its link stays.
   Never upload a second copy.

No connector in this session? Say so, and leave it to the next one. Never share anything there.

## Diary entry

`Diary/YYYY-MM-DD-<slug>.md`. A second session on one day extends the file with `## Addendum HH:MM`. Read the newest
entry first and carry its open items over.

```markdown
# YYYY-MM-DD: <focus in one line>

## Decided
Numbered, with the reason. Say who decided: the owner or Claude.

## Done
Missions by slug, files by repository path, numbers with split and metric.

## Open
- [ ] <owner>: <what>, unblocked by <what>

## For the next session
Traps and workarounds found today.
```
