# Registry of models and datasets

Nothing is used without an entry here: one file per model or dataset, `<name>.yaml`. `tests/test_registry.py` checks that
every entry is complete and that every model the program loads has one. No model or dataset is in git; an entry says how
to get it again.

| Field | What it says |
|---|---|
| `name` | the file's name without `.yaml` |
| `kind` | `model` or `dataset` |
| `used_for` | what the program or the training does with it |
| `version` | which release or commit |
| `origin` | where it comes from |
| `licence` | the licence the source states |
| `licence_url` | where that licence was read |
| `read_on` | the day it was read, as `YYYY-MM-DD` |
| `allows` | `use`, `training`, `published_weights`, `commercial_use`, each `"yes"`, `"no"` or `"unknown"`, in quotes |
| `credit` | whom to name or cite |
| `how_to_get` | how to get the same files again |
| `files` | a list of `path` and `sha256`; for a Python package the path starts in `site-packages` |
| `remarks` | what else one has to know |

The four answers under `allows`:

- `use`: may the program run it?
- `training`: may it, or what it puts out, be used to train models of our own?
- `published_weights`: may weights trained that way be published?
- `commercial_use`: may it be used in something that is sold?

`unknown` is an answer. Don't guess: write `unknown` until the source says more, and say in `remarks` what is missing.
