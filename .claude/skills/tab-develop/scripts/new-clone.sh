#!/usr/bin/env bash
# A checkout of its own for one mission, next to the main one, so that sessions can work side by side.
#   new-clone.sh <mission-slug>     the folder name in kitty-specs/, or the start of it
#   new-clone.sh --dry-run <mission-slug>
set -euo pipefail
dry=; if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
[[ $# -eq 1 ]] || { echo "usage: new-clone.sh [--dry-run] <mission-slug>" >&2; exit 2; }
here=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
main=$(git -C "$here" rev-parse --show-toplevel)

mapfile -t hits < <(cd "$main/kitty-specs" && ls -d -- "$1"* 2>/dev/null || true)
[[ ${#hits[@]} -eq 1 && -f $main/kitty-specs/${hits[0]}/meta.json ]] || {
  echo "no single mission starts with '$1'. There are:" >&2
  (cd "$main/kitty-specs" && ls -d -- */ | tr -d /) >&2; exit 2; }
slug=${hits[0]}
branch=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["target_branch"])' "$main/kitty-specs/$slug/meta.json")
dir=$(dirname "$main")/guitar-tab-${branch#feature/}

# The clone sees committed work only.
git -C "$main" cat-file -e "origin/main:kitty-specs/$slug/spec.md" 2>/dev/null || {
  echo "origin/main doesn't have $slug yet: merge and push the setup first, then 'git fetch'." >&2; [[ $dry ]] || exit 1; }
[[ ! -e $dir ]] || { echo "$dir exists already" >&2; exit 1; }

echo "clone:  $dir"; echo "branch: $branch"
if [[ ! $dry ]]; then
  git clone -q "$(git -C "$main" remote get-url origin)" "$dir"
  if git -C "$dir" show-ref -q --verify "refs/remotes/origin/$branch"; then
    git -C "$dir" switch -q "$branch"
  else
    git -C "$dir" switch -q --no-track -c "$branch" origin/main
  fi
  [[ -d $main/venv ]] && ln -s "$main/venv" "$dir/venv"
  for f in "$main"/data/input/*.*; do [[ -f $f ]] && ln -s "$f" "$dir/data/input/"; done
  [[ -f $main/.claude/settings.local.json ]] && cp "$main/.claude/settings.local.json" "$dir/.claude/"
  # Claude keeps memory per folder: let the clone use the main one.
  projects=$HOME/.claude/projects
  memory=$projects/$(sed 's/[^A-Za-z0-9]/-/g' <<<"$main")/memory
  mine=$projects/$(sed 's/[^A-Za-z0-9]/-/g' <<<"$dir")
  if [[ -d $memory && ! -e $mine/memory ]]; then mkdir -p "$mine" && ln -s "$memory" "$mine/memory"; fi
fi
printf '\nStart with:\n  cd "%s" && claude "Run mission %s. Load the skill tab-develop and follow its mission recipe."\n' "$dir" "$slug"
