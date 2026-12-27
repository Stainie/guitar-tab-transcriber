#!/usr/bin/env bash
# The project's Obsidian vault, for agents. Never changes the vault; prints little.
#   brain.sh recall <word>...   notes about a subject: topic notes first, then the best matches
#   brain.sh unlinked           diary entries, missions and memories that no topic note links to yet
#   brain.sh status             what a new session should know (run by the SessionStart hook)
#   brain.sh path               where the vault is
#   brain.sh backup <folder>    zips the vault and Claude's memory there, tests the zip, prints a reference for an upload
# The vault is a sibling of the repository (TAB_VAULT overrides). Without one (someone else's clone) recall
# searches the specs only and the rest says so.
set -uo pipefail
here=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
main=$(dirname "$(git -C "$here" rev-parse --path-format=absolute --git-common-dir)")
vault=${TAB_VAULT:-$main/../guitar-tab-second-brain}
[[ -d $vault/Topics ]] && vault=$(cd "$vault" && pwd) || vault=

notes() { # everything worth a link from a topic note
  find "$main/kitty-specs" -mindepth 2 -maxdepth 2 -name spec.md 2>/dev/null
  [[ -n $vault ]] || return 0
  find "$vault/Diary" "$vault/Project" "$vault/Research" -name '*.md' 2>/dev/null
  find -L "$vault/Claude memory" -maxdepth 1 -name '*.md' ! -name MEMORY.md 2>/dev/null
}
name() { [[ $1 == */spec.md ]] && basename "$(dirname "$1")" || basename "$1" .md; }
unlinked() {
  local all; all=$(cat "$vault"/Topics/*.md "$vault/Home.md" 2>/dev/null)
  notes | while read -r f; do n=$(name "$f"); [[ $all == *"$n"* ]] || echo "$n"; done | sort
}

case ${1:-status} in
  recall)
    shift; (($#)) || { echo "recall what?" >&2; exit 2; }
    pattern=$(IFS='|'; echo "$*")
    if [[ -n $vault ]]; then
      echo "Topic notes:"; grep -liE -- "$pattern" "$vault"/Topics/*.md "$vault"/Inbox/*.md 2>/dev/null | head -5
    fi
    echo "Best matches (hits, file):"
    notes | tr '\n' '\0' | xargs -0 grep -ciE -- "$pattern" /dev/null | grep -v ':0$' |
      awk -F: '{ n=$NF; sub(/:[0-9]+$/, ""); print n "\t" $0 }' | sort -rn | head -10
    ;;
  unlinked) if [[ -n $vault ]]; then unlinked; else echo "no vault here"; fi ;;
  path) if [[ -n $vault ]]; then echo "$vault"; else echo "no vault here"; exit 1; fi ;;
  backup)
    [[ -n $vault ]] || { echo "no vault here" >&2; exit 1; }
    [[ -d ${2:-} ]] || { echo "backup to which existing folder?" >&2; exit 2; }
    out=$(cd "$2" && pwd)/second-brain-$(date +%Y-%m-%d-%H%M).zip
    # Follows the link to the memory; Missions and CLAUDE.md are links into the repository, which git keeps.
    (cd "$vault" && zip -qr "$out" . -x 'Missions/*' CLAUDE.md '.obsidian/workspace*') && unzip -tq "$out" >/dev/null ||
      { echo "backup failed" >&2; exit 1; }
    echo "sha256:$(sha256sum "$out" | cut -d' ' -f1):$out"
    ;;
  status)
    echo "Guitar tab transcriber. Missions, their order and start prompts: kitty-specs/README.md."
    dirty=$(git --no-optional-locks -C "$main" status --porcelain 2>/dev/null | wc -l)
    ((dirty)) && echo "Checkout $main: $dirty uncommitted files on $(git -C "$main" branch --show-current). Not yours? Another session is at work: use your own clone."
    if [[ -n $vault ]]; then
      newest=$(cd "$vault/Diary" 2>/dev/null && ls -- *.md 2>/dev/null | tail -1)
      open=$(grep -c '^- \[ \]' "$vault/Project/Open questions.md" 2>/dev/null)
      echo "Second brain ($vault): newest diary ${newest:-none}; ${open:-0} open items in 'Project/Open questions.md'."
      inbox=$(find "$vault/Inbox" -type f -name '*.md' -printf '%f; ' 2>/dev/null)
      [[ -n $inbox ]] && echo "The owner's Inbox notes: $inbox"
      count=$(unlinked | grep -c .)
      ((count)) && echo "$count notes have no topic link yet (brain.sh unlinked)."
    fi
    echo "Before changing code: skill tab-develop. To recall or record: skill tab-second-brain."
    ;;
  *) echo "recall, unlinked, status, path or backup" >&2; exit 2 ;;
esac
exit 0
