#!/bin/bash
# Checkpoint notebooks/NI_talk code + docs onto the `ni-talk` branch and push it, WITHOUT switching branches (work stays on
# master; notebooks/ stays ignored there). Uses a temporary index: tree = master's HEAD + the current NI_talk files, parent =
# the previous ni-talk commit, so ni-talk keeps a dated history. No caches / figures / data; deck-link files left out.
#   bash notebooks/NI_talk/_shared/checkpoint.sh "message"        (from anywhere inside the repo)
# Browse / restore without checking out:  git log ni-talk -- <file>;  git show ni-talk~1:<file> > <file>
# Never `git checkout ni-talk` in this working copy: switching back to master would delete the tracked NI_talk files.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MSG="${1:-checkpoint}"
EXCLUDE=(notebooks/NI_talk/slides/README.md notebooks/NI_talk/slides/LEDGER.md
         notebooks/NI_talk/slides/intrinsic_fc_as_a_canonical_view_of_the_human_brain/CLEANUP.md)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
find notebooks/NI_talk -type f \( -name '*.py' -o -name '*.md' -o -name '*.sh' -o -name '*.sbatch' -o -name '*.yml' \) \
  -not -path '*/cache/*' -not -path '*/__pycache__/*' -not -path '*/.ipynb_checkpoints/*' | sort \
  | grep -vxF -f <(printf '%s\n' "${EXCLUDE[@]}") > "$TMP/files"
export GIT_INDEX_FILE="$TMP/index"
git read-tree HEAD
xargs git add -f < "$TMP/files"
TREE=$(git write-tree)
PARENT=$(git rev-parse --verify -q ni-talk || true)
if [ -n "$PARENT" ] && [ "$(git rev-parse "$PARENT^{tree}")" = "$TREE" ]; then
  echo "ni-talk already up to date ($(git rev-parse --short "$PARENT"))"; exit 0
fi
C=$(git commit-tree "$TREE" ${PARENT:+-p "$PARENT"} -m "NI talk checkpoint: $MSG ($(date +%F))")
git branch -f ni-talk "$C"
unset GIT_INDEX_FILE
git diff --stat "${PARENT:-HEAD}" "$C" -- notebooks/NI_talk | tail -1
git push -q origin ni-talk && echo "pushed ni-talk $(git rev-parse --short "$C"): $(wc -l < "$TMP/files") files"
