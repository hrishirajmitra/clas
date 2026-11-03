#!/bin/bash
# Copy the tracked files of this checkout to a directory in the Ada home (default clas-exp).
# Usage: scripts/sync_ada.sh [remote-dir]
# Refuses when the home directory there is nearly full: tar removes each file before it
# rewrites it, so a sync into an exhausted quota deletes the remote copy.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
dest="${1:-clas-exp}"
free_kb=$(ssh -o LogLevel=ERROR ada 'df -k ~ | tail -1' | awk '{print $4}')
if [ "$free_kb" -lt 102400 ]; then
  echo "only ${free_kb} KB free in the Ada home; not syncing" >&2
  exit 1
fi
git ls-files | grep -v '^third_party' | tar -cf - -T - \
  | ssh -o LogLevel=ERROR ada "mkdir -p ~/$dest && tar -xf - -C ~/$dest"
echo "synced to ada:~/$dest (${free_kb} KB free before)"
