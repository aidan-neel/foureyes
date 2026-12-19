#!/usr/bin/env bash
# Update (and optionally check/deploy) a local foureyes / yolo-patch-forge checkout.
# Usage:
#   ./update.sh [folder]               # pull latest main + sync uv deps
#   ./update.sh --stash [folder]       # auto-stash dirty edits before pulling
#   ./update.sh status [folder]        # show git & model cache status
#   ./update.sh models [folder]        # list available Foureyes models
#   ./update.sh deploy [folder]        # update & restart live Forge UI (homeserver)
#   ./update.sh --clone [folder]       # clone aidan-neel/foureyes into folder
set -euo pipefail

REPO_URL="${FOUREYES_REPO_URL:-https://github.com/aidan-neel/foureyes.git}"
ACTION="update"
STASH=0
TARGET_DIR=""

usage() {
  cat <<'EOF'
Usage: ./update.sh [command|flags] [folder]

Commands:
  (default)        git fetch + fast-forward pull + uv sync in the foureyes folder
  status           show branch, commit, behind/ahead status, and local cache info
  models           list available Foureyes checkpoints via scripts/foureyes_local.py
  deploy           run scripts/deploy_web.sh (live Forge web UI on homeserver)

Flags:
  --stash          auto-stash uncommitted changes before pulling and pop after
  --clone          clone foureyes into [folder] (default: ./foureyes) if missing
  -h, --help       show this help

Folder lookup (when [folder] is omitted):
  1. $FOUREYES_DIR
  2. current directory or the directory containing update.sh (if a git repo)
  3. ./foureyes, ~/foureyes, ~/yolo-patch-forge, ~/Desktop/foureyes,
     ~/Documents/foureyes, ~/Projects/foureyes, ~/dev/foureyes, ~/code/foureyes
  4. shallow search under $HOME for a git repo named foureyes or pointing to aidan-neel/foureyes
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --stash) STASH=1 ;;
    --clone) ACTION="clone" ;;
    status|models|deploy|update) ACTION="$1" ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ -n "$TARGET_DIR" ]]; then
        echo "Unexpected extra argument: $1" >&2
        exit 2
      fi
      TARGET_DIR="$1"
      ;;
  esac
  shift
done

is_foureyes_repo() {
  local dir="$1"
  [[ -d "$dir" ]] || return 1
  git -C "$dir" rev-parse --is-inside-work-tree >/dev/null 2>&1 || return 1
  local root remote
  root="$(git -C "$dir" rev-parse --show-toplevel 2>/dev/null || true)"
  remote="$(git -C "$dir" remote get-url origin 2>/dev/null || true)"
  [[ "$remote" == *foureyes* ]] || [[ -f "$root/scripts/foureyes_local.py" ]]
}

find_repo() {
  if [[ -n "$TARGET_DIR" ]]; then
    if [[ ! -d "$TARGET_DIR" ]]; then
      echo "Folder not found: $TARGET_DIR" >&2
      return 1
    fi
    if git -C "$TARGET_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
      git -C "$TARGET_DIR" rev-parse --show-toplevel
      return 0
    fi
    if [[ -d "$TARGET_DIR/foureyes" ]] && is_foureyes_repo "$TARGET_DIR/foureyes"; then
      git -C "$TARGET_DIR/foureyes" rev-parse --show-toplevel
      return 0
    fi
    echo "Not a git checkout of foureyes: $TARGET_DIR" >&2
    return 1
  fi

  local script_dir candidate
  script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
  for candidate in \
    "${FOUREYES_DIR:-}" \
    "$PWD" \
    "$script_dir" \
    "$PWD/foureyes" \
    "$HOME/foureyes" \
    "$HOME/yolo-patch-forge" \
    "$HOME/Desktop/foureyes" \
    "$HOME/Documents/foureyes" \
    "$HOME/Projects/foureyes" \
    "$HOME/dev/foureyes" \
    "$HOME/code/foureyes"; do
    [[ -n "$candidate" ]] || continue
    if is_foureyes_repo "$candidate"; then
      git -C "$candidate" rev-parse --show-toplevel
      return 0
    fi
  done

  while IFS= read -r gitdir; do
    candidate="$(dirname "$gitdir")"
    if is_foureyes_repo "$candidate"; then
      git -C "$candidate" rev-parse --show-toplevel
      return 0
    fi
  done < <(find "$HOME" -maxdepth 3 \( -type d -o -type f \) -name .git 2>/dev/null)

  echo "Could not find a foureyes checkout." >&2
  echo "Pass a folder (./update.sh /path/to/foureyes) or run ./update.sh --clone" >&2
  return 1
}

if [[ "$ACTION" == "clone" ]]; then
  dest="${TARGET_DIR:-$PWD/foureyes}"
  if [[ -e "$dest" ]]; then
    echo "Destination already exists: $dest" >&2
    exit 1
  fi
  echo "Cloning $REPO_URL -> $dest"
  git clone "$REPO_URL" "$dest"
  if command -v uv >/dev/null 2>&1 && [[ -f "$dest/pyproject.toml" ]]; then
    (cd "$dest" && uv sync --frozen --quiet)
  fi
  echo "Ready at $dest"
  exit 0
fi

REPO="$(find_repo)"
echo "Repo: $REPO"

if [[ "$ACTION" == "status" ]]; then
  git -C "$REPO" fetch --quiet origin || true
  branch="$(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
  head_sha="$(git -C "$REPO" rev-parse --short HEAD)"
  echo "Branch: $branch ($head_sha)"
  git -C "$REPO" status -sb
  cache_dir="${FOUREYES_CACHE_DIR:-$HOME/.cache/foureyes}"
  if [[ -d "$cache_dir" ]]; then
    echo "Cached checkpoints ($cache_dir):"
    ls -lh "$cache_dir"
  fi
  if command -v systemctl >/dev/null 2>&1 && systemctl --user list-unit-files yolo-patch-forge-ui.service >/dev/null 2>&1; then
    echo "Forge service: $(systemctl --user is-active yolo-patch-forge-ui.service || true)"
  fi
  exit 0
fi

if [[ "$ACTION" == "models" ]]; then
  exec uv run --project "$REPO" "$REPO/scripts/foureyes_local.py" --list
fi

if [[ "$ACTION" == "deploy" ]]; then
  exec "$REPO/scripts/deploy_web.sh"
fi

# Default action: fetch + fast-forward pull + uv sync
stashed=0
if [[ -n "$(git -C "$REPO" status --porcelain)" ]]; then
  if [[ "$STASH" -eq 1 ]]; then
    echo "Stashing local changes..."
    git -C "$REPO" stash push -u -m "update.sh auto-stash $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    stashed=1
  else
    echo "Working tree has uncommitted changes in $REPO." >&2
    echo "Commit/stash them or re-run with: ./update.sh --stash \"$REPO\"" >&2
    exit 1
  fi
fi

old_sha="$(git -C "$REPO" rev-parse HEAD)"
branch="$(git -C "$REPO" rev-parse --abbrev-ref HEAD)"
echo "Fetching origin..."
git -C "$REPO" fetch --prune origin

if [[ "$branch" == "HEAD" ]]; then
  echo "Detached HEAD; checking out origin/main..."
  git -C "$REPO" checkout --detach origin/main
else
  git -C "$REPO" pull --ff-only origin "$branch"
fi

new_sha="$(git -C "$REPO" rev-parse HEAD)"
if [[ "$old_sha" == "$new_sha" ]]; then
  echo "Already up to date ($(git -C "$REPO" rev-parse --short HEAD))."
else
  echo "Updated $(git -C "$REPO" rev-parse --short "$old_sha") -> $(git -C "$REPO" rev-parse --short "$new_sha"):"
  git -C "$REPO" log --oneline "${old_sha}..${new_sha}"
fi

if [[ "$stashed" -eq 1 ]]; then
  echo "Restoring stashed changes..."
  git -C "$REPO" stash pop
fi

if command -v uv >/dev/null 2>&1 && [[ -f "$REPO/pyproject.toml" ]]; then
  echo "Syncing Python environment with uv..."
  (cd "$REPO" && uv sync --frozen --quiet)
fi

echo "Done."
