#!/usr/bin/env bash
# Deploys origin/main when it moves. Run by scripts/systemd/yolo-patch-forge-autodeploy.timer.
set -euo pipefail

scripts="$(cd "$(dirname "$0")" && pwd)"
live="${YPF_LIVE_DIR:-$HOME/yolo-patch-forge-live}"
state="$(git -C "$live" rev-parse --absolute-git-dir)/autodeploy-main"

git -C "$live" fetch --quiet origin main
latest="$(git -C "$live" rev-parse FETCH_HEAD)"
previous="$(git -C "$live" rev-parse HEAD)"

# Compare with the last main handled, not HEAD, so a branch put live by hand stays until the next merge.
[[ -f "$state" ]] || echo "$previous" >"$state"
[[ "$latest" != "$(<"$state")" ]] || exit 0

echo "main moved to ${latest:0:8}"
if "$scripts/deploy_web.sh" "$latest"; then
  echo "$latest" >"$state"
  exit 0
fi

# Recorded as handled so a broken commit is not rebuilt every minute.
echo "$latest" >"$state"
echo "Deploy of ${latest:0:8} failed. Restoring ${previous:0:8}" >&2
"$scripts/deploy_web.sh" "$previous"
exit 1
