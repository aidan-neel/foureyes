#!/usr/bin/env bash
# Moves the live web UI to a committed revision and restarts it. Usage: scripts/deploy_web.sh [rev]
set -euo pipefail

repo="$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)"
live="${YPF_LIVE_DIR:-$HOME/yolo-patch-forge-live}"
unit="${YPF_LIVE_UNIT:-yolo-patch-forge-ui.service}"
port="${YPF_LIVE_PORT:-8097}"
rev="$(git -C "$repo" rev-parse --verify "${1:-HEAD}^{commit}")"

if [[ ! -d "$live" ]]; then
  git -C "$repo" worktree add --detach "$live" "$rev"
  for dir in runs datasets weights; do ln -sfn "$repo/$dir" "$live/$dir"; done
fi

# A manual deploy and the autodeploy timer must not build in the same checkout at once.
exec 9>"$(git -C "$live" rev-parse --absolute-git-dir)/deploy.lock"
flock 9

# runs/ is a symlink to the main checkout, so tracked result files under it must not be checked out here.
git -C "$live" sparse-checkout set --no-cone '/*' '!/runs/'
git -C "$live" checkout --detach --quiet "$rev"
(cd "$live" && uv sync --frozen --quiet)
(cd "$live/web" && bun install --frozen-lockfile --silent && bun run build >/dev/null)
systemctl --user restart "$unit"

for _ in $(seq 1 60); do
  curl -sf "http://127.0.0.1:$port/healthz" >/dev/null && break
  sleep 1
done

curl -sf "http://127.0.0.1:$port/api/photoreal/catalog" | python3 -c '
import json, sys
catalog = json.load(sys.stdin)
patches, photos = catalog["patches"], catalog["photos"]
if not patches:
    sys.exit("Deployed, but the catalog lists 0 patches. Check: journalctl --user -u yolo-patch-forge-ui")
print(f"{len(patches)} patches, {len(photos)} photos")
'
echo "live at $(git -C "$live" rev-parse --short HEAD)"
