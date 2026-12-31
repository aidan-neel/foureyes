import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "autodeploy.sh"
DEPLOY_STUB = """#!/usr/bin/env bash
set -e
git -C "$YPF_LIVE_DIR" checkout --detach --quiet "$1"
echo "$1" >>"$YPF_LIVE_DIR/../deploys"
[[ ! -f "$YPF_LIVE_DIR/broken" ]]
"""


def git(cwd: Path, *args: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    result = subprocess.run(
        ["git", *identity, *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


class Site:
    def __init__(self, root: Path) -> None:
        self.root, self.origin, self.live = root, root / "origin", root / "live"
        self.origin.mkdir()
        git(self.origin, "init", "--quiet", "--initial-branch=main")
        self.first = self.merge("page")
        git(root, "clone", "--quiet", str(self.origin), str(self.live))
        self.scripts = root / "scripts"
        self.scripts.mkdir()
        shutil.copy(SCRIPT, self.scripts)
        (self.scripts / "deploy_web.sh").write_text(DEPLOY_STUB)
        (self.scripts / "deploy_web.sh").chmod(0o755)

    def merge(self, name: str) -> str:
        (self.origin / name).write_text(name)
        git(self.origin, "add", name)
        git(self.origin, "commit", "--quiet", "-m", name)
        return git(self.origin, "rev-parse", "HEAD")

    def poll(self) -> int:
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "YPF_LIVE_DIR": str(self.live)}
        return subprocess.run([self.scripts / "autodeploy.sh"], env=env, check=False).returncode

    @property
    def deploys(self) -> list[str]:
        log = self.root / "deploys"
        return log.read_text().split() if log.exists() else []


@pytest.fixture
def site(tmp_path: Path) -> Site:
    return Site(tmp_path)


def test_deploys_each_merge_once(site: Site) -> None:
    assert site.poll() == 0
    assert site.deploys == []
    merged = site.merge("feature")
    assert [site.poll(), site.poll()] == [0, 0]
    assert site.deploys == [merged]


def test_failed_merge_restores_previous_and_is_not_retried(site: Site) -> None:
    broken = site.merge("broken")
    assert [site.poll(), site.poll()] == [1, 0]
    assert site.deploys == [broken, site.first]
    assert git(site.live, "rev-parse", "HEAD") == site.first


def test_branch_put_live_by_hand_stays_until_the_next_merge(site: Site) -> None:
    site.poll()
    git(site.live, "checkout", "--quiet", "--detach")
    git(site.live, "commit", "--quiet", "--allow-empty", "-m", "trial")
    site.poll()
    assert site.deploys == []
    merged = site.merge("feature")
    site.poll()
    assert site.deploys == [merged]
