# Orchestration Stack & Engineering Workflow

## Exact T3 Code Delegation Targets
Always call `orchestrator_capabilities` once per thread before the first `delegate_task`.

**Strict reasoning-effort ceilings**: Never use `max` (or `ultra`/`ultrathink`/`persistent`) on any model. **`xhigh` at most for any model**, and **`high` at most for GPT-6.3 Astra**.

| Role | `providerInstanceId` | `model` | `options` | Typical Usage |
|---|---|---|---|---|
| **GPT-6.3 Astra** (Extreme ML) | `codex` | `gpt-6.3-astra` | `{"reasoningEffort": "high"}` (hard ceiling: `high`) | Root-cause ML diagnosis, loss/training/inference recipes, quantitative ablations |
| **Fable 5.2** (Red-Team / Architect) | `claudeAgent` | `claude-fable-5-2` | `{"effort": "xhigh"}` (hard ceiling: `xhigh`, NEVER `max`) | Independent red-team of datasets, compositors, shortcuts, eval bugs, and recipes before GPU runs |
| **DeepSeek V4.1 Flash** (Worker) | `opencode` | `opencode-go/deepseek-v4.1-flash` | `{"variant": "high"}` (`"low"` for quick lookups) | Bounded code implementation, scripts, web/UI features, unit tests (CPU-only when GPU is busy) |

### Briefing & Safety Discipline
- **Read-only audits**: Explicitly instruct Astra and Fable 5.2 `READ-ONLY & CPU-ONLY (CUDA_VISIBLE_DEVICES="")` when auditing/designing so they never edit files or contend for the RTX 3060.
- **Disjoint ownership**: Never assign two writers to overlapping paths. Keep at most 2 parallel delegates active at once.
- **Consult both architects before big GPU runs**: Running Astra + Fable 5.2 in parallel costs ~5–10 minutes on CPU and has repeatedly prevented multi-hour wasted GPU runs (1080p eval bug, RetinaNet gap, 80.6% letterbox active-area bug, soft-OR KD bias).
- **Research log**: Maintain `runs/defense_vN/RESEARCH_LOG.md` recording every hypothesis, run, metric, visual check, and dead end for each defense version.

## Standard Check Commands
```bash
# Python checks (CPU-only safe)
CUDA_VISIBLE_DEVICES="" uv run pytest tests/test_defense*.py tests/test_web_defense_live.py -q
uv run ruff check src/ scripts/ tests/
uv run ruff format --check src/ scripts/ tests/
bash scripts/check-file-length.sh

# Frontend checks
cd web && npx tsc --noEmit && npx biome check src && npm run build
```

## Live Forge Deployment & GitHub Releases
- **Live worktree sync** (`/home/aneel/yolo-patch-forge-live` is a git worktree — use detached checkout on `origin/main` or the branch being tested):
  ```bash
  cd /home/aneel/yolo-patch-forge-live
  git fetch origin main && git checkout --detach origin/main
  cd web && npm run build
  systemctl --user restart yolo-patch-forge-ui.service
  curl -sf http://127.0.0.1:8097/api/defense/live/status
  ```
- **GPU cleanup after live probe**:
  ```bash
  curl -sf -X POST http://127.0.0.1:8097/api/defense/live/unload
  ```
- **Checkpoint & Release Naming Convention (`v6+`, Claude-tier ladder)**:
  - Format: `v<N>_<tier>_<physScore>_<fps>fps` where `<physScore> = round(mean(APRICOT@5%, Recorded 22-frame Recall))` (`0–99`).
  - Tiers: `haiku` (BN-folded ResNet18-TinyFPN @ 512, ~570fps ANE-native CNN), `opus` (distilled `ConvNeXt-Tiny` @ 512, ~142fps), `fable` (single-file bundled 2-model cascade ensemble, ~30fps).
  - Release tags: `foureyes-vN.0` (e.g. `foureyes-v5.0`, `foureyes-v6.0`, `foureyes-haiku-v1.0`).
  - Example v6 release files: `v6_opus_89_142fps.pt`, `v6_opus_89_142fps_ts.pt`, `v6_fable_91_30fps.pt` (single-file cascade bundle), `v6_operating_points.json`, `SHA256SUMS.txt`.
  - Note: never write raw `(@5%)` / `(@1%)` outside backticks in GitHub release notes (GitHub parses `@1` / `@5` as user mentions!).
  - GitHub Releases (repo `aidan-neel/foureyes` is private — downloads require `gh release download` or GitHub auth; Tailnet users can also download directly from Forge `/api/defense/live/downloads/<id>`):
  ```bash
  gh release create foureyes-vN.0 --repo aidan-neel/foureyes --title "..." --notes "..." <files...>
  ```
