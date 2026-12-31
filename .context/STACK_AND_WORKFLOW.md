# Orchestration Stack & Engineering Workflow

## Exact T3 Code Delegation Targets
Always call `orchestrator_capabilities` once per thread before the first `delegate_task`.

**Strict reasoning-effort ceilings**: Never use `max` (or `ultra`/`ultrathink`/`persistent`) on any model. Cap Opus 5.6, Astra, Helium, and DeepSeek at **`high`**; allow **`xhigh`** only on **Gemini 4 Carbon** for ML work (when exposed by the provider; `orchestrator_capabilities` currently exposes `["low", "medium", "high"]` on `antigravity/gemini-4-carbon`, so fall back to `"high"` until `"xhigh"` is exposed).

| Role | `providerInstanceId` | `model` | `options` | Typical Usage |
|---|---|---|---|---|
| **Claude Opus 5.6 High** (Default when safeguards allow) | `claudeAgent` | `claude-opus-5-6` | `{"effort": "high"}` (hard ceiling: `high`) | Default delegate when safeguards allow. Extremely smart, autistic and hard to talk to — give unambiguous specs and translate output |
| **GPT-6.3 Astra High** (Fallback) | `codex` | `gpt-6.3-astra` | `{"reasoningEffort": "high"}` (hard ceiling: `high`) | Fallback when Opus 5.6 is unavailable or blocked by safeguards; root-cause ML diagnosis, loss/training/inference recipes, quantitative ablations |
| **Gemini 4 Carbon xHigh** (Max-intelligence ML) | `antigravity` | `gemini-4-carbon` | `{"thought_level": "xhigh"}` (or `"high"` when `xhigh` isn't exposed; Antigravity sessions only) | Replaces Fable 5.2. Independent ML architect & red-team of datasets, compositors, shortcuts, eval bugs, and recipes before GPU runs |
| **Gemini Helium** (Worker, only if really needed) | `antigravity` | `gemini-helium` | `{"thought_level": "high"}` (`"low"`/`"medium"` for quick lookups; Antigravity sessions only) | Fast bounded implementation slices, scripts, web/UI features, unit tests when genuinely needed |
| **DeepSeek V4.1 Flash 1214** (Worker, only if really needed) | `opencode` | `opencode-go/deepseek-v4.1-flash` (or `opencode/deepseek-v4.1-flash`) | `{"variant": "high"}` (`"low"` for quick lookups; never `fast` or `pro`) | Bounded code implementation, scripts, web/UI features, unit tests (CPU-only when GPU is busy) when genuinely needed |

### Briefing & Safety Discipline
- **Read-only audits**: Explicitly instruct Opus 5.6, Astra, and Carbon `READ-ONLY & CPU-ONLY (CUDA_VISIBLE_DEVICES="")` when auditing/designing so they never edit files or contend for the RTX 3060.
- **Disjoint ownership**: Never assign two writers to overlapping paths. Keep at most 2 parallel delegates active at once.
- **Consult architects before big GPU runs**: Running Carbon + Opus 5.6 (or Astra fallback) in parallel costs ~5–10 minutes on CPU and has repeatedly prevented multi-hour wasted GPU runs (1080p eval bug, RetinaNet gap, 80.6% letterbox active-area bug, soft-OR KD bias).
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
- **Merging to `main` deploys.** `yolo-patch-forge-autodeploy.timer` checks `main` every minute and runs `scripts/deploy_web.sh`, which restarts the live app. A failed deploy restores the previous revision and is not retried until the next merge.
  ```bash
  journalctl --user -u yolo-patch-forge-autodeploy -n 50                  # last deploys
  systemctl --user disable --now yolo-patch-forge-autodeploy.timer        # turn it off
  scripts/deploy_web.sh <rev>                                             # put a branch live until the next merge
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
