"""Fixed prose for the v2 REPORT.md: what was seen when, the protocol, and the limitations."""

HONESTY = """## What was seen before v2 was designed

- **v1 test results were seen before v2 was designed.** v1's one-shot test report showed the
  segmenter failing on Dust II shirts (AUROC 0.565) and flagging graffiti, stripes, and checker
  benign prints, and that is why v2 adds Dust II training data, hard-negative emphasis, and
  zoom augmentation. No v1 per-sample test score was used to tune anything.
- **No v2 choice used v2 test data.** Every v2 choice (data mix, architecture, epochs,
  test-time upscale, score rule, thresholds, mitigation recipe) was made on val only, through
  `read_fit_index`, which refuses test suites. Each test suite was built after the freeze and
  scored once by the command in `runs/defense_v2/REPORT_COMMAND.md`.
- The v1 test suites (`test_id`, `dust2_fni`, `dust2_fpi`, `apricot`, `apricot_tainted`,
  `coco_reserved`) are rebuilt unchanged, so the v1-to-v2 rows below compare the same samples.
  Because v1's test results shaped v2's design, those rows are no longer a clean held-out
  measurement; `dust2_fresh` (new patches, held-out callouts and cameras, frozen poster
  mounts, test-only benign families) is the honest one."""

PROTOCOL = """## Protocol

- **Splits.** Patches are grouped into lineages (byte identity, perceptual hash, low-frequency
  colour, shared seeded init, warm-start chains); each lineage sits in one split
  (`runs/defense_v2/split_manifest.json`). Every v1 patch keeps exactly its v1 split (pinned).
  Fresh defense attacks (`runs/defense_attacks/`, their own seeded inits, optimised only on the
  defense's train banks) take their intended split when their lineage is all fresh, the most
  restrictive one when it mixes splits, and the existing split when it touches an earlier patch.
- **Banks.** The defense baked its own Dust II G-buffer banks on cameras no attack used: train
  (callouts a_site, a_long, catwalk; 12 viewpoints), val and fresh test (callouts ramp, goose;
  4 viewpoints each, different between val and test). Fit suites never read an attack bank;
  `defense audit` checks that no view file, view id, or view content is shared between fit and
  test, and that the fresh test's callouts never appear in fit-train views.
- **Fit data.** Train = v1 train renders and 2D composites (v1 and fresh train patches, benign
  textures, clean frames on train-only COCO backgrounds) plus every train patch printed on both
  Dust II surfaces (shirt and poster, 32 train views each) with 12 benign composites per used
  view (hard families graffiti, stripes, checker, plaid, polka dots drawn 2.5x as often). Val =
  the same for val patches on every val view, 8 benign composites per view, uniform families.
- **Negatives** in every built suite go through the positives' exact path: the 2D
  print-and-place compositor or the Dust II G-buffer compositor with the Epson matte print
  model, then the same post-processing (resize jitter 0.6-1.0, Gaussian noise up to 0.02, JPEG
  q50-95). Fit benign families: natural COCO crops, plain colours, text signs, QR-like codes,
  graffiti, stripes, plaid, polka dots, badge posters, gradients, checkers. **Test-only benign
  families** (never in fit): camo, floral, tie-dye, halftone photo, band logo, leopard. They are
  reported as their own subset and never count as a suite's main negatives.
- **Selection.** Checkpoint, architecture, test-time upscale, and top-k score were chosen on
  val by a fixed score: `0.9 * sum_d w_d * (0.5 * AUROC_d + 0.5 * TPR_d at the all-negatives 5%
  threshold) + 0.1 * mean IoU`, with `w = 0.2` (2D), `0.45` (Dust II shirt), `0.35` (poster).
- **Freeze, then test once.** `frozen_operating_points.json` (git HEAD with no uncommitted
  defense code, checkpoint SHA-256, inference setting, UTC time, thresholds at 1% and 5% val
  FPR, mitigation recipe) is written before any test suite is read. Each test suite is scored
  once into `test_report_<suite>.json`; rescoring and re-freezing are refused.
- **Test suites.** `dust2_fresh`: fresh test-split patches on the fresh test banks (both
  surfaces), 4 seen-family and 4 unseen-family benign composites per view. `test_id`,
  `dust2_fni`, `dust2_fpi`, `apricot`, `apricot_tainted`, `coco_reserved`: as in v1, plus one
  unseen-family composite per Dust II view, reported separately.
- **Metrics.** As in v1: image AUROC; TPR at the frozen thresholds; the FPR those thresholds
  give on the suite's own (seen-family and clean) negatives; pixel IoU. FNI recall recovery and
  FPI hallucination removal against the view's first benign composite (or the paired clean v1
  frame), at confidence >= 0.25. FNI is scored on shirt FNI-person patches, FPI on poster FPI
  patches."""

LIMITATIONS = """## Limitations

- No adaptive attacker: every number assumes the attacker does not know the detector.
- `dust2_fni` and `dust2_fpi` use the attack banks: their agents, poster mounts, and callouts
  also appear in the fit banks (on different cameras), and v1's results on them shaped v2.
  `dust2_fresh` holds out callouts, cameras, and poster mounts, but its agents and the shirt
  geometry are the fit ones.
- Fresh attacks were optimised on the defense's own train banks with the attack code base that
  made the holdout patches, so they share its parametrisation and print model; a different
  attack family could look different.
- APRICOT masks are axis-aligned boxes; APRICOT has no in-suite negatives (reserved COCO pool).
- The compositors are simulations; no physical prints were tested."""
