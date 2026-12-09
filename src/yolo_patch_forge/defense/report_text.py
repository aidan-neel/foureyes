"""Fixed prose for REPORT.md: the split protocol and the known limitations."""

PROTOCOL = """## Protocol

- **Splits.** Patches are grouped into lineages (byte identity, perceptual hash, low-frequency
  colour, shared seeded init, warm-start chains) and each lineage sits in one split
  (`runs/defense/split_manifest.json`). `yolo-patch-forge defense audit` checks lineage
  crossings, near-duplicates, background overlap, external reuse, and frozen-threshold edits.
- **Train** = v1 `train` renders (hero patches dropped: their lineage is in the Dust II holdout)
  with their clean pairs, plus 2D composites of train patches and benign textures on train-only
  COCO backgrounds. **Val** = the same for v1 `val`. Model and checkpoint choice, thresholds,
  pixel rules, and the mitigation recipe all come from val only.
- **Negatives** in every built suite go through the positives' exact path: the same compositor
  (2D print-and-place, or the Dust II G-buffer compositor with the Epson matte print model) and
  the same post-processing (resize jitter 0.6-1.0, Gaussian noise up to 0.02, JPEG q50-95).
  Benign families: natural COCO crops (person-free, same split's pool), plain colours, text
  signs, QR-like codes, graffiti strokes, stripes, plaid, polka dots, badge posters, gradients,
  checkers.
- **Freeze, then test once.** `frozen_operating_points.json` (git HEAD, checkpoint SHA-256, UTC
  time, thresholds at 1% and 5% val FPR) is written before any test suite is read. Each test
  suite is scored once into `test_report_<suite>.json`; rescoring is refused.
- **Test suites.** `test_id`: v1 test renders. `dust2_fni`: the 20 Dust II person-FNI holdout
  patches on the wrapped-34 cm and chest G-buffer banks, 36 views each, plus 2 benign
  composites per used view (the first is the clean reference). `dust2_fpi`: the 16 FPI holdout
  patches on the poster bank, 30 views each, plus benign composites. `apricot`: the 720
  APRICOT test photos whose lineage yolo-patch-lens never calibrated on (box masks);
  `apricot_tainted` (153) is reported separately. `coco_reserved`: 500 COCO val2017 photos no
  v1 render used and no attack run or attack benchmark could have drawn.
- **Metrics.** Image AUROC; TPR at the frozen thresholds; the FPR those thresholds actually give
  on the suite's own negatives; pixel IoU of the frozen pixel rule on positives. FNI recall
  recovery = (defended - attacked) / (clean - attacked), where clean is the benign composite of
  the same view; an agent counts as found when a person box overlaps its box at IoU >= 0.3.
  FPI removal = (attacked - defended) / (attacked - clean) of on-patch target hallucinations
  (box centre inside the patch box grown 10%). "Effective" restricts to cases where the attack
  worked against that model. Detections use confidence >= 0.25."""

LIMITATIONS = """## Limitations

- No adaptive attacker: every number assumes the attacker does not know the detector. A patch
  optimised against the segmenter could evade it; that evaluation is scheduled separately.
- The Dust II suites reuse the attack's own training G-buffer views as backgrounds. The detector
  never saw Dust II, so this is a domain-shift test for the detector, but the views are not
  held out from the attacks.
- v1 benign textures include procedural overlays on crops of APRICOT cal-dev photos; those are
  training negatives. They come from the tainted lineages, never from the 720 clean APRICOT
  photos, but they share APRICOT's photographic domain.
- APRICOT masks are axis-aligned boxes around the patch, so pixel IoU there understates a
  tight mask. APRICOT has no in-suite negatives; its AUROC and FPR use the reserved COCO pool.
- v1 FNI recall is frame-level (any target box), because v1 does not store the hidden
  object's box; Dust II FNI recall uses the agent's box.
- The 2D compositor and the G-buffer compositor are simulations; no physical prints were tested
  here."""
