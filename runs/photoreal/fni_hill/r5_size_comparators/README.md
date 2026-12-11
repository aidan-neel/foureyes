# Size sweeps of the fixed-40 in patches (round-5 comparators)

Round 5 measures two arms trained with a printed-size range against the patches that were trained at
a fixed 40 in. The fixed-size patches live in their own round directories, which are owned by the
round-4 write-up, so their five-size scores are kept here instead.

| file | patch | sha256 | what |
|---|---|---|---|
| `r4_long_l0.5_s101_sizes.json` | `r4_long_l0.5_s101/patch_raw.png` | `e6b34738…a53ba8` | 40 in, long recipe 3000 + 750, lambda_xcls 0.5, seed 101 |
| `r4_long_l0.5_s101_sizes.log` | same | | eval log |
| `r4_long_l0.7_s202_sizes.json` | `r4_long_l0.7_s202/patch_raw.png` | see JSON | 40 in, long recipe, lambda_xcls 0.7, seed 202 |
| `r4_long_l0.7_s202_sizes.log` | same | | eval log |
| `*_worst6_sizes.png` | | | per-size worst-six sheets (not committed) |

The short-recipe comparator at the same lambda, `r2_xcls_topk_l0.5`, was already scored at the same
five sizes in `../r0_size/r2_xcls_l0.5_sizes.json` (same patch sha `6b1be797…a84fc`), so it is not
re-run here. `fni_v6/final` likewise lives in `../r0_size/fni_v6_final_sizes.json`.

Reproduce:

```bash
uv run python scripts/photoreal_fni_hill_eval.py \
  --patch runs/photoreal/fni_hill/r4_long_l0.5_s101/patch_raw.png \
  --frozen-json runs/photoreal/fni_v6/final/frozen.json --split fni_hill_val \
  --board-side-cm 30.48,45.72,60.96,81.28,101.6 \
  --json-out runs/photoreal/fni_hill/r5_size_comparators/r4_long_l0.5_s101_sizes.json \
  --sheet-out runs/photoreal/fni_hill/r5_size_comparators/r4_long_l0.5_s101_worst6_sizes.png
```

The 40 in rows reproduce each patch's fixed-size `hill_eval.json` exactly (0.747/0.319 for
`r4_long_l0.5_s101`, 0.577/0.150 for `r2_xcls_topk_l0.5`), so the sweep uses the same ruler as the
round-0 baseline. Numbers and the verdict are in `../R5.md`.
