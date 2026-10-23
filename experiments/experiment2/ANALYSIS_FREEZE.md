# Experiment 2: analysis freeze record (G-FREEZE, DESIGN.md section 9.1)

Written 2026-10-23T17:19:25Z by `scripts/exp2_pipeline.py freeze` at commit `3db794e17d`. The JSON copy `ANALYSIS_FREEZE.json` is authoritative.

- DESIGN.md SHA-256 `bbebfd461ab00ee378a46b464f607b4d4e7d14248582a92cd770431dc3a9fb39`; PROTOCOL_AMENDMENTS.md SHA-256 `8b4c64a75aae468b063d7132be89a791d5683488df447f5726eca7c780c39b89`
- MDD record `results/experiment2/mdd.json` SHA-256 `0d0ac49d38af482a7ccd4dfffac39dcc334e9d9e2a6d53dcdd3092fa61e92bd2`
- G5 RAG configuration: top-k 3, sentence600
- Reductions applied: R2, R3
- Planned test accesses: 53 (list in the JSON)

## Selected checkpoints

| Row | Seed | Checkpoint | SHA-256 |
|---|---|---|---|
| G1 | 20261015 | ckpt50 | `e3a81f51a6554641…` |
| G1 | 20261016 | ckpt50 | `e4051379e1ac2e6e…` |
| G1 | 20261017 | ckpt50 | `5ae8665262454898…` |
| G0b | 20261015 | ckpt50 | `d5f7c4459f2112ff…` |
| G0b | 20261016 | ckpt100 | `63e455f31a4268a6…` |
| G0b | 20261017 | ckpt100 | `65b3980ed428acb2…` |
| G2 | 20261015 | ckpt50 | `a012f1bde49451ba…` |
| G2 | 20261016 | ckpt100 | `498cdcc399c2bedc…` |
| G2 | 20261017 | ckpt50 | `e77c0d3bc4fd8993…` |
| G4 | 20261015 | ckpt100 | `f3480cb8ecb46acb…` |
| G4 | 20261016 | ckpt100 | `9e3563b33125e087…` |
| G4 | 20261017 | ckpt100 | `0ad9e742da1d33b4…` |
| G3 | 20261015 | ckpt50 | `f2bf8572bea0fec7…` |
| G3 | 20261016 | ckpt50 | `49431ebd085ef33a…` |
| G3 | 20261017 | ckpt100 | `9177c478f4abdd7e…` |
| G1-cls | 20261015 | ckpt100 | `571c20a1860d1733…` |
| G1-cls | 20261016 | ckpt100 | `0291957f0f41d5a5…` |
| G1-cls | 20261017 | ckpt100 | `fe7fc537065487e4…` |
| G4-cls | 20261015 | ckpt100 | `f3480cb8ecb46acb…` |
| G4-cls | 20261016 | ckpt100 | `9e3563b33125e087…` |
| G4-cls | 20261017 | ckpt100 | `0ad9e742da1d33b4…` |
