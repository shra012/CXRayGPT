# Commit hash map (history rewrite 2026-10-17)

On 2026-10-17 all commit messages were rewritten to remove AI co-author trailer lines, at the user's request. Only the message text changed: every commit's tree hash is identical before and after, so the code and file content at each commit is byte-identical.

Documents written before the rewrite (`FREEZE.md`, `EVALUATION_PROTOCOL.md`, run records in `locked_cohort/` and `experiments/experiment2/runs/`) cite the **old** hashes. Use this table to resolve them.

| Old commit | New commit | Tree (unchanged) | Subject |
|---|---|---|---|
| `874ece176df8` | `152e3cfdac6d` | `7f55e96cd931` | Experiment 2: P7 throughput settings, A17 drop C1-512 (user decisions after G-SMOKE) |
| `20e8ad06e5bf` | `6941c81a65ad` | `6558857f0b1b` | Experiment 2 Phase 2: G-SMOKE run, re-costing says stop and ask user |
| `4e8a5872ecdf` | `1d85cf39f0c0` | `1667a3346ae5` | xraybench: --study-list filter for evaluate/compare/mdd (P6(7)) |
| `6c188ffb65d5` | `4768f01bc6a5` | `3b33abf64677` | Experiment 2: log deviation D-E2-1 (A6 triggered, no escalation by user decision) |
| `4495bd162543` | `172309fd4321` | `031f2f69b277` | Experiment 2 Phase 1: A6 check TRIGGERED, Phase 1 stopped at G-A6 |
| `f20c6bdc8f80` | `8bac48a44003` | `2e21af4803db` | Experiment 2: P6 generator implementation prespecification |
| `a0d1a8d67939` | `5e0b8b49e94f` | `3502cc8fe143` | Experiment 2 Phase 2-5 code: feature cache, cached classifiers, QLoRA generator, G-SMOKE |
| `387c2474edb4` | `a6c01b434cd9` | `c369537b54fc` | Experiment 2: QLoRA env record, external model provenance, P5 external inference settings |
| `d11f0d0c4a47` | `b6f67067178b` | `3c4fcea7a550` | Trainer: record dirty tracked paths in the run record |
| `8388ca4d534b` | `587273d7a1c7` | `1779a4cd79db` | Trainer: --train-study-list for frozen subset CSVs (sha256-verified) |
| `d4539d147568` | `3002be8e9b1e` | `e35993694abc` | Experiment 2: final design, protocol amendments A11-A16, generator/val subsets |
| `e9f3a40a9d77` | `22d884d56a53` | `0f9a51cd7a8f` | Experiment 2 groundwork: evaluation harness, data loader, CNN trainer, audit docs |
| `e5c1d63f7a57` | `ba1bbaa482a4` | `5a75592795ef` | Clean up repository: remove superseded plan and stale index, unused imports |
| `a7d5ab4f3a2e` | `67a3f1ee6181` | `82d0e95bc5e8` | Experiment 1: locked cohort frozen, protocol FROZEN, report and figures |
| `5b3077f96774` | `d434b43dd611` | `10b54afde82f` | Experiment 1: lock configs (GILBERT v2 valsel primary target), sensitivity target columns |
| `159c9fa14821` | `80cf872f8ad2` | `ac7820e85608` | Experiment 1: GILBERT v2 report targets (val-selected), label checks, protocol draft |
| `7c878565f456` | `bf340ee024e8` | `e1f32b0dfe0e` | Experiment 1: validated near-duplicate method v3, MS-CXR holdout, dry run passes gate |
| `a4c5e6881f39` | `333960ed8957` | `2bf427933503` | Experiment 1: prespecified train subset, optional subject holdout, near-dup stats |
| `d182cde28e08` | `ea29fd11ccd6` | `602714b59e75` | Record environment, prespecified label analyses, feasibility review |
| `0862b5440a69` | `9115d459d827` | `baaeed4184c5` | Experiment 1: leakage-free cohort pipeline, downloader, label audit, power analysis |

## Repointing (2026-10-17)

Every reference to an old hash in the repository and in local run records
(`locked_cohort*/`, `experiments/experiment2/runs/`, predictions) was then
replaced with the new hash. The resulting file digests were updated wherever
they are cited:

- `FREEZE.md`, `locked_cohort/freeze_record.json` and the checksum lists;
- `xraybench.PROTOCOL_SHA256`;
- the design docs and run records.

The only change to the frozen `EVALUATION_PROTOCOL.md` is the commit-hash text.
Its SHA-256 moved from `26db0136…7856` to `e5ee350c…`, and all checksum lists
verify. This table is kept so the old hashes can still be resolved.
