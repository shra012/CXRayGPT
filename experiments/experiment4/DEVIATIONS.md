# Experiment 4: deviations log (`D-E4-n`)

Dated entries; frozen documents are not edited. Infrastructure fixes are logged and the queue resumes.

## D-E4-1 (2026-11-18): phrase-unit count 973, not 971

Design §2.1 counted pool (image, phrase) pairs as 971 by grouping on (image, phrase text). Two pool
phrases are attached to two MS-CXR categories on the same image. The manifest keeps the
(image, category, phrase) unit so that every phrase unit has one category for the category location
prior and the per-category results: **973** pool phrase units (dev 206, confirm 767). The test part is
unchanged (189). Category units (945 / 188), images (883 / 164) and subjects (755 / 96) match §2.1.
Found while building the manifest, before any image was opened.

## D-E4-2 (2026-11-20): exploratory attribution methods and test-part model paths not yet implemented

The exploratory methods of design §3.1 (Grad-CAM++, occlusion sensitivity) and §3.2 (Chefer et al.
attention explainability) were not implemented before pool-dev; no gate input depends on them. The
test-part-only systems (G-ENC, K-ENS3 / K-RAD; design §1.1, §12.2) have geometry support
(`resize_crop` inverse, round trip passed) but no worker path yet. Both must be added and rehearsed
on `valsyn` before the runs that need them, or dropped by a dated amendment; either is decided by the
main session with the user before any single-use run.

## D-E4-3 (2026-11-20): CPU analysis fixes after the pool-dev outputs existed

Two bugs in `scripts/exp4_analysis.py` surfaced on `valsyn` / dev and were fixed without any new
access: threshold families were not keyed by target (G1 T-phrase and T-own fell into one family and
were skipped), and the blur aggregate failed because blur exists for seed 20261015 only (A-E4-1 item 6).
T-own descriptive summaries now pool seeds (each seed asserts a different unit set). The worker outputs
were not re-generated. Earlier, two infrastructure fixes were made on `valsyn` only: torch CPU threads
capped at 4 (CPU contention with other agents made the image transform 60× slower) and the RadGraph
job skips generators absent from `valsyn`.

## D-E4-4 (2026-11-20): `valsyn` G-FUSE run repeated

The first `valsyn` G-FUSE invocation (val only) ran before the teacher-forced batching change of
A-E4-2; it was repeated with the final code (outputs of the first run kept locally under `gen_v0/`).
No MS-CXR image is involved.

## D-E4-5 (2026-11-27): G1 seed 20261015 pool-confirm job repeated after the machine shutdown

The pool-confirm queue (one run, user-approved 2026-11-20) was stopped by the planned machine
shutdown of 2026-11-21 while the G1 seed 20261015 invocation was running (G-FUSE and every earlier job
had finished). After the restart the main session resumed the queue with the same command; finished
jobs were skipped and the G1 seed 20261015 invocation started again from the beginning. The
interrupted invocation wrote no record and no result of it was read. Its access row stays in
`experiments/exp4_holdout_access_log.csv`, so the confirm ledger shows the 18 planned accesses plus
this one repeat (19 rows). Infrastructure interruption, not a re-run for a result.

## D-E4-6 (2026-12-02): test-part queue stopped between jobs by a user pause on 2026-12-01

The single-use test-part queue (`--part test --test-run --no-green`, user-approved 2026-11-20) was
stopped on 2026-12-01 by a user pause, between jobs: the realise job and the C4-lab seed 20261015 job
had already finished and written their records, and no job was running at the stop. The main session
relaunched the same command on 2026-12-02; finished jobs were skipped (idempotent runner). No job was
interrupted, no job was repeated, and no extra guard-logged test access resulted from the pause.
Infrastructure pause, not a re-run for a result.
