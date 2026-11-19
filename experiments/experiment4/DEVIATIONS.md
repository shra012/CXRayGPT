# Experiment 4: deviations log (`D-E4-n`)

Dated entries; frozen documents are not edited. Infrastructure fixes are logged and the queue resumes.

## D-E4-1 (2026-11-18): phrase-unit count 973, not 971

Design §2.1 counted pool (image, phrase) pairs as 971 by grouping on (image, phrase text). Two pool
phrases are attached to two MS-CXR categories on the same image. The manifest keeps the
(image, category, phrase) unit so that every phrase unit has one category for the category location
prior and the per-category results: **973** pool phrase units (dev 206, confirm 767). The test part is
unchanged (189). Category units (945 / 188), images (883 / 164) and subjects (755 / 96) match §2.1.
Found while building the manifest, before any image was opened.
