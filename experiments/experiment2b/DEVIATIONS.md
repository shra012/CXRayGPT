# Experiment 2b: deviations and incidents (dated; append only)

The frozen pre-registrations (`DESIGN.md` for step 1, `STEP2_DESIGN.md` for step 2) are not
edited. Changes and incidents are recorded here.

## D-2b-1 (2026-11-11): step-1 training killed by a Windows driver update; rerun from scratch

- **Type.** Incident. No protocol change.
- **What happened.** Windows Update installed NVIDIA driver 596.08 at about 2026-11-11T01:14Z.
  It killed `train_G1-C2lab` at about optimizer step 920 of 2,195.
- **Not out of memory.** Peak VRAM was 7.7 GB, and host RAM was free.
- **Action taken.**
  - The queue was restarted at 01:45:52Z (pid 2715). The status file has a `NOTE` line.
  - Under `DESIGN.md` §7, the queue moved the unfinished run directory aside
    (`G1-C2lab_seed20261015.incomplete-2026-11-11T014552Z`).
  - The job reran from scratch on the new driver with identical code, seed, data order and
    settings.
- **Effect.**
  - About 2.4 GPU-h of training was lost, plus about 0.5 h of idle GPU.
  - The comparator, G1 seed 20261015 (Exp 2), was trained on the old driver. A driver change
    can alter kernels and so floating-point results, but not the recipe. The difference is
    folded into the step-1 arm comparison, which is single-seed in any case.
- **Mitigation.** Step 2's generator trainer writes a resume state every 100 optimizer steps
  and continues from it after a kill (`STEP2_DESIGN.md` §5.6).
- **Recommendation to the user.** Pause or defer Windows Update driver installs while GPU
  queues run.
