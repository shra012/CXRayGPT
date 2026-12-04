# Paper v2: reframed abstract and results outline (draft for review)

Source numbers: experiment reports in `experiments/` (Exp 1–8), all test results from single-use, logged accesses.
Base document: `Group3-Final-Report-Revised.docx` (2026-11-18). This draft changes the framing and adds Exp 3 review, 4, 5, 6, 7, 8.

## Proposed title

**What a Label-Conditioned Chest X-Ray Report Generator Actually Uses: A Pre-Registered Evaluation of Image Use, Localization, Retrieval, Selective Reporting and External Robustness**

Shorter alternative: *CXRayGPT Revisited: Gains That Hold, Claims That Don't. A Pre-Registered Evaluation of a Label-Conditioned Chest X-Ray Report Generator*

## Reframed abstract (~250 words)

Chest X-ray report generators can write fluent, label-accurate text without using the image. We re-evaluate CXRayGPT, an XRayGPT-style generator with classifier labels injected into its prompt, under a leakage-free MIMIC-CXR-JPG protocol: patient-disjoint splits, selection on validation only, analysis plans frozen before test, and every test access logged. A three-seed factorial ablation shows the original gain came from injected labels, not image tokens (+0.005, n.s.), and that retrieval lowers accuracy. Our revised system, G-ENC (RAD-DINO encoder, ConvNeXt labels), raises test CheXbert micro-F1-14 from 0.307 to 0.481 and depends on the image (image-swap index 0.159), but fails a pre-registered grounding gate: a "normal" instruction overrides the image 52% of the time. Five further pre-registered tests give mostly negative answers. Generators localize findings worse than an anatomical prior (ΔPG −0.32 to −0.51). Evidence retrieval does not improve accuracy (−0.008, n.s.), and an LLM judge of evidence support fails validation. An uncertainty score detects report errors (AUROC 0.784) but is no better than classifier entropy alone; 89% of the errors it misses are copied injected labels, which uncertainty cannot see. Two results hold up. The gain over the earlier system transfers to two external datasets (IU X-ray +0.067, VinDr-CXR +0.073), and G-ENC is far more robust than LLaVA-Rad to moderate blur and resolution loss (+0.21), although it trails LLaVA-Rad on clean VinDr images (−0.050). Report accuracy alone overstates what a label-conditioned generator sees; we release the protocol and audit.

## Core message (one line)

Label injection buys report accuracy, not visual grounding; the claims that survive are transfer and robustness, and the main failure mode is prompt copying.

## Results outline (section → experiment → numbers → figure/table)

**IV-A. Benchmark and ablation (Exp 1–2): keep as is, compress.**
Table I cohort; Table II ablation (labels +0.065 credited; image tokens +0.005 n.s.; RAG −0.066).

**IV-B. Final system (Exp 2b): keep, compress.**
G-ENC 0.481 vs G1 0.307 (+0.174) vs LLaVA-Rad 0.562 (−0.081); RadGraph 0.219 (beats LLaVA-Rad +0.022). Fig. 2.

**IV-C. Image use (Exp 3): keep, add review.**
Gate table (G-ENC image-dependent, not grounded; NORM-override 0.52). Add: two-reviewer failure taxonomy κ 0.509 [0.424, 0.595] < 0.60, so taxonomy reported as unreliable; main confusions image misread vs visual neglect, prompt copying vs unclear.

**IV-D. Localization (Exp 4): NEW, negative.**
Pointing game vs category prior (MS-CXR). Pool-confirm primary: G-FUSE ΔPG −0.318 [−0.358, −0.276], H1 not supported. K-ENS2 +0.093 but fails L-b. Test part (descriptive, 164 images): G-ENC −0.508, no use of the annotated region (RE −0.006 n.s.); classifiers +0.08 to +0.11. Table: ΔPG and RE per system.

**IV-E. Retrieval and citation grounding (Exp 5): NEW, negative.**
H1 R* − A0 −0.008 [−0.018, 0.002] n.s.; beats copying nearest exemplar +0.066; contradicting evidence adopted 0.097 ≈ base FP 0.101. Judge gate fails (entailment precision 0.578 < 0.80), faithfulness judge-estimated only: 48% sentences supported, 21% of supported sentences wrong for the patient. Contamination@3 0.645 (limit 0.20).

**IV-F. Selective reporting (Exp 6): NEW, mixed.**
Metric validated on ReXVal (τ_b 0.414 ≥ 0.30). R AUROC 0.784 vs B-best 0.778 (ΔAURC −0.0025 n.s.); beats legacy H0 (+0.136 AUROC). Gate fails (calibration slope 0.74 under prevalence shift 0.62 → 0.84). Key finding: 89% of auto-draft-band errors are prompt copying. Fig: risk–coverage curve.

**IV-G. External validity, subgroups, robustness (Exp 7): NEW, positive.**
Primary P-E7 IU +0.067 [0.057, 0.077]; VinDr G-ENC − G1 +0.073, G-ENC − LLaVA-Rad −0.050 (both Holm). Subgroups: G-ENC worse on PA (−0.112) and lateral-available (−0.123), better on portable AP (+0.115); no gap interaction with LLaVA-Rad. Robustness: G-ENC flat at L1–L2; LLaVA-Rad collapses at blur/resolution L2 (0.563 → 0.35), G-ENC advantage +0.15 to +0.32; at L3 G-ENC drops more than G1. CheXpert valid excluded (reference labels misaligned, D-E7-8). Fig: robustness curves.

**IV-H. Operational (Exp 8): NEW, short paragraph.**
p50 8.4 s/study, 0.64 studies/s batched, peak 11.6 GB on one 16 GB GPU; no abstention on blank images; greedy output reproduces exactly for 78.5% of studies across batch composition.

**V. Discussion (rewrite).**
1. Labels drive accuracy; prompt copying is the dominant, uncertainty-invisible error.
2. Image dependence ≠ grounding ≠ localization.
3. Retrieval and LLM judges need validation before they can support "grounded" claims.
4. What transfers: G-ENC over G1 externally, robustness to blur/resolution.
5. Limitations: single institution training, one seed for G-ENC, LLaVA-Rad contaminated on IU, CheXpert valid unusable, κ < 0.60.

## Space plan

Current paper is ~4 pages two-column. Adding IV-D–IV-H needs ~1.5 pages: compress II (literature) and VI–XI (course sections) to ~0.5 page, one combined table for Exp 4–6 gates, two new figures (risk–coverage, robustness).

## Open questions for you

1. Title: long or short alternative?
2. Keep course sections VI–XI (deliverables, roles, DATA-266 relevance, novelty, impact) or cut for a venue version?
3. Target: class report update only, or also a venue draft?
