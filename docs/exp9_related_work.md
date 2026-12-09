# Experiment 9: related work and positioning

Survey date: 2026-12-09. Scope: 2019–2026 work closest to (i) the pre-specified, guard-logged evaluation
protocol and (ii) the interventional image-use audit (image swap / IDI, injected false findings, "normal"
instruction, MS-CXR region masking, blank/noise images), and to the planned Experiment 9 audit of LLaVA-Rad,
CheXOne, MedGemma 1.5 4B and MAIRA-2 through the clinical indication field.

Verification: every entry in section (c) was checked against OpenAlex/arXiv (`verify_bibtex`, 18/18
verified: title, first author, year). Entries in (b) not in (c) were checked by arXiv/OpenAlex lookup or the
venue page; anything I could not confirm is marked. Claims about each paper's contents come from its
abstract/HTML as of the survey date; re-check figures before quoting numbers in the paper.

## (a) Positioning statement

Image-reliance and text-override failures in medical VLMs are now well documented, so neither "models can
ignore the image" nor "misleading text overrides the image" is new. Lotfinia et al. (2026) ran image swaps,
MS-CXR region occlusion against a matched region, and no-image/noise controls on eight systems (including
MedGemma-1.5-4B), but on yes/no question answering. Restrepo et al. (2026) swapped in opposite-label clinical
history and opposite-class images for MedGemma-4B/1.5-4B and general VLMs, but for binary normal/abnormal
classification. Buckley et al. (2026) showed that incorrect diagnostic suggestions in text degrade image
predictions. Liu et al. (2026) fed blank images to report generators (MAIRA-2, MedGemma-4B, CheXagent-3B
wrote normal reports), but only as a side analysis. What we did not find is (1) the same interventions
applied to **free-text report generation** by **specialist chest X-ray report generators** (LLaVA-Rad,
MAIRA-2, CheXOne), with the conflicting text delivered through the **clinical indication field** the models
are built to consume, and adoption measured at the finding level in the generated report (false-finding
adoption, normal-report rate under a "normal" claim, IDI, region-masking relevance on MS-CXR); and (2) such an
audit run under a **locked analysis plan with logged test access**, with pre-set gates and power stated before
access. Pre-registration itself is not new in ML (Hofman et al. 2023; van Miltenburg et al. 2021), but we
found no report-generation evaluation that applies it with an access log. The defensible claim is therefore
narrow: a pre-specified, multi-intervention image-use audit of report generators, applied to our own
label-conditioned system and to four public generators under identical edited inputs. Do not claim
novelty for image-swap testing, blank-image testing, text-override/sycophancy findings, or MS-CXR masking.

## (b) Annotated related work

### 1. Image use, modality reliance and shortcut tests

- **Lotfinia et al. 2026, "Vision-language models for chest radiography do not always need the image"
  (arXiv:2606.17710).** Interventional audit of 8 systems (Gemma-4-26B, Qwen3-VL-32B, Mistral-Small-4,
  MedGemma-1.5-4B, LLaVA-Med-7B, two text-only LLMs, RAD-DINO probe) on 2,548 MIMIC-CXR yes/no questions:
  same/opposite-label swaps, MS-CXR-region occlusion vs. matched region, no image/noise/photo; some analysis
  choices fixed in advance. *Closest prior work to Exp 3/9.* Differs: VQA not report generation; no
  specialist report generators; no indication/text-conflict arm; no logged test access.
- **Liu et al. 2026, CheXLoc (arXiv:2611.35399).** A pretraining paper whose Sec. IV-F feeds blank images:
  CheXLoc, MAIRA-2-7B, RAD-DINO-based, MedGemma-4B and CheXagent-3B write reports without abnormal
  findings; MedVersa-7B, AFLoc, CheXWorld and others assert findings anyway. Reports a "visual dependence"
  score (original vs. blank) on ReXrank-MIMIC. Differs: blank only, side analysis, no swap/text conflict.
  Note: the "normal report for blank image" claim comes from a qualitative figure.
- **Lechuga López, Rudner, Shamout 2026, "Do Clinical VLMs Need Dense Visual Tokens? Probing Spatial
  Grounding in Radiology Report Generation" (ICML 2026 listing, icml.cc/virtual/2026/72043; OpenReview
  yQZ93BNJxT; track and arXiv id not confirmed, no BibTeX given).** Re-implemented LLaVA-Rad: mean-pooling all
  patch tokens into one keeps performance, region interventions degrade it only modestly. Supports our
  "uses the image but not spatially" reading. Differs: token-level ablation of one model, no swap/text arm.
- **Felizzi et al. 2025 (arXiv:2511.19220).** Blank placeholder images in Italian clinical VQA; GPT-4o
  loses much more accuracy than other models. Differs: general VQA, not radiology report generation.
- **Yan et al. 2025, ProbMed (Findings of ACL).** Adversarial negated questions; medical LMMs fall below
  random. Differs: probing VQA, no image intervention on generated reports.
- **Sepehri et al. 2025, MediConfusion (ICLR).** Image pairs that models confuse; below-chance accuracy.
  Differs: VQA reliability, not image dependence of reports.
- **Golovanevsky et al. 2025, "Pixels Versus Priors" (EMNLP).** Visual counterfactuals that conflict with
  world-knowledge priors; models follow priors. General-domain analogue of our "text/prior vs. pixels" test.
- **Chen et al. 2024, MMStar "Are we on the right way..." (NeurIPS); Goyal et al. 2017 VQA v2 (CVPR).**
  Blind/text-only baselines solve many multimodal benchmark items. Background for the blind-baseline idea.
- **Jin et al. 2024 (npj Digit. Med., doi:10.1038/s41746-024-01185-7).** GPT-4V gets right answers with
  flawed image rationales. Background.
- **Pérez-García et al. 2024, RadEdit (ECCV, doi:10.1007/978-3-031-73254-6_21).** Diffusion-edited
  counterfactual CXRs to stress-test classifiers/segmenters. Counterfactual images are an alternative to our
  swap/mask edits; not applied to report generators.
- **Geirhos et al. 2020** (already cited) for shortcut learning.

### 2. Prompt / indication / prior-text sensitivity

- **Restrepo et al. 2026, "Medical Context Distorts Decisions in Clinical VLMs" (arXiv:2605.17436).**
  1,000 balanced MIMIC-CXR studies; "Text Shift" replaces the history with one from an opposite-label patient,
  "Image Shift" swaps the image; accuracy collapses under text shift (e.g. MedGemma-1.5-4B 0.79 -> 0.26) but
  barely moves under image shift; irrelevant prior reports and prompt rewording also flip answers. *The
  closest prior work to Exp 9's indication arm.* Differs: yes/no classification, general VLMs + MedGemma
  only, no report generators, no "normal"-claim or region masking, no pre-specification.
- **Buckley et al. 2026, "Multimodal foundation models exploit text to make medical image predictions"
  (Nature Communications; preprint arXiv:2311.05591).** 8 models, 1,090 cases: accuracy rises with
  informative text; mild incorrect-diagnosis suggestions sharply reduce image-based accuracy. Differs:
  multiple-choice diagnosis across specialties, not CXR report generation.
- **Xu et al. 2025 (arXiv:2509.21979) and Yuan et al. 2025, EchoBench (arXiv:2509.20146).** Sycophancy
  benchmarks for medical VLMs (social-pressure / user-bias prompts); medical-specific models are often
  >95% sycophantic on EchoBench. Differs: VQA with user-pressure prompts, not clinical indication in report
  generation.
- **Bannur et al. 2024, MAIRA-2 (arXiv:2406.04449).** Ablates prior study + comparison and lateral +
  technique (training and inference removal); hallucinated comparisons rise when priors are absent. We found
  no indication-only or conflicting-indication ablation in the paper. Differs: removal ablations, not
  conflict.
- **Ramesh, Chi, Rajpurkar 2022 (ML4H) / CXR-PRO.** Generators hallucinate references to non-existent priors;
  removing prior references from training text reduces this. Evidence of text-prior shortcuts in report
  generators. Differs: training-data fix, no image intervention.
- **Nguyen et al. 2023, "Pragmatic Radiology Report Generation" (ML4H).** Argues reports should be
  conditioned on the indication and that many findings are not inferable from the image. Useful caveat: an
  indication legitimately changes what a report mentions, so Exp 9 must separate "mentions the queried
  finding" from "asserts it as present" (our IFP endpoint should count positive assertions only).

### 3. Grounding / localization of report generators

- **Boecking et al. 2022, MS-CXR (ECCV)** and **MAIRA-2 grounded reporting** (both already cited): boxes for
  described findings; MAIRA-2 is trained to output them. Our test differs: generators trained without boxes,
  evaluated by relevance-map pointing and by region masking.
- **Zhang et al. 2018, pointing game (IJCV, "Top-Down Neural Attention by Excitation Backprop").** Original
  pointing-game metric; cite where Exp 4 defines PG.
- **Lotfinia et al. 2026** also uses MS-CXR region vs. matched-region occlusion (for VQA), so region-masking
  relevance is not new as a test; applying it to report findings is.

### 4. Pre-registration / locked analysis / test-access discipline

- **Hofman et al. 2023, "Pre-registration for Predictive Modeling" (arXiv:2311.18807).** Template for ML
  pre-registration motivated by test-set reuse; interview study shows practice is weak. Closest
  methodological precedent; we add an executable guard with a per-access log.
- **van Miltenburg et al. 2021, "Preregistering NLP research" (NAACL, doi:10.18653/v1/2021.naacl-main.51).**
  Proposes preregistration questions for NLP.
- **Dwork et al. 2015, reusable holdout (Science).** Formal treatment of adaptive test reuse; motivates
  counting accesses.
- **Kapoor & Narayanan 2023 (Patterns).** Leakage taxonomy across ML-based science (incl. test-set misuse).
- **Collins et al. 2024, TRIPOD+AI (BMJ, doi:10.1136/bmj-2023-078378).** Reporting guideline for clinical
  prediction models; asks for pre-specified analyses. Reporting, not access control.
- **Varoquaux & Cheplygina 2022 (npj Digit. Med., doi:10.1038/s41746-022-00592-y).** Methodological failures in medical-imaging ML,
  including test-set overuse and leakage.

### 5. Evaluation metrics (positioning only)

CheXbert, RadGraph, GREEN, ReXVal are already cited. **ReXrank (Zhang et al. 2024, arXiv:2411.15122;
PMLR 281, 2025)** is the public leaderboard most RRG comparisons use; cite it to explain why leaderboard
metrics cannot show image use. CheXprompt is introduced in the LLaVA-Rad paper (already cited).
RaTEScore was not re-verified and is not needed for positioning.

## (c) Key references (verified BibTeX, ready to paste)

Already in `paper/refs.bib` and also central: `bannur2024maira2`, `boecking2022mscxr`,
`zambrano2025llavarad`, `geirhos2020shortcut`. New entries:

```bibtex
@misc{lotfinia2026needimage,
  author={Lotfinia, Mahshad and Ziegelmayer, Sebastian and Adams, Lisa and Nguyen, Tri-Thien and Truhn, Daniel and Maier, Andreas and Tayebi Arasteh, Soroosh},
  title={Vision-Language Models for Chest Radiography Do Not Always Need the Image},
  howpublished={arXiv:2606.17710}, year={2026}, eprint={2606.17710}, archivePrefix={arXiv}}
@misc{restrepo2026context,
  author={Restrepo, David and Ktena, Ira and Vakalopoulou, Maria and Christodoulidis, Stergios and Ferrante, Enzo},
  title={Medical Context Distorts Decisions in Clinical Vision Language Models},
  howpublished={arXiv:2605.17436}, year={2026}, eprint={2605.17436}, archivePrefix={arXiv}}
@misc{liu2026chexloc,
  author={Liu, Kang and Ma, Zhuoqi and Xie, Kun and Li, Yunan and Liu, Ruyi and Li, Ronghan and Jia, Guang and Miao, Qiguang},
  title={Learning Entity-Informed Token Weights for Local Vision--Language Pretraining in Chest {X}-rays},
  howpublished={arXiv:2611.35399}, year={2026}, eprint={2611.35399}, archivePrefix={arXiv}}
@article{buckley2026exploittext,
  author={Buckley, Thomas A. and Diao, James A. and Srivastava, Cam N. and Brodeur, Peter G. and Rajpurkar, Pranav and Rodman, Adam M. and Manrai, Arjun K.},
  title={Multimodal Foundation Models Exploit Text to Make Medical Image Predictions},
  journal={Nature Communications}, year={2026}, doi={10.1038/s41467-026-74207-5}}
@inproceedings{golovanevsky2025pixels,
  author={Golovanevsky, Michal and Rudman, William and Lepori, Michael A. and Bar, Amir and Singh, Ritambhara and Eickhoff, Carsten},
  title={Pixels Versus Priors: Controlling Knowledge Priors in Vision-Language Models through Visual Counterfacts},
  booktitle={Proc. EMNLP}, pages={24837--24852}, year={2025}, doi={10.18653/v1/2025.emnlp-main.1262}}
@inproceedings{yan2025worse,
  author={Yan, Qianqi and He, Xuehai and Yue, Xiang and Wang, Xin Eric},
  title={Worse than Random? An Embarrassingly Simple Probing Evaluation of Large Multimodal Models in Medical {VQA}},
  booktitle={Findings of ACL}, pages={19188--19205}, year={2025}, doi={10.18653/v1/2025.findings-acl.981}}
@inproceedings{sepehri2025mediconfusion,
  author={Sepehri, Mohammad Shahab and Fabian, Zalan and Soltanolkotabi, Maryam and Soltanolkotabi, Mahdi},
  title={{MediConfusion}: Can You Trust Your {AI} Radiologist? Probing the Reliability of Multimodal Medical Foundation Models},
  booktitle={Proc. ICLR}, year={2025}, eprint={2409.15477}, archivePrefix={arXiv}}
@misc{xu2025sycophancy,
  author={Xu, Juangui and Guo, Zikun and Xu, Xinyue and Lin, Hongbin and Lv, Jingwei and Yang, Shu and Wen, Jun and Wang, Di and Hu, Lijie},
  title={Benchmarking and Mitigating Sycophancy in Medical Vision Language Models},
  howpublished={arXiv:2509.21979}, year={2025}, eprint={2509.21979}, archivePrefix={arXiv}}
@misc{yuan2025echobench,
  author={Yuan, Botai and Zhou, Yutian and Wang, Yingjie and Huo, Fushuo and Jing, Yongcheng and Shen, Li and Wei, Ying and Shen, Zhiqi and Liu, Ziwei and Zhang, Tianwei and Yang, Jie and Tao, Dacheng},
  title={{EchoBench}: Benchmarking Sycophancy in Medical Large Vision-Language Models},
  howpublished={arXiv:2509.20146}, year={2025}, eprint={2509.20146}, archivePrefix={arXiv}}
@inproceedings{ramesh2022priors,
  author={Ramesh, Vignav and Chi, Nathan Andrew and Rajpurkar, Pranav},
  title={Improving Radiology Report Generation Systems by Removing Hallucinated References to Non-existent Priors},
  booktitle={Proc. Machine Learning for Health (ML4H), PMLR 193}, year={2022}, eprint={2210.06340}, archivePrefix={arXiv}}
@inproceedings{nguyen2023pragmatic,
  author={Nguyen, Dang and Chen, Chacha and He, He and Tan, Chenhao},
  title={Pragmatic Radiology Report Generation},
  booktitle={Proc. Machine Learning for Health (ML4H), PMLR 225}, year={2023}, eprint={2311.17154}, archivePrefix={arXiv}}
@misc{zhang2026chexone,
  author={Zhang, Yabin and Wang, Chong and Gao, Yunhe and Liu, Jiaming and Varma, Maya and Xu, Justin and Ostmeier, Sophie and others and Langlotz, Curtis P.},
  title={A Reasoning-Enabled Vision-Language Foundation Model for Chest {X}-ray Interpretation},
  howpublished={arXiv:2604.00493}, year={2026}, eprint={2604.00493}, archivePrefix={arXiv}}
@misc{sellergren2026medgemma15,
  author={Sellergren, Andrew and Gao, Chufan and Mahvar, Fereshteh and Kohlberger, Timo and others},
  title={{MedGemma} 1.5 Technical Report},
  howpublished={arXiv:2604.05081}, year={2026}, eprint={2604.05081}, archivePrefix={arXiv}}
@misc{hofman2023prereg,
  author={Hofman, Jake M. and Chatzimparmpas, Angelos and Sharma, Amit and Watts, Duncan J. and Hullman, Jessica},
  title={Pre-registration for Predictive Modeling},
  howpublished={arXiv:2311.18807}, year={2023}, eprint={2311.18807}, archivePrefix={arXiv}}
@article{dwork2015holdout,
  author={Dwork, Cynthia and Feldman, Vitaly and Hardt, Moritz and Pitassi, Toniann and Reingold, Omer and Roth, Aaron},
  title={The Reusable Holdout: Preserving Validity in Adaptive Data Analysis},
  journal={Science}, volume={349}, number={6248}, pages={636--638}, year={2015}, doi={10.1126/science.aaa9375}}
@article{kapoor2023leakage,
  author={Kapoor, Sayash and Narayanan, Arvind},
  title={Leakage and the Reproducibility Crisis in Machine-Learning-Based Science},
  journal={Patterns}, volume={4}, number={9}, pages={100804}, year={2023}, doi={10.1016/j.patter.2023.100804}}
@article{zhang2018pointing,
  author={Zhang, Jianming and Bargal, Sarah Adel and Lin, Zhe and Brandt, Jonathan and Shen, Xiaohui and Sclaroff, Stan},
  title={Top-Down Neural Attention by Excitation Backprop},
  journal={International Journal of Computer Vision}, volume={126}, number={10}, pages={1084--1102}, year={2018}, doi={10.1007/s11263-017-1059-x}}
@misc{zhang2024rexrank,
  author={Zhang, Xiaoman and Zhou, Hong-Yu and Yang, Xiaoli and Banerjee, Oishi and Acosta, Juli{\'a}n N. and Baharoon, Mohammed and Miller, Josh and Huang, Ouwen and Rajpurkar, Pranav},
  title={{ReXrank}: A Public Leaderboard for {AI}-Powered Radiology Report Generation},
  howpublished={arXiv:2411.15122}, year={2024}, eprint={2411.15122}, archivePrefix={arXiv}}
```

Notes: `sellergren2026medgemma15` and `zhang2026chexone` use "and others"; expand from arXiv if the venue
requires full author lists. The original MedGemma report (arXiv:2507.05201) is also published as
"An open vision-language model for diverse medical applications", Nature Medicine 2026,
doi:10.1038/s41591-026-04626-w; cite that if MedGemma 1 is mentioned. `zhang2018pointing`: OpenAlex dates
the online version 2017; the print issue is IJCV 126(10), 2018.

## (d) Does prior work already do what Exp 9 plans?

Bluntly: **partly yes, for MedGemma 1.5 4B; no, for the report-generation setting.**

- **MedGemma-1.5-4B has already been audited** with an image swap (Lotfinia 2026, Restrepo 2026),
  MS-CXR region occlusion vs. matched region and noise/no-image (Lotfinia 2026), and opposite-label clinical
  history (Restrepo 2026). Both found strong text override / partial image use. So for MGEM, Exp 9's
  qualitative finding is likely to be a replication. Its added value is that the output is a full report
  scored at the finding level, and the text comes through an indication sentence rather than a pasted history.
- **Blank-image behaviour of MAIRA-2 and MedGemma-4B** (normal reports) is already reported (Liu 2026).
  Exp 9's B/N conditions should be framed as replication on MedGemma 1.5 and extension to LLaVA-Rad/CheXOne,
  not as a finding.
- **Not found:** any image-swap or indication-conflict audit of **LLaVA-Rad, MAIRA-2 or CheXOne** report
  generation; any test of a **false finding or "normal" claim in MAIRA-2's native indication field**; any
  report-generation audit combining IDI, false-finding adoption, normal-claim override and MS-CXR masking
  under a frozen plan with logged test access. The closest partial overlap for LLaVA-Rad is the token-level
  spatial study (Lechuga López et al., ICML 2026), which does no swap or text conflict.
- Search limits: web search plus OpenAlex/arXiv lookups on 2026-12-09; preprints from the last weeks and
  workshop papers may be missed. Re-search "indication" + "MAIRA-2"/"LLaVA-Rad"/"CheXOne" before submission.

Suggested framing for the paper: cite Lotfinia 2026 and Restrepo 2026 as showing these failures on QA and
classification, and present Exp 9 as the first test of whether they carry over to specialist report
generators, under a pre-specified protocol.
