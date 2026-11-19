#!/usr/bin/env python3
"""Experiment 6 gate V: score ReXVal with the local automated scorers and apply the fixed V1-V4 rules.

``experiments/experiment6/DESIGN_DRAFT.md`` 3.2, D9/D10. ReXVal 1.0.0 is at
``data/external/rexval-dataset-1.0.0/`` (SHA256SUMS verified by the user). Its text is MIMIC-derived: it is
read only by the local scorers (CheXbert, GREEN-RadLlama2-7b, RadGraph); every output here is numbers keyed by
``(study_number, candidate)``; nothing is printed except aggregates.

**One planned guarded access (D10).** ReXVal reportedly draws its studies from the MIMIC-CXR test split, so
the whole gate run is logged once in ``experiments/test_access_log.csv`` (experiment6, analysis
``ReXVal metric validation``). The first step (``label``) logs it; later steps pass ``--continue-access``
(verified, not re-logged). No model of ours runs on ReXVal; nothing is tuned on it.

Steps (env):
``label``     [xraygpt, GPU] CheXbert codes of the reference and the 4 candidates of each study.
``green``     [xrb-llm, GPU] GREEN significant-error count of each (reference, candidate) pair.
``radgraph``  [xrb-radgraph] RadGraph F1 (partial) of each pair (anchor only).
``gate``      [base, CPU] E1/FA/OM counts (12 risk labels, U-Zero), BLEU-2, radiologist means, V1-V4, the
              fallback decision and the aggregate overlap with our test split -> ``rexval_results.json``.

``--data-dir`` / ``--out-dir`` / ``--test-access-log`` exist for the synthetic tests (``--synthetic`` skips the
access log; refused on the real directory).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import CHEXBERT_COLUMNS  # noqa: E402
from xraybench import exp6_rexval as V  # noqa: E402
from xraybench import exp6_signals as S  # noqa: E402

DATA = REPO / "data" / "external" / "rexval-dataset-1.0.0"
OUT = REPO / "experiments" / "experiment6" / "runs" / "rexval"
RESULTS = REPO / "experiments" / "experiment6" / "rexval_results.json"
CANDIDATES = ("radgraph", "bertscore", "s_emb", "bleu")          # candidate-report columns of the samples file
SAMPLES = "50_samples_gt_and_candidates.csv"
ANNOT = "6_valid_raters_per_rater_error_categories.csv"
ANALYSIS = "ReXVal metric validation"


def pairs_text(data_dir: Path):
    """[(study_number, candidate, reference text, candidate text)] in a fixed order; study_number = row index."""
    df = pd.read_csv(data_dir / SAMPLES, keep_default_na=False)
    out = []
    for i in range(len(df)):
        for c in CANDIDATES:
            out.append((i, c, str(df.at[i, "gt_report"]), str(df.at[i, c])))
    return out, df["study_id"].astype(str).tolist()


def _access(args, first: bool):
    if args.synthetic:
        if Path(args.data_dir).resolve() == DATA.resolve():
            raise SystemExit("--synthetic is for test fixtures only")
        return None
    if first:
        if not args.test_run or not (args.reason or "").strip():
            raise SystemExit("ReXVal scoring is the planned guarded access (D10): pass --test-run --reason")
        from xraybench.evaluate import TEST_ACCESS_LOG, guard_split_access

        return guard_split_access("test", True, args.reason, experiment="experiment6", analysis=ANALYSIS,
                                  model_id="ReXVal-scorers", log_path=args.test_access_log or TEST_ACCESS_LOG)
    if not args.continue_access:
        raise SystemExit("later ReXVal steps need --continue-access <id logged by the label step>")
    from xraybench.evaluate import TEST_ACCESS_LOG

    path = Path(args.test_access_log or TEST_ACCESS_LOG)
    rows = list(csv.DictReader(open(path, newline=""))) if path.exists() else []
    if not any(r.get("access_id") == args.continue_access and r.get("analysis") == ANALYSIS for r in rows):
        raise SystemExit("--continue-access id is not a logged ReXVal access")
    return args.continue_access


def cmd_label(args, labeller=None) -> int:
    access = _access(args, first=True)
    pairs, _ = pairs_text(args.data_dir)
    n_st = len(pairs) // len(CANDIDATES)
    refs = [pairs[i * len(CANDIDATES)][2] for i in range(n_st)]
    texts = refs + [p[3] for p in pairs]
    if labeller is None:
        from xraybench.report_metrics import label_texts_with_chexbert

        codes, info = label_texts_with_chexbert(texts, device=args.device)
    else:
        codes, info = labeller(texts), {"labeller": "test"}
    keys = [(i, "gt") for i in range(n_st)] + [(p[0], p[1]) for p in pairs]
    out = pd.DataFrame(keys, columns=["study_number", "candidate"])
    for j, c in enumerate(CHEXBERT_COLUMNS):
        out[c] = np.asarray(codes)[:, j]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_dir / "chexbert.csv", index=False)
    (args.out_dir / "access.json").write_text(json.dumps({"test_access_id": access, "chexbert": {
        k: info.get(k) for k in ("sha256", "hf_revision", "file")} if isinstance(info, dict) else None}))
    print(json.dumps({"rows": len(out), "test_access_id_logged": access is not None}))
    return 0


def cmd_green(args, scorer=None) -> int:
    _access(args, first=False)
    pairs, _ = pairs_text(args.data_dir)
    if scorer is None:
        from xraybench import green_scorer as GRS

        sc = GRS.GreenScorer.load(GRS.DEFAULT_MODEL_DIR, precision="4bit", device=args.device, vram_cap_mib=12288,
                                  cache_path=args.out_dir / "green_cache.json.gz")
        rows = sc.score([p[2] for p in pairs], [p[3] for p in pairs])
        sig = [r["green_sig_total"] for r in rows]
    else:
        sig = scorer([p[2] for p in pairs], [p[3] for p in pairs])
    pd.DataFrame({"study_number": [p[0] for p in pairs], "candidate": [p[1] for p in pairs], "green_sig": sig}).to_csv(
        args.out_dir / "green.csv", index=False)
    print(json.dumps({"rows": len(pairs)}))
    return 0


def cmd_radgraph(args, scorer=None) -> int:
    _access(args, first=False)
    pairs, _ = pairs_text(args.data_dir)
    if scorer is None:
        from xraybench import radgraph_scorer as RGS

        ann = RGS.RadGraphAnnotator(RGS.PRIMARY_MODEL, device=args.device,
                                    cache_path=args.out_dir / "radgraph_annotations.json.gz")
        f1 = RGS.score_pairs([p[3] for p in pairs], [p[2] for p in pairs], ann)["radgraph_f1_partial"]
    else:
        f1 = scorer([p[3] for p in pairs], [p[2] for p in pairs])
    pd.DataFrame({"study_number": [p[0] for p in pairs], "candidate": [p[1] for p in pairs],
                  "radgraph_f1": list(f1)}).to_csv(args.out_dir / "radgraph.csv", index=False)
    print(json.dumps({"rows": len(pairs)}))
    return 0


def cmd_gate(args) -> int:
    _access(args, first=False)
    pairs, study_ids = pairs_text(args.data_dir)
    lab = pd.read_csv(args.out_dir / "chexbert.csv", dtype={"candidate": str})
    codes = {(r.study_number, r.candidate): np.array([getattr(r, c) for c in CHEXBERT_COLUMNS]) for r in lab.itertuples()}
    rows = []
    for i, c, ref_t, cand_t in pairs:
        o = S.outcomes(S.binarize_codes(codes[(i, c)][None]), S.binarize_codes(codes[(i, "gt")][None]))
        rows.append({"study": i, "candidate": c, "e1_count": int(o["E1_count"][0]), "fa_count": int(o["FA_count"][0]),
                     "om_count": int(o["OM_count"][0]), "bleu2": V.bleu2(cand_t, ref_t)})
    ours = pd.DataFrame(rows)
    for name, col in (("green.csv", "green_sig"), ("radgraph.csv", "radgraph_f1")):
        f = args.out_dir / name
        if f.exists():
            add = pd.read_csv(f).rename(columns={"study_number": "study"})
            ours = ours.merge(add[["study", "candidate", col]], on=["study", "candidate"], how="left")
    ann = V.normalise_annotations(pd.read_csv(args.data_dir / ANNOT))
    rad = V.radiologist_pairs(ann)
    pairs_df = rad.merge(ours, on=["study", "candidate"], how="inner")
    if len(pairs_df) != len(ours):
        raise SystemExit("radiologist and automated pairs do not align")
    res = V.gate(pairs_df, n_boot=args.n_boot)
    res["n_pairs"], res["n_studies"] = int(len(pairs_df)), int(pairs_df["study"].nunique())
    res["descriptive"] = {"rad_sig_mean": float(pairs_df["rad_sig"].mean()), "e1_count_mean": float(pairs_df["e1_count"].mean()),
                          "share_e1_ge1": float((pairs_df["e1_count"] >= 1).mean())}
    man = pd.read_csv(args.manifest, usecols=["study_id", "subject_id", "split"], dtype=str)
    m = man[man["study_id"].isin(set(study_ids))]
    res["overlap_with_locked_cohort"] = {"in_test": int((m["split"] == "test").sum()),
                                         "test_patients": int(m.loc[m["split"] == "test", "subject_id"].nunique()),
                                         "in_val": int((m["split"] == "val").sum()), "in_train": int((m["split"] == "train").sum()),
                                         "not_in_cohort": int(len(set(study_ids)) - len(m))}
    acc = args.out_dir / "access.json"
    res["test_access_id"] = json.loads(acc.read_text()).get("test_access_id") if acc.exists() else None
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"V1": res["V1"]["tau_b"], "V1_pass": res["V1"]["pass"], "decision": res["decision"]["primary_outcome"]}))
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("label", "green", "radgraph", "gate"))
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--out-dir", type=Path, default=OUT)
    p.add_argument("--results", type=Path, default=RESULTS)
    p.add_argument("--manifest", type=Path, default=REPO / "experiments" / "experiment1" / "locked_cohort" / "manifest.csv")
    p.add_argument("--test-run", action="store_true")
    p.add_argument("--reason", default=None)
    p.add_argument("--continue-access", default=None)
    p.add_argument("--test-access-log", type=Path, default=None)
    p.add_argument("--synthetic", action="store_true", help="tests only")
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-boot", type=int, default=V.N_BOOT)
    return p.parse_args(argv)


def main(argv=None, **inject) -> int:
    args = parse_args(argv)
    fn = {"label": cmd_label, "green": cmd_green, "radgraph": cmd_radgraph, "gate": cmd_gate}[args.step]
    return fn(args, **inject) if inject else fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
