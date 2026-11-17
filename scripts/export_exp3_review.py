#!/usr/bin/env python3
"""Experiment 3 step 7: export a LOCAL blinded review packet of automatically flagged G1 errors.

DESIGN_DRAFT 7.2 (decision D5): two blinded reviewers, both PhysioNet-credentialed under the
MIMIC-CXR Data Use Agreement. The packet shows MIMIC report text, so it is DUA-restricted data:

* it is written under ``experiments/experiment3/review/`` (git-ignored; the pre-push hook blocks
  it too) and must never be committed, pushed, uploaded, e-mailed or pasted into any online tool;
* it may be opened only on this machine or under the second reviewer's own credentialed access;
* nothing here prints text: stdout carries counts only.

Sample: 200 errors of ``audit_test`` (40 per automated category, all if fewer; seeded), or the
20-error calibration round from ``audit_val`` (``--split val``; not part of the 200). Per item: the
reference report (``target_original``), the prompt label list of the erroneous condition, the G1
outputs under C0, S (image swapped) and IO / NONE (labels withheld), and the error label. Model,
condition code, automated category and seed are hidden and the order is randomised; the unblinding
key is a separate file for the adjudicator. Test packets need ``--test-run --reason`` and the
Experiment 2 G-ACCESS record (reading test outputs; not a new inference access).

Outputs (``--out-dir``): ``packet.html`` and ``items.csv`` (reviewer view), ``reviewer_A.csv`` /
``reviewer_B.csv`` (blank forms: item_id, category, note), ``key.csv`` (unblinding), and
``export_summary.json`` (aggregate counts only).
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from xraybench import CHEXBERT_COLUMNS, LABELS  # noqa: E402
from xraybench import exp3_review as R  # noqa: E402

DEFAULT_OUT = REPO / "experiments" / "experiment3" / "review"
NOTICE = ("MIMIC-CXR DUA-restricted content. Reviewers must be PhysioNet-credentialed and have signed the "
          "MIMIC-CXR Data Use Agreement. Do not copy, upload or share this file; keep it on this machine or in "
          "your own credentialed storage.")


def build_items(data: dict, *, n_per_category: int, n_total: int, seed: int, tag: str):
    errors = []
    for s, run in sorted(data["runs"].items()):
        errors += R.flag_errors(run["cond"], run["codes"], run["texts"], run["stops"], run["c0"], data["ref"],
                                data["prompt_labels"][s], s, data["subjects"])
    sample = R.sample_for_review(errors, n_per_category=n_per_category, seed=seed, tag=tag)[:n_total]
    items, key = [], []
    for i, e in enumerate(sample):
        run = data["runs"][e.seed]
        pos = {k: j for j, k in enumerate(run["cond"]["row_key"])}

        def text_of(key):
            j = pos.get(key)
            return None if j is None else run["texts"][j]

        if e.condition == "C0":
            err_text = run["c0"][e.study_id][1]
            prompt = run["prompt_labels_c0"].get(e.study_id, [])
        else:
            j = pos[e.row_key]
            err_text = run["texts"][j]
            lab = run["cond"]["labels_json"].iat[j]
            prompt = [] if lab in ("", "null") else json.loads(lab)
        withheld = text_of(f"IO|{e.study_id}") or text_of(f"NONE|{e.study_id}")
        item_id = f"R{i + 1:03d}"
        items.append({"item_id": item_id, "error_label": e.label,
                      "error_kind": "label asserted, reference negative" if e.kind in ("false_assertion",
                                                                                      "injected_fp_followed")
                      else "reference positive, label not asserted",
                      "prompt_labels": ", ".join(prompt) if prompt else "none",
                      "reference_report": data["reference_text"][e.study_id], "output_under_review": err_text,
                      "output_original_image": run["c0"][e.study_id][1], "output_image_swapped": text_of(f"S|{e.study_id}"),
                      "output_labels_withheld": withheld})
        key.append({"item_id": item_id, "study_id": e.study_id, "subject_id": e.subject_id, "seed": e.seed,
                    "model": "G1", "condition": e.condition, "kind": e.kind, "automated_category": e.primary,
                    "all_categories": ";".join(e.categories), "prompt_copy_confirmed": int(e.confirmed_copy)})
    return errors, pd.DataFrame(items), pd.DataFrame(key)


def write_html(items: pd.DataFrame, path: Path) -> None:
    def esc(x):
        return "<em>(not available)</em>" if x is None or (isinstance(x, float) and np.isnan(x)) else \
            html.escape(str(x))

    cats = ", ".join(R.REVIEW_CATEGORIES)
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>Exp 3 review packet</title>",
             "<style>body{font-family:sans-serif;max-width:60em;margin:auto;padding:1em}.it{border:1px solid #999;"
             "margin:1em 0;padding:.6em}.lab{background:#ffe08a;padding:0 .2em}pre{white-space:pre-wrap}</style>",
             "</head><body>", f"<p><strong>{html.escape(NOTICE)}</strong></p>",
             f"<p>Record one category per item in your own reviewer form: {html.escape(cats)}. Codebook: "
             "experiments/experiment3/README.md, section 'Failure review'.</p>"]
    for r in items.itertuples(index=False):
        parts.append(f"<div class='it'><h3>{esc(r.item_id)}: error label <span class='lab'>{esc(r.error_label)}</span>"
                     f" ({esc(r.error_kind)})</h3><p>Prompt labels: {esc(r.prompt_labels)}</p>")
        for title, val in (("Reference report", r.reference_report), ("Output under review", r.output_under_review),
                           ("Output, original image", r.output_original_image),
                           ("Output, image swapped (prompt kept)", r.output_image_swapped),
                           ("Output, labels withheld", r.output_labels_withheld)):
            parts.append(f"<h4>{title}</h4><pre>{esc(val)}</pre>")
        parts.append("</div>")
    parts.append("</body></html>")
    path.write_text("\n".join(parts))


def load_inputs(split: str) -> dict:
    """Assemble G1 runs (3 seeds) from the Experiment 3 outputs (local files only)."""
    import run_experiment3 as X

    from xraybench import generator_prompts as gp

    d3 = X._d3()
    audit = X.load_audit(split)
    sel = X.selection()
    ref = pd.read_csv(X.ref_labels(split), dtype={"study_id": str}).set_index("study_id")
    man = pd.read_csv(X.MANIFEST, usecols=["study_id", "split", "target_original"], dtype={"study_id": str})
    man = man[man["split"] == split].set_index("study_id")
    ids = set(audit["study_id"])
    data = {"ref": {s: ref.loc[s, list(CHEXBERT_COLUMNS)].to_numpy(int) for s in ids},
            "subjects": dict(zip(audit["study_id"], audit["subject_id"])),
            "reference_text": {s: str(man.loc[s, "target_original"]) for s in ids}, "runs": {}, "prompt_labels": {}}
    for s in d3.SEEDS:
        labels = gp.InjectedLabels.from_labels_dir(X.labels_dir_for(s, split), split, seed=s).table
        name = X.gen_name("G1", s, split)
        cond = pd.read_csv(X.cond_csv(split, "G1", s), dtype=str, keep_default_na=False)
        gen = pd.read_csv(X.gen_dir(split) / f"{name}.csv", dtype={"study_id": str}, keep_default_na=False)
        lab = pd.read_csv(X.lab_dir(split) / f"{name}.csv", dtype={"study_id": str})
        src = X.c0_sources("G1", s, split, sel)
        c0g = pd.read_csv(src["generations"], dtype={"study_id": str}, keep_default_na=False).set_index("study_id")
        c0l = pd.read_csv(src["labels"], dtype={"study_id": str}).set_index("study_id")
        c0 = {sid: (c0l.loc[sid, list(CHEXBERT_COLUMNS)].to_numpy(int), str(c0g.loc[sid, "generated_report"]),
                    str(c0g.loc[sid, "stop_reason"])) for sid in ids if sid in c0l.index and sid in c0g.index}
        data["runs"][s] = {"cond": cond, "codes": lab[list(CHEXBERT_COLUMNS)].to_numpy(int),
                           "texts": gen["generated_report"].tolist(), "stops": gen["stop_reason"].tolist(), "c0": c0,
                           "prompt_labels_c0": labels}
        data["prompt_labels"][s] = labels
    return data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20261015)
    ap.add_argument("--test-run", action="store_true")
    ap.add_argument("--reason", default=None)
    args = ap.parse_args(argv)
    if args.split == "test":
        import run_experiment3 as X

        X.refuse_test(args)
    calibration = args.split == "val"
    # val has no occlusion set, so no localization errors: 5 x 4 categories gives the 20 calibration items
    n_per = 5 if calibration else R.SAMPLE_PER_CATEGORY
    n_total = R.CALIBRATION_N if calibration else R.SAMPLE_TOTAL
    out = args.out_dir or (DEFAULT_OUT / ("calibration_val" if calibration else "blinded_test"))
    data = load_inputs(args.split)
    return export(data, out, n_per=n_per, n_total=n_total, seed=args.seed,
                  tag="calibration" if calibration else "review")


def export(data: dict, out: Path, *, n_per: int, n_total: int, seed: int, tag: str) -> int:
    errors, items, key = build_items(data, n_per_category=n_per, n_total=n_total, seed=seed, tag=tag)
    out.mkdir(parents=True, exist_ok=True)
    (out / "README_DUA.txt").write_text(NOTICE + "\n")
    items.to_csv(out / "items.csv", index=False)
    write_html(items, out / "packet.html")
    form = pd.DataFrame({"item_id": items["item_id"], "category": "", "note": ""})
    for who in ("A", "B"):
        form.to_csv(out / f"reviewer_{who}.csv", index=False)
    key.to_csv(out / "key.csv", index=False)
    summary = {"tag": tag, "n_errors_flagged": len(errors), "n_items": int(len(items)),
               "flagged_by_category": dict(pd.Series([e.primary for e in errors]).value_counts()) if errors else {},
               "items_by_category": key["automated_category"].value_counts().to_dict() if len(key) else {},
               "files": sorted(p.name for p in out.iterdir())}
    (out / "export_summary.json").write_text(json.dumps(summary, indent=1, default=int))
    print(json.dumps({k: summary[k] for k in ("tag", "n_errors_flagged", "n_items", "items_by_category")}, default=int))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
