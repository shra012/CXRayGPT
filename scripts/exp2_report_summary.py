"""Build experiments/experiment2/experiment2_results_summary.json from existing
aggregate result JSONs only (no test access, no row-level data)."""
import json, glob, os, hashlib, sys

# Usage: python scripts/exp2_report_summary.py experiments/experiment2/experiment2_results_summary.json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E2 = f"{ROOT}/experiments/experiment2"
EV = f"{E2}/runs/scoring/test/eval"
PCLS = f"{EV}/P-cls_classification_family_test.json"
PREP = f"{EV}/P-rep_report_external_families_test.json"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def r(x, n=4):
    return None if x is None else round(float(x), n)


def est(e):
    return {"point": r(e["point"]), "ci95": [r(e["ci_low"]), r(e["ci_high"])]}


def summ(s, with_decision=False):
    o = {
        "a_value": est(s["a"]), "b_value": est(s["b"]),
        "delta": r(s["delta"]["point"]),
        "ci95": [r(s["delta"]["ci_low"]), r(s["delta"]["ci_high"])],
        "p_boot": r(s["p_value"]),
    }
    if "decision_interval" in s:
        di = s["decision_interval"]
        o["ci975"] = [r(di["ci_low"]), r(di["ci_high"])]
    if "per_seed_delta" in s:
        o["per_seed_delta"] = {k: r(v) for k, v in s["per_seed_delta"].items()}
    if s.get("mdd") is not None:
        o["mdd"] = r(s["mdd"])
        o["not_detectable_flag"] = s.get("not_detectable")
    return o


cls = json.load(open(PCLS))
rep = json.load(open(PREP))
C, R = cls["results"], rep["results"]

out = {
    "experiment": "experiment2",
    "title": "Fair baselines and factorial architecture ablation: aggregate results",
    "created": "2026-10-25",
    "note": "Aggregates only. Built from the two frozen Phase 7 test evaluations and val "
            "records; no new test access. p-values from the paired patient cluster bootstrap "
            "(B = 2000) have resolution 1/2001 = 0.0005; 0.0005 means p <= 0.0005.",
    "sources": {
        "P-cls": {"path": os.path.relpath(PCLS, ROOT), "sha256": sha(PCLS)},
        "P-rep": {"path": os.path.relpath(PREP, ROOT), "sha256": sha(PREP)},
        "mdd": {"path": "results/experiment2/mdd.json", "sha256": sha(f"{ROOT}/results/experiment2/mdd.json")},
        "g_access": {"path": "experiments/experiment2/G_ACCESS.json", "sha256": sha(f"{E2}/G_ACCESS.json")},
    },
    "population": {"test_studies": C["population"] if False else cls["population"]["n_studies"],
                   "test_patients": cls["population"]["n_patients"]},
}
ga = json.load(open(f"{E2}/G_ACCESS.json"))
out["g_access"] = {"passed": ga["passed"], "planned": ga["planned"], "logged": ga["logged"],
                   "by_kind": ga["logged_by_kind"]}

# ---- co-primaries
pc = C["primary"]
out["primary"] = {}
o = summ(pc["summary"]); o.update({"id": "P-cls", "contrast": "G1-cls - C1", "endpoint": "macro_auroc_9",
                                   "alpha": 0.025, "decision": pc["decision"]})
o["secondary_deltas"] = {k: {"delta": r(pc["paired"][k]["delta"]["point"]),
                             "ci95": [r(pc["paired"][k]["delta"]["ci_low"]), r(pc["paired"][k]["delta"]["ci_high"])],
                             "a": r(pc["paired"][k]["a"]["point"]), "b": r(pc["paired"][k]["b"]["point"])}
                         for k in ("macro_auroc_14", "macro_auprc_9", "macro_f1_9", "macro_ece_9", "macro_brier_9")}
o["per_label_auroc_delta"] = {lab: {"delta": r(v["point"]), "ci95": [r(v["ci_low"]), r(v["ci_high"])]}
                              for lab, v in pc["per_label"]["auroc_14_descriptive"].items()}
o["per_label_holm_9"] = {lab: {"p_holm": r(t["p_holm"]), "reject": t["reject"]}
                         for lab, t in pc["per_label"]["auroc_9"]["tests"].items()}
dm = C["primary_sensitivity_contrasts"]["G1-cls - C1-40"]["summary"]
o["data_matched_sensitivity_G1cls_minus_C1_40"] = summ(dm)
sens = {}
for k in ("youden", "u_ones", "s2a", "s2b"):
    s = C["sensitivity"][k]
    sens[k] = summ(s["summary"]); sens[k]["endpoint"] = s["summary"]["endpoint"]
    if "n_studies" in s: sens[k]["n_studies"] = s["n_studies"]
s1 = C["sensitivity"]["s1"]
sens["s1_radiologist"] = summ(s1["radiologist"]["summary"])
sens["s1_chexpert_same_studies"] = summ(s1["chexpert_same_studies"]["summary"])
sens["s1_n_studies"], sens["s1_n_patients"] = s1["n_studies"], s1["n_patients"]
sens["s1_eligible_labels"] = s1["eligible_primary_labels"]
o["sensitivity"] = sens
out["primary"]["P-cls"] = o

pr = R["primary"]
o = summ(pr["summary"]); o.update({"id": "P-rep", "contrast": "G1 - G0b", "endpoint": "chexbert_micro_f1_14",
                                   "reference": "CheXbert labels of target_original, U-Zero",
                                   "alpha": 0.025, "decision": pr["decision"]})
o["secondary_deltas"] = {k: {"delta": r(pr["paired"][k]["delta"]["point"]),
                             "ci95": [r(pr["paired"][k]["delta"]["ci_low"]), r(pr["paired"][k]["delta"]["ci_high"])],
                             "a": r(pr["paired"][k]["a"]["point"]), "b": r(pr["paired"][k]["b"]["point"])}
                         for k in ("chexbert_macro_f1_14", "chexbert_micro_f1_5", "chexbert_macro_f1_5", "radgraph_f1",
                                   "chexbert_micro_precision_14", "chexbert_micro_recall_14")}
o["sensitivity"] = {}
for k, v in pr["sensitivity"].items():
    o["sensitivity"][k] = summ(v["summary"])
out["primary"]["P-rep"] = o

# ---- GREEN subset
g = R["green_subset"]
pp = g["primary_pair"]
out["green_subset"] = {
    "decision": "B2", "n_studies": g["population"]["n_studies"], "n_patients": g["population"]["n_patients"],
    "precision": "4-bit NF4 (P10)",
    "green_G1_minus_G0b": summ(pp["summary_green"]),
    "chexbert_micro_f1_14_on_subset_G1_minus_G0b": summ(pp["summary"]),
    "components_mean_per_report": {
        m: {k: r(g["rows"][m]["u_zero"]["metrics"][k]["point"]) for k in ("green_matched", "green_sig_total", "green_insig_total")}
        for m in ("G1", "G0b")},
}

# ---- secondary joint Holm families
jf = R["joint_families"]
out["secondary_holm"] = {
    fam: {"m": jf[fam]["m"], "tests": {k: {"p": r(t["p"]), "p_holm": r(t["p_holm"]), "reject": t["reject"]}
                                        for k, t in jf[fam]["tests"].items()}}
    for fam in ("secondary_primary_pairs", "secondary_ablation")}

# ---- Holm families with credit
def fam_block(f):
    blk = {"endpoint": f["endpoint"], "m": f["holm"]["m"], "contrasts": {}}
    for cid, c in f["contrasts"].items():
        o = summ(c["summary"])
        o.update({"isolates": c.get("isolates"), "p_holm": r(c["holm"]["p_holm"]), "holm_reject": c["holm"]["reject"],
                  "credit": c["credit"]})
        if "radgraph_f1" in c.get("paired", {}):
            rg = c["paired"]["radgraph_f1"]
            o["radgraph_f1_delta"] = {"delta": r(rg["delta"]["point"]), "ci95": [r(rg["delta"]["ci_low"]), r(rg["delta"]["ci_high"])]}
        for k in ("macro_auprc_9", "macro_ece_9"):
            if k in c.get("paired", {}):
                o[k + "_delta"] = {"delta": r(c["paired"][k]["delta"]["point"]),
                                   "ci95": [r(c["paired"][k]["delta"]["ci_low"]), r(c["paired"][k]["delta"]["ci_high"])]}
        blk["contrasts"][cid] = o
    return blk

out["families"] = {"classification": fam_block(C["family"]),
                   "report": fam_block(R["families"]["report"]),
                   "external": fam_block(R["families"]["external"])}

# ---- rows
rows_cls = {}
for m, v in C["rows"].items():
    mt = v["calibrated"]["metrics"]; ss = v["calibrated"]["seed_spread"]["macro_auroc_9"]
    rows_cls[m] = {k: est(mt[k]) for k in ("macro_auroc_9", "macro_auroc_14", "macro_auprc_9", "macro_f1_9", "macro_ece_9", "macro_brier_9")}
    rows_cls[m]["macro_ece_9_uncalibrated"] = est(v["uncalibrated"]["metrics"]["macro_ece_9"])
    rows_cls[m]["seed_sd_macro_auroc_9"] = r(ss["sd"], 5)
    rows_cls[m]["per_seed_macro_auroc_9"] = {k: r(x) for k, x in ss["per_seed"].items()}
rows_rep = {}
for m, v in R["rows"].items():
    u = v["primary"]["u_zero"]; mt = u["metrics"]
    rows_rep[m] = {k: est(mt[k]) for k in ("chexbert_micro_f1_14", "chexbert_macro_f1_14", "chexbert_micro_f1_5", "chexbert_macro_f1_5", "radgraph_f1")}
    ss = (u.get("seed_spread") or {}).get("chexbert_micro_f1_14")
    if ss:
        rows_rep[m]["seed_sd_micro_f1_14"] = r(ss["sd"])
        rows_rep[m]["per_seed_micro_f1_14"] = {k: r(x) for k, x in ss["per_seed"].items()}
out["rows_test"] = {"classification": rows_cls, "report": rows_rep}

# ---- val reference values (full val for P-cls/P-rep; val selection subset for report rows)
mdd = json.load(open(f"{ROOT}/results/experiment2/mdd.json"))
out["val_reference"] = {
    "P-cls_full_val": {"C1": r(mdd["primary"]["P-cls"]["val"]["auroc_a"]), "G1-cls": r(mdd["primary"]["P-cls"]["val"]["auroc_b"])},
    "P-rep_full_val": {"G0b": r(mdd["primary"]["P-rep"]["val"]["point_a"]), "G1": r(mdd["primary"]["P-rep"]["val"]["point_b"])},
    "report_val_selection_subset_micro_f1_14": {},
}
for f in sorted(glob.glob(f"{E2}/runs/scoring/eval/final/*_valsel_seeds3.json")):
    d = json.load(open(f)); mt = d["report"]["primary"]["u_zero"]["metrics"]
    name = os.path.basename(f).split("_valsel")[0].replace("G2inj", "G2+inj")
    out["val_reference"]["report_val_selection_subset_micro_f1_14"][name] = r(mt["chexbert_micro_f1_14"]["point"])
out["mdd"] = {"P-cls": r(cls["spec"]["primary"]["mdd"]),
              "P-rep": r(rep["spec"]["primary"]["mdd"])}

# ---- efficiency
RUNS = f"{E2}/runs"
def mean(xs): return sum(xs) / len(xs)
eff = {}
train_h = {}
for f in glob.glob(f"{RUNS}/*/run_record.json"):
    rid = f.split("/")[-2]
    if rid.startswith(("smoke", "a6_", "c4lab")): continue
    d = json.load(open(f))
    if d.get("throughput", {}).get("wall_seconds"):
        key = d["model_id"]; h = d["throughput"]["wall_seconds"] / 3600
        vr = d["peak_vram"]["reserved_mib"]; tp = d["model"]["trainable_parameters"]
    else:
        key = {"c1_densenet121_224": "C1", "c1_40_densenet121_224": "C1-40", "c2_convnext_tiny_224": "C2",
               "c3": "C3", "c4": "C4", "c5": "C5"}[rid.rsplit("_seed", 1)[0]]
        h = sum((e.get("train_seconds") or 0) + (e.get("val_seconds") or 0) for e in d.get("history") or []) / 3600
        vr = d.get("peak_vram", {}).get("reserved_mib") or d.get("peak_vram_reserved_mib")
        tp = d["model"].get("trainable_parameters") or d["model"].get("parameters")
    t = train_h.setdefault(key, {"h": [], "vram": [], "trainable": tp})
    t["h"].append(h); t["vram"].append(vr)
for k, t in train_h.items():
    eff[k] = {"trainable_parameters": t["trainable"], "train_gpu_h_mean": r(mean(t["h"]), 2),
              "train_peak_reserved_mib_max": r(max(t["vram"]), 0)}
eff["G1-cls"] = dict(eff["G1"]); eff["G4-cls"] = dict(eff["G4"])
cache = json.load(open(f"{ROOT}/data/cache/exp2_visual_test/exp2vis_ed6a787cd3bd_blip2_eval_224_fp16/test__vit/meta.json"))
cache_s = cache["last_run_stats"]["seconds"]
eff["_vision_feature_cache_test"] = {"seconds": r(cache_s, 1), "images_per_s": r(cache["last_run_stats"]["images_per_second"], 1),
                                     "batch": cache["batch_size"], "note": "EVA ViT-g + Q-Former, fp16, batch 32, incl. writing ViT tokens"}
for m in ("C1", "C1-40", "C2", "C3", "C4", "C5", "G1-cls", "G4-cls"):
    secs = [json.load(open(f))["seconds"] for f in glob.glob(f"{RUNS}/test_predictions/{m}_seed*_test.csv.json")]
    vr = [json.load(open(f))["peak_vram"]["reserved_mib"] for f in glob.glob(f"{RUNS}/test_predictions/{m}_seed*_test.csv.json")]
    s = mean(secs); n = 2986
    e2e = s + (cache_s if m not in ("C1", "C1-40", "C2") else 0)
    eff.setdefault(m, {})
    eff[m].update({"test_inference_seconds_mean": r(s, 2), "classifier_studies_per_s_end_to_end": r(n / e2e, 1),
                   "inference_peak_reserved_mib": r(max(vr), 0)})
gen = {}
for f in glob.glob(f"{RUNS}/generations_test/*.json"):
    d = json.load(open(f)); b = os.path.basename(f)
    m = b.split("_seed")[0].split("_test")[0].replace("G5_top3_sentence600", "G5").replace("G2inj", "G2+inj")
    dec = d.get("decoding", {})
    g_ = gen.setdefault(m, {"s": [], "vram": [], "bs": dec.get("batch_size"), "loop": dec.get("decode_loop"), "tok": []})
    g_["s"].append(d["seconds_per_study"]); g_["vram"].append(d["peak_vram"]["reserved_mib"]); g_["tok"].append(d["aggregates"]["mean_new_tokens"])
for m, g_ in gen.items():
    eff.setdefault(m, {})
    eff[m].update({"generation_s_per_study_mean": r(mean(g_["s"]), 3), "generation_batch": g_["bs"] or 1,
                   "decode_loop": g_["loop"] or "hf", "generation_peak_reserved_mib_max": r(max(g_["vram"]), 0),
                   "mean_new_tokens": r(mean(g_["tok"]), 1)})
eff["G2+inj"].update({"trainable_parameters": eff["G2"]["trainable_parameters"], "note": "G2 checkpoint, injected prompt at inference"})
eff["G5"].update({"trainable_parameters": eff["G1"]["trainable_parameters"], "note": "G1 checkpoint + RAG evidence block, batch 8 (P13)"})
eff["G0a"].update({"trainable_parameters": 0, "note": "released XRayGPT, inference only, fp16, batch 1"})
eff["EXT"].update({"trainable_parameters": 0, "note": "LLaVA-Rad, inference only, fp16, batch 1"})
total_params = {  # approximate, from ARCHITECTURE.md / EXTERNAL_MODELS.md / run records
    "C1": 6968206, "C1-40": 6968206, "C2": 27830894,
    "C3": 986e6 + 105.19e6 + 3149824 + 65550, "C4": 986e6 + 105.19e6 + 3149824 + 65550, "C5": 986e6 + 105.19e6 + 3149824 + 65550,
}
llm = 6.74e9
total_params.update({"G1": 986e6 + 105.19e6 + 3149824 + 65550 + llm + 39976960})
total_params.update({"G2": total_params["G1"], "G2+inj": total_params["G1"], "G5": total_params["G1"], "G1-cls": total_params["C4"],
                     "G4": total_params["G1"] - 39976960, "G4-cls": total_params["C4"],
                     "G3": llm + 39976960, "G0b": 986e6 + 105.19e6 + 3149824 + llm,
                     "G0a": 986e6 + 105.19e6 + 3149824 + llm, "EXT": 197.3e6 + 19.93e6 + llm + 159.9e6})
for m, v in total_params.items():
    eff.setdefault(m, {})["total_parameters_approx"] = int(v)
eff["_notes"] = ("Generation s/study is amortised wall time on the 2,986 test studies at the stated batch "
                 "(continuous greedy loop for trained generators; HF loop batch 1 for G0a/EXT); it is not a p50/p95 "
                 "single-study latency. Classifier studies/s include the test vision-feature cache time for "
                 "cached-feature models and JPEG decoding for CNNs. Total parameter counts are approximate; "
                 "the LLM is 4-bit NF4 for trained generators, fp16 for G0a/EXT. EXT LoRA is merged into the LLM, "
                 "its vision count includes the unused text tower. G1-cls/G4-cls total = classification path only (ViT + Q-Former + proj + head; Vicuna and LoRA are not run for classification); G3 total = LLM + LoRA (no image path).")
out["efficiency"] = eff

# ---- GPU-hours (recorded job time)
gh = {"generator_training": sum(mean(t["h"]) * len(t["h"]) for k, t in train_h.items() if k.startswith("G"))}
gh["classifier_training"] = sum(mean(t["h"]) * len(t["h"]) for k, t in train_h.items() if not k.startswith("G"))
gh["val_generation"] = sum(json.load(open(f)).get("generation_seconds") or 0 for f in glob.glob(f"{RUNS}/generations/*.json")) / 3600
gh["test_generation"] = sum(json.load(open(f)).get("generation_seconds") or 0 for f in glob.glob(f"{RUNS}/generations_test/*.json")) / 3600
gh["green_test_subset"] = sum(json.load(open(f))["runtime_seconds"] for f in glob.glob(f"{E2}/runs/scoring/test/green/*.json")) / 3600
gh = {k: r(v, 1) for k, v in gh.items()}
gh["sum_recorded"] = r(sum(gh.values()), 1)
gh["note"] = ("Recorded job time only; excludes C4-lab and fold models, A6 50% run, feature caching, smoke runs, "
              "CheXbert/RadGraph scoring, preflight and idle/sleep losses. Exceeds the 150 GPU-h ceiling by user decision (B1/B2).")
out["gpu_hours"] = gh

# ---- credit-rule verdicts per component
F = out["families"]
def verdict(fam, cid, component, note=""):
    c = F[fam]["contrasts"][cid]; cr = c["credit"]
    return {"component": component, "family": fam, "contrast": cid, "delta": c["delta"], "ci95": c["ci95"],
            "p_holm": c["p_holm"], "per_seed_delta": c["per_seed_delta"], "mdd": c.get("mdd"),
            "criteria": {"holm_p_lt_0.05": cr["holm_p_lt_0.05"], "ci95_excludes_0_benefit": cr["ci95_excludes_0_benefit"],
                         "all_3_seeds_benefit": cr["all_seed_deltas_positive"]},
            "harness_status": cr["status"], "verdict": "PASS" if cr["status"] == "credited" else "FAIL", "note": note}
cv = [
    verdict("report", "G1 - G2", "Label injection (trained + inferred with injected labels)"),
    verdict("report", "G2+inj - G2", "Label injection, legacy zero-shot (inference only)"),
    verdict("report", "G1 - G3", "Image path (image tokens, given the same labels)",
            "CI includes 0 and |delta| < MDD: not detectable at this sample size"),
    verdict("report", "G1 - G4", "LoRA (report endpoint)", "seed 20261016 delta negative"),
    verdict("report", "G5 - G1", "RAG (adding retrieval)", "significant decrease: RAG harmful on this endpoint"),
    verdict("classification", "G1-cls - G4-cls", "LoRA, indirect effect on the classifier (via LM-shaped projection)",
            "small effect (+0.006 AUROC)"),
    verdict("classification", "C5 - C4", "Q-Former trainability (classification only)"),
    verdict("classification", "C4 - C3", "Projection training (BCE)"),
    verdict("classification", "G4-cls - C4", "Multitask LM supervision of the projection",
            "significant decrease: LM loss lowers classifier AUROC"),
    verdict("classification", "C4 - C1-40", "Frozen foundation features + projection vs CNN (matched data)",
            "significant decrease vs DenseNet-121"),
]
c1 = rows_cls["C1"]["per_seed_macro_auroc_9"]; c140 = rows_cls["C1-40"]["per_seed_macro_auroc_9"]
d_ps = {k: r(c1[k] - c140[k]) for k in c1}
d_pt = r(out["primary"]["P-cls"]["data_matched_sensitivity_G1cls_minus_C1_40"]["delta"] - out["primary"]["P-cls"]["delta"])
cv.append({"component": "Training-data size (C1 full locked train vs C1-40 40% prefix)", "family": None,
           "contrast": "C1 - C1-40 (descriptive; not a prespecified Holm contrast)", "delta": d_pt, "ci95": None,
           "p_holm": None, "per_seed_delta": d_ps, "mdd": None,
           "criteria": {"holm_p_lt_0.05": None, "ci95_excludes_0_benefit": None, "all_3_seeds_benefit": all(v > 0 for v in d_ps.values())},
           "harness_status": "not tested", "verdict": "NOT CREDITED (criteria 1-2 not evaluable; criterion 3 met)",
           "note": "delta = difference of the two seed-averaged test AUROCs; no paired test CI exists and none was computed "
                   "(no new test analysis). Val A6 check (seed 20261015, 50% vs 100%): +0.0072, 95% CI [+0.0051, +0.0093]."})
out["credit_rule"] = {"rule": "Holm p < 0.05 within family AND 95% CI of seed-averaged delta excludes 0 in the benefit "
                              "direction AND all three seed-wise deltas share that sign (DESIGN.md section 5)",
                      "verdicts": cv}

dst = sys.argv[1]
json.dump(out, open(dst, "w"), indent=1)
print("wrote", dst)
for v in cv: print(v["verdict"], "|", v["component"], v["delta"], v["ci95"], v["p_holm"], v["per_seed_delta"])
print(json.dumps(out["gpu_hours"]))
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'note'} for k, v in eff.items() if not k.startswith('_')}, indent=0)[:4000])
