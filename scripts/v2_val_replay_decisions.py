"""Val replay of the v2 rule-iteration decisions (aggregates only).

Decision rules -- fixed 2026-10-16 BEFORE any val replay result was viewed; they encode
the criteria that were applied on test during tuning:
  A  acceptance (val): residual core temporal <= 25, lost>=1 pos <= 6, spurious>=1 pos <= 8, empties == 0.
  R1 a phrase-rule change (iter0->1, iter3/1->4) is kept iff val residual decreases and
     neither lost nor spurious rises by more than 0.5 pp.
  R2 the iter4->5 change is a correctness fix (malformed output), kept regardless; the
     val metrics are reported only.
  R3 Rule 3 is adopted iff the best no-Rule-3 configuration fails A on lost or spurious.
  R4 Rule 3 variant: among Rule 3 variants on the same phrase rules, the one meeting A
     with the lowest residual (else lowest residual).
  F  final: configuration meeting all of A with the lowest residual; if none meets A,
     fewest failed criteria then lowest residual. Candidates are only configurations
     reachable through the R1-R4 path (as was done on test).
"""
import json, sys
from pathlib import Path
D = Path("/home/shravan/Workspace/XRayGpt/experiments/experiment1/report_targets/v2_iterations")
CFG = {"iter0": "replay_iter0", "iter1": "replay_iter1", "iter2": "replay_iter2", "iter3": "replay_iter3",
       "iter4": "replay_iter4", "iter5": "replay_iter5", "iter5r": "replay_iter5r",
       "iter5_revertonly": "replay_iter5_revertonly"}
KEYS = ["residual_core_temporal_rows_pct", "residual_comparison_term_rows_pct", "reports_any_lost_positive_pct",
        "reports_any_spurious_positive_pct", "reports_any_spurious_from_blank_or_negative_pct",
        "reports_any_uncertain_to_positive_pct", "reports_any_uncertain_change_pct", "reports_any_label_change_pct",
        "reports_with_new_verbless_fragment_pct", "reports_with_new_verbless_fragment_robust_pct", "empty_rows",
        "pooled_lost_positive_rate_pct_13"]
TEST_ORIG = {"iter0": "iter0", "iter1": "iter1", "iter2": "iter2", "iter3": "iter3", "iter4": "iter4",
             "iter5": "iter5", "iter5r": "iter5r"}
out = {"decision_rules": __doc__, "configs": {}, "baselines": {}}
for k, tag in CFG.items():
    b = json.load(open(D / f"{tag}.json"))
    out["configs"][k] = {"replay": b["replay"], "rules_module_sha256": b["rules_module_sha256"],
                         "metrics": {sp: {m: b["tradeoff"]["target_gilbert_v2"][sp][m] for m in KEYS}
                                     for sp in ["val", "train", "test", "all"]},
                         "acceptance_by_split": b["acceptance_by_split"], "report_repair": b["report_repair"],
                         "per_label_val": b["per_label_by_split"]["val"]}
    if k == "iter5":
        for v in ["target_regex", "target_gilbert", "target_combo"]:
            out["baselines"][v] = {sp: {m: b["tradeoff"][v][sp][m] for m in KEYS} for sp in ["val", "train", "test"]}
# reproduction check vs the original test-tuned runs
repro = {}
for k, t in TEST_ORIG.items():
    o = json.load(open(D / f"{t}.json"))["tradeoff"]["target_gilbert_v2"]["test"]
    r = out["configs"][k]["metrics"]["test"]
    repro[k] = {m: (o[m], r[m]) for m in ["residual_core_temporal_rows_pct", "reports_any_lost_positive_pct",
                                         "reports_any_spurious_positive_pct", "empty_rows"]}
    repro[k]["identical"] = all(a == b for a, b in list(repro[k].values()))
out["test_reproduction_of_original_iterations"] = repro
# sampling check: train sample vs full train for final configs
blk = json.load(open("/home/shravan/Workspace/XRayGpt/experiments/experiment1/report_targets/label_preservation_summary.json"))["v2"]
ct = blk["changes"]["target_gilbert_v2"]["split=train"]
full_r = {"residual_core_temporal_rows_pct": blk["residual_temporal"]["train"]["target_gilbert_v2"],
          "reports_any_lost_positive_pct": ct["reports_any_lost_positive_pct"],
          "reports_any_spurious_positive_pct": ct["reports_any_spurious_positive_pct"],
          "reports_any_uncertain_change_pct": ct["reports_any_uncertain_change_pct"]}
out["train_sample_vs_full"] = {"iter5r (sample, full train)": {m: (out["configs"]["iter5r"]["metrics"]["train"][m], v)
                                                              for m, v in full_r.items()}}

def M(k, sp="val"):
    return out["configs"][k]["metrics"][sp]
def fails(k, sp="val"):
    m = M(k, sp)
    return [n for n, ok in [("residual", m["residual_core_temporal_rows_pct"] <= 25), ("lost", m["reports_any_lost_positive_pct"] <= 6),
                            ("spurious", m["reports_any_spurious_positive_pct"] <= 8), ("empties", m["empty_rows"] == 0)] if not ok]
def r1(a, b, sp="val"):
    x, y = M(a, sp), M(b, sp)
    return (y["residual_core_temporal_rows_pct"] < x["residual_core_temporal_rows_pct"]
            and y["reports_any_lost_positive_pct"] - x["reports_any_lost_positive_pct"] <= 0.5
            and y["reports_any_spurious_positive_pct"] - x["reports_any_spurious_positive_pct"] <= 0.5)
def best_r3(cands, sp="val"):
    ok = [c for c in cands if not fails(c, sp)]
    pool = ok or cands
    return min(pool, key=lambda c: M(c, sp)["residual_core_temporal_rows_pct"])
table = []
for sp in ["val", "test"]:
    rows = []
    rows.append(("D1 keep iter1 phrase rules + per-rule fallback (vs iter0)", "keep", "keep" if r1("iter0", "iter1", sp) else "revert"))
    base = "iter1" if r1("iter0", "iter1", sp) else "iter0"
    need_r3_1 = any(f in ("lost", "spurious") for f in fails(base, sp))
    rows.append((f"D2 adopt Rule 3 on iter1 rules (no-Rule-3 fails A on {fails('iter1', sp)})", "adopt", "adopt" if need_r3_1 else "not adopt"))
    rows.append(("D3 Rule 3 variant on iter1 rules (iter2 revert-only vs iter3 partial)", "iter3", best_r3(["iter2", "iter3"], sp)))
    rows.append(("D4 keep iter4 phrase rules (vs iter1, both without Rule 3)", "keep", "keep" if r1("iter1", "iter4", sp) else "revert"))
    rows.append(("D5 iter5 correctness fix (vs iter4)", "keep", "keep (R2)"))
    need_r3 = any(f in ("lost", "spurious") for f in fails("iter5", sp))
    rows.append((f"D6 adopt Rule 3 on iter5 rules (iter5 fails A on {fails('iter5', sp)})", "adopt", "adopt" if need_r3 else "not adopt"))
    rows.append(("D7 Rule 3 variant on iter5 rules (revert-only vs partial)", "iter5r", best_r3(["iter5_revertonly", "iter5r"], sp)))
    cands = ["iter5"] + (["iter5r", "iter5_revertonly"] if need_r3 else [])
    ok = [c for c in cands if not fails(c, sp)]
    final = min(ok, key=lambda c: M(c, sp)["residual_core_temporal_rows_pct"]) if ok else \
        min(cands, key=lambda c: (len(fails(c, sp)), M(c, sp)["residual_core_temporal_rows_pct"]))
    rows.append(("F final configuration", "iter5r", final))
    table.append({"split_used": sp, "rows": [{"decision": a, "made_on_test": b, "replayed": c, "same": (str(c).split(" ")[0] == b)} for a, b, c in rows]})
out["decision_table"] = table
out["val_selected_final"] = table[0]["rows"][-1]["replayed"]
out["val_confirmed"] = all(r["same"] for r in table[0]["rows"])
json.dump(out, open(D / "iteration_metrics_by_split.json", "w"), indent=1)
for t in table:
    print("== decisions using", t["split_used"])
    for r in t["rows"]:
        print(f"  {r['decision'][:95]:95s} test:{r['made_on_test']:8s} replay:{str(r['replayed']):10s} same:{r['same']}")
print("repro", {k: v["identical"] for k, v in repro.items()})
print("train sample vs full", out["train_sample_vs_full"])
for k in CFG:
    for sp in ["val", "train", "test"]:
        m = M(k, sp)
        print(k.ljust(17), sp.ljust(5), " ".join(f"{m[x]}" .rjust(7) for x in KEYS), fails(k, sp))
for v, x in out["baselines"].items():
    for sp in ["val", "train", "test"]:
        print(v.ljust(17), sp.ljust(5), " ".join(f"{x[sp][m]}".rjust(7) for m in KEYS))
