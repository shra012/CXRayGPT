#!/bin/bash
cd /home/shravan/Workspace/XRayGpt
R=/home/shravan/Workspace/XRayGpt/experiments/experiment1/report_targets/v2_iterations/rules_modules
run() { tag=$1; shift; echo "== $tag start $(date +%T)"; HF_HUB_OFFLINE=1 /home/shravan/anaconda3/envs/xraygpt/bin/python -I scripts/build_targets_v2.py --splits train,val,test --train-sample-frac 0.2 --iteration-tag $tag "$@" > /home/shravan/Workspace/XRayGpt/experiments/experiment1/report_targets/v2_iterations/$tag.log 2>&1; echo "== $tag exit $? $(date +%T)"; }
run replay_iter0 --rules-module $R/rules_iter0.py --per-rule-fallback 0 --report-repair-rounds 0
run replay_iter1 --rules-module $R/rules_iter1.py --report-repair-rounds 0
run replay_iter2 --rules-module $R/rules_iter1.py --report-repair-rounds 4 --repair-partial 0
run replay_iter3 --rules-module $R/rules_iter1.py --report-repair-rounds 4 --repair-partial 1
run replay_iter4 --rules-module $R/rules_iter4.py --report-repair-rounds 0
run replay_iter5 --rules-module $R/rules_iter5.py --report-repair-rounds 0
run replay_iter5r --rules-module $R/rules_iter5.py --report-repair-rounds 4 --repair-partial 1
run replay_iter5_revertonly --rules-module $R/rules_iter5.py --report-repair-rounds 4 --repair-partial 0
echo ALLDONE
