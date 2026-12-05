"""Capture paper screenshots of the running demo (demo/app.py on 127.0.0.1:7860) with Playwright.

Usage: <python with playwright> demo/screenshots.py --out paper/figures/demo
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

LABELS = ("Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Enlarged Cardiomediastinum", "Fracture",
          "Lung Lesion", "Lung Opacity", "No Finding", "Pleural Effusion", "Pleural Other", "Pneumonia",
          "Pneumothorax", "Support Devices")

URL = "http://127.0.0.1:7860"


def wait_server(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(URL, timeout=5)
            return
        except Exception:
            time.sleep(5)
    raise SystemExit("demo server did not come up")


def pick_example(page, label):
    page.get_by_label("Public example (IU X-ray)").click()
    page.get_by_role("option", name=label).click()
    page.wait_for_timeout(2500)


def textbox(page, label):
    return page.get_by_label(label)


def wait_filled(page, label, timeout_s=300, previous=None):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        v = textbox(page, label).input_value()
        if v.strip() and v != previous:
            return v
        page.wait_for_timeout(1000)
    raise SystemExit(f"{label} not filled")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only-injection", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wait_server()
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport={"width": 1600, "height": 860}, device_scale_factor=2)
        page.goto(URL)
        page.wait_for_timeout(3000)
        prev = None
        for label, name in (("IU 2 (cardiomegaly)", "report_cardiomegaly"), ("IU 73 (pleural effusion)", "report_effusion"),
                            ("IU 1 (normal)", "report_normal")) if not a.only_injection else ():
            pick_example(page, label)
            page.get_by_role("button", name="Analyse").click()
            prev = wait_filled(page, "Generated report (G-ENC, greedy)", previous=prev)
            page.wait_for_selector(".band", timeout=300_000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(a.out / f"{name}.png"), full_page=True)
            print("saved", name, flush=True)
        # label-injection tests on the same image: (a) false findings on a normal study, (b) "No Finding" only
        # on an abnormal study (the prompt-copying direction of Experiment 3)
        for ex_label, drop, add, name in (("IU 1 (normal)", None, ("Pleural Effusion", "Cardiomegaly"), "inject_false_on_normal"),
                                          ("IU 73 (pleural effusion)", "all", ("No Finding",), "inject_normal_on_effusion")):
            page.get_by_role("tab", name="Report").click()
            pick_example(page, ex_label)
            page.get_by_role("button", name="Analyse").click()
            prev = wait_filled(page, "Generated report (G-ENC, greedy)", previous=prev)
            page.wait_for_selector(".band", timeout=300_000)
            page.get_by_role("tab", name="Label-injection test").click()
            page.wait_for_timeout(1000)
            for lab in LABELS:
                cb = page.get_by_label(lab, exact=True)
                if cb.is_checked() and (drop == "all" or lab == "No Finding"):
                    cb.uncheck()
            for lab in add:
                page.get_by_label(lab, exact=True).check()
            old = page.get_by_label("Report with edited labels").input_value()
            page.get_by_role("button", name="Regenerate with these labels").click()
            wait_filled(page, "Report with edited labels", previous=old)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(a.out / f"{name}.png"), full_page=True)
            print("saved", name, flush=True)
        b.close()


if __name__ == "__main__":
    main()
