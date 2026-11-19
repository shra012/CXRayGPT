#!/usr/bin/env python3
"""Experiment 5: build knowledge corpus K (DESIGN.md section 2.1) on the CPU from public sources.

Fetches (resumable; raw documents cached under ``data/exp5/corpus_K/raw/``, git-ignored):

* PMC Open Access via the Europe PMC REST API: per CheXbert label the frozen query
  ``xraybench.exp5_corpus.pmc_query`` sorted by citation count; the licence of every hit is checked
  (only ``cc by`` / ``cc0``); the first ``PMC_PER_LABEL`` new articles with full text are kept;
  abstract + body paragraphs (no tables, figures or references) of ``fullTextXML``.
* Wikipedia: the frozen titles (redirects resolved), plain-text extract of the current revision; the
  revision id and timestamp are the snapshot.
* RadLex 4.3 (local CSV): definitions of the frozen RIDs and their direct children.

Then chunks, de-duplicates and labels (``exp5_corpus``), writes ``chunks.jsonl`` (git-ignored) and the
aggregate manifest ``experiments/experiment5/corpus_K_manifest.json`` (committed; no chunk text).
No MIMIC data is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xraybench import LABELS  # noqa: E402
from xraybench import exp5_corpus as K  # noqa: E402

UA = {"User-Agent": "corpus-builder/1.0 (research; python-urllib)"}
EPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest"
WIKI = "https://en.wikipedia.org/w/api.php"


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url: str, params=None, tries: int = 6) -> bytes:
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 404:
                raise
            time.sleep(10 * (i + 1))
    raise RuntimeError(f"fetch failed after {tries} tries")


def pmc_text(xml_bytes: bytes) -> tuple:
    root = ET.fromstring(xml_bytes)
    title = " ".join("".join(t.itertext()) for t in root.iter("article-title"))[:300]
    parts = []
    for ab in root.iter("abstract"):
        parts += ["".join(p.itertext()) for p in ab.iter("p")]
    for body in root.iter("body"):
        skip = set()
        for tag in ("table-wrap", "fig", "ref-list", "supplementary-material", "disp-formula"):
            for el in body.iter(tag):
                skip.update(id(x) for x in el.iter())
        parts += ["".join(p.itertext()) for p in body.iter("p") if id(p) not in skip]
    return title, "\n".join(p for p in parts if p.strip())


def fetch_pmc(raw: Path, log) -> list:
    docs, have = [], set()
    for lab in LABELS:
        q = K.pmc_query(lab)
        res = json.loads(get(f"{EPMC}/search", {"query": q, "format": "json", "resultType": "core",
                                                 "pageSize": 100, "sort": "CITED desc"}))
        hits = res.get("resultList", {}).get("result", [])
        n_new = 0
        for h in hits:
            if n_new >= K.PMC_PER_LABEL:
                break
            pmcid, lic = h.get("pmcid"), (h.get("license") or "").lower()
            if not pmcid or pmcid in have or lic not in K.LICENCES["pmc_oa"]:
                continue
            f = raw / "pmc" / f"{pmcid}.xml"
            if not f.exists():
                try:
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(get(f"{EPMC}/{pmcid}/fullTextXML"))
                    time.sleep(0.3)
                except Exception:  # noqa: BLE001
                    continue
            try:
                title, text = pmc_text(f.read_bytes())
            except ET.ParseError:
                continue
            if len(K.normalise(text)) < 1000:
                continue
            meta = raw / "pmc" / f"{pmcid}.meta.json"
            if not meta.exists():
                meta.write_text(json.dumps({"retrieved_utc": now(), "license": lic, "citedByCount": h.get("citedByCount"),
                                            "pubYear": h.get("pubYear"), "xml_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}))
            m = json.loads(meta.read_text())
            have.add(pmcid)
            n_new += 1
            docs.append({"source": "pmc_oa", "source_id": pmcid, "url": f"https://europepmc.org/article/PMC/{pmcid}",
                         "licence": K.LICENCES["pmc_oa"][lic], "retrieved_utc": m["retrieved_utc"],
                         "source_version": f"EuropePMC fullTextXML sha256:{m['xml_sha256'][:16]}", "title": K.normalise(title),
                         "text": text, "label_query": lab})
        log[lab] = {"hit_count": res.get("hitCount"), "kept": n_new}
        print(f"  pmc {lab}: hits {res.get('hitCount')}, kept {n_new}", flush=True)
    return docs


def fetch_wiki(raw: Path) -> list:
    docs = []
    for lab in LABELS:
        for title in K.WIKI_TITLES[lab]:
            f = raw / "wiki" / (title.replace(" ", "_").replace("/", "_") + ".json")
            if not f.exists():
                d = json.loads(get(WIKI, {"action": "query", "prop": "extracts|revisions|info", "explaintext": 1,
                                          "exsectionformat": "plain", "rvprop": "ids|timestamp", "titles": title,
                                          "redirects": 1, "format": "json", "formatversion": 2}))
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"retrieved_utc": now(), "response": d}))
                time.sleep(1.0)
            j = json.loads(f.read_text())
            page = j["response"]["query"]["pages"][0]
            if page.get("missing"):
                continue
            text = page.get("extract", "")
            for cut in ("\nSee also\n", "\nReferences\n", "\nExternal links\n", "\nFurther reading\n"):
                if cut in text:
                    text = text.split(cut)[0]
            rev = page["revisions"][0]
            docs.append({"source": "wikipedia", "source_id": f"wpid{page['pageid']}",
                         "url": f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}", "licence": K.LICENCES["wikipedia"],
                         "retrieved_utc": j["retrieved_utc"], "source_version": f"revid:{rev['revid']} ts:{rev['timestamp']}",
                         "title": page["title"], "text": text, "label_query": lab})
    # one article may serve two labels (e.g. a redirect); keep the first
    seen, out = set(), []
    for d in docs:
        if d["source_id"] not in seen:
            seen.add(d["source_id"])
            out.append(d)
    return out


def fetch_radlex() -> list:
    docs, seen = [], set()
    for lab in LABELS:
        for r in K.radlex_rows(K.RADLEX_RIDS[lab]):
            if r["rid"] in seen or not r["Definitions"].strip():
                continue
            seen.add(r["rid"])
            docs.append({"source": "radlex", "source_id": r["rid"], "url": f"http://radlex.org/RID/{r['rid']}",
                         "licence": K.LICENCES["radlex"], "retrieved_utc": "2026-11-19T00:00:00Z",
                         "source_version": "RadLex 4.3 (Radlex.csv sha256:3777991e6175)", "title": r["Preferred Label"],
                         "text": f"{r['Preferred Label']}: {r['Definitions']}", "label_query": lab})
    return docs


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=REPO / "data" / "exp5" / "corpus_K")
    p.add_argument("--manifest", type=Path, default=REPO / "experiments" / "experiment5" / "corpus_K_manifest.json")
    args = p.parse_args(argv)
    raw = args.out_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    log = {}
    docs = fetch_pmc(raw, log) + fetch_wiki(raw) + fetch_radlex()
    lex = K.LabelLexicon.build()
    for d in docs:
        d["sha256_of_source_text"] = K.sha256_text(K.normalise(d["text"]))
    chunks = []
    for d in docs:
        chunks += K.make_chunks(d, lex, start_index=len(chunks))
    keep, stats = K.dedup_keep([c["text"] for c in chunks])
    chunks = [c for c, k in zip(chunks, keep) if k]
    lines = [json.dumps(c, sort_keys=True) for c in chunks]
    out = args.out_dir / "chunks.jsonl"
    out.write_text("\n".join(lines) + "\n")
    (args.out_dir / "docs.jsonl").write_text("\n".join(json.dumps({k: v for k, v in d.items() if k != "text"}, sort_keys=True)
                                                       for d in docs) + "\n")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    man = K.corpus_manifest(chunks, docs, stats, lex, sha)
    man.update({"created_utc": now(), "pmc_query_log": log, "chunks_path": str(out.relative_to(REPO))})
    args.manifest.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"documents": man["documents_by_source"], "chunks": man["chunks_by_source"], "dedup": stats,
                      "unlabelled": man["chunks_without_label"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
