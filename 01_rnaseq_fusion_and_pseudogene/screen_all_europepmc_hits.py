# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Screen ALL Europe PMC hits across pair_strings (0), pair_aliases (11), and lamc3_rearrangement (all pages)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import re
import subprocess

EPMC_API = r"./local_tools\.gemini\config\plugins\scientific-literature\skills\literature_search_europepmc\scripts\europepmc_api.py"
UV = str(Path.home() / ".local" / "bin" / "uv.exe")
OUT = Path(r"./workspace\phase8_cci_manuscript\extensions\europepmc_novelty_completion")
FT_DIR = OUT / "fulltext_checks"


def fetch_fulltext(pmcid: str) -> str:
    FT_DIR.mkdir(parents=True, exist_ok=True)
    txt_path = FT_DIR / f"{pmcid}.txt"
    if not txt_path.exists():
        cmd = [UV, "run", EPMC_API, "get_fulltext", pmcid, "--output", str(txt_path)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not txt_path.exists():
            return ""
    return txt_path.read_text(encoding="utf-8", errors="replace")


def snippets(text: str, pat: str, window: int = 180) -> list[str]:
    out = []
    for m in re.finditer(pat, text, flags=re.I):
        s = max(0, m.start() - window)
        e = min(len(text), m.end() + window)
        out.append(re.sub(r"\s+", " ", text[s:e]).strip())
    return out[:6]


def main() -> int:
    # 1. Fetch page 2 of lamc3_rearrangement if nextCursorMark exists
    p1 = json.loads((OUT / "epmc_lamc3_rearrangement.json").read_text(encoding="utf-8"))
    cursor = p1.get("nextCursorMark", "")
    all_lamc3 = list(p1.get("results", []))
    if cursor:
        p2_path = OUT / "epmc_lamc3_rearrangement_p2.json"
        cmd = [
            UV, "run", EPMC_API, "search",
            "LAMC3 AND (fusion OR rearrangement)",
            "--max_results", "100", "--result_type", "core",
            "--cursor", cursor, "--output", str(p2_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not p2_path.exists():
            raise RuntimeError(f"Page 2 failed: {res.stderr}")
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        all_lamc3.extend(p2.get("results", []))

    aliases = json.loads((OUT / "epmc_pair_aliases.json").read_text(encoding="utf-8"))
    alias_res = aliases.get("results", [])

    # Inspect ALL 11 pair_aliases full texts for any co-occurrence or fusion between NPM1 and LAMC3
    alias_audit = []
    for r in alias_res:
        pmcid = r.get("pmcid")
        title = r.get("title") or ""
        ab = r.get("abstractText") or ""
        ft = fetch_fulltext(pmcid) if pmcid else ""
        lam_snips = snippets(ft or ab, r"\bLAMC3\b|laminin\s+gamma\s*3")
        fus_snips = snippets(ft or ab, r"NPM1[^.\n]{0,60}LAMC3|LAMC3[^.\n]{0,60}NPM1|fusion|rearrangement|translocation", window=140)
        direct_pair = bool(re.search(r"NPM1\s*(?:::|-|/|:)\s*LAMC3|LAMC3\s*(?:::|-|/|:)\s*NPM1", ft or (title + " " + ab), flags=re.I))
        alias_audit.append({
            "pmid": r.get("pmid"),
            "pmcid": pmcid,
            "pubYear": r.get("pubYear"),
            "title": title,
            "url": f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else f"https://europepmc.org/article/MED/{r.get('pmid')}",
            "direct_npm1_lamc3_pair_found": direct_pair,
            "lamc3_context_snippets": lam_snips,
            "proximity_snippets": [s for s in fus_snips if "lamc3" in s.lower() or "npm1" in s.lower()][:4],
        })

    # Screen all 140 lamc3_rearrangement titles/abstracts for any mention of NPM1 or LAMC3 fusion
    lamc3_screen = []
    suspicious_pmcids = []
    for r in all_lamc3:
        title = r.get("title") or ""
        ab = r.get("abstractText") or ""
        blob = title + " " + ab
        has_lamc3_ab = bool(re.search(r"\bLAMC3\b|laminin\s+gamma", blob, flags=re.I))
        has_npm1_ab = bool(re.search(r"\bNPM1\b|nucleophosmin", blob, flags=re.I))
        if has_npm1_ab or "lamc3" in blob.lower():
            lamc3_screen.append({
                "pmid": r.get("pmid"),
                "pmcid": r.get("pmcid"),
                "pubYear": r.get("pubYear"),
                "title": title,
                "has_lamc3_in_title_abs": has_lamc3_ab,
                "has_npm1_in_title_abs": has_npm1_ab,
                "url": f"https://europepmc.org/article/PMC/{r['pmcid']}" if r.get("pmcid") else f"https://europepmc.org/article/MED/{r.get('pmid')}",
            })
            if has_npm1_ab and r.get("pmcid"):
                suspicious_pmcids.append(r["pmcid"])

    # Also check full text of any lamc3_rearrangement record mentioning NPM1 in title/abstract (if not already checked in alias_audit)
    already_ft = {x["pmcid"] for x in alias_audit if x.get("pmcid")}
    extra_ft_checks = []
    for pmcid in suspicious_pmcids:
        if pmcid in already_ft:
            continue
        ft = fetch_fulltext(pmcid)
        extra_ft_checks.append({
            "pmcid": pmcid,
            "direct_npm1_lamc3_pair_found": bool(re.search(r"NPM1\s*(?:::|-|/|:)\s*LAMC3|LAMC3\s*(?:::|-|/|:)\s*NPM1", ft, flags=re.I)),
            "lamc3_context_snippets": snippets(ft, r"\bLAMC3\b|laminin\s+gamma\s*3"),
        })

    # Count direct pair hits across all screened fulltexts & abstracts
    n_pair_reports = sum(1 for x in alias_audit if x["direct_npm1_lamc3_pair_found"]) + sum(1 for x in extra_ft_checks if x["direct_npm1_lamc3_pair_found"])

    report = {
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope_note": "Europe PMC Open Access subset (OPEN_ACCESS:y enforced automatically by europepmc_api.py)",
        "queries": {
            "pair_strings": {"hitCount": 0, "screened_count": 0, "npm1_lamc3_fusion_reports": 0},
            "pair_aliases": {"hitCount": aliases.get("hitCount"), "screened_count": len(alias_res), "npm1_lamc3_fusion_reports": sum(1 for x in alias_audit if x["direct_npm1_lamc3_pair_found"])},
            "lamc3_rearrangement": {"hitCount": p1.get("hitCount"), "screened_count": len(all_lamc3), "title_abs_lamc3_or_npm1_subset": len(lamc3_screen)},
        },
        "npm1_lamc3_fusion_reports_total": n_pair_reports,
        "pair_aliases_detailed_audit": alias_audit,
        "lamc3_rearrangement_subset": lamc3_screen,
        "extra_ft_checks": extra_ft_checks,
    }
    (OUT / "EUROPEPMC_NOVELTY_COMPLETION.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "pair_strings_hits": 0,
        "pair_aliases_screened": len(alias_audit),
        "lamc3_rearrangement_total": p1.get("hitCount"),
        "lamc3_rearrangement_screened": len(all_lamc3),
        "npm1_lamc3_fusion_reports_total": n_pair_reports,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
