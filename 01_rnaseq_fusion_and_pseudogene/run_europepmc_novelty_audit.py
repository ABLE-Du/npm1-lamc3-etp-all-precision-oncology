# De-identified public-release copy for npm1-lamc3-etp-all-precision-oncology.
# Local absolute paths and case identifiers were replaced with portable relative
# defaults (./workspace, ./clinical_data_restricted, SCH-ETP-01). Configure paths for local execution.

"""Run and audit all 3 Europe PMC open-access novelty queries cleanly via europepmc_api.py."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import subprocess

EPMC_API = r"./local_tools\.gemini\config\plugins\scientific-literature\skills\literature_search_europepmc\scripts\europepmc_api.py"
UV = str(Path.home() / ".local" / "bin" / "uv.exe")
OUT = Path(r"./workspace\phase8_cci_manuscript\extensions\europepmc_novelty_completion")

QUERIES = [
    (
        "pair_strings",
        '"NPM1-LAMC3" OR "LAMC3-NPM1" OR "NPM1::LAMC3" OR "LAMC3::NPM1"',
        OUT / "epmc_pair_strings.json",
    ),
    (
        "pair_aliases",
        '(NPM1 OR NPM OR nucleophosmin OR B23) AND (LAMC3 OR "laminin gamma 3")',
        OUT / "epmc_pair_aliases.json",
    ),
    (
        "lamc3_rearrangement",
        "LAMC3 AND (fusion OR rearrangement)",
        OUT / "epmc_lamc3_rearrangement.json",
    ),
]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {"run_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "queries": {}}
    for key, q, fpath in QUERIES:
        cmd = [UV, "run", EPMC_API, "search", q, "--max_results", "100", "--result_type", "core", "--output", str(fpath)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not fpath.exists():
            raise RuntimeError(f"Query {key} failed rc={res.returncode}: {res.stderr}\n{res.stdout}")
        data = json.loads(fpath.read_text(encoding="utf-8"))
        results = data.get("results", [])
        slim = []
        for r in results:
            slim.append({
                "pmid": r.get("pmid"),
                "pmcid": r.get("pmcid"),
                "doi": r.get("doi"),
                "pubYear": r.get("pubYear"),
                "journalTitle": (r.get("journalInfo") or {}).get("journal", {}).get("medlineAbbreviation") or r.get("journalTitle"),
                "title": r.get("title"),
                "abstractText": r.get("abstractText") or "",
                "url": f"https://europepmc.org/article/PMC/{r['pmcid']}" if r.get("pmcid") else f"https://europepmc.org/article/MED/{r.get('pmid')}",
            })
        summary["queries"][key] = {
            "query": q + " AND OPEN_ACCESS:y",
            "hitCount": data.get("hitCount", len(results)),
            "returned_count": len(results),
            "nextCursorMark": data.get("nextCursorMark", ""),
            "records_preview": [
                {"pmid": x["pmid"], "pmcid": x["pmcid"], "pubYear": x["pubYear"], "title": x["title"], "url": x["url"]}
                for x in slim
            ],
        }
        print(f"{key}: hitCount={data.get('hitCount')} returned={len(results)}")
    (OUT / "epmc_audit_raw_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
