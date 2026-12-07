#!/usr/bin/env python3
"""Pillar 3: Exact Two-Sided Fisher Co-Medication & Sequential-Switch Forensics.

Evaluates strictly disjoint MS-restricted arms (DMT + Co-Reported Agent vs
DMT WITHOUT Co-Reported Agent) across both all_reports AND serious_only (serious:1)
for Ocrelizumab, Ofatumumab, Rituximab, Cladribine, and Fingolimod.

Co-reported exposure classes:
  1. Natalizumab (carry-over PML & JC-virus surveillance signature)
  2. Systemic Corticosteroids (acute relapse pulse therapy / protopathic confounding)
  3. Immunoglobulin Replacement (IVIG/SCIG humoral immunodeficiency marker)
  4. Anti-Herpetic Antivirals (Acyclovir / Valacyclovir)
  5. S1P Modulators (Fingolimod / Siponimod / Ozanimod / Ponesimod sequential switch;
     evaluated for anti-CD20 and cladribine index cohorts only)

Important methodological caveat: OpenFDA FAERS reports do not systematically capture
treatment initiation, discontinuation, or washout timestamps; co-reported drugs reflect
documented concomitant exposure, sequential switch/carry-over, or therapeutic/protopathic
co-prescription and cannot establish temporal directionality or causality.

Output:
  - faers_ms_ddi_switch_results.csv
"""

from __future__ import annotations

import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from faers_ms_dmt_analysis import (
    BASE_URL,
    DRUG_BY_ID,
    ENDPOINTS,
    MS_CLAUSE,
    apply_bh_fdr_by_group,
    compute_disproportionality,
    get_max_receivedate,
)
from openfda_client import (
    extract_validated_openfda_total,
    fetch_openfda_json,
    is_validated_openfda_not_found,
)

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "openfda"

INDEX_DRUGS = ["ocrelizumab", "ofatumumab", "rituximab", "cladribine", "fingolimod"]
EP_BY_ID = {e["endpoint_id"]: e for e in ENDPOINTS}

COMED_SPECS: list[dict[str, Any]] = [
    {
        "comed_id": "natalizumab",
        "comed_label": "Natalizumab (Tysabri / Tyruko)",
        "clinical_hypothesis": "Carry-over PML / sequential switch surveillance",
        "clause": '(patient.drug.openfda.generic_name:"NATALIZUMAB" OR patient.drug.medicinalproduct:"TYSABRI" OR patient.drug.medicinalproduct:"TYRUKO" OR patient.drug.medicinalproduct:"NATALIZUMAB")',
        "exclude_index_drugs": {"natalizumab"},
        "endpoints": ["pml", "serious_respiratory_sepsis", "fatal_outcome"],
    },
    {
        "comed_id": "systemic_corticosteroids",
        "comed_label": "Systemic Corticosteroids (Methylprednisolone / Prednisone / Prednisolone)",
        "clinical_hypothesis": "Acute relapse pulse immunosuppression / protopathic confounding",
        "clause": '(patient.drug.openfda.generic_name:"METHYLPREDNISOLONE" OR patient.drug.openfda.generic_name:"PREDNISONE" OR patient.drug.openfda.generic_name:"PREDNISOLONE" OR patient.drug.medicinalproduct:"METHYLPREDNISOLONE" OR patient.drug.medicinalproduct:"SOLU-MEDROL" OR patient.drug.medicinalproduct:"SOLUMEDROL" OR patient.drug.medicinalproduct:"PREDNISONE" OR patient.drug.medicinalproduct:"PREDNISOLONE")',
        "exclude_index_drugs": set(),
        "endpoints": ["serious_respiratory_sepsis", "herpes_zoster", "neutropenia", "immune_colitis_ibd", "fatal_outcome"],
    },
    {
        "comed_id": "immunoglobulin_ivig",
        "comed_label": "Immunoglobulin Replacement (IVIG / SCIG)",
        "clinical_hypothesis": "Clinically significant humoral immunodeficiency / replacement marker",
        "clause": '(patient.drug.openfda.generic_name:"IMMUNE GLOBULIN" OR patient.drug.medicinalproduct:"IMMUNE GLOBULIN" OR patient.drug.medicinalproduct:"IMMUNOGLOBULIN" OR patient.drug.medicinalproduct:"GAMMAGARD" OR patient.drug.medicinalproduct:"PRIVIGEN" OR patient.drug.medicinalproduct:"GAMUNEX" OR patient.drug.medicinalproduct:"OCTAGAM" OR patient.drug.medicinalproduct:"PANZYGA" OR patient.drug.medicinalproduct:"HIZENTRA" OR patient.drug.medicinalproduct:"CUVITRU" OR patient.drug.medicinalproduct:"HYQVIA")',
        "exclude_index_drugs": set(),
        "endpoints": ["hypogammaglobulinemia", "serious_respiratory_sepsis", "neutropenia", "fatal_outcome"],
    },
    {
        "comed_id": "antivirals_vzv",
        "comed_label": "Anti-Herpetic Antivirals (Acyclovir / Valacyclovir)",
        "clinical_hypothesis": "VZV treatment / prophylaxis co-reporting marker",
        "clause": '(patient.drug.openfda.generic_name:"ACYCLOVIR" OR patient.drug.openfda.generic_name:"VALACYCLOVIR" OR patient.drug.medicinalproduct:"ACYCLOVIR" OR patient.drug.medicinalproduct:"ACICLOVIR" OR patient.drug.medicinalproduct:"VALACYCLOVIR" OR patient.drug.medicinalproduct:"VALACICLOVIR" OR patient.drug.medicinalproduct:"VALTREX" OR patient.drug.medicinalproduct:"ZOVIRAX")',
        "exclude_index_drugs": set(),
        "endpoints": ["herpes_zoster", "serious_respiratory_sepsis"],
    },
    {
        "comed_id": "s1p_modulators",
        "comed_label": "S1P Modulators (Fingolimod / Siponimod / Ozanimod / Ponesimod)",
        "clinical_hypothesis": "Prior/sequential S1P switch co-reporting (lymphopenia / PML / VZV)",
        "clause": '(patient.drug.openfda.generic_name:"FINGOLIMOD" OR patient.drug.openfda.generic_name:"SIPONIMOD" OR patient.drug.openfda.generic_name:"OZANIMOD" OR patient.drug.openfda.generic_name:"PONESIMOD" OR patient.drug.medicinalproduct:"GILENYA" OR patient.drug.medicinalproduct:"FINGOLIMOD" OR patient.drug.medicinalproduct:"MAYZENT" OR patient.drug.medicinalproduct:"ZEPOSIA" OR patient.drug.medicinalproduct:"PONVORY")',
        "exclude_index_drugs": {"fingolimod"},
        "endpoints": ["pml", "lymphopenia", "herpes_zoster", "serious_respiratory_sepsis"],
    },
]

TEMPORAL_CAVEAT = (
    "FAERS lacks systematic drug-start, discontinuation, and washout timestamps; "
    "co-reporting reflects concomitant exposure, sequential switch/carry-over, or "
    "therapeutic/protopathic co-prescription and cannot establish temporal directionality."
)


def query_count_strict(search: str) -> int:
    q = urllib.parse.quote(search, safe=':+"()[]').replace("%20", "+")
    url = f"{BASE_URL}?search={q}&limit=1"
    payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
    if isinstance(payload, dict) and "error" in payload:
        if is_validated_openfda_not_found(payload["error"]):
            return 0
        raise RuntimeError(f"OpenFDA non-NOT_FOUND API error in DDI query: {payload['error']}")
    total, _ = extract_validated_openfda_total(payload, context=search)
    return total


def main() -> None:
    print("[Pillar 3] Running MS Co-Medication & Sequential-Switch Forensics (All Reports + serious:1)...")
    max_rec_iso, _, last_updated = get_max_receivedate()

    # Pre-fetch base index drug counts & endpoint counts inside MS (all_reports & serious_only)
    needed_eps = sorted({ep for cs in COMED_SPECS for ep in cs["endpoints"]})
    base_totals: dict[tuple[str, str], int] = {}
    base_ep: dict[tuple[str, str, str], int] = {}

    for did in INDEX_DRUGS:
        u = DRUG_BY_ID[did]["union_clause"]
        for sev in ("all_reports", "serious_only"):
            sc = " AND serious:1" if sev == "serious_only" else ""
            base_totals[(did, sev)] = query_count_strict(f"{MS_CLAUSE} AND {u}{sc}")
            for eid in needed_eps:
                base_ep[(did, sev, eid)] = query_count_strict(f"{MS_CLAUSE} AND {u}{sc} AND {EP_BY_ID[eid]['clause']}")

    rows: list[dict[str, Any]] = []
    for cs in COMED_SPECS:
        cid = cs["comed_id"]
        cclause = cs["clause"]
        for did in INDEX_DRUGS:
            if did in cs["exclude_index_drugs"]:
                continue
            dspec = DRUG_BY_ID[did]
            u = dspec["union_clause"]
            for sev in ("all_reports", "serious_only"):
                sc = " AND serious:1" if sev == "serious_only" else ""
                n_tot = base_totals[(did, sev)]
                n_with = query_count_strict(f"{MS_CLAUSE} AND {u} AND {cclause}{sc}")
                n_without = n_tot - n_with
                if n_without < 0:
                    raise RuntimeError(f"Negative disjoint count for {did}+{cid} ({sev}): tot={n_tot}, with={n_with}")

                for eid in cs["endpoints"]:
                    ep = EP_BY_ID[eid]
                    ev_tot = base_ep[(did, sev, eid)]
                    if n_with == 0:
                        a = 0
                    else:
                        a = query_count_strict(f"{MS_CLAUSE} AND {u} AND {cclause}{sc} AND {ep['clause']}")
                    b = n_with - a
                    c = ev_tot - a
                    d_cell = n_without - c
                    if min(a, b, c, d_cell) < 0:
                        raise RuntimeError(
                            f"Negative DDI 2x2 cell for {did}+{cid}/{eid} ({sev}): a={a}, b={b}, c={c}, d={d_cell}"
                        )
                    st = compute_disproportionality(a, b, c, d_cell)
                    rows.append(
                        {
                            "analysis_family": f"ms_ddi_{sev}",
                            "severity_filter": sev,
                            "index_drug_id": did,
                            "index_drug": dspec["drug_name"],
                            "comed_id": cid,
                            "comed_label": cs["comed_label"],
                            "clinical_hypothesis": cs["clinical_hypothesis"],
                            "endpoint_id": eid,
                            "endpoint_label": ep["endpoint_label"],
                            "openfda_last_updated": last_updated,
                            "max_receivedate": max_rec_iso,
                            "temporal_caveat": TEMPORAL_CAVEAT,
                            **st,
                        }
                    )

    df = pd.DataFrame(rows)
    df = apply_bh_fdr_by_group(df, ["analysis_family"])
    df.to_csv(ROOT / "faers_ms_ddi_switch_results.csv", index=False)
    print(f"[Pillar 3] Saved faers_ms_ddi_switch_results.csv ({len(df)} rows)\n")

    sub = df[df["severity_filter"] == "serious_only"].sort_values("ror", ascending=False)
    cols = ["index_drug", "comed_id", "endpoint_id", "a_case_events", "case_n", "c_comp_events", "comp_n", "ror", "ror_ci_lo", "ror_ci_hi", "fisher_p_display", "q_bh_display"]
    pd.set_option("display.max_rows", 120)
    pd.set_option("display.max_columns", 16)
    pd.set_option("display.width", 220)
    print("=== Top MS serious:1 Co-Medication & Switch Signals ===")
    print(sub[cols].head(30).to_string(index=False))


if __name__ == "__main__":
    main()
