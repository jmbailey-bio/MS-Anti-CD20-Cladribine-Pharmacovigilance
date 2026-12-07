#!/usr/bin/env python3
"""Pillar 2: MS-Indication-Stratified Real-World OpenFDA FAERS Surveillance.

Audits 7 high-efficacy MS disease-modifying therapies (ocrelizumab, ofatumumab,
ublituximab, rituximab, cladribine, natalizumab, fingolimod) across 14 prespecified
MedDRA safety endpoints using union generic + brand/medicinalproduct matching.

Analysis strata (ALL evaluated under both all_reports AND serious:1 sensitivity):
  1. MS-Restricted vs Rest-of-MS FAERS Background (7 DMTs x 14/13 endpoints)
  2. Strictly Disjoint MS Head-to-Head Pairs (8 pairs x 14/13 endpoints, 100% complete):
       Ocrelizumab vs Ofatumumab, Ocrelizumab vs Ublituximab,
       Ocrelizumab vs Rituximab, Ofatumumab vs Ublituximab,
       Ocrelizumab vs Cladribine, Ofatumumab vs Cladribine,
       Ocrelizumab vs Natalizumab, Cladribine vs Fingolimod
  3. Same-Drug Indication Shift (strictly disjoint):
       Rituximab MS-only vs Rituximab Lymphoma/CLL (Broad)
       Rituximab MS-only vs Rituximab Rheumatoid Arthritis-only
  4. Global All-Indications Benchmark (7 DMTs x 14/13 endpoints)
  5. Prespecified Sensitivity Analyses:
       - Female-only (patient.patientsex:2, serious:1) Ocrelizumab Breast Cancer (Global vs MS)
       - Single-PT IMMUNE-MEDIATED ENTEROCOLITIS across all 7 MS DMTs (all_reports & serious:1)
  6. Annual MS Reporting Velocity (2018 through dynamic snapshot max receivedate) +
     matched partial-year comparison + post-US-approval windows + Consumer vs HCP reporter mix.

Outputs:
  - faers_ms_cohort_counts.csv
  - faers_ms_disproportionality_results.csv
  - faers_ms_temporal_velocity.csv
"""

from __future__ import annotations

import math
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from openfda_client import (
    exact_fisher_with_log10p,
    extract_validated_openfda_total,
    fetch_openfda_json,
    haldane_or_ci95,
    is_validated_openfda_not_found,
)

MONTH_ABBR = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "openfda"
BASE_URL = "https://api.fda.gov/drug/event.json"

MS_CLAUSE = '(patient.drug.drugindication:"MULTIPLE SCLEROSIS" OR patient.drug.drugindication:"CLINICALLY ISOLATED SYNDROME")'
LYMPHOMA_CLL_CLAUSE = '(patient.drug.drugindication:"LYMPHOMA" OR patient.drug.drugindication:"CHRONIC LYMPHOCYTIC LEUKAEMIA" OR patient.drug.drugindication:"CHRONIC LYMPHOCYTIC LEUKEMIA")'
RA_CLAUSE = 'patient.drug.drugindication:"RHEUMATOID ARTHRITIS"'
CONSUMER_CLAUSE = 'primarysource.qualification:5'
HCP_CLAUSE = '(primarysource.qualification:1 OR primarysource.qualification:2 OR primarysource.qualification:3)'
IME_EXACT_CLAUSE = 'patient.reaction.reactionmeddrapt.exact:"IMMUNE-MEDIATED ENTEROCOLITIS"'

DRUG_SPECS: list[dict[str, str]] = [
    {
        "drug_id": "ocrelizumab",
        "drug_name": "Ocrelizumab",
        "brand_label": "Ocrevus / Ocrevus Zunovo",
        "drug_class": "Anti-CD20 (IV/SC)",
        "fda_ms_approval": "2017-03-28",
        "fda_approval_note": "Ocrevus IV 2017-03-28; Ocrevus Zunovo SC 2024-09-13",
        "generic_clause": 'patient.drug.openfda.generic_name:"OCRELIZUMAB"',
        "union_clause": '(patient.drug.openfda.generic_name:"OCRELIZUMAB" OR patient.drug.medicinalproduct:"OCREVUS" OR patient.drug.medicinalproduct:"OCRELIZUMAB")',
    },
    {
        "drug_id": "ofatumumab",
        "drug_name": "Ofatumumab",
        "brand_label": "Kesimpta (MS) / Arzerra (CLL)",
        "drug_class": "Anti-CD20 (SC)",
        "fda_ms_approval": "2020-08-20",
        "fda_approval_note": "Kesimpta MS 2020-08-20 (Arzerra CLL 2009-10-26)",
        "generic_clause": 'patient.drug.openfda.generic_name:"OFATUMUMAB"',
        "union_clause": '(patient.drug.openfda.generic_name:"OFATUMUMAB" OR patient.drug.medicinalproduct:"KESIMPTA" OR patient.drug.medicinalproduct:"ARZERRA" OR patient.drug.medicinalproduct:"OFATUMUMAB")',
    },
    {
        "drug_id": "ublituximab",
        "drug_name": "Ublituximab",
        "brand_label": "Briumvi",
        "drug_class": "Anti-CD20 (IV, glycoengineered)",
        "fda_ms_approval": "2022-12-28",
        "fda_approval_note": "Briumvi IV 2022-12-28",
        "generic_clause": 'patient.drug.openfda.generic_name:"UBLITUXIMAB"',
        "union_clause": '(patient.drug.openfda.generic_name:"UBLITUXIMAB" OR patient.drug.medicinalproduct:"BRIUMVI" OR patient.drug.medicinalproduct:"UBLITUXIMAB")',
    },
    {
        "drug_id": "rituximab",
        "drug_name": "Rituximab",
        "brand_label": "Rituxan / MabThera / Biosimilars",
        "drug_class": "Anti-CD20 (IV, off-label MS)",
        "fda_ms_approval": "1997-11-26",
        "fda_approval_note": "Off-label in MS (NHL 1997-11-26; RA 2006-02-28)",
        "generic_clause": 'patient.drug.openfda.generic_name:"RITUXIMAB"',
        "union_clause": '(patient.drug.openfda.generic_name:"RITUXIMAB" OR patient.drug.medicinalproduct:"RITUXAN" OR patient.drug.medicinalproduct:"MABTHERA" OR patient.drug.medicinalproduct:"TRUXIMA" OR patient.drug.medicinalproduct:"RUXIENCE" OR patient.drug.medicinalproduct:"RIABNI" OR patient.drug.medicinalproduct:"RITUXIMAB")',
    },
    {
        "drug_id": "cladribine",
        "drug_name": "Cladribine",
        "brand_label": "Mavenclad (MS) / Leustatin (HCL)",
        "drug_class": "Oral IRT",
        "fda_ms_approval": "2019-03-29",
        "fda_approval_note": "Mavenclad MS 2019-03-29 (Leustatin IV HCL 1993-02-26)",
        "generic_clause": 'patient.drug.openfda.generic_name:"CLADRIBINE"',
        "union_clause": '(patient.drug.openfda.generic_name:"CLADRIBINE" OR patient.drug.medicinalproduct:"MAVENCLAD" OR patient.drug.medicinalproduct:"LEUSTATIN" OR patient.drug.medicinalproduct:"CLADRIBINE")',
    },
    {
        "drug_id": "natalizumab",
        "drug_name": "Natalizumab",
        "brand_label": "Tysabri / Tyruko",
        "drug_class": "Anti-alpha4-integrin (PML control)",
        "fda_ms_approval": "2004-11-23",
        "fda_approval_note": "Tysabri 2004-11-23 (reintroduced TOUCH 2006-06-05)",
        "generic_clause": 'patient.drug.openfda.generic_name:"NATALIZUMAB"',
        "union_clause": '(patient.drug.openfda.generic_name:"NATALIZUMAB" OR patient.drug.medicinalproduct:"TYSABRI" OR patient.drug.medicinalproduct:"TYRUKO" OR patient.drug.medicinalproduct:"NATALIZUMAB")',
    },
    {
        "drug_id": "fingolimod",
        "drug_name": "Fingolimod",
        "brand_label": "Gilenya",
        "drug_class": "S1P modulator (benchmark)",
        "fda_ms_approval": "2010-09-21",
        "fda_approval_note": "Gilenya 2010-09-21",
        "generic_clause": 'patient.drug.openfda.generic_name:"FINGOLIMOD"',
        "union_clause": '(patient.drug.openfda.generic_name:"FINGOLIMOD" OR patient.drug.medicinalproduct:"GILENYA" OR patient.drug.medicinalproduct:"FINGOLIMOD")',
    },
]

DRUG_BY_ID = {d["drug_id"]: d for d in DRUG_SPECS}


def _pt_or(pts: list[str]) -> str:
    inner = " OR ".join(f'patient.reaction.reactionmeddrapt.exact:"{pt}"' for pt in pts)
    return f"({inner})" if len(pts) > 1 else inner


ENDPOINTS: list[dict[str, str]] = [
    {
        "endpoint_id": "pml",
        "endpoint_label": "Progressive multifocal leukoencephalopathy (PML)",
        "short_label": "PML",
        "clause": _pt_or(["PROGRESSIVE MULTIFOCAL LEUKOENCEPHALOPATHY"]),
    },
    {
        "endpoint_id": "hypogammaglobulinemia",
        "endpoint_label": "Hypogammaglobulinemia / Immunoglobulins decreased",
        "short_label": "Hypogammaglobulinemia",
        "clause": _pt_or(
            [
                "HYPOGAMMAGLOBULINAEMIA",
                "IMMUNOGLOBULINS DECREASED",
                "BLOOD IMMUNOGLOBULIN G DECREASED",
                "BLOOD IMMUNOGLOBULIN M DECREASED",
                "BLOOD IMMUNOGLOBULIN A DECREASED",
            ]
        ),
    },
    {
        "endpoint_id": "serious_respiratory_sepsis",
        "endpoint_label": "Serious Lower Respiratory / COVID-19 Pneumonia & Sepsis",
        "short_label": "Pneumonia / Sepsis",
        "clause": _pt_or(
            [
                "PNEUMONIA",
                "COVID-19 PNEUMONIA",
                "LOWER RESPIRATORY TRACT INFECTION",
                "SEPSIS",
                "SEPTIC SHOCK",
                "UROSEPSIS",
            ]
        ),
    },
    {
        "endpoint_id": "herpes_zoster",
        "endpoint_label": "Herpes Zoster / Varicella-Zoster Reactivation",
        "short_label": "Herpes Zoster",
        "clause": _pt_or(
            [
                "HERPES ZOSTER",
                "OPHTHALMIC HERPES ZOSTER",
                "HERPES ZOSTER DISSEMINATED",
                "HERPES ZOSTER MENINGITIS",
                "VARICELLA",
            ]
        ),
    },
    {
        "endpoint_id": "neutropenia",
        "endpoint_label": "Neutropenia / Febrile Neutropenia / Agranulocytosis",
        "short_label": "Neutropenia",
        "clause": _pt_or(
            [
                "NEUTROPENIA",
                "FEBRILE NEUTROPENIA",
                "NEUTROPHIL COUNT DECREASED",
                "AGRANULOCYTOSIS",
            ]
        ),
    },
    {
        "endpoint_id": "lymphopenia",
        "endpoint_label": "Lymphopenia / Lymphocyte Count Decreased",
        "short_label": "Lymphopenia",
        "clause": _pt_or(["LYMPHOPENIA", "LYMPHOCYTE COUNT DECREASED"]),
    },
    {
        "endpoint_id": "immune_colitis_ibd",
        "endpoint_label": "Immune-Mediated Colitis / Inflammatory Bowel Disease",
        "short_label": "Immune Colitis / IBD",
        "clause": _pt_or(
            [
                "COLITIS",
                "COLITIS ULCERATIVE",
                "COLITIS MICROSCOPIC",
                "IMMUNE-MEDIATED ENTEROCOLITIS",
                "CROHN'S DISEASE",
                "INFLAMMATORY BOWEL DISEASE",
            ]
        ),
    },
    {
        "endpoint_id": "breast_cancer",
        "endpoint_label": "Breast Cancer / Breast Malignancy",
        "short_label": "Breast Malignancy",
        "clause": _pt_or(
            [
                "BREAST CANCER",
                "BREAST CANCER FEMALE",
                "BREAST CANCER METASTATIC",
                "INVASIVE DUCTAL BREAST CARCINOMA",
                "INVASIVE BREAST CARCINOMA",
                "INVASIVE LOBULAR BREAST CARCINOMA",
                "BREAST CANCER IN SITU",
            ]
        ),
    },
    {
        "endpoint_id": "skin_malignancy",
        "endpoint_label": "Non-Melanoma Skin Malignancy (BCC / SCC / Skin Cancer)",
        "short_label": "Skin Malignancy",
        "clause": _pt_or(["BASAL CELL CARCINOMA", "SQUAMOUS CELL CARCINOMA OF SKIN", "SKIN CANCER"]),
    },
    {
        "endpoint_id": "hbv_reactivation",
        "endpoint_label": "Hepatitis B Reactivation / Infection",
        "short_label": "Hepatitis B",
        "clause": _pt_or(["HEPATITIS B REACTIVATION", "HEPATITIS B"]),
    },
    {
        "endpoint_id": "infusion_injection_anaphylaxis",
        "endpoint_label": "Infusion / Injection Systemic Reaction & Anaphylaxis",
        "short_label": "Infusion / Anaphylaxis",
        "clause": _pt_or(
            [
                "INFUSION RELATED REACTION",
                "ANAPHYLACTIC REACTION",
                "ANAPHYLACTIC SHOCK",
                "INJECTION RELATED REACTION",
                "CYTOKINE RELEASE SYNDROME",
            ]
        ),
    },
    {
        "endpoint_id": "bradycardia_macular_edema",
        "endpoint_label": "Bradycardia / AV Block & Macular Edema (S1P Control)",
        "short_label": "Bradycardia / Macular Edema",
        "clause": _pt_or(
            [
                "BRADYCARDIA",
                "SINUS BRADYCARDIA",
                "ATRIOVENTRICULAR BLOCK",
                "ATRIOVENTRICULAR BLOCK FIRST DEGREE",
                "ATRIOVENTRICULAR BLOCK SECOND DEGREE",
                "ATRIOVENTRICULAR BLOCK COMPLETE",
                "MACULAR OEDEMA",
            ]
        ),
    },
    {
        "endpoint_id": "fatal_outcome",
        "endpoint_label": "Fatal Outcome (seriousnessdeath:1)",
        "short_label": "Fatal Outcome",
        "clause": "seriousnessdeath:1",
    },
    {
        "endpoint_id": "serious_outcome",
        "endpoint_label": "Serious Report Outcome (serious:1)",
        "short_label": "Serious Outcome",
        "clause": "serious:1",
    },
]

H2H_PAIRS: list[tuple[str, str]] = [
    ("ocrelizumab", "ofatumumab"),
    ("ocrelizumab", "ublituximab"),
    ("ocrelizumab", "rituximab"),
    ("ofatumumab", "ublituximab"),
    ("ocrelizumab", "cladribine"),
    ("ofatumumab", "cladribine"),
    ("ocrelizumab", "natalizumab"),
    ("cladribine", "fingolimod"),
]


def query_faers_count(search: str | None = None) -> tuple[int, str]:
    """Query OpenFDA event count enforcing strict validated NOT_FOUND -> 0 vs RuntimeError.

    Strictly validates that any non-NOT_FOUND payload contains an integer `meta.results.total >= 0`.
    """
    if search:
        q = urllib.parse.quote(search, safe=':+"()[]').replace("%20", "+")
        url = f"{BASE_URL}?search={q}&limit=1"
    else:
        url = f"{BASE_URL}?limit=1"

    payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
    if isinstance(payload, dict) and "error" in payload:
        if is_validated_openfda_not_found(payload["error"]):
            return 0, ""
        raise RuntimeError(f"Unexpected OpenFDA error payload (non-NOT_FOUND): {payload['error']}")
    return extract_validated_openfda_total(payload, context=search or "ALL")


def get_max_receivedate() -> tuple[str, str, str]:
    """Dynamically retrieve the latest OpenFDA receivedate via `sort=receivedate:desc&limit=1`."""
    url = f"{BASE_URL}?sort=receivedate:desc&limit=1"
    payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
    if not isinstance(payload, dict) or ("error" in payload):
        raise RuntimeError(f"Failed to retrieve max receivedate: {payload}")
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        raise RuntimeError("No records returned from OpenFDA sort=receivedate:desc&limit=1.")
    raw = str(results[0].get("receivedate", "")).strip()
    if len(raw) != 8 or not raw.isdigit():
        raise RuntimeError(f"Invalid receivedate format from OpenFDA: {raw!r}")
    iso = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    last_upd = str(payload.get("meta", {}).get("last_updated", ""))
    return iso, raw, last_upd


def compute_disproportionality(a: int, b: int, c: int, d: int) -> dict[str, Any]:
    if min(a, b, c, d) < 0:
        raise RuntimeError(f"Negative 2x2 contingency cell encountered: a={a}, b={b}, c={c}, d={d}")
    ror, ror_lo, ror_hi = haldane_or_ci95(a, b, c, d)

    # PRR + 95% CI (with 0.5 continuity correction only when needed)
    aa, bb, cc, dd = float(a), float(b), float(c), float(d)
    if 0.0 in (aa, bb, cc, dd):
        aa += 0.5
        bb += 0.5
        cc += 0.5
        dd += 0.5
    p1 = aa / (aa + bb)
    p0 = cc / (cc + dd)
    prr = p1 / p0
    se_prr = math.sqrt(max(0.0, (1.0 / aa) - (1.0 / (aa + bb)) + (1.0 / cc) - (1.0 / (cc + dd))))
    prr_lo = math.exp(math.log(prr) - 1.959963984540054 * se_prr)
    prr_hi = math.exp(math.log(prr) + 1.959963984540054 * se_prr)

    # WHO-UMC Empirical Bayes Information Component (Norén et al. 2013)
    n_tot = float(a + b + c + d)
    expected = ((a + b) * (a + c)) / n_tot if n_tot > 0 else 0.0
    ic = math.log2((a + 0.5) / (expected + 0.5))
    ic025 = ic - 3.3 * ((a + 0.5) ** -0.5) - 2.0 * ((a + 0.5) ** -1.5)

    p_val, neg_log10_p, p_disp = exact_fisher_with_log10p(a, b, c, d)
    return {
        "a_case_events": a,
        "b_case_non_events": b,
        "c_comp_events": c,
        "d_comp_non_events": d,
        "case_n": a + b,
        "comp_n": c + d,
        "case_pct": round(a / (a + b) * 100.0, 4) if (a + b) > 0 else np.nan,
        "comp_pct": round(c / (c + d) * 100.0, 4) if (c + d) > 0 else np.nan,
        "ror": ror,
        "ror_ci_lo": ror_lo,
        "ror_ci_hi": ror_hi,
        "prr": prr,
        "prr_ci_lo": prr_lo,
        "prr_ci_hi": prr_hi,
        "ic": ic,
        "ic025": ic025,
        "fisher_p": p_val,
        "fisher_p_display": p_disp,
        "neg_log10_p": neg_log10_p,
    }


def apply_bh_fdr_by_group(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Compute Benjamini-Hochberg FDR strictly on the log10 scale (`neg_log10_q`).

    Preserves exact ranking and precision for extreme underflow rows (e.g., -log10(p) > 308):
        neg_log10_q[r] = max(0.0, max_{j >= r} (neg_log10_p[j] - log10(m / j)))
    Exports `q_bh` (normal float64 or NaN when < 1e-308), `neg_log10_q` (exact for all rows),
    and `q_bh_display` ('<1e-308' when neg_log10_q >= 308.0).
    """
    df = df.copy()
    df["q_bh"] = np.nan
    df["neg_log10_q"] = np.nan
    df["q_bh_display"] = ""
    for _, grp in df.groupby(group_cols, sort=False):
        idx = list(grp.index)
        n = len(idx)
        nlp = [float(df.at[i, "neg_log10_p"]) for i in idx]
        # Order from most significant (largest -log10 p) to least significant (smallest -log10 p)
        order = sorted(range(n), key=lambda k: -nlp[k])
        nlq_arr = [0.0] * n
        prev_nlq = 0.0  # corresponds to q <= 1.0 (running max from rank n down to 1)
        for rank_rev, pos in enumerate(reversed(order)):
            rank = n - rank_rev
            raw_nlq = nlp[pos] - math.log10(n / rank)
            nlq = max(0.0, prev_nlq, raw_nlq)
            nlq_arr[pos] = nlq
            prev_nlq = nlq
        for pos, orig_idx in enumerate(idx):
            nlq = nlq_arr[pos]
            df.at[orig_idx, "neg_log10_q"] = nlq
            if nlq >= 308.0:
                df.at[orig_idx, "q_bh"] = np.nan
                df.at[orig_idx, "q_bh_display"] = "<1e-308"
            else:
                qv = min(1.0, 10.0 ** (-nlq))
                df.at[orig_idx, "q_bh"] = qv
                df.at[orig_idx, "q_bh_display"] = f"{qv:.4g}"
    return df


def main() -> None:
    print("[Pillar 2] Retrieving OpenFDA FAERS snapshot metadata...")
    max_rec_iso, max_rec_raw, last_updated = get_max_receivedate()
    max_year = int(max_rec_raw[:4])
    max_month = int(max_rec_raw[4:6])
    max_day = int(max_rec_raw[6:8])
    is_partial_year = (max_month < 12) or (max_day < 31)
    partial_span = f"Jan-{MONTH_ABBR[max_month]}" if max_month > 1 else "Jan"

    global_all_n, _ = query_faers_count(None)
    global_ser_n, _ = query_faers_count("serious:1")
    ms_all_n, _ = query_faers_count(MS_CLAUSE)
    ms_ser_n, _ = query_faers_count(f"{MS_CLAUSE} AND serious:1")
    zunovo_global_all_n, _ = query_faers_count('patient.drug.medicinalproduct:"OCREVUS ZUNOVO"')
    zunovo_global_ser_n, _ = query_faers_count('patient.drug.medicinalproduct:"OCREVUS ZUNOVO" AND serious:1')
    zunovo_ms_all_n, _ = query_faers_count(f'{MS_CLAUSE} AND patient.drug.medicinalproduct:"OCREVUS ZUNOVO"')
    zunovo_ms_ser_n, _ = query_faers_count(f'{MS_CLAUSE} AND patient.drug.medicinalproduct:"OCREVUS ZUNOVO" AND serious:1')
    print(
        f"  meta.last_updated={last_updated}, max_receivedate={max_rec_iso} ({partial_span} {max_year}) | "
        f"Global={global_all_n:,} (serious={global_ser_n:,}) | "
        f"MS={ms_all_n:,} (serious={ms_ser_n:,}) | "
        f"Ocrevus Zunovo MS={zunovo_ms_all_n:,} (serious={zunovo_ms_ser_n:,}) / Global={zunovo_global_all_n:,} (serious={zunovo_global_ser_n:,})"
    )

    # 1. Cohort counts, union vs generic capture audit, & Consumer vs HCP reporter mix
    cohort_rows: list[dict[str, Any]] = []
    drug_counts: dict[tuple[str, str, str], int] = {}  # (scope, severity, drug_id) -> N

    for d in DRUG_SPECS:
        did = d["drug_id"]
        gen = d["generic_clause"]
        uni = d["union_clause"]
        app_date = d["fda_ms_approval"].replace("-", "")

        g_gen, _ = query_faers_count(gen)
        g_uni, _ = query_faers_count(uni)
        g_ser, _ = query_faers_count(f"{uni} AND serious:1")

        ms_gen, _ = query_faers_count(f"{MS_CLAUSE} AND {gen}")
        ms_uni, _ = query_faers_count(f"{MS_CLAUSE} AND {uni}")
        ms_ser, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND serious:1")

        ms_cons_all, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND {CONSUMER_CLAUSE}")
        ms_hcp_all, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND {HCP_CLAUSE}")
        ms_cons_ser, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND serious:1 AND {CONSUMER_CLAUSE}")
        ms_hcp_ser, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND serious:1 AND {HCP_CLAUSE}")

        post_app_ms_all, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND receivedate:[{app_date} TO {max_rec_raw}]")
        post_app_ms_ser, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND serious:1 AND receivedate:[{app_date} TO {max_rec_raw}]")

        drug_counts[("global", "all_reports", did)] = g_uni
        drug_counts[("global", "serious_only", did)] = g_ser
        drug_counts[("ms", "all_reports", did)] = ms_uni
        drug_counts[("ms", "serious_only", did)] = ms_ser

        known_rep_all = ms_cons_all + ms_hcp_all
        known_rep_ser = ms_cons_ser + ms_hcp_ser

        cohort_rows.append(
            {
                "drug_id": did,
                "drug_name": d["drug_name"],
                "brand_label": d["brand_label"],
                "drug_class": d["drug_class"],
                "fda_ms_approval": d["fda_ms_approval"],
                "fda_approval_note": d["fda_approval_note"],
                "openfda_last_updated": last_updated,
                "max_receivedate": max_rec_iso,
                "global_generic_n": g_gen,
                "global_union_n": g_uni,
                "global_missed_by_generic_n": g_uni - g_gen,
                "global_missed_by_generic_pct": round((g_uni - g_gen) / g_uni * 100.0, 2) if g_uni else 0.0,
                "global_serious_n": g_ser,
                "global_serious_pct": round(g_ser / g_uni * 100.0, 2) if g_uni else 0.0,
                "ms_generic_n": ms_gen,
                "ms_union_n": ms_uni,
                "ms_missed_by_generic_n": ms_uni - ms_gen,
                "ms_missed_by_generic_pct": round((ms_uni - ms_gen) / ms_uni * 100.0, 2) if ms_uni else 0.0,
                "ms_serious_n": ms_ser,
                "ms_serious_pct": round(ms_ser / ms_uni * 100.0, 2) if ms_uni else 0.0,
                "ms_share_of_global_pct": round(ms_uni / g_uni * 100.0, 2) if g_uni else 0.0,
                "ms_consumer_all_n": ms_cons_all,
                "ms_hcp_all_n": ms_hcp_all,
                "ms_consumer_all_pct_of_total": round(ms_cons_all / ms_uni * 100.0, 2) if ms_uni else 0.0,
                "ms_hcp_all_pct_of_total": round(ms_hcp_all / ms_uni * 100.0, 2) if ms_uni else 0.0,
                "ms_consumer_all_pct_of_known": round(ms_cons_all / known_rep_all * 100.0, 2) if known_rep_all else 0.0,
                "ms_hcp_all_pct_of_known": round(ms_hcp_all / known_rep_all * 100.0, 2) if known_rep_all else 0.0,
                "ms_consumer_serious_n": ms_cons_ser,
                "ms_hcp_serious_n": ms_hcp_ser,
                "ms_consumer_serious_pct_of_total": round(ms_cons_ser / ms_ser * 100.0, 2) if ms_ser else 0.0,
                "ms_hcp_serious_pct_of_total": round(ms_hcp_ser / ms_ser * 100.0, 2) if ms_ser else 0.0,
                "ms_consumer_serious_pct_of_known": round(ms_cons_ser / known_rep_ser * 100.0, 2) if known_rep_ser else 0.0,
                "ms_hcp_serious_pct_of_known": round(ms_hcp_ser / known_rep_ser * 100.0, 2) if known_rep_ser else 0.0,
                "post_approval_ms_all_n": post_app_ms_all,
                "post_approval_ms_serious_n": post_app_ms_ser,
                "global_faers_total_n": global_all_n,
                "global_faers_serious_n": global_ser_n,
                "ms_faers_total_n": ms_all_n,
                "ms_faers_serious_n": ms_ser_n,
                "ocrevus_zunovo_ms_all_n": zunovo_ms_all_n if did == "ocrelizumab" else 0,
                "ocrevus_zunovo_ms_serious_n": zunovo_ms_ser_n if did == "ocrelizumab" else 0,
                "ocrevus_zunovo_global_all_n": zunovo_global_all_n if did == "ocrelizumab" else 0,
                "ocrevus_zunovo_global_serious_n": zunovo_global_ser_n if did == "ocrelizumab" else 0,
            }
        )

    df_cohorts = pd.DataFrame(cohort_rows)
    df_cohorts.to_csv(ROOT / "faers_ms_cohort_counts.csv", index=False)
    print(f"[Pillar 2] Saved faers_ms_cohort_counts.csv ({len(df_cohorts)} drugs)")

    # 2. Temporal reporting velocity (2018 through dynamic max_rec_raw + matched partial-year comparison)
    print(f"[Pillar 2] Querying annual MS reporting velocity (2018 through {partial_span} {max_year})...")
    vel_rows: list[dict[str, Any]] = []
    years = list(range(2018, max_year + 1))
    prev_yr = max_year - 1
    prev_end_raw = f"{prev_yr}{max_rec_raw[4:]}"
    for d in DRUG_SPECS:
        did = d["drug_id"]
        uni = d["union_clause"]
        for yr in years:
            end_raw = max_rec_raw if (yr == max_year and is_partial_year) else f"{yr}1231"
            n_all, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND receivedate:[{yr}0101 TO {end_raw}]")
            n_ser, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND serious:1 AND receivedate:[{yr}0101 TO {end_raw}]")
            vel_rows.append(
                {
                    "drug_id": did,
                    "drug_name": d["drug_name"],
                    "fda_ms_approval": d["fda_ms_approval"],
                    "period_type": "annual_partial" if (yr == max_year and is_partial_year) else "annual_full",
                    "period_label": f"{yr} ({partial_span})" if (yr == max_year and is_partial_year) else str(yr),
                    "year": yr,
                    "ms_all_reports": n_all,
                    "ms_serious_reports": n_ser,
                    "ms_serious_pct": round(n_ser / n_all * 100.0, 2) if n_all else np.nan,
                    "openfda_last_updated": last_updated,
                    "max_receivedate": max_rec_iso,
                }
            )
        # Matched partial-year comparison (prev_yr vs max_year through same month/day)
        n_prev_m_all, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND receivedate:[{prev_yr}0101 TO {prev_end_raw}]")
        n_prev_m_ser, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND serious:1 AND receivedate:[{prev_yr}0101 TO {prev_end_raw}]")
        n_curr_m_all, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND receivedate:[{max_year}0101 TO {max_rec_raw}]")
        n_curr_m_ser, _ = query_faers_count(f"{MS_CLAUSE} AND {uni} AND serious:1 AND receivedate:[{max_year}0101 TO {max_rec_raw}]")
        for plab, yr_num, na, ns in [
            (f"{prev_yr} ({partial_span} matched)", prev_yr, n_prev_m_all, n_prev_m_ser),
            (f"{max_year} ({partial_span} matched)", max_year, n_curr_m_all, n_curr_m_ser),
        ]:
            vel_rows.append(
                {
                    "drug_id": did,
                    "drug_name": d["drug_name"],
                    "fda_ms_approval": d["fda_ms_approval"],
                    "period_type": "matched_partial_year",
                    "period_label": plab,
                    "year": yr_num,
                    "ms_all_reports": na,
                    "ms_serious_reports": ns,
                    "ms_serious_pct": round(ns / na * 100.0, 2) if na else np.nan,
                    "openfda_last_updated": last_updated,
                    "max_receivedate": max_rec_iso,
                }
            )

    df_vel = pd.DataFrame(vel_rows)
    df_vel.to_csv(ROOT / "faers_ms_temporal_velocity.csv", index=False)
    print(f"[Pillar 2] Saved faers_ms_temporal_velocity.csv ({len(df_vel)} rows)")

    # 3. Query endpoint event counts for MS-restricted and Global cohorts (both all_reports & serious_only)
    print("[Pillar 2] Querying 14 prespecified MedDRA endpoints across MS & Global strata...")
    bg_ep_counts: dict[tuple[str, str, str], int] = {}  # (scope, severity, endpoint_id)
    drug_ep_counts: dict[tuple[str, str, str, str], int] = {}  # (scope, severity, drug_id, endpoint_id)

    for scope, base_clause in [("ms", MS_CLAUSE), ("global", "")]:
        for severity in ("all_reports", "serious_only"):
            sev_clause = "serious:1" if severity == "serious_only" else ""
            for ep in ENDPOINTS:
                eid = ep["endpoint_id"]
                if severity == "serious_only" and eid == "serious_outcome":
                    continue
                parts_bg = [p for p in (base_clause, sev_clause, ep["clause"]) if p]
                bg_cnt, _ = query_faers_count(" AND ".join(parts_bg))
                bg_ep_counts[(scope, severity, eid)] = bg_cnt

                for d in DRUG_SPECS:
                    did = d["drug_id"]
                    parts_d = [p for p in (base_clause, d["union_clause"], sev_clause, ep["clause"]) if p]
                    dcnt, _ = query_faers_count(" AND ".join(parts_d))
                    drug_ep_counts[(scope, severity, did, eid)] = dcnt

    disprop_rows: list[dict[str, Any]] = []

    # Stratum 1 & Stratum 4: MS vs Rest-of-MS Background AND Global vs Rest-of-Global Background
    for scope, family_prefix, bg_all_n, bg_ser_n in [
        ("ms", "ms_vs_bg", ms_all_n, ms_ser_n),
        ("global", "global_vs_bg", global_all_n, global_ser_n),
    ]:
        for severity in ("all_reports", "serious_only"):
            tot_bg = bg_all_n if severity == "all_reports" else bg_ser_n
            for d in DRUG_SPECS:
                did = d["drug_id"]
                n_drug = drug_counts[(scope, severity, did)]
                for ep in ENDPOINTS:
                    eid = ep["endpoint_id"]
                    if severity == "serious_only" and eid == "serious_outcome":
                        continue
                    a = drug_ep_counts[(scope, severity, did, eid)]
                    b = n_drug - a
                    tot_ev = bg_ep_counts[(scope, severity, eid)]
                    c = tot_ev - a
                    d_cell = (tot_bg - n_drug) - c
                    stats_res = compute_disproportionality(a, b, c, d_cell)
                    disprop_rows.append(
                        {
                            "analysis_family": f"{family_prefix}_{severity}",
                            "stratum_type": f"{scope}_vs_rest_background",
                            "severity_filter": severity,
                            "case_cohort": d["drug_name"],
                            "comparator_cohort": "Rest of MS FAERS" if scope == "ms" else "Rest of Global FAERS",
                            "comparison_label": f"{d['drug_name']} vs {'Rest-of-MS' if scope == 'ms' else 'Global'}",
                            "overlap_excluded_n": 0,
                            "endpoint_id": eid,
                            "endpoint_label": ep["endpoint_label"],
                            "openfda_last_updated": last_updated,
                            "max_receivedate": max_rec_iso,
                            **stats_res,
                        }
                    )

    # Stratum 2: Strictly Disjoint MS Head-to-Head Pairs (both all_reports & serious_only, 100% complete!)
    print("[Pillar 2] Computing 8 strictly disjoint MS head-to-head pairs (All Reports + serious:1)...")
    for d1_id, d2_id in H2H_PAIRS:
        d1 = DRUG_BY_ID[d1_id]
        d2 = DRUG_BY_ID[d2_id]
        for severity in ("all_reports", "serious_only"):
            sev_clause = " AND serious:1" if severity == "serious_only" else ""
            overlap_n, _ = query_faers_count(f"{MS_CLAUSE} AND {d1['union_clause']} AND {d2['union_clause']}{sev_clause}")
            n1_only = drug_counts[("ms", severity, d1_id)] - overlap_n
            n2_only = drug_counts[("ms", severity, d2_id)] - overlap_n
            if n1_only < 0 or n2_only < 0:
                raise RuntimeError(f"Impossible disjoint overlap for {d1_id} vs {d2_id} ({severity}): overlap={overlap_n}")

            for ep in ENDPOINTS:
                eid = ep["endpoint_id"]
                if severity == "serious_only" and eid == "serious_outcome":
                    continue
                if overlap_n == 0:
                    ov_ev = 0
                else:
                    ov_ev, _ = query_faers_count(
                        f"{MS_CLAUSE} AND {d1['union_clause']} AND {d2['union_clause']}{sev_clause} AND {ep['clause']}"
                    )
                a = drug_ep_counts[("ms", severity, d1_id, eid)] - ov_ev
                b = n1_only - a
                c = drug_ep_counts[("ms", severity, d2_id, eid)] - ov_ev
                d_cell = n2_only - c
                stats_res = compute_disproportionality(a, b, c, d_cell)
                disprop_rows.append(
                    {
                        "analysis_family": f"ms_h2h_{severity}",
                        "stratum_type": "ms_disjoint_head_to_head",
                        "severity_filter": severity,
                        "case_cohort": f"{d1['drug_name']} (MS, excl. {d2['drug_name']})",
                        "comparator_cohort": f"{d2['drug_name']} (MS, excl. {d1['drug_name']})",
                        "comparison_label": f"{d1['drug_name']} vs {d2['drug_name']}",
                        "overlap_excluded_n": overlap_n,
                        "endpoint_id": eid,
                        "endpoint_label": ep["endpoint_label"],
                        "openfda_last_updated": last_updated,
                        "max_receivedate": max_rec_iso,
                        **stats_res,
                    }
                )

    # Stratum 3: Same-Drug Indication Shift (strictly disjoint Rituximab MS-only vs Lymphoma_CLL_Broad & RA-only)
    print("[Pillar 2] Computing Same-Drug Indication Shift (Rituximab MS-only vs Lymphoma_CLL_Broad & RA-only)...")
    rtx_u = DRUG_BY_ID["rituximab"]["union_clause"]
    rtx_cohorts = {
        "rtx_ms_only": f"{rtx_u} AND {MS_CLAUSE} AND NOT {LYMPHOMA_CLL_CLAUSE} AND NOT {RA_CLAUSE}",
        "rtx_lymphoma_cll_broad": f"{rtx_u} AND {LYMPHOMA_CLL_CLAUSE} AND NOT {MS_CLAUSE} AND NOT {RA_CLAUSE}",
        "rtx_ra_only": f"{rtx_u} AND {RA_CLAUSE} AND NOT {MS_CLAUSE} AND NOT {LYMPHOMA_CLL_CLAUSE}",
    }
    rtx_totals: dict[tuple[str, str], int] = {}
    rtx_ev: dict[tuple[str, str, str], int] = {}
    for cid, cclause in rtx_cohorts.items():
        for severity in ("all_reports", "serious_only"):
            sev_c = " AND serious:1" if severity == "serious_only" else ""
            tot, _ = query_faers_count(f"{cclause}{sev_c}")
            rtx_totals[(cid, severity)] = tot
            for ep in ENDPOINTS:
                eid = ep["endpoint_id"]
                if severity == "serious_only" and eid == "serious_outcome":
                    continue
                ev_n, _ = query_faers_count(f"{cclause}{sev_c} AND {ep['clause']}")
                rtx_ev[(cid, severity, eid)] = ev_n

    for comp_id, comp_label in [
        ("rtx_lymphoma_cll_broad", "Rituximab Lymphoma_CLL_Broad"),
        ("rtx_ra_only", "Rituximab RA-only"),
    ]:
        for severity in ("all_reports", "serious_only"):
            n1 = rtx_totals[("rtx_ms_only", severity)]
            n2 = rtx_totals[(comp_id, severity)]
            for ep in ENDPOINTS:
                eid = ep["endpoint_id"]
                if severity == "serious_only" and eid == "serious_outcome":
                    continue
                a = rtx_ev[("rtx_ms_only", severity, eid)]
                b = n1 - a
                c = rtx_ev[(comp_id, severity, eid)]
                d_cell = n2 - c
                stats_res = compute_disproportionality(a, b, c, d_cell)
                disprop_rows.append(
                    {
                        "analysis_family": f"indication_shift_{severity}",
                        "stratum_type": "same_drug_indication_shift",
                        "severity_filter": severity,
                        "case_cohort": "Rituximab MS-only",
                        "comparator_cohort": comp_label,
                        "comparison_label": f"Rituximab MS-only vs {comp_label.replace('Rituximab ', '')}",
                        "overlap_excluded_n": 0,
                        "endpoint_id": eid,
                        "endpoint_label": ep["endpoint_label"],
                        "openfda_last_updated": last_updated,
                        "max_receivedate": max_rec_iso,
                        **stats_res,
                    }
                )

    # Stratum 5a: Live Female-Only (patient.patientsex:2) Ocrelizumab Breast Cancer serious:1 Sensitivity
    print("[Pillar 2] Computing Female-Only (patientsex:2) Ocrelizumab Breast Cancer serious:1 Sensitivity...")
    ocr_u = DRUG_BY_ID["ocrelizumab"]["union_clause"]
    bc_ep = [ep for ep in ENDPOINTS if ep["endpoint_id"] == "breast_cancer"][0]
    for f_scope, f_base, comp_lbl, cmp_lbl in [
        ("global", "patient.patientsex:2 AND serious:1", "Rest of Global FAERS (Female Only)", "Ocrelizumab vs Global (Female Only)"),
        ("ms", f"{MS_CLAUSE} AND patient.patientsex:2 AND serious:1", "Rest of MS FAERS (Female Only)", "Ocrelizumab vs Rest-of-MS (Female Only)"),
    ]:
        f_bg_n, _ = query_faers_count(f_base)
        f_bg_ev, _ = query_faers_count(f"{f_base} AND {bc_ep['clause']}")
        f_ocr_n, _ = query_faers_count(f"{f_base} AND {ocr_u}")
        f_ocr_ev, _ = query_faers_count(f"{f_base} AND {ocr_u} AND {bc_ep['clause']}")
        stats_res = compute_disproportionality(
            f_ocr_ev,
            f_ocr_n - f_ocr_ev,
            f_bg_ev - f_ocr_ev,
            (f_bg_n - f_ocr_n) - (f_bg_ev - f_ocr_ev),
        )
        disprop_rows.append(
            {
                "analysis_family": "female_only_breast_cancer_sensitivity_serious_only",
                "stratum_type": f"female_only_{f_scope}_vs_rest_background",
                "severity_filter": "serious_only",
                "case_cohort": "Ocrelizumab (Female Only)",
                "comparator_cohort": comp_lbl,
                "comparison_label": cmp_lbl,
                "overlap_excluded_n": 0,
                "endpoint_id": "breast_cancer",
                "endpoint_label": bc_ep["endpoint_label"],
                "openfda_last_updated": last_updated,
                "max_receivedate": max_rec_iso,
                **stats_res,
            }
        )

    # Stratum 5b: Single-PT IMMUNE-MEDIATED ENTEROCOLITIS Sensitivity across all 7 MS DMTs (all & serious:1)
    print("[Pillar 2] Computing Single-PT IMMUNE-MEDIATED ENTEROCOLITIS MS Sensitivity...")
    for severity, bg_tot in [("all_reports", ms_all_n), ("serious_only", ms_ser_n)]:
        sev_clause = " AND serious:1" if severity == "serious_only" else ""
        bg_ime_n, _ = query_faers_count(f"{MS_CLAUSE}{sev_clause} AND {IME_EXACT_CLAUSE}")
        for d in DRUG_SPECS:
            did = d["drug_id"]
            n_drug = drug_counts[("ms", severity, did)]
            a, _ = query_faers_count(f"{MS_CLAUSE} AND {d['union_clause']}{sev_clause} AND {IME_EXACT_CLAUSE}")
            b = n_drug - a
            c = bg_ime_n - a
            d_cell = (bg_tot - n_drug) - c
            stats_res = compute_disproportionality(a, b, c, d_cell)
            disprop_rows.append(
                {
                    "analysis_family": f"ms_specific_pt_ime_{severity}",
                    "stratum_type": "ms_specific_pt_vs_rest_background",
                    "severity_filter": severity,
                    "case_cohort": d["drug_name"],
                    "comparator_cohort": "Rest of MS FAERS",
                    "comparison_label": f"{d['drug_name']} vs Rest-of-MS (Single-PT IME)",
                    "overlap_excluded_n": 0,
                    "endpoint_id": "immune_mediated_enterocolitis_exact",
                    "endpoint_label": "Immune-Mediated Enterocolitis (exact single MedDRA PT)",
                    "openfda_last_updated": last_updated,
                    "max_receivedate": max_rec_iso,
                    **stats_res,
                }
            )

    df_disprop = pd.DataFrame(disprop_rows)
    df_disprop = apply_bh_fdr_by_group(df_disprop, ["analysis_family"])
    df_disprop.to_csv(ROOT / "faers_ms_disproportionality_results.csv", index=False)
    print(f"[Pillar 2] Saved faers_ms_disproportionality_results.csv ({len(df_disprop)} total rows)")

    # Print executive summary of MS serious_only highlights
    sub = df_disprop[df_disprop["analysis_family"] == "ms_vs_bg_serious_only"]
    piv = sub.pivot(index="case_cohort", columns="endpoint_id", values="ror")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print("\n=== MS serious:1-Restricted ROR Matrix (vs Rest-of-MS Background) ===")
    print(piv.round(2).to_string())


if __name__ == "__main__":
    main()
