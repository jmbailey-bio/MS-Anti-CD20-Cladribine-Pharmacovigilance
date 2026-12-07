#!/usr/bin/env python3
"""Pillar 1: Live ClinicalTrials.gov API v2 Pivotal Phase 3/4 MS Safety Registry Synthesis.

Explicit, 100% reproducible eligibility rule:
- Primary randomized safety synthesis: all nine double-blind, placebo- or non-anti-CD20
  active-comparator pivotal Phase 3 registrational RCTs with posted ClinicalTrials.gov
  adverseEventsModule evaluating FDA-approved anti-CD20 monoclonal antibodies
  (ocrelizumab, ofatumumab, ublituximab) or oral cladribine tablets in multiple sclerosis:
    * Active-controlled Anti-CD20 vs Teriflunomide (k=4):
        ASCLEPIOS I (NCT02792218), ASCLEPIOS II (NCT02792231) [ofatumumab 20 mg SC]
        ULTIMATE I (NCT03277261), ULTIMATE II (NCT03277248) [ublituximab 450 mg IV]
    * Active-controlled Anti-CD20 vs Interferon beta-1a (k=2, DB period only):
        OPERA I (NCT01247324), OPERA II (NCT01412333) [ocrelizumab 600 mg IV]
    * Placebo-controlled Phase 3 trials (k=3, DB / Initial Treatment Period only):
        ORATORIO (NCT01194570) [ocrelizumab 600 mg IV vs placebo in PPMS]
        CLARITY (NCT00213135), ORACLE MS (NCT00725985) [cladribine 3.5 & 5.25 mg/kg vs placebo]
- Separate open-label within-molecule SC-vs-IV bridging trial (NEVER pooled with placebo
  or non-anti-CD20 active comparators):
    OCARINA II (NCT05232825) [Phase 3 open-label ocrelizumab 920 mg SC vs 600 mg IV->SC]
- Descriptive single-arm Phase IV real-world anchor (NEVER pooled with RCTs):
    CLAD CROSS (NCT04934800) [cladribine tablets switch cohort]
- Unposted registry anchors documented for provenance (hasResults=False on CT.gov):
    RIDOSE-MS (NCT03979456), RIFUND-MS (NCT02746744) [anchored via peer-reviewed PubMed reports]

Methodological safeguards:
1. Strict double-blind / initial-treatment period extraction (zero OLE contamination).
2. Automatic MedDRA sourceVocabulary version deduplication: if a trial posts multiple
   MedDRA versions in seriousEvents (e.g., ASCLEPIOS II posts both MedDRA 22.0 and 23.1),
   retains strictly the latest MedDRA version and logs superseded rows dropped.
3. Strict within-comparator pooling (never pools heterogeneous active and placebo comparators,
   and never pools open-label within-molecule SC-vs-IV bridging with external controls).
4. Both exact unique-subject counts (any_serious_ae, all_cause_mortality) and auditable
   MedDRA PT baskets (including explicit zero-check PML and hypogammaglobulinemia baskets)
   with both zero-overlap PT sums (UB) and exact per-arm maximum-overlap lower bounds (LB)
   summed across mutually exclusive randomized arms.
5. Yusuf-Peto one-step score OR, Mantel-Haenszel OR (no continuity correction),
   DerSimonian-Laird random-effects OR, Peto heterogeneity (I^2 = N/A for k<=1),
   Benjamini-Hochberg FDR across all estimable Pillar 1 pooled Peto tests, and
   Cochran Q_between subgroup interaction tests with BH-FDR disclosure.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "ctgov"
USER_AGENT = "jmbailey-bio-open-science/1.0"

TRIAL_SPECS: list[dict[str, Any]] = [
    {
        "trial_name": "ASCLEPIOS I",
        "nct_id": "NCT02792218",
        "drug": "Ofatumumab",
        "drug_class": "Anti-CD20 (SC)",
        "comparator": "Teriflunomide",
        "comparator_stratum": "teriflunomide",
        "ms_phenotype": "RMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Core (up to 2.7 yr + 100 d)",
        "exp_groups_primary": ["EG000"],
        "exp_groups_approved_dose": ["EG000"],
        "ctrl_groups": ["EG001"],
        "ole_groups_excluded": [],
        "allocation_ratio": "1:1",
    },
    {
        "trial_name": "ASCLEPIOS II",
        "nct_id": "NCT02792231",
        "drug": "Ofatumumab",
        "drug_class": "Anti-CD20 (SC)",
        "comparator": "Teriflunomide",
        "comparator_stratum": "teriflunomide",
        "ms_phenotype": "RMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Core (up to 2.7 yr + 100 d)",
        "exp_groups_primary": ["EG000"],
        "exp_groups_approved_dose": ["EG000"],
        "ctrl_groups": ["EG001"],
        "ole_groups_excluded": [],
        "allocation_ratio": "1:1",
    },
    {
        "trial_name": "ULTIMATE I",
        "nct_id": "NCT03277261",
        "drug": "Ublituximab",
        "drug_class": "Anti-CD20 (IV)",
        "comparator": "Teriflunomide",
        "comparator_stratum": "teriflunomide",
        "ms_phenotype": "RMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Core (up to 116 wk)",
        "exp_groups_primary": ["EG000"],
        "exp_groups_approved_dose": ["EG000"],
        "ctrl_groups": ["EG001"],
        "ole_groups_excluded": [],
        "allocation_ratio": "1:1",
    },
    {
        "trial_name": "ULTIMATE II",
        "nct_id": "NCT03277248",
        "drug": "Ublituximab",
        "drug_class": "Anti-CD20 (IV)",
        "comparator": "Teriflunomide",
        "comparator_stratum": "teriflunomide",
        "ms_phenotype": "RMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Core (up to 116 wk)",
        "exp_groups_primary": ["EG000"],
        "exp_groups_approved_dose": ["EG000"],
        "ctrl_groups": ["EG001"],
        "ole_groups_excluded": [],
        "allocation_ratio": "1:1",
    },
    {
        "trial_name": "OPERA I",
        "nct_id": "NCT01247324",
        "drug": "Ocrelizumab",
        "drug_class": "Anti-CD20 (IV)",
        "comparator": "Interferon beta-1a",
        "comparator_stratum": "interferon_beta_1a",
        "ms_phenotype": "RMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Period (96 wk; OLE EG002/EG003 excluded)",
        "exp_groups_primary": ["EG001"],
        "exp_groups_approved_dose": ["EG001"],
        "ctrl_groups": ["EG000"],
        "ole_groups_excluded": ["EG002", "EG003"],
        "allocation_ratio": "1:1",
    },
    {
        "trial_name": "OPERA II",
        "nct_id": "NCT01412333",
        "drug": "Ocrelizumab",
        "drug_class": "Anti-CD20 (IV)",
        "comparator": "Interferon beta-1a",
        "comparator_stratum": "interferon_beta_1a",
        "ms_phenotype": "RMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Period (96 wk; OLE EG002/EG003 excluded)",
        "exp_groups_primary": ["EG001"],
        "exp_groups_approved_dose": ["EG001"],
        "ctrl_groups": ["EG000"],
        "ole_groups_excluded": ["EG002", "EG003"],
        "allocation_ratio": "1:1",
    },
    {
        "trial_name": "ORATORIO",
        "nct_id": "NCT01194570",
        "drug": "Ocrelizumab",
        "drug_class": "Anti-CD20 (IV)",
        "comparator": "Placebo",
        "comparator_stratum": "placebo_ocrelizumab",
        "ms_phenotype": "PPMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Period (>=120 wk; OLE EG002/EG003 excluded)",
        "exp_groups_primary": ["EG001"],
        "exp_groups_approved_dose": ["EG001"],
        "ctrl_groups": ["EG000"],
        "ole_groups_excluded": ["EG002", "EG003"],
        "allocation_ratio": "2:1",
    },
    {
        "trial_name": "CLARITY",
        "nct_id": "NCT00213135",
        "drug": "Cladribine",
        "drug_class": "Oral IRT",
        "comparator": "Placebo",
        "comparator_stratum": "placebo_cladribine",
        "ms_phenotype": "RRMS",
        "design_role": "pivotal_rct",
        "period_extracted": "Double-Blind Core (96 wk; all doses 3.5+5.25 & 3.5 mg/kg sensitivity)",
        "exp_groups_primary": ["EG000", "EG001"],
        "exp_groups_approved_dose": ["EG001"],
        "ctrl_groups": ["EG002"],
        "ole_groups_excluded": [],
        "allocation_ratio": "2:1 (all doses) / 1:1 (3.5 mg/kg)",
    },
    {
        "trial_name": "ORACLE MS",
        "nct_id": "NCT00725985",
        "drug": "Cladribine",
        "drug_class": "Oral IRT",
        "comparator": "Placebo",
        "comparator_stratum": "placebo_cladribine",
        "ms_phenotype": "CIS / Early MS",
        "design_role": "pivotal_rct",
        "period_extracted": "Initial Treatment Period (96 wk; OLMP/LTFU EG003-EG011 excluded)",
        "exp_groups_primary": ["EG000", "EG001"],
        "exp_groups_approved_dose": ["EG001"],
        "ctrl_groups": ["EG002"],
        "ole_groups_excluded": [f"EG{i:03d}" for i in range(3, 12)],
        "allocation_ratio": "2:1 (all doses) / 1:1 (3.5 mg/kg)",
    },
    {
        "trial_name": "OCARINA II",
        "nct_id": "NCT05232825",
        "drug": "Ocrelizumab SC",
        "drug_class": "Anti-CD20 (SC vs IV bridging)",
        "comparator": "Ocrelizumab IV (then SC from Wk 24)",
        "comparator_stratum": "within_molecule_sc_vs_iv",
        "ms_phenotype": "RMS / PPMS",
        "design_role": "phase3_open_label_bridging",
        "period_extracted": "Open-Label Controlled + SC Treatment Period (up to 138.1 wk; not pooled with external-control RCTs)",
        "exp_groups_primary": ["EG001"],
        "exp_groups_approved_dose": ["EG001"],
        "ctrl_groups": ["EG000"],
        "ole_groups_excluded": [],
        "allocation_ratio": "1:1 (open-label SC vs IV->SC)",
    },
    {
        "trial_name": "CLAD CROSS",
        "nct_id": "NCT04934800",
        "drug": "Cladribine",
        "drug_class": "Oral IRT",
        "comparator": "Single-Arm",
        "comparator_stratum": "single_arm_descriptive",
        "ms_phenotype": "RRMS (Switch)",
        "design_role": "phase4_single_arm_anchor",
        "period_extracted": "Prospective Switch Cohort (up to 2 yr; descriptive only)",
        "exp_groups_primary": ["EG000"],
        "exp_groups_approved_dose": ["EG000"],
        "ctrl_groups": [],
        "ole_groups_excluded": [],
        "allocation_ratio": "Single-Arm",
    },
    {
        "trial_name": "RIDOSE-MS",
        "nct_id": "NCT03979456",
        "drug": "Rituximab",
        "drug_class": "Anti-CD20 (IV, off-label)",
        "comparator": "Rituximab 6-monthly vs 12-monthly",
        "comparator_stratum": "unposted_ctgov_anchor",
        "ms_phenotype": "RRMS",
        "design_role": "literature_anchor_unposted",
        "period_extracted": "No CT.gov results posted (anchored via PMID:43135276)",
        "exp_groups_primary": [],
        "exp_groups_approved_dose": [],
        "ctrl_groups": [],
        "ole_groups_excluded": [],
        "allocation_ratio": "1:1 (literature)",
    },
    {
        "trial_name": "RIFUND-MS",
        "nct_id": "NCT02746744",
        "drug": "Rituximab",
        "drug_class": "Anti-CD20 (IV, off-label)",
        "comparator": "Dimethyl fumarate",
        "comparator_stratum": "unposted_ctgov_anchor",
        "ms_phenotype": "RRMS",
        "design_role": "literature_anchor_unposted",
        "period_extracted": "No CT.gov results posted (anchored via peer-reviewed publication)",
        "exp_groups_primary": [],
        "exp_groups_approved_dose": [],
        "ctrl_groups": [],
        "ole_groups_excluded": [],
        "allocation_ratio": "1:1 (literature)",
    },
]

# Strictly audited MedDRA Preferred Term sets (case-insensitive exact normalized matches)
MALIGNANT_NEOPLASM_TERMS = {
    "adenocarcinoma of the cervix",
    "anaplastic large-cell lymphoma",
    "basal cell carcinoma",
    "breast cancer",
    "cervix carcinoma",
    "cervix carcinoma stage 0",
    "endometrial cancer",
    "endometrial stromal sarcoma",
    "fibrosarcoma",
    "invasive breast carcinoma",
    "invasive ductal breast carcinoma",
    "malignant fibrous histiocytoma",
    "malignant melanoma",
    "malignant melanoma in situ",
    "mantle cell lymphoma",
    "metastatic malignant melanoma",
    "myelodysplastic syndrome",
    "non-hodgkin's lymphoma recurrent",
    "ovarian cancer",
    "pancreatic carcinoma metastatic",
    "papillary thyroid cancer",
    "renal cancer",
    "squamous cell carcinoma of skin",
    "uterine cancer",
}

BREAST_MALIGNANCY_TERMS = {
    "breast cancer",
    "invasive breast carcinoma",
    "invasive ductal breast carcinoma",
}

HEMATOLOGIC_CYTOPENIA_TERMS = {
    "agranulocytosis",
    "bone marrow toxicity",
    "cytopenia",
    "febrile neutropenia",
    "leukopenia",
    "lymphocyte count decreased",
    "lymphopenia",
    "neutropenia",
    "neutropenic sepsis",
    "pancytopenia",
}

IMMUNE_COLITIS_IBD_TERMS = {
    "colitis ulcerative",
    "crohn's disease",
    "colitis microscopic",
    "immune-mediated enterocolitis",
    "colitis",
}

INFUSION_INJECTION_HYPERSENS_TERMS = {
    "anaphylactic reaction",
    "drug hypersensitivity",
    "hypersensitivity",
    "infusion related reaction",
    "injection related reaction",
    "injection site reaction",
}

SEVERE_INFECTION_SUBSET_TERMS = {
    "biliary sepsis",
    "central nervous system enteroviral infection",
    "chronic hepatitis b",
    "covid-19",
    "covid-19 pneumonia",
    "encephalitis",
    "herpes zoster",
    "herpes zoster infection neurological",
    "herpes zoster oticus",
    "lower respiratory tract infection",
    "lung abscess",
    "meningitis aseptic",
    "meningoencephalitis viral",
    "neutropenic sepsis",
    "pneumonia",
    "pneumonia aspiration",
    "pneumonia bacterial",
    "pneumonia influenzal",
    "pulmonary tuberculosis",
    "sepsis",
    "septic shock",
    "staphylococcal sepsis",
    "tick-borne viral encephalitis",
    "tuberculosis",
    "urosepsis",
}


def fetch_ctgov_study(nct_id: str) -> dict[str, Any]:
    url = f"https://clinicaltrials.gov/api/v2/studies/{nct_id}"
    if os.environ.get("BIO_API_CACHE_DIR"):
        try:
            import bio_api_cache  # type: ignore

            raw = bio_api_cache.fetch_bytes(url, service="clinicaltrials", timeout=30)
            return json.loads(raw.decode("utf-8"))
        except ImportError:
            pass

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cfile = CACHE_DIR / f"{nct_id}_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:12]}.json"
    if cfile.exists():
        return json.loads(cfile.read_text(encoding="utf-8"))

    time.sleep(0.25)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    cfile.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def parse_meddra_version(vocab: str | None) -> tuple[int, int]:
    if not vocab:
        return (0, 0)
    m = re.search(r"(\d+)(?:\.(\d+))?", vocab)
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))


def deduplicate_meddra_events(events: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str, str, int]:
    """If a trial submits multiple MedDRA sourceVocabulary versions, retain strictly the latest version."""
    vocabs = sorted({str(e.get("sourceVocabulary") or "").strip() for e in events if e.get("sourceVocabulary")})
    if len(vocabs) <= 1:
        sel = vocabs[0] if vocabs else ""
        return events, sel, sel, 0
    best_vocab = max(vocabs, key=parse_meddra_version)
    kept = [e for e in events if str(e.get("sourceVocabulary") or "").strip() == best_vocab]
    dropped = len(events) - len(kept)
    return kept, best_vocab, "; ".join(vocabs), dropped


def sum_arm_basket(
    events: list[dict[str, Any]],
    group_ids: list[str],
    matcher: Any,
) -> tuple[int, int, list[str]]:
    """Return (zero_overlap_pt_sum, tight_arm_lb, matched_terms_with_counts) for specified group IDs.

    Because separate randomized arms (e.g., cladribine 5.25 mg/kg EG000 and 3.5 mg/kg EG001)
    contain mutually exclusive participants, the tight maximum-overlap lower bound is computed
    per arm first (`max_PT_count_within_arm`) and then summed across arms:
        arm_lb = sum_g max_PT count(PT, g).
    """
    gset = set(group_ids)
    total_sum = 0
    per_arm_max: dict[str, int] = {g: 0 for g in group_ids}
    matched: list[str] = []
    for ev in events:
        soc = str(ev.get("organSystem") or "").strip()
        term = str(ev.get("term") or "").strip()
        if not matcher(soc, term):
            continue
        ev_by_arm: dict[str, int] = {}
        for st in ev.get("stats", []):
            gid = st.get("groupId")
            if gid in gset:
                ev_by_arm[gid] = ev_by_arm.get(gid, 0) + int(st.get("numAffected") or 0)
        cnt = sum(ev_by_arm.values())
        if cnt > 0:
            total_sum += cnt
            for gid, g_cnt in ev_by_arm.items():
                if g_cnt > per_arm_max[gid]:
                    per_arm_max[gid] = g_cnt
            matched.append(f"{term}:{cnt}")
    tight_lb = sum(per_arm_max.values())
    return total_sum, tight_lb, sorted(matched)


def parse_participant_flow_summary(data: dict[str, Any]) -> tuple[int | float, list[str]]:
    """Dynamically extract initial-period STARTED total and discontinuation-due-to-death counts."""
    pf = data.get("resultsSection", {}).get("participantFlowModule", {})
    groups = {g.get("id"): str(g.get("title") or g.get("id") or "") for g in pf.get("groups", [])}
    periods = pf.get("periods", [])
    initial_started: int | float = np.nan
    death_notes: list[str] = []
    if periods:
        milestones = periods[0].get("milestones", [])
        if milestones:
            vals = [int(a.get("numSubjects") or 0) for a in milestones[0].get("achievements", [])]
            if vals:
                initial_started = sum(vals)
        for per in periods:
            ptitle = str(per.get("title") or "").strip()
            for dw in per.get("dropWithdraws", []):
                dtype = str(dw.get("type") or "").strip()
                if "death" in dtype.lower():
                    parts = []
                    for r in dw.get("reasons", []):
                        gid = r.get("groupId")
                        n_sub = int(r.get("numSubjects") or 0)
                        parts.append(f"{groups.get(gid, gid)}={n_sub}")
                    if parts:
                        death_notes.append(f"{ptitle} ({dtype}): {', '.join(parts)}")
    return initial_started, death_notes


def peto_meta(studies: list[tuple[str, int, int, int, int]]) -> dict[str, Any]:
    """Yusuf-Peto fixed-effect one-step score OR meta-analysis (for sparse events and single-zero cells).

    Each tuple: (trial_name, a_exp_events, n_exp, c_ctrl_events, n_ctrl).
    Note: Under unbalanced 2:1 allocation with zero control events, the one-step Peto score
    approximation can attenuate/shrink extreme ORs compared with exact conditional estimators.
    """
    valid = []
    for name, a, n1, c, n0 in studies:
        if n1 <= 0 or n0 <= 0:
            continue
        m1 = a + c
        ntot = n1 + n0
        if m1 == 0 or m1 == ntot:
            # Double-zero (or all-event) trial contributes 0 to O-E and V in Peto
            continue
        e_val = (n1 * m1) / ntot
        v_val = (n1 * n0 * m1 * (ntot - m1)) / (ntot * ntot * (ntot - 1.0))
        if v_val <= 0:
            continue
        valid.append((name, a - e_val, v_val))

    k_total = len(studies)
    k_info = len(valid)
    tot_a = sum(s[1] for s in studies)
    tot_n1 = sum(s[2] for s in studies)
    tot_c = sum(s[3] for s in studies)
    tot_n0 = sum(s[4] for s in studies)

    # Exact Fisher on pooled 2x2 (especially exact for k=1)
    _, fisher_p = stats.fisher_exact([[tot_a, tot_n1 - tot_a], [tot_c, tot_n0 - tot_c]], alternative="two-sided")

    if k_info == 0:
        return {
            "k_trials": k_total,
            "k_informative": 0,
            "exp_events": tot_a,
            "exp_n": tot_n1,
            "ctrl_events": tot_c,
            "ctrl_n": tot_n0,
            "peto_or": np.nan,
            "peto_ci_lo": np.nan,
            "peto_ci_hi": np.nan,
            "peto_p": np.nan,
            "peto_log_or": np.nan,
            "peto_se_log_or": np.nan,
            "peto_q": np.nan,
            "peto_i2_pct": "N/A",
            "fisher_pooled_p": float(fisher_p),
        }

    sum_oe = sum(x[1] for x in valid)
    sum_v = sum(x[2] for x in valid)
    log_or = sum_oe / sum_v
    se = math.sqrt(1.0 / sum_v)
    or_val = math.exp(log_or)
    lo = math.exp(log_or - 1.959963984540054 * se)
    hi = math.exp(log_or + 1.959963984540054 * se)
    z = log_or / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))

    if k_info <= 1:
        q_val = np.nan
        i2_str = "N/A"
    else:
        q_val = sum((oe * oe) / v for _, oe, v in valid) - (sum_oe * sum_oe) / sum_v
        q_val = max(0.0, float(q_val))
        df = k_info - 1
        i2 = max(0.0, (q_val - df) / q_val * 100.0) if q_val > 0 else 0.0
        i2_str = f"{i2:.1f}"

    return {
        "k_trials": k_total,
        "k_informative": k_info,
        "exp_events": tot_a,
        "exp_n": tot_n1,
        "ctrl_events": tot_c,
        "ctrl_n": tot_n0,
        "peto_or": or_val,
        "peto_ci_lo": lo,
        "peto_ci_hi": hi,
        "peto_p": p_val,
        "peto_log_or": log_or,
        "peto_se_log_or": se,
        "peto_q": q_val,
        "peto_i2_pct": i2_str,
        "fisher_pooled_p": float(fisher_p),
    }


def mh_meta(studies: list[tuple[str, int, int, int, int]]) -> dict[str, Any]:
    """Mantel-Haenszel OR without continuity correction + Robins-Breslow-Greenland 95% CI."""
    num = 0.0
    den = 0.0
    p_r = 0.0
    p_s = 0.0
    q_r = 0.0
    q_s = 0.0
    for _, a, n1, c, n0 in studies:
        if n1 <= 0 or n0 <= 0 or (a + c == 0):
            continue
        b = n1 - a
        d = n0 - c
        n = float(n1 + n0)
        r_i = (a * d) / n
        s_i = (b * c) / n
        p_i = (a + d) / n
        q_i = (b + c) / n
        num += r_i
        den += s_i
        p_r += p_i * r_i
        p_s += p_i * s_i
        q_r += q_i * r_i
        q_s += q_i * s_i

    if num <= 0.0 or den <= 0.0:
        return {"mh_or": np.nan, "mh_ci_lo": np.nan, "mh_ci_hi": np.nan}

    or_mh = num / den
    var_log = (p_r / (2.0 * num * num)) + ((p_s + q_r) / (2.0 * num * den)) + (q_s / (2.0 * den * den))
    se = math.sqrt(max(0.0, var_log))
    lo = math.exp(math.log(or_mh) - 1.959963984540054 * se)
    hi = math.exp(math.log(or_mh) + 1.959963984540054 * se)
    return {"mh_or": or_mh, "mh_ci_lo": lo, "mh_ci_hi": hi}


def dl_random_effects_meta(studies: list[tuple[str, int, int, int, int]]) -> dict[str, Any]:
    """DerSimonian-Laird random-effects OR (0.5 continuity correction on single-zero trials; double-zero excluded)."""
    ys = []
    vs = []
    for _, a, n1, c, n0 in studies:
        if n1 <= 0 or n0 <= 0:
            continue
        if a == 0 and c == 0:
            continue
        b = n1 - a
        d = n0 - c
        aa, bb, cc, dd = float(a), float(b), float(c), float(d)
        if 0.0 in (aa, bb, cc, dd):
            aa += 0.5
            bb += 0.5
            cc += 0.5
            dd += 0.5
        yi = math.log((aa * dd) / (bb * cc))
        vi = 1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd
        ys.append(yi)
        vs.append(vi)

    k = len(ys)
    if k == 0:
        return {"dl_or": np.nan, "dl_ci_lo": np.nan, "dl_ci_hi": np.nan, "dl_p": np.nan, "dl_tau2": np.nan}

    y_arr = np.array(ys, dtype=float)
    v_arr = np.array(vs, dtype=float)
    w_fe = 1.0 / v_arr
    mu_fe = float(np.sum(w_fe * y_arr) / np.sum(w_fe))

    if k == 1:
        tau2 = 0.0
    else:
        q = float(np.sum(w_fe * (y_arr - mu_fe) ** 2))
        c_denom = float(np.sum(w_fe) - np.sum(w_fe**2) / np.sum(w_fe))
        tau2 = max(0.0, (q - (k - 1)) / c_denom) if c_denom > 0 else 0.0

    w_re = 1.0 / (v_arr + tau2)
    mu_re = float(np.sum(w_re * y_arr) / np.sum(w_re))
    se_re = math.sqrt(1.0 / float(np.sum(w_re)))
    or_re = math.exp(mu_re)
    lo = math.exp(mu_re - 1.959963984540054 * se_re)
    hi = math.exp(mu_re + 1.959963984540054 * se_re)
    p_re = float(2.0 * stats.norm.sf(abs(mu_re / se_re)))
    return {
        "dl_or": or_re,
        "dl_ci_lo": lo,
        "dl_ci_hi": hi,
        "dl_p": p_re,
        "dl_tau2": tau2,
    }


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    if n == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: (math.isnan(x[1]), x[1]))
    valid_idx = [i for i, p in indexed if not math.isnan(p)]
    m = len(valid_idx)
    out = [float("nan")] * n
    if m == 0:
        return out
    prev = 1.0
    for rank_rev, orig_i in enumerate(reversed(valid_idx)):
        rank = m - rank_rev
        q = min(prev, pvals[orig_i] * m / rank)
        out[orig_i] = min(1.0, max(0.0, q))
        prev = out[orig_i]
    return out


def main() -> None:
    print("[Pillar 1] Fetching live ClinicalTrials.gov v2 MS pivotal trials...")
    meta_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []

    baskets: list[tuple[str, str, Any]] = [
        ("serious_infections", "Infections and infestations SOC (SAEs)", lambda soc, term: soc.lower() == "infections and infestations"),
        ("serious_pneumonia_sepsis_zoster", "Severe pneumonia/COVID-19/sepsis/zoster/opportunistic SAEs", lambda soc, term: term.lower() in SEVERE_INFECTION_SUBSET_TERMS),
        ("malignant_neoplasms", "Malignant neoplasms (benign excluded; in situ carcinomas/melanoma retained)", lambda soc, term: soc.lower().startswith("neoplasms") and term.lower() in MALIGNANT_NEOPLASM_TERMS),
        ("breast_malignancy", "Breast malignancy SAEs (benign excluded)", lambda soc, term: soc.lower().startswith("neoplasms") and term.lower() in BREAST_MALIGNANCY_TERMS),
        ("hematologic_cytopenia_sae", "Hematologic cytopenia / lymphopenia / neutropenia SAEs", lambda soc, term: term.lower() in HEMATOLOGIC_CYTOPENIA_TERMS),
        ("immune_mediated_colitis_sae", "Immune-mediated colitis / IBD SAEs", lambda soc, term: term.lower() in IMMUNE_COLITIS_IBD_TERMS),
        ("infusion_injection_hypersens_sae", "Infusion / injection / hypersensitivity SAEs", lambda soc, term: term.lower() in INFUSION_INJECTION_HYPERSENS_TERMS),
        ("pml_sae", "Progressive multifocal leukoencephalopathy (PML) SAEs (zero-check basket)", lambda soc, term: any(k in term.lower() for k in ("progressive multifocal leukoencephalopathy", "jc virus", "john cunningham"))),
        ("hypogammaglobulinemia_sae", "Hypogammaglobulinemia / Immunoglobulins decreased SAEs (zero-check basket)", lambda soc, term: any(k in term.lower() for k in ("hypogammaglobulin", "immunoglobulin", "agammaglobulin"))),
    ]

    for spec in TRIAL_SPECS:
        nct = spec["nct_id"]
        data = fetch_ctgov_study(nct)
        has_res = bool(data.get("hasResults", False))
        ps = data.get("protocolSection", {})
        status = ps.get("statusModule", {}).get("overallStatus", "")
        results_first_post = ps.get("statusModule", {}).get("resultsFirstPostDateStruct", {}).get("date", "")
        last_update = ps.get("statusModule", {}).get("lastUpdatePostDateStruct", {}).get("date", "")
        sponsor = ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "")
        phases = ",".join(ps.get("designModule", {}).get("phases", []) or [])
        masking = ps.get("designModule", {}).get("designInfo", {}).get("maskingInfo", {}).get("masking", "")
        enroll_n = ps.get("designModule", {}).get("enrollmentInfo", {}).get("count", "")

        if not has_res:
            meta_rows.append(
                {
                    "trial_name": spec["trial_name"],
                    "nct_id": nct,
                    "drug": spec["drug"],
                    "drug_class": spec["drug_class"],
                    "comparator": spec["comparator"],
                    "comparator_stratum": spec["comparator_stratum"],
                    "ms_phenotype": spec["ms_phenotype"],
                    "design_role": spec["design_role"],
                    "masking": masking,
                    "has_ctgov_results": False,
                    "overall_status": status,
                    "phases": phases,
                    "lead_sponsor": sponsor,
                    "enrollment_n": enroll_n,
                    "initial_flow_started_n": np.nan,
                    "results_first_post_date": results_first_post,
                    "last_update_post_date": last_update,
                    "period_extracted": spec["period_extracted"],
                    "allocation_ratio": spec["allocation_ratio"],
                    "ae_time_frame": "",
                    "meddra_version_selected": "",
                    "meddra_versions_present": "",
                    "superseded_sae_rows_dropped": 0,
                    "exp_n_sae": np.nan,
                    "ctrl_n_sae": np.nan,
                    "exp_any_sae": np.nan,
                    "ctrl_any_sae": np.nan,
                    "exp_n_deaths": np.nan,
                    "ctrl_n_deaths": np.nan,
                    "exp_deaths": np.nan,
                    "ctrl_deaths": np.nan,
                    "notes": "No structured adverseEventsModule on CT.gov; contextualized via peer-reviewed publication.",
                }
            )
            continue

        initial_flow_n, flow_death_notes = parse_participant_flow_summary(data)
        ae = data.get("resultsSection", {}).get("adverseEventsModule", {})
        time_frame = str(ae.get("timeFrame") or "").strip()
        eg_map = {eg["id"]: eg for eg in ae.get("eventGroups", [])}
        raw_sae = ae.get("seriousEvents", [])
        sae_events, sel_vocab, all_vocabs, dropped_dups = deduplicate_meddra_events(raw_sae)

        extra_notes = []
        if dropped_dups > 0:
            extra_notes.append(f"Deduplicated {dropped_dups} superseded SAE rows (retained {sel_vocab} from [{all_vocabs}]).")
        if spec["ole_groups_excluded"]:
            ole_deaths = sum(int(eg_map[g].get("deathsNumAffected") or 0) for g in spec["ole_groups_excluded"] if g in eg_map)
            ole_sae = sum(int(eg_map[g].get("seriousNumAffected") or 0) for g in spec["ole_groups_excluded"] if g in eg_map)
            extra_notes.append(f"Excluded non-randomized OLE/LTFU groups ({','.join(spec['ole_groups_excluded'])}; OLE SAEs={ole_sae}, deaths={ole_deaths}).")

        exp_ids = spec["exp_groups_primary"]
        ctrl_ids = spec["ctrl_groups"]

        exp_n_sae = sum(int(eg_map[g].get("seriousNumAtRisk") or 0) for g in exp_ids)
        exp_any_sae = sum(int(eg_map[g].get("seriousNumAffected") or 0) for g in exp_ids)
        ctrl_n_sae = sum(int(eg_map[g].get("seriousNumAtRisk") or 0) for g in ctrl_ids) if ctrl_ids else np.nan
        ctrl_any_sae = sum(int(eg_map[g].get("seriousNumAffected") or 0) for g in ctrl_ids) if ctrl_ids else np.nan

        exp_deaths_avail = all(eg_map[g].get("deathsNumAtRisk") is not None for g in exp_ids)
        ctrl_deaths_avail = bool(ctrl_ids) and all(eg_map[g].get("deathsNumAtRisk") is not None for g in ctrl_ids)
        exp_n_deaths = sum(int(eg_map[g].get("deathsNumAtRisk") or 0) for g in exp_ids) if exp_deaths_avail else np.nan
        exp_deaths = sum(int(eg_map[g].get("deathsNumAffected") or 0) for g in exp_ids) if exp_deaths_avail else np.nan
        ctrl_n_deaths = sum(int(eg_map[g].get("deathsNumAtRisk") or 0) for g in ctrl_ids) if ctrl_deaths_avail else np.nan
        ctrl_deaths = sum(int(eg_map[g].get("deathsNumAffected") or 0) for g in ctrl_ids) if ctrl_deaths_avail else np.nan

        if not exp_deaths_avail:
            flow_detail = "; ".join(flow_death_notes) if flow_death_notes else "none listed in participantFlowModule"
            extra_notes.append(
                f"Pre-2017 FDAAA submission: all-cause mortality table omitted in CT.gov adverseEventsModule "
                f"(excluded from mortality pooling; dynamically parsed participantFlowModule death discontinuations: {flow_detail})."
            )

        # CLAD CROSS lymphopenia otherEvent note
        if nct == "NCT04934800":
            for oe in ae.get("otherEvents", []):
                if str(oe.get("term") or "").strip().lower() == "lymphopenia":
                    lcnt = sum(int(st.get("numAffected") or 0) for st in oe.get("stats", []) if st.get("groupId") == "EG000")
                    extra_notes.append(f"Other AEs include Lymphopenia in {lcnt}/{exp_n_sae} ({lcnt / exp_n_sae * 100:.2f}%) participants.")

        meta_rows.append(
            {
                "trial_name": spec["trial_name"],
                "nct_id": nct,
                "drug": spec["drug"],
                "drug_class": spec["drug_class"],
                "comparator": spec["comparator"],
                "comparator_stratum": spec["comparator_stratum"],
                "ms_phenotype": spec["ms_phenotype"],
                "design_role": spec["design_role"],
                "masking": masking,
                "has_ctgov_results": True,
                "overall_status": status,
                "phases": phases,
                "lead_sponsor": sponsor,
                "enrollment_n": enroll_n,
                "initial_flow_started_n": initial_flow_n,
                "results_first_post_date": results_first_post,
                "last_update_post_date": last_update,
                "period_extracted": spec["period_extracted"],
                "allocation_ratio": spec["allocation_ratio"],
                "ae_time_frame": time_frame,
                "meddra_version_selected": sel_vocab,
                "meddra_versions_present": all_vocabs,
                "superseded_sae_rows_dropped": dropped_dups,
                "exp_n_sae": exp_n_sae,
                "ctrl_n_sae": ctrl_n_sae,
                "exp_any_sae": exp_any_sae,
                "ctrl_any_sae": ctrl_any_sae,
                "exp_n_deaths": exp_n_deaths,
                "ctrl_n_deaths": ctrl_n_deaths,
                "exp_deaths": exp_deaths,
                "ctrl_deaths": ctrl_deaths,
                "notes": " ".join(extra_notes),
            }
        )

        # Build dose subsets to extract (primary + approved 3.5 mg/kg sensitivity for cladribine RCTs)
        dose_variants = [("primary", exp_ids)]
        if spec["exp_groups_approved_dose"] != exp_ids:
            dose_variants.append(("approved_35mg_only", spec["exp_groups_approved_dose"]))

        for dose_tag, e_ids in dose_variants:
            e_n_sae = sum(int(eg_map[g].get("seriousNumAtRisk") or 0) for g in e_ids)
            e_any_sae = sum(int(eg_map[g].get("seriousNumAffected") or 0) for g in e_ids)
            c_n_sae = sum(int(eg_map[g].get("seriousNumAtRisk") or 0) for g in ctrl_ids) if ctrl_ids else 0
            c_any_sae = sum(int(eg_map[g].get("seriousNumAffected") or 0) for g in ctrl_ids) if ctrl_ids else 0

            # 1. Exact unique-subject any_serious_ae
            event_rows.append(
                {
                    "trial_name": spec["trial_name"],
                    "nct_id": nct,
                    "drug": spec["drug"],
                    "drug_class": spec["drug_class"],
                    "comparator": spec["comparator"],
                    "comparator_stratum": spec["comparator_stratum"],
                    "design_role": spec["design_role"],
                    "dose_cohort": dose_tag,
                    "endpoint": "any_serious_ae",
                    "endpoint_label": "Any Serious Adverse Event (exact unique subjects)",
                    "count_type": "exact_unique_subjects",
                    "exp_n": e_n_sae,
                    "exp_events_ub": e_any_sae,
                    "exp_events_lb": e_any_sae,
                    "exp_raw_pt_sum": e_any_sae,
                    "exp_pct_ub": round(e_any_sae / e_n_sae * 100.0, 2) if e_n_sae else np.nan,
                    "ctrl_n": c_n_sae if ctrl_ids else np.nan,
                    "ctrl_events_ub": c_any_sae if ctrl_ids else np.nan,
                    "ctrl_events_lb": c_any_sae if ctrl_ids else np.nan,
                    "ctrl_raw_pt_sum": c_any_sae if ctrl_ids else np.nan,
                    "ctrl_pct_ub": round(c_any_sae / c_n_sae * 100.0, 2) if c_n_sae else np.nan,
                    "matched_terms_exp": "eventGroups.seriousNumAffected",
                    "matched_terms_ctrl": "eventGroups.seriousNumAffected" if ctrl_ids else "",
                }
            )

            # 2. Exact unique-subject all_cause_mortality (only when posted in CT.gov)
            e_d_avail = all(eg_map[g].get("deathsNumAtRisk") is not None for g in e_ids)
            c_d_avail = (not ctrl_ids) or all(eg_map[g].get("deathsNumAtRisk") is not None for g in ctrl_ids)
            if e_d_avail and c_d_avail:
                e_n_d = sum(int(eg_map[g].get("deathsNumAtRisk") or 0) for g in e_ids)
                e_d = sum(int(eg_map[g].get("deathsNumAffected") or 0) for g in e_ids)
                c_n_d = sum(int(eg_map[g].get("deathsNumAtRisk") or 0) for g in ctrl_ids) if ctrl_ids else 0
                c_d = sum(int(eg_map[g].get("deathsNumAffected") or 0) for g in ctrl_ids) if ctrl_ids else 0
                event_rows.append(
                    {
                        "trial_name": spec["trial_name"],
                        "nct_id": nct,
                        "drug": spec["drug"],
                        "drug_class": spec["drug_class"],
                        "comparator": spec["comparator"],
                        "comparator_stratum": spec["comparator_stratum"],
                        "design_role": spec["design_role"],
                        "dose_cohort": dose_tag,
                        "endpoint": "all_cause_mortality",
                        "endpoint_label": "All-Cause Mortality (exact unique subjects)",
                        "count_type": "exact_unique_subjects",
                        "exp_n": e_n_d,
                        "exp_events_ub": e_d,
                        "exp_events_lb": e_d,
                        "exp_raw_pt_sum": e_d,
                        "exp_pct_ub": round(e_d / e_n_d * 100.0, 2) if e_n_d else np.nan,
                        "ctrl_n": c_n_d if ctrl_ids else np.nan,
                        "ctrl_events_ub": c_d if ctrl_ids else np.nan,
                        "ctrl_events_lb": c_d if ctrl_ids else np.nan,
                        "ctrl_raw_pt_sum": c_d if ctrl_ids else np.nan,
                        "ctrl_pct_ub": round(c_d / c_n_d * 100.0, 2) if c_n_d else np.nan,
                        "matched_terms_exp": "eventGroups.deathsNumAffected",
                        "matched_terms_ctrl": "eventGroups.deathsNumAffected" if ctrl_ids else "",
                    }
                )

            # 3. MedDRA PT baskets (report both zero-overlap PT sum UB capped at any_sae AND max-single-PT LB)
            for b_key, b_label, matcher in baskets:
                e_raw, e_lb, e_terms = sum_arm_basket(sae_events, e_ids, matcher)
                e_ub = min(e_raw, e_any_sae)
                if ctrl_ids:
                    c_raw, c_lb, c_terms = sum_arm_basket(sae_events, ctrl_ids, matcher)
                    c_ub = min(c_raw, c_any_sae)
                else:
                    c_raw, c_lb, c_ub, c_terms = np.nan, np.nan, np.nan, []

                event_rows.append(
                    {
                        "trial_name": spec["trial_name"],
                        "nct_id": nct,
                        "drug": spec["drug"],
                        "drug_class": spec["drug_class"],
                        "comparator": spec["comparator"],
                        "comparator_stratum": spec["comparator_stratum"],
                        "design_role": spec["design_role"],
                        "dose_cohort": dose_tag,
                        "endpoint": b_key,
                        "endpoint_label": b_label,
                        "count_type": "meddra_pt_basket_bounds",
                        "exp_n": e_n_sae,
                        "exp_events_ub": e_ub,
                        "exp_events_lb": e_lb,
                        "exp_raw_pt_sum": e_raw,
                        "exp_pct_ub": round(e_ub / e_n_sae * 100.0, 2) if e_n_sae else np.nan,
                        "ctrl_n": c_n_sae if ctrl_ids else np.nan,
                        "ctrl_events_ub": c_ub,
                        "ctrl_events_lb": c_lb,
                        "ctrl_raw_pt_sum": c_raw,
                        "ctrl_pct_ub": round(float(c_ub) / c_n_sae * 100.0, 2) if (ctrl_ids and c_n_sae) else np.nan,
                        "matched_terms_exp": "; ".join(e_terms),
                        "matched_terms_ctrl": "; ".join(c_terms),
                    }
                )

    df_meta = pd.DataFrame(meta_rows)
    df_ev = pd.DataFrame(event_rows)

    # Homogeneous comparator pooling strata (STRICTLY RCTs only; never mixing comparators!)
    strata_defs = [
        ("ofatumumab_vs_teriflunomide", "Ofatumumab SC vs Teriflunomide (ASCLEPIOS I/II)", "primary", lambda r: r["drug"] == "Ofatumumab" and r["comparator_stratum"] == "teriflunomide"),
        ("ublituximab_vs_teriflunomide", "Ublituximab IV vs Teriflunomide (ULTIMATE I/II)", "primary", lambda r: r["drug"] == "Ublituximab" and r["comparator_stratum"] == "teriflunomide"),
        ("anti_cd20_vs_teriflunomide", "All Anti-CD20 vs Teriflunomide (ASCLEPIOS + ULTIMATE)", "primary", lambda r: r["comparator_stratum"] == "teriflunomide"),
        ("ocrelizumab_vs_ifnb1a", "Ocrelizumab IV vs IFN beta-1a (OPERA I/II DB)", "primary", lambda r: r["comparator_stratum"] == "interferon_beta_1a"),
        ("ocrelizumab_vs_placebo", "Ocrelizumab IV vs Placebo (ORATORIO DB, PPMS)", "primary", lambda r: r["comparator_stratum"] == "placebo_ocrelizumab"),
        ("cladribine_all_vs_placebo", "Cladribine All Doses vs Placebo (CLARITY + ORACLE ITP)", "primary", lambda r: r["comparator_stratum"] == "placebo_cladribine"),
        ("cladribine_35mg_vs_placebo", "Cladribine 3.5 mg/kg vs Placebo (FDA-Approved Dose Sensitivity)", "approved_35mg_only", lambda r: r["comparator_stratum"] == "placebo_cladribine"),
    ]

    endpoints_order = [
        "any_serious_ae",
        "all_cause_mortality",
        "serious_infections",
        "serious_pneumonia_sepsis_zoster",
        "malignant_neoplasms",
        "breast_malignancy",
        "hematologic_cytopenia_sae",
        "immune_mediated_colitis_sae",
        "infusion_injection_hypersens_sae",
        "pml_sae",
        "hypogammaglobulinemia_sae",
    ]

    meta_summary_rows: list[dict[str, Any]] = []
    # Store subgroup Peto logOR/SE for formal SC-Ofatumumab vs IV-Ublituximab Cochran Q_between test
    subgroup_cache: dict[tuple[str, str], dict[str, Any]] = {}

    rct_df = df_ev[df_ev["design_role"] == "pivotal_rct"].copy()

    for s_id, s_label, dose_tag, filt_fn in strata_defs:
        sub_base = rct_df[rct_df["dose_cohort"] == dose_tag]
        sub_base = sub_base[sub_base.apply(filt_fn, axis=1)]
        for ep in endpoints_order:
            ep_df = sub_base[sub_base["endpoint"] == ep]
            if ep_df.empty:
                continue
            ep_label = str(ep_df.iloc[0]["endpoint_label"])
            ctype = str(ep_df.iloc[0]["count_type"])

            studies_ub = [
                (str(r["trial_name"]), int(r["exp_events_ub"]), int(r["exp_n"]), int(r["ctrl_events_ub"]), int(r["ctrl_n"]))
                for _, r in ep_df.iterrows()
            ]
            studies_lb = [
                (str(r["trial_name"]), int(r["exp_events_lb"]), int(r["exp_n"]), int(r["ctrl_events_lb"]), int(r["ctrl_n"]))
                for _, r in ep_df.iterrows()
            ]

            peto_ub = peto_meta(studies_ub)
            mh_ub = mh_meta(studies_ub)
            dl_ub = dl_random_effects_meta(studies_ub)
            peto_lb = peto_meta(studies_lb)

            exp_lb_sum = sum(s[1] for s in studies_lb)
            ctrl_lb_sum = sum(s[3] for s in studies_lb)

            row = {
                "stratum_id": s_id,
                "stratum_label": s_label,
                "dose_cohort": dose_tag,
                "endpoint": ep,
                "endpoint_label": ep_label,
                "count_type": ctype,
                "k_trials": peto_ub["k_trials"],
                "k_informative": peto_ub["k_informative"],
                "exp_events_ub": peto_ub["exp_events"],
                "exp_events_lb": exp_lb_sum,
                "exp_n": peto_ub["exp_n"],
                "exp_pct_ub": round(peto_ub["exp_events"] / peto_ub["exp_n"] * 100.0, 2) if peto_ub["exp_n"] else np.nan,
                "ctrl_events_ub": peto_ub["ctrl_events"],
                "ctrl_events_lb": ctrl_lb_sum,
                "ctrl_n": peto_ub["ctrl_n"],
                "ctrl_pct_ub": round(peto_ub["ctrl_events"] / peto_ub["ctrl_n"] * 100.0, 2) if peto_ub["ctrl_n"] else np.nan,
                "peto_or": peto_ub["peto_or"],
                "peto_ci_lo": peto_ub["peto_ci_lo"],
                "peto_ci_hi": peto_ub["peto_ci_hi"],
                "peto_p": peto_ub["peto_p"],
                "q_bh": np.nan,
                "peto_q": peto_ub["peto_q"],
                "peto_i2_pct": peto_ub["peto_i2_pct"],
                "peto_or_lb": peto_lb["peto_or"],
                "peto_ci_lo_lb": peto_lb["peto_ci_lo"],
                "peto_ci_hi_lb": peto_lb["peto_ci_hi"],
                "peto_p_lb": peto_lb["peto_p"],
                "q_bh_lb": np.nan,
                "mh_or": mh_ub["mh_or"],
                "mh_ci_lo": mh_ub["mh_ci_lo"],
                "mh_ci_hi": mh_ub["mh_ci_hi"],
                "dl_or": dl_ub["dl_or"],
                "dl_ci_lo": dl_ub["dl_ci_lo"],
                "dl_ci_hi": dl_ub["dl_ci_hi"],
                "dl_p": dl_ub["dl_p"],
                "dl_tau2": dl_ub["dl_tau2"],
                "fisher_pooled_p": peto_ub["fisher_pooled_p"],
                "q_between_sc_vs_iv": np.nan,
                "p_interaction_sc_vs_iv": np.nan,
                "q_bh_interaction_sc_vs_iv": np.nan,
            }
            meta_summary_rows.append(row)
            subgroup_cache[(s_id, ep)] = peto_ub

    # Compute formal Cochran Q_between interaction test: SC Ofatumumab vs IV Ublituximab (both vs Teriflunomide)
    inter_indices = []
    inter_pvals = []
    for idx, row in enumerate(meta_summary_rows):
        if row["stratum_id"] != "anti_cd20_vs_teriflunomide":
            continue
        ep = row["endpoint"]
        p_omb = subgroup_cache.get(("ofatumumab_vs_teriflunomide", ep))
        p_ubl = subgroup_cache.get(("ublituximab_vs_teriflunomide", ep))
        if p_omb and p_ubl and not math.isnan(p_omb["peto_log_or"]) and not math.isnan(p_ubl["peto_log_or"]):
            diff = p_omb["peto_log_or"] - p_ubl["peto_log_or"]
            var_diff = p_omb["peto_se_log_or"] ** 2 + p_ubl["peto_se_log_or"] ** 2
            q_bet = (diff * diff) / var_diff
            p_int = float(stats.chi2.sf(q_bet, df=1))
            row["q_between_sc_vs_iv"] = q_bet
            row["p_interaction_sc_vs_iv"] = p_int
            inter_indices.append(idx)
            inter_pvals.append(p_int)

    bh_q = bh_fdr(inter_pvals)
    for idx, qv in zip(inter_indices, bh_q):
        meta_summary_rows[idx]["q_bh_interaction_sc_vs_iv"] = qv

    # Compute BH-FDR across all estimable Pillar 1 pooled Peto tests (both UB primary and LB sensitivity)
    p1_ub_pvals = [float(r["peto_p"]) if pd.notna(r["peto_p"]) else float("nan") for r in meta_summary_rows]
    p1_lb_pvals = [float(r["peto_p_lb"]) if pd.notna(r["peto_p_lb"]) else float("nan") for r in meta_summary_rows]
    p1_ub_q = bh_fdr(p1_ub_pvals)
    p1_lb_q = bh_fdr(p1_lb_pvals)
    for idx, (qu, ql) in enumerate(zip(p1_ub_q, p1_lb_q)):
        meta_summary_rows[idx]["q_bh"] = qu
        meta_summary_rows[idx]["q_bh_lb"] = ql

    df_summary = pd.DataFrame(meta_summary_rows)
    n_est_ub = int(df_summary["peto_p"].notna().sum())
    n_fdr_ub = int((df_summary["q_bh"] < 0.05).sum())
    n_fdr_lb = int((df_summary["q_bh_lb"] < 0.05).sum())
    print(f"[Pillar 1] Estimable pooled Peto tests: {n_est_ub} | BH-FDR q<0.05 (UB): {n_fdr_ub}/{n_est_ub} | (LB): {n_fdr_lb}/{n_est_ub}")

    df_meta.to_csv(ROOT / "ctgov_ms_trial_metadata.csv", index=False)
    df_ev.to_csv(ROOT / "ctgov_ms_sae_events.csv", index=False)
    df_summary.to_csv(ROOT / "ctgov_ms_meta_summary.csv", index=False)

    print(f"[Pillar 1] Saved ctgov_ms_trial_metadata.csv ({len(df_meta)} trials)")
    print(f"[Pillar 1] Saved ctgov_ms_sae_events.csv ({len(df_ev)} rows)")
    print(f"[Pillar 1] Saved ctgov_ms_meta_summary.csv ({len(df_summary)} pooled summaries)\n")

    # Print key executive table
    cols = [
        "stratum_id",
        "endpoint",
        "k_trials",
        "exp_events_lb",
        "exp_events_ub",
        "exp_n",
        "ctrl_events_lb",
        "ctrl_events_ub",
        "ctrl_n",
        "peto_or",
        "peto_ci_lo",
        "peto_ci_hi",
        "peto_p",
        "q_bh",
        "peto_or_lb",
        "peto_p_lb",
        "peto_i2_pct",
    ]
    key_eps = ["any_serious_ae", "all_cause_mortality", "serious_infections", "serious_pneumonia_sepsis_zoster", "malignant_neoplasms", "breast_malignancy", "hematologic_cytopenia_sae", "infusion_injection_hypersens_sae", "pml_sae", "hypogammaglobulinemia_sae"]
    pd.set_option("display.max_rows", 120)
    pd.set_option("display.max_columns", 22)
    pd.set_option("display.width", 240)
    print(df_summary[df_summary["endpoint"].isin(key_eps)][cols].to_string(index=False))


if __name__ == "__main__":
    main()
