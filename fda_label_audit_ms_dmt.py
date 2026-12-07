#!/usr/bin/env python3
"""Pillar 4: Dynamically Parsed Live OpenFDA USPI Regulatory Disclosure Audit.

100% dynamic text/regex parsing across OpenFDA drug/label.json SPL records with
ZERO brand-specific conditional overrides or hardcoded safety assertions.

Audits current FDA United States Prescribing Information (USPI) for:
  Ocrevus (ocrelizumab IV), Ocrevus Zunovo (ocrelizumab/hyaluronidase-ocsq SC),
  Kesimpta (ofatumumab SC), Briumvi (ublituximab-xiiy IV), Rituxan (rituximab IV),
  Mavenclad (cladribine oral), Tysabri (natalizumab IV), and Gilenya (fingolimod oral).

Output:
  - fda_label_audit_ms_dmt.csv
"""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path
from typing import Any

import pandas as pd

from openfda_client import fetch_openfda_json, is_validated_openfda_not_found

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".cache" / "openfda_labels"
LABEL_BASE = "https://api.fda.gov/drug/label.json"

PRODUCT_QUERIES: list[dict[str, str]] = [
    {"product_id": "ocrevus", "brand_query": "OCREVUS", "exclude_phrase": "ZUNOVO", "display_name": "Ocrevus (ocrelizumab IV)", "generic": "Ocrelizumab"},
    {"product_id": "ocrevus_zunovo", "brand_query": "OCREVUS ZUNOVO", "exclude_phrase": "", "display_name": "Ocrevus Zunovo (ocrelizumab SC)", "generic": "Ocrelizumab / hyaluronidase-ocsq"},
    {"product_id": "kesimpta", "brand_query": "KESIMPTA", "exclude_phrase": "", "display_name": "Kesimpta (ofatumumab SC)", "generic": "Ofatumumab"},
    {"product_id": "briumvi", "brand_query": "BRIUMVI", "exclude_phrase": "", "display_name": "Briumvi (ublituximab IV)", "generic": "Ublituximab-xiiy"},
    {"product_id": "rituxan", "brand_query": "RITUXAN", "exclude_phrase": "HYCELA", "display_name": "Rituxan (rituximab IV)", "generic": "Rituximab"},
    {"product_id": "mavenclad", "brand_query": "MAVENCLAD", "exclude_phrase": "", "display_name": "Mavenclad (cladribine oral)", "generic": "Cladribine"},
    {"product_id": "tysabri", "brand_query": "TYSABRI", "exclude_phrase": "", "display_name": "Tysabri (natalizumab IV)", "generic": "Natalizumab"},
    {"product_id": "gilenya", "brand_query": "GILENYA", "exclude_phrase": "", "display_name": "Gilenya (fingolimod oral)", "generic": "Fingolimod"},
]


def _join_field(rec: dict[str, Any], *keys: str) -> str:
    parts: list[str] = []
    for k in keys:
        val = rec.get(k)
        if isinstance(val, list):
            parts.extend(str(x) for x in val)
        elif isinstance(val, str):
            parts.append(val)
    return "\n".join(parts)


def fetch_latest_brand_label(brand_query: str, exclude_phrase: str = "") -> tuple[dict[str, Any] | None, str]:
    search = f'openfda.brand_name:"{brand_query}"'
    q = urllib.parse.quote(search, safe=':+"()[]').replace("%20", "+")
    url = f"{LABEL_BASE}?search={q}&limit=100"
    payload = fetch_openfda_json(url, cache_dir=CACHE_DIR)
    if "error" in payload:
        if is_validated_openfda_not_found(payload["error"]):
            return None, ""
        raise RuntimeError(f"OpenFDA drug/label API error for {brand_query}: {payload['error']}")
    if payload.get("_openfda_not_found"):
        return None, ""

    last_upd = str(payload.get("meta", {}).get("last_updated", ""))
    candidates = []
    target_up = brand_query.upper()
    excl_up = exclude_phrase.upper()

    for rec in payload.get("results", []):
        ofda = rec.get("openfda", {})
        brands = [str(b).upper().strip() for b in ofda.get("brand_name", [])]
        if not any(target_up in b for b in brands):
            continue
        if excl_up and any(excl_up in b for b in brands):
            continue
        # Prefer exact brand match and human prescription drug labels with warnings_and_cautions
        exact_match = any(b == target_up for b in brands)
        has_wp = bool(rec.get("warnings_and_cautions") or rec.get("warnings"))
        eff = str(rec.get("effective_time", "00000000"))
        ver = int(str(rec.get("version", "0")) if str(rec.get("version", "0")).isdigit() else 0)
        candidates.append((exact_match, has_wp, eff, ver, rec))

    if not candidates:
        return None, last_upd
    candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
    return candidates[0][4], last_upd


def classify_domain_tier(
    boxed_txt: str,
    wp_txt: str,
    ar_txt: str,
    cp_txt: str,
    full_txt: str,
    pattern: re.Pattern[str],
) -> tuple[str, int]:
    """Uniform hierarchical tier classifier across USPI sections (3=Boxed, 2=W&P, 1=AR/ClinPharm/Other, 0=None).

    Strictly separates Warnings & Precautions from Contraindications.
    """
    if boxed_txt and pattern.search(boxed_txt):
        return "Boxed Warning", 3
    if wp_txt and pattern.search(wp_txt):
        return "Warnings & Precautions", 2
    if ar_txt and pattern.search(ar_txt):
        return "Adverse Reactions / Postmarketing", 1
    if cp_txt and pattern.search(cp_txt):
        return "Clinical Pharmacology", 1
    if full_txt and pattern.search(full_txt):
        return "Other Section Only", 1
    return "Not Mentioned", 0


def parse_boxed_warning_domains(boxed_txt: str) -> str:
    """Dynamically extract standard Boxed Warning topics from boxed_warning SPL text."""
    if not boxed_txt.strip():
        return ""
    domain_patterns = [
        ("Infusion-Related Reactions", re.compile(r"infusion[- ]related\s+reaction", re.I)),
        ("Severe Mucocutaneous Reactions", re.compile(r"severe\s+mucocutaneous\s+reaction", re.I)),
        ("HBV Reactivation", re.compile(r"hepatitis\s+B\s+(?:virus\s+)?reactivation|\bHBV\b", re.I)),
        ("PML", re.compile(r"progressive\s+multifocal\s+leukoencephalopathy|\bPML\b", re.I)),
        ("Malignancies", re.compile(r"\bmalignanc(?:y|ies)\b", re.I)),
        ("Teratogenicity", re.compile(r"teratogenicit|embryo[- ]fetal", re.I)),
    ]
    found = [label for label, pat in domain_patterns if pat.search(boxed_txt)]
    return "; ".join(found)


def extract_snippet(text: str, pattern: re.Pattern[str], max_len: int = 160) -> str:
    m = pattern.search(text)
    if not m:
        return ""
    start = max(0, m.start() - 40)
    end = min(len(text), m.end() + 100)
    snip = re.sub(r"\s+", " ", text[start:end]).strip()
    return snip[:max_len]


def main() -> None:
    print("[Pillar 4] Auditing live OpenFDA drug/label.json USPIs dynamically...")

    # Uniform domain regexes applied identically to every product (zero brand-specific conditionals)
    re_pml = re.compile(r"progressive\s+multifocal\s+leukoencephalopathy|\bPML\b|JC\s+virus", re.I)
    re_pml_carry = re.compile(r"natalizumab|prior\s+(?:or\s+concurrent\s+)?immunosuppress|prior\s+treatment|treated\s+previously|baseline.{0,30}magnetic\s+resonance\s+imaging", re.I)
    re_hypogamma = re.compile(r"hypogammaglobulin[ae]mia|immunoglobulin(?:s)?\s+(?:level|decrease|reduction|depletion)|quantitative\s+serum\s+immunoglobulin|decreased\s+Ig[GM]", re.I)
    re_igg_monitor = re.compile(r"(?:monitor|measure|assess|check|obtain|test).{0,60}(?:quantitative\s+serum\s+immunoglobulin|immunoglobulin\s+level|\bIgG\b|\bIgM\b)", re.I)
    re_colitis = re.compile(r"immune[- ]mediated\s+colitis|immune[- ]mediated\s+enterocolitis|ulcerative\s+colitis|microscopic\s+colitis", re.I)
    re_breast = re.compile(r"breast\s+cancer(?!\s+resistance\s+protein)|breast\s+malignan|mammogra", re.I)
    re_malignancy = re.compile(r"(?:risk\s+of\s+malignan|malignancies\s*:|5\.\d+\s+malignan|treatment\s+with\s+\w+\s+may\s+increase\s+the\s+risk\s+of\s+malignan|breast\s+cancer(?!\s+resistance\s+protein)|basal\s+cell\s+carcinoma|cutaneous\s+malignan|skin\s+malignan|secondary\s+malignan)", re.I)
    re_hbv = re.compile(r"hepatitis\s+B\s+(?:virus\s+)?(?:reactivation|screening|infection)|\bHBV\b|HBsAg", re.I)
    re_hbv_screen = re.compile(r"(?:screen|test).{0,80}(?:HBV|hepatitis\s+B|HBsAg|anti-HBc)", re.I)
    re_zoster = re.compile(r"herpes\s+zoster|varicella[- ]zoster|\bVZV\b", re.I)
    re_zoster_proph = re.compile(
        r"(?:anti[- ]?herpes\s+prophylaxis"
        r"|(?:herpes\s+zoster|varicella[- ]zoster|\bVZV\b).{0,90}(?:prophylax|vaccin|antiviral|immuniz)"
        r"|(?:prophylax|vaccin|immuniz).{0,90}(?:herpes\s+zoster|varicella[- ]zoster|zoster\s+vaccine|\bVZV\b))",
        re.I,
    )
    re_neutro = re.compile(r"neutropenia|febrile\s+neutropenia|agranulocytosis|decreased\s+neutrophil\s+(?:levels?|counts?)|decrease\s+in\s+(?:the\s+)?neutrophil\s+(?:levels?|counts?)|neutrophil\s+counts?\s+(?:decreased|below|less\s+than)", re.I)
    re_late_neutro = re.compile(r"late[- ]onset\s+neutropenia|delayed\s+neutropenia", re.I)
    re_pml_postmarketing = re.compile(r"post[- ]?marketing.{0,700}(?:progressive\s+multifocal\s+leukoencephalopathy|\bPML\b)", re.I | re.S)
    re_lympho = re.compile(r"lymphopenia|decreased\s+lymphocyte|lymphocyte\s+count(?:s)?", re.I)
    re_infusion = re.compile(r"infusion[- ]related\s+reaction|infusion\s+reaction|injection[- ]related\s+reaction|anaphylax", re.I)

    rows: list[dict[str, Any]] = []
    for pq in PRODUCT_QUERIES:
        rec, last_upd = fetch_latest_brand_label(pq["brand_query"], pq["exclude_phrase"])
        if rec is None:
            rows.append(
                {
                    "product_id": pq["product_id"],
                    "display_name": pq["display_name"],
                    "generic": pq["generic"],
                    "indexed_in_openfda_label": False,
                    "openfda_last_updated": last_upd,
                    "spl_set_id": "",
                    "spl_version": "",
                    "effective_time": "",
                    "has_boxed_warning": False,
                    "boxed_warning_excerpt": "",
                }
            )
            continue

        boxed = _join_field(rec, "boxed_warning")
        wp = _join_field(rec, "warnings_and_cautions", "warnings")
        contra = _join_field(rec, "contraindications")
        ar = _join_field(rec, "adverse_reactions")
        cp = _join_field(rec, "clinical_pharmacology")
        dosage = _join_field(rec, "dosage_and_administration", "indications_and_usage", "use_in_specific_populations", "clinical_studies")
        full_txt = "\n".join([boxed, wp, contra, ar, cp, dosage])

        eff_raw = str(rec.get("effective_time", ""))
        eff_iso = f"{eff_raw[:4]}-{eff_raw[4:6]}-{eff_raw[6:8]}" if len(eff_raw) == 8 else eff_raw

        pml_tier, pml_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_pml)
        hypo_tier, hypo_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_hypogamma)
        col_tier, col_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_colitis)
        br_tier, br_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_breast)
        mal_tier, mal_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_malignancy)
        hbv_tier, hbv_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_hbv)
        vzv_tier, vzv_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_zoster)
        neu_tier, neu_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_neutro)
        lym_tier, lym_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_lympho)
        inf_tier, inf_score = classify_domain_tier(boxed, wp, ar, cp, full_txt, re_infusion)

        # Check PML carry-over / prior immunosuppressant language across ALL PML mentions in Boxed/W&P/AR
        pml_windows: list[str] = []
        for sec in (boxed, wp, ar):
            for m_pml in re_pml.finditer(sec):
                pml_windows.append(sec[max(0, m_pml.start() - 120) : min(len(sec), m_pml.end() + 700)])
        pml_context = " ".join(pml_windows)
        has_pml_carry = bool(pml_context and re_pml_carry.search(pml_context))
        pm_match = re.search(r"post[- ]?marketing\s+experience.*", ar, re.I | re.S)
        pm_ar_txt = pm_match.group(0) if pm_match else ""
        has_pml_postmarketing = bool(re_pml.search(pm_ar_txt) or re_pml_postmarketing.search(wp))
        has_igg_mon = bool(re_igg_monitor.search(wp + "\n" + dosage))
        has_hbv_scr = bool(re_hbv_screen.search(boxed + "\n" + wp + "\n" + dosage))
        has_vzv_pro = bool(re_zoster_proph.search(wp + "\n" + dosage))
        has_late_neu = bool(re_late_neutro.search(full_txt))

        boxed_domains = parse_boxed_warning_domains(boxed)
        boxed_clean = re.sub(r"\s+", " ", boxed).strip()[:260]
        rows.append(
            {
                "product_id": pq["product_id"],
                "display_name": pq["display_name"],
                "generic": pq["generic"],
                "indexed_in_openfda_label": True,
                "openfda_last_updated": last_upd,
                "spl_set_id": str(rec.get("set_id", "")),
                "spl_version": str(rec.get("version", "")),
                "effective_time": eff_iso,
                "has_boxed_warning": bool(boxed.strip()),
                "boxed_warning_domains": boxed_domains,
                "boxed_warning_excerpt": boxed_clean,
                "pml_tier": pml_tier,
                "pml_score": pml_score,
                "pml_carryover_prior_dmt_mentioned": has_pml_carry,
                "pml_postmarketing_explicit": has_pml_postmarketing,
                "pml_excerpt": extract_snippet(wp if re_pml.search(wp) else boxed, re_pml, max_len=200),
                "hypogammaglobulinemia_tier": hypo_tier,
                "hypogammaglobulinemia_score": hypo_score,
                "igg_monitoring_mentioned": has_igg_mon,
                "immune_colitis_tier": col_tier,
                "immune_colitis_score": col_score,
                "immune_colitis_excerpt": extract_snippet(wp if re_colitis.search(wp) else ar, re_colitis),
                "breast_cancer_tier": br_tier,
                "breast_cancer_score": br_score,
                "malignancy_tier": mal_tier,
                "malignancy_score": mal_score,
                "hbv_reactivation_tier": hbv_tier,
                "hbv_reactivation_score": hbv_score,
                "hbv_screening_mentioned": has_hbv_scr,
                "herpes_zoster_tier": vzv_tier,
                "herpes_zoster_score": vzv_score,
                "zoster_prophylaxis_or_vaccine_mentioned": has_vzv_pro,
                "neutropenia_tier": neu_tier,
                "neutropenia_score": neu_score,
                "neutropenia_excerpt": extract_snippet(
                    wp if re_neutro.search(wp) else (ar if re_neutro.search(ar) else cp),
                    re_neutro,
                    max_len=180,
                ),
                "late_onset_neutropenia_mentioned": has_late_neu,
                "lymphopenia_tier": lym_tier,
                "lymphopenia_score": lym_score,
                "infusion_injection_tier": inf_tier,
                "infusion_injection_score": inf_score,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "fda_label_audit_ms_dmt.csv", index=False)
    print(f"[Pillar 4] Saved fda_label_audit_ms_dmt.csv ({len(df)} products)\n")

    show_cols = [
        "display_name",
        "effective_time",
        "has_boxed_warning",
        "pml_tier",
        "hypogammaglobulinemia_tier",
        "immune_colitis_tier",
        "breast_cancer_tier",
        "malignancy_tier",
        "hbv_reactivation_tier",
        "herpes_zoster_tier",
        "neutropenia_tier",
        "infusion_injection_tier",
    ]
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 240)
    print(df[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()
