# Comparative Infection, Hypogammaglobulinemia, Immune-Mediated Colitis, and Carry-Over PML Pharmacovigilance of Anti-CD20 Monoclonal Antibodies and Oral Cladribine in Multiple Sclerosis

Not yet passed internal AI review.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24923165.svg)](https://doi.org/10.5281/zenodo.24923165)

**Author:** Jacob M. Bailey (Independent Researcher, ORCID: [0009-0000-6433-5772](https://orcid.org/0009-0000-6433-5772))  
**Contact:** `jacob.michael.bailey@gmail.com`  
**Zenodo DOI:** [10.5281/zenodo.24923165](https://doi.org/10.5281/zenodo.24923165)  
**Preprint:** [`MS_Anti_CD20_Cladribine_Pharmacovigilance_Preprint.pdf`](MS_Anti_CD20_Cladribine_Pharmacovigilance_Preprint.pdf) | [`MS_Anti_CD20_Cladribine_Pharmacovigilance_Preprint.md`](MS_Anti_CD20_Cladribine_Pharmacovigilance_Preprint.md)

## Overview

This repository contains the complete, live-reproducible code, tracked empirical datasets, 300-DPI publication figures, and typeset preprint for a four-pillar translational pharmacovigilance study comparing continuous anti-CD20 monoclonal antibodies (ocrelizumab, ofatumumab, ublituximab, off-label rituximab) and pulsed oral cladribine tablets in multiple sclerosis (MS), contextualized alongside the **RIDOSE-MS** (PMID:43135276, Epub Nov 26, 2026) and Phase IV **CLAD CROSS** (PMID:43131496, Epub Dec 3, 2026) clinical studies:

1. **Pillar 1 — Pivotal ClinicalTrials.gov API v2 Safety Registry Synthesis (`ctgov_ms_dmt_safety_analysis.py`):** Strictly within-comparator synthesis of all nine double-blind, placebo- or non-anti-CD20 active-comparator pivotal Phase 3 MS registrational RCTs with posted adverse event modules (*N* = 7,286 analyzed SAE participants across 7,307 initial flow and 7,313 enrolled in ASCLEPIOS I/II, ULTIMATE I/II, OPERA I/II DB, ORATORIO DB, CLARITY, and ORACLE MS ITP; excluding open-label extensions, deduplicating 81 superseded MedDRA 22.0 rows in ASCLEPIOS II, exporting explicit zero-check PML and hypogammaglobulinemia baskets, and computing exact per-arm lower bounds and BH-FDR across all 53 estimable pooled Peto tests), alongside the separate open-label SC-vs-IV bridging trial OCARINA II (`NCT05232825`, *N* = 236) and descriptive single-arm Phase IV CLAD CROSS cohort (*N* = 256).
2. **Pillar 2 — MS-Indication-Stratified OpenFDA FAERS Surveillance (`faers_ms_dmt_analysis.py`):** Surveillance of 732,071 MS reports (335,227 `serious:1`, OpenFDA snapshot `2026-10-28`, dynamic max `receivedate` `2026-09-30`) across seven MS DMTs and 14 prespecified MedDRA endpoints, eight strictly disjoint MS head-to-head pairs, a same-drug Rituximab indication-shift control (MS-only vs Lymphoma/CLL [Broad] and RA-only), female-only breast cancer and single-PT `IMMUNE-MEDIATED ENTEROCOLITIS` sensitivities, union generic-plus-brand capture and Consumer-vs-HCP reporter auditing, and log-scale BH-FDR under both `all_reports` and `serious:1`.
3. **Pillar 3 — Co-Medication Forensics (`faers_ms_ddi_switch_forensics.py`):** Exact two-sided Fisher forensics across 172 disjoint MS contrasts examining natalizumab co-reporting in PML/fatal outcomes, S1P modulator co-reporting in lymphopenia/PML, IVIG replacement, systemic corticosteroids (including inverse IV-premedication associations), and anti-herpetic antivirals under both `all_reports` and `serious:1`.
4. **Pillar 4 — Live 2025–2026 FDA USPI Regulatory Disclosure Audit (`fda_label_audit_ms_dmt.py`):** Dynamic section-scoped SPL parsing (`limit=100` originator selection, OpenFDA `drug/label.json` snapshot `2026-12-04`) across Ocrevus, Ocrevus Zunovo, Kesimpta, Briumvi, Rituxan, Mavenclad, Tysabri, and Gilenya.

## Key Empirical Highlights

- **Class-Wide Anti-CD20 Immune-Mediated Colitis & Neutropenia Labeling Asymmetries:** Restricting to `serious:1` newly unmasked ublituximab immune-mediated colitis/IBD (ROR 1.39 → 3.12, *q*<sub>BH</sub> = 7.08 × 10⁻⁴) alongside already FDR-significant colitis/IBD across ocrelizumab (ROR 2.50, *q*<sub>BH</sub> = 4.56 × 10⁻⁴²), rituximab (ROR 1.83), and ofatumumab (ROR 1.68)—plus exact single-PT `IMMUNE-MEDIATED ENTEROCOLITIS` reports across all four anti-CD20 mAbs (`9, 1, 1, 1` vs `0` for cladribine/natalizumab/fingolimod)—despite 2026 FDA USPI Warnings & Precautions listing immune-mediated colitis exclusively for Ocrevus and Ocrevus Zunovo. Similarly, neutropenia is strongly disproportionate across all four anti-CD20 mAbs (ROR 3.74–7.29) yet omitted from the April 2026 Kesimpta USPI.
- **Hypogammaglobulinemia Disproportionality Hierarchy & Discordant Cohort Context:** In disjoint `serious:1` MS contrasts, ocrelizumab showed higher hypogammaglobulinemia reporting than subcutaneous ofatumumab (ROR 1.73, *q*<sub>BH</sub> = 1.33 × 10⁻⁵) and oral cladribine (ROR 11.20, *q*<sub>BH</sub> = 9.85 × 10⁻²²), while within rituximab, MS-only hypogammaglobulinemia exceeded Lymphoma/CLL (Broad) (ROR 2.73) and RA-only (ROR 5.12)—findings discussed alongside prospective observational evidence showing comparable IgG/IgM declines between ofatumumab and ocrelizumab after baseline and duration adjustment (PMID:42413316).
- **Natalizumab PML Co-Reporting & Sex/Indication Breast Cancer Resolution:** Natalizumab co-reporting accounted for 24.0% (6/25 ofatumumab; ROR 29.86) to 80.0% (4/5 cladribine; ROR 273.5) of serious MS PML reports (33.9% fingolimod, 46.4% ocrelizumab, 52.9% rituximab). Combined sex and MS-indication restriction resolved global ocrelizumab breast cancer enrichment (global `serious:1` ROR 1.70; global female-only ROR 1.21) to null versus Rest-of-MS (MS `serious:1` ROR 0.94; MS female-only ROR 0.98, *p* = 0.649), while modest residual head-to-head excess persisted versus ofatumumab (ROR 1.37) and rituximab (ROR 1.59).

## Repository Structure

| File | Description |
|---|---|
| `ctgov_ms_dmt_safety_analysis.py` | Pillar 1 ClinicalTrials.gov API v2 parser & within-comparator meta-analysis |
| `ctgov_ms_trial_metadata.csv` | Trial provenance, MedDRA deduplication audit, dynamic flow counts, and OCARINA II / CLAD CROSS anchors |
| `ctgov_ms_sae_events.csv` | Per-trial exact unique-subject, zero-check PML/hypogamma, and `[LB–UB]` MedDRA SAE basket counts |
| `ctgov_ms_meta_summary.csv` | Pooled Peto (UB + LB), BH-FDR, Mantel–Haenszel, DerSimonian–Laird, and SC-vs-IV interaction tables |
| `openfda_client.py` | Portable OpenFDA client with strict integer validation and exact subnormal/underflow Fisher −log10(*p*) |
| `faers_ms_dmt_analysis.py` | Pillar 2 MS-stratified FAERS disproportionality, disjoint H2H, indication shift, and sensitivity pipeline |
| `faers_ms_cohort_counts.csv` | Union vs `generic_name` capture audit, Ocrevus Zunovo MS/global counts, and Consumer-vs-HCP reporter shares |
| `faers_ms_disproportionality_results.csv` | Complete 664-row disproportionality matrix (`all_reports` + `serious:1` + female-only & single-PT sensitivities) |
| `faers_ms_temporal_velocity.csv` | Annual (2018–partial Jan–Sep 2026) and matched 9-month (2025 vs 2026) reporting trajectories |
| `faers_ms_ddi_switch_forensics.py` | Pillar 3 exact two-sided Fisher co-medication forensics |
| `faers_ms_ddi_switch_results.csv` | Complete 172-row disjoint co-medication table (`all_reports` + `serious:1`) |
| `fda_label_audit_ms_dmt.py` | Pillar 4 dynamic OpenFDA USPI SPL regulatory disclosure parser |
| `fda_label_audit_ms_dmt.csv` | Live 2025–2026 USPI safety matrix across 8 MS DMT brands |
| `make_figures.py` | 100% CSV-driven 300-DPI figure builder (`figures/fig1`–`fig4`) |
| `build_pdf.py` & `preprint_pdf_css.py` | Academic preprint Markdown-to-PDF typesetter (headless Chrome) |
| `MS_Anti_CD20_Cladribine_Pharmacovigilance_Preprint.md/.pdf` | Complete manuscript and typeset preprint |

## Reproducibility

All scripts are self-contained and portable across macOS and Linux using Python 3.11+ (`uv` recommended):

```bash
uv run --with scipy --with pandas python ctgov_ms_dmt_safety_analysis.py
uv run --with scipy --with pandas python faers_ms_dmt_analysis.py
uv run --with scipy --with pandas python faers_ms_ddi_switch_forensics.py
uv run --with scipy --with pandas python fda_label_audit_ms_dmt.py
uv run --with scipy --with pandas --with matplotlib python make_figures.py
uv run --with markdown --with pymupdf python build_pdf.py
```

## License

Released under the [MIT License](LICENSE).
