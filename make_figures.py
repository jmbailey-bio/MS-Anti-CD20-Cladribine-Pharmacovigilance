#!/usr/bin/env python3
"""Generate 4 300-DPI Publication Figures (100% CSV-Driven, Zero Hardcoded Values).

Reads ONLY tracked root CSV outputs from Pillars 1-4:
  - ctgov_ms_trial_metadata.csv
  - ctgov_ms_meta_summary.csv
  - faers_ms_cohort_counts.csv
  - faers_ms_temporal_velocity.csv
  - faers_ms_disproportionality_results.csv
  - faers_ms_ddi_switch_results.csv
  - fda_label_audit_ms_dmt.csv

Outputs in figures/:
  - figures/fig1_ctgov_ms_safety_forest.png
  - figures/fig2_faers_velocity_dilution_heatmap.png
  - figures/fig3_h2h_indication_ddi_forensics.png
  - figures/fig4_fda_uspi_and_capture_audit.png
"""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.85,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    }
)

UNICODE_MINUS = "\u2212"
EN_DASH = "\u2013"


def fmt_p(p_val: float, p_disp: str = "") -> str:
    if p_disp and ("<" in str(p_disp)):
        return str(p_disp)
    if pd.isna(p_val):
        return "N/A"
    if p_val == 0.0:
        return "<1e-308"
    if p_val < 0.001:
        s = f"{p_val:.1e}".replace("e-0", "e-").replace("-", UNICODE_MINUS)
        return s
    if p_val < 0.01 or (0.045 <= p_val <= 0.055):
        return f"{p_val:.3f}"
    return f"{p_val:.2f}"


def is_fdr_sig(row: pd.Series, alpha: float = 0.05) -> bool:
    if "neg_log10_q" in row.index and pd.notna(row["neg_log10_q"]):
        return float(row["neg_log10_q"]) > -math.log10(alpha)
    if "q_bh" in row.index and pd.notna(row["q_bh"]):
        return float(row["q_bh"]) < alpha
    return False


def fdr_stars(row: pd.Series) -> str:
    if "neg_log10_q" in row.index and pd.notna(row["neg_log10_q"]):
        nlq = float(row["neg_log10_q"])
        if nlq > 3.0:
            return "***"
        if nlq > 2.0:
            return "**"
        if nlq > -math.log10(0.05):
            return "*"
        return ""
    qv = row.get("q_bh", np.nan)
    if pd.isna(qv):
        return ""
    return "***" if qv < 0.001 else ("**" if qv < 0.01 else ("*" if qv < 0.05 else ""))


def fmt_or_ci(est: float, lo: float, hi: float) -> str:
    if any(pd.isna(x) for x in (est, lo, hi)):
        return "Not estimable (0/0)"
    if est >= 100 or hi >= 1000:
        return f"{est:.1f} ({lo:.1f}{EN_DASH}{hi:.0f})"
    if est >= 10 or hi >= 100:
        return f"{est:.2f} ({lo:.2f}{EN_DASH}{hi:.1f})"
    return f"{est:.2f} ({lo:.2f}{EN_DASH}{hi:.2f})"


def style_log_xaxis(ax: plt.Axes, xmin: float, xmax: float, xticks: list[float]) -> None:
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{x:g}" for x in xticks])


def plot_clipped_ci_point(
    ax: plt.Axes,
    y: float,
    est: float,
    lo: float,
    hi: float,
    xmin: float,
    xmax: float,
    color: str,
    marker: str = "D",
    markersize: float = 5.4,
    mfc: str | None = None,
    lw: float = 1.4,
    zorder: int = 4,
) -> None:
    """Plot point + 95% CI on log-x axis with inward-trimmed clipped stems and crisp outward arrowheads."""
    if any(pd.isna(v) or v <= 0 for v in (est, lo, hi)):
        return
    lo_clipped = lo < xmin
    hi_clipped = hi > xmax
    lo_c = xmin * 1.03 if lo_clipped else lo
    hi_c = xmax * 0.97 if hi_clipped else hi
    if lo_c < hi_c:
        ax.plot([lo_c, hi_c], [y, y], color=color, lw=lw, zorder=zorder - 1, solid_capstyle="butt", clip_on=True)

    if lo_clipped:
        ax.annotate(
            "",
            xy=(xmin * 1.005, y),
            xytext=(xmin * 1.22, y),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=8.0, shrinkA=0, shrinkB=0),
            zorder=zorder,
            annotation_clip=True,
        )
    if hi_clipped:
        ax.annotate(
            "",
            xy=(xmax * 0.995, y),
            xytext=(xmax / 1.22, y),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=8.0, shrinkA=0, shrinkB=0),
            zorder=zorder,
            annotation_clip=True,
        )

    if xmin <= est <= xmax:
        ax.plot(
            est,
            y,
            marker=marker,
            color=color,
            markerfacecolor=color if mfc is None else mfc,
            markeredgewidth=1.15,
            markersize=markersize,
            zorder=zorder + 1,
            clip_on=True,
        )
    elif est > xmax:
        ax.plot(xmax * 0.94, y, marker=">", color=color, markersize=markersize, zorder=zorder + 1, clip_on=True)
    elif est < xmin:
        ax.plot(xmin * 1.06, y, marker="<", color=color, markersize=markersize, zorder=zorder + 1, clip_on=True)


# ==============================================================================
# FIGURE 1: Comparator-Stratified Pivotal Phase 3 CT.gov Safety Forest Plot
# ==============================================================================
def make_fig1() -> None:
    df = pd.read_csv(ROOT / "ctgov_ms_meta_summary.csv")
    df_meta = pd.read_csv(ROOT / "ctgov_ms_trial_metadata.csv")
    rcts = df_meta[df_meta["design_role"] == "pivotal_rct"]
    n_rcts = len(rcts)
    n_total_pts = int(rcts["exp_n_sae"].sum() + rcts["ctrl_n_sae"].sum())

    strata_meta = [
        ("ofatumumab_vs_teriflunomide", "Ofatumumab SC vs Teriflunomide", "#0f766e", False),
        ("ublituximab_vs_teriflunomide", "Ublituximab IV vs Teriflunomide", "#0369a1", False),
        ("anti_cd20_vs_teriflunomide", "All Anti-CD20 vs Teriflunomide", "#1e3a8a", True),
        ("ocrelizumab_vs_ifnb1a", "Ocrelizumab IV vs IFN β-1a DB", "#7c3aed", False),
        ("ocrelizumab_vs_placebo", "Ocrelizumab IV vs Placebo DB", "#a21caf", False),
        ("cladribine_all_vs_placebo", "Cladribine All Doses vs Placebo", "#c2410c", False),
        ("cladribine_35mg_vs_placebo", "Cladribine 3.5 mg/kg vs Placebo", "#ea580c", False),
    ]
    k_sae_map = df[df["endpoint"] == "any_serious_ae"].set_index("stratum_id")["k_trials"].to_dict()
    k_mort_map = df[df["endpoint"] == "all_cause_mortality"].set_index("stratum_id")["k_trials"].to_dict()
    strata_order = []
    for sid, base_lbl, col, is_pooled in strata_meta:
        k_sae = int(k_sae_map[sid])
        k_mort = int(k_mort_map.get(sid, k_sae))
        dag = "†" if k_mort < k_sae else ""
        strata_order.append((sid, f"{base_lbl} (k={k_sae}){dag}", col, is_pooled))

    panels = [
        ("any_serious_ae", "A. Any Serious AE (Unique Subjects)", (0.25, 4.5), [0.3, 0.5, 1, 2, 4]),
        ("serious_infections", "B. Serious Infections (MedDRA SOC, UB)", (0.20, 6.0), [0.25, 0.5, 1, 2, 4]),
        ("malignant_neoplasms", "C. Malignant Neoplasms (Benign Excl.)", (0.20, 35.0), [0.25, 0.5, 1, 2, 5, 15, 35]),
        ("all_cause_mortality", "D. All-Cause Mortality (Posted Arms)", (0.05, 40.0), [0.1, 0.25, 1, 4, 15, 40]),
    ]

    fig = plt.figure(figsize=(16.8, 9.9))
    outer = gridspec.GridSpec(2, 2, figure=fig, wspace=0.10, hspace=0.35, left=0.175, right=0.985, top=0.895, bottom=0.105)

    for p_idx, (ep_id, title, (xmin, xmax), xticks) in enumerate(panels):
        sub_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[p_idx // 2, p_idx % 2], width_ratios=[0.95, 1.25], wspace=0.03)
        ax = fig.add_subplot(sub_gs[0, 0])
        ax_txt = fig.add_subplot(sub_gs[0, 1])

        ep_df = df[df["endpoint"] == ep_id].set_index("stratum_id")
        y_positions = np.arange(len(strata_order))[::-1]

        ax.axvline(1.0, color="#6b7280", ls="--", lw=0.95, zorder=1)
        style_log_xaxis(ax, xmin, xmax, xticks)
        ax.set_ylim(-0.7, len(strata_order) - 0.15)
        ax.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax_txt.set_xlim(0, 1)
        ax_txt.set_ylim(-0.7, len(strata_order) - 0.15)
        ax_txt.axis("off")

        ax_txt.text(0.01, len(strata_order) - 0.24, "Exp / Ctrl", fontsize=7.6, fontweight="bold", color="#374151", va="bottom")
        ax_txt.text(0.45, len(strata_order) - 0.24, "Peto OR (95% CI)", fontsize=7.6, fontweight="bold", color="#374151", va="bottom")
        ax_txt.text(0.84, len(strata_order) - 0.24, "p | I²", fontsize=7.6, fontweight="bold", color="#374151", va="bottom")

        for row_i, (sid, slabel, col, is_pooled) in enumerate(strata_order):
            y = y_positions[row_i]
            if is_pooled:
                ax.axhspan(y - 0.42, y + 0.42, color="#eff6ff", zorder=0)
                ax_txt.axhspan(y - 0.42, y + 0.42, color="#eff6ff", zorder=0)

            if sid not in ep_df.index:
                ax_txt.text(0.01, y, "Not posted", fontsize=7.4, color="#6b7280", va="center")
                continue

            r = ep_df.loc[sid]
            ev_str = f"{int(r['exp_events_ub'])}/{int(r['exp_n'])} vs {int(r['ctrl_events_ub'])}/{int(r['ctrl_n'])}"
            est, lo, hi = r["peto_or"], r["peto_ci_lo"], r["peto_ci_hi"]
            pval = r["peto_p"]
            i2_s = str(r["peto_i2_pct"]) if pd.notna(r["peto_i2_pct"]) else "N/A"
            i2_disp = f"{float(i2_s):.0f}%" if i2_s not in ("N/A", "nan") else "N/A"

            if pd.notna(est):
                plot_clipped_ci_point(
                    ax,
                    y,
                    float(est),
                    float(lo),
                    float(hi),
                    xmin,
                    xmax,
                    color=col,
                    marker="D" if is_pooled else "s",
                    markersize=6.0 if is_pooled else 5.0,
                    lw=1.65 if is_pooled else 1.35,
                )
                or_str = fmt_or_ci(float(est), float(lo), float(hi))
                pi_str = f"{fmt_p(float(pval))} | {i2_disp}"
            else:
                ax.text(1.0, y, "0/0 events", fontsize=7.1, color="#6b7280", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1))
                or_str = "Not estimable (0/0)"
                pi_str = "N/A | N/A"

            fw = "bold" if (is_pooled or (pd.notna(pval) and float(pval) < 0.05)) else "normal"
            txt_col = "#111827" if (is_pooled or (pd.notna(pval) and float(pval) < 0.05)) else "#374151"
            ax_txt.text(0.01, y, ev_str, fontsize=7.2, color=txt_col, fontweight=fw, va="center")
            ax_txt.text(0.45, y, or_str, fontsize=7.2, color=txt_col, fontweight=fw, va="center")
            ax_txt.text(0.84, y, pi_str, fontsize=7.0, color=txt_col, fontweight=fw, va="center")

        # Interaction subtitle cleanly above panel (never colliding with x-axis or footer)
        sub_int = ""
        if "anti_cd20_vs_teriflunomide" in ep_df.index:
            r_int = ep_df.loc["anti_cd20_vs_teriflunomide"]
            if pd.notna(r_int["p_interaction_sc_vs_iv"]):
                sub_int = f" [SC vs IV Q: p={fmt_p(float(r_int['p_interaction_sc_vs_iv']))}, q={fmt_p(float(r_int['q_bh_interaction_sc_vs_iv']))}]"

        ax.set_yticks(y_positions)
        if p_idx % 2 == 0:
            ax.set_yticklabels([s[1] for s in strata_order], fontsize=8.0)
            for tick_lbl, (_, _, _, is_p) in zip(ax.get_yticklabels(), strata_order):
                if is_p:
                    tick_lbl.set_fontweight("bold")
                    tick_lbl.set_color("#1e3a8a")
        else:
            ax.set_yticklabels([])

        ax.set_xlabel("Yusuf-Peto Odds Ratio (log scale; >1 favors comparator)", fontsize=7.9)
        ax.set_title(title + sub_int, loc="left", pad=11, fontsize=9.1)

    # Dynamically build MedDRA deduplication & missing-mortality provenance footer from CSV
    dedup_rows = rcts[rcts["superseded_sae_rows_dropped"] > 0]
    dedup_parts = [
        f"{r['trial_name']} deduplicated to {r['meddra_version_selected']} ({int(r['superseded_sae_rows_dropped'])} superseded rows dropped)"
        for _, r in dedup_rows.iterrows()
    ]
    missing_mort_trials = list(rcts[rcts["exp_n_deaths"].isna()]["trial_name"])
    posted_clad_mort_trials = list(
        rcts[(rcts["comparator_stratum"] == "placebo_cladribine") & rcts["exp_n_deaths"].notna()]["trial_name"]
    )
    k_clad_mort = int(k_mort_map.get("cladribine_all_vs_placebo", 0))
    n_p1_fdr = int((df["q_bh"] < 0.05).sum()) if "q_bh" in df.columns else 0
    n_p1_est = int(df["peto_p"].notna().sum())

    fig.suptitle(
        f"Pivotal Double-Blind Phase 3 ClinicalTrials.gov MS Safety Registry Synthesis ({n_rcts} RCTs, N={n_total_pts:,}; Strictly Within-Comparator Strata)",
        fontsize=11.6,
        fontweight="bold",
        y=0.962,
    )
    footer1_parts = [
        "Strict double-blind / initial-treatment periods only (non-randomized OLE/LTFU arms excluded).",
    ]
    if dedup_parts:
        footer1_parts.append("; ".join(dedup_parts) + ".")
    if missing_mort_trials:
        footer1_parts.append(
            f"†{', '.join(missing_mort_trials)} omits CT.gov all-cause mortality table "
            f"(Panel D reflects {', '.join(posted_clad_mort_trials)} only, k={k_clad_mort})."
        )
    footer1_parts.append(
        f"Across all {n_p1_est} estimable pooled Peto tests, {n_p1_fdr}/{n_p1_est} survive BH-FDR (q<0.05). "
        "Outward arrows denote 95% CIs extending beyond plotted x-axis bounds; exact numeric bounds appear in right columns."
    )
    footer1 = textwrap.fill(" ".join(footer1_parts), width=168)
    fig.text(0.5, 0.016, footer1, ha="center", va="bottom", fontsize=7.4, color="#4b5563")
    fig.savefig(FIG_DIR / "fig1_ctgov_ms_safety_forest.png", dpi=300)
    plt.close(fig)
    print("[Fig 1] Saved figures/fig1_ctgov_ms_safety_forest.png")


# ==============================================================================
# FIGURE 2: MS FAERS Velocity, Non-Serious Dilution Diagnostic, & Serious Heatmap
# ==============================================================================
def make_fig2() -> None:
    df_coh = pd.read_csv(ROOT / "faers_ms_cohort_counts.csv")
    df_vel = pd.read_csv(ROOT / "faers_ms_temporal_velocity.csv")
    df_dis = pd.read_csv(ROOT / "faers_ms_disproportionality_results.csv")

    max_rec = str(df_coh["max_receivedate"].iloc[0])
    ms_all_tot = int(df_coh["ms_faers_total_n"].iloc[0])
    ms_ser_tot = int(df_coh["ms_faers_serious_n"].iloc[0])

    fig = plt.figure(figsize=(16.4, 11.2))
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.05, 1.25],
        width_ratios=[1.10, 1.0],
        wspace=0.45,
        hspace=0.34,
        left=0.135,
        right=0.975,
        top=0.875,
        bottom=0.092,
    )

    # --- Panel A: Temporal MS Reporting Velocity ---
    ax_a = fig.add_subplot(gs[0, 0])
    vel_ann = df_vel[df_vel["period_type"].isin(["annual_full", "annual_partial"])].copy()
    partial_rows = vel_ann[vel_ann["period_type"] == "annual_partial"]
    partial_year = int(partial_rows["year"].iloc[0]) if not partial_rows.empty else None
    partial_lbl_raw = str(partial_rows["period_label"].iloc[0]) if not partial_rows.empty else ""
    partial_span = partial_lbl_raw.split("(")[-1].rstrip(")").replace("-", EN_DASH) if "(" in partial_lbl_raw else ""

    drug_styles = {
        "Ocrelizumab": ("#1d4ed8", "o", "-"),
        "Ofatumumab": ("#0f766e", "s", "-"),
        "Ublituximab": ("#0284c7", "^", "-"),
        "Rituximab": ("#7c3aed", "D", "--"),
        "Cladribine": ("#ea580c", "P", "-"),
        "Natalizumab": ("#64748b", "v", ":"),
        "Fingolimod": ("#be123c", "X", ":"),
    }

    years = sorted(vel_ann["year"].unique())
    min_yr, max_yr = min(years), max(years)
    for dname, (col, mk, ls) in drug_styles.items():
        sub = vel_ann[vel_ann["drug_name"] == dname].sort_values("year")
        vals = np.log10(sub["ms_all_reports"].to_numpy(dtype=float) + 1.0)
        ax_a.plot(sub["year"], vals, label=dname, color=col, marker=mk, linestyle=ls, lw=1.75, markersize=4.8)

    # CSV-derived FDA US MS approval markers positioned in open whitespace (zero curve collisions!)
    app_offsets = {
        "Cladribine": (0.10, 0.62, "left"),
        "Ofatumumab": (0.10, 1.72, "left"),
        "Ublituximab": (0.12, 0.85, "left"),
    }
    for _, row in df_coh.iterrows():
        dname = str(row["drug_name"])
        if dname not in app_offsets:
            continue
        adate = str(row["fda_ms_approval"])
        yr_f = int(adate[:4]) + (int(adate[5:7]) - 1) / 12.0
        if float(min_yr) <= yr_f <= float(max_yr) + 0.5:
            col = drug_styles[dname][0]
            dx, y_pos, ha = app_offsets[dname]
            ax_a.axvline(yr_f, color=col, ls=":", lw=1.1, alpha=0.8)
            ax_a.text(
                yr_f + dx,
                y_pos,
                f"{dname} FDA\n({adate[:7]})",
                fontsize=7.0,
                color=col,
                fontweight="bold",
                ha=ha,
                va="center",
                bbox=dict(fc="white", ec=col, lw=0.65, alpha=0.96, pad=1.8),
            )

    if partial_year is not None:
        ax_a.axvspan(partial_year - 0.35, partial_year + 0.35, color="#fef3c7", alpha=0.45, zorder=0)
    ax_a.set_xticks(years)
    ax_a.set_xticklabels([f"{y}*" if (partial_year is not None and y == partial_year) else str(y) for y in years])
    ax_a.set_ylabel(r"Annual MS FAERS Reports, $\log_{10}(N + 1)$")
    if partial_year is not None:
        ax_a.set_xlabel(f"Calendar Year (*{partial_year} partial {partial_span} through {max_rec})")
    else:
        ax_a.set_xlabel(f"Calendar Year (through {max_rec})")
    ax_a.set_ylim(-0.18, 4.45)
    ax_a.grid(True, color="#e5e7eb", lw=0.6)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    # Place 4-column legend cleanly OUTSIDE above Panel A so ZERO markers are occluded
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=4,
        frameon=True,
        facecolor="white",
        edgecolor="#d1d5db",
        framealpha=0.98,
        fontsize=7.3,
        columnspacing=1.0,
        handlelength=1.8,
    )
    ax_a.set_title("A. MS FAERS Annual Reporting Velocity & Approval Milestones", loc="left", pad=38)

    # --- Panel B: Non-Serious Dilution Diagnostic ---
    ax_b = fig.add_subplot(gs[0, 1])
    dil_targets = [
        ("Ublituximab", "immune_colitis_ibd", "Ublituximab: Colitis / IBD"),
        ("Ublituximab", "serious_respiratory_sepsis", "Ublituximab: Pneum. / Sepsis"),
        ("Ublituximab", "neutropenia", "Ublituximab: Neutropenia"),
        ("Ublituximab", "fatal_outcome", "Ublituximab: Fatal Outcome"),
        ("Ofatumumab", "immune_colitis_ibd", "Ofatumumab: Colitis / IBD"),
        ("Ofatumumab", "serious_respiratory_sepsis", "Ofatumumab: Pneum. / Sepsis"),
        ("Ocrelizumab", "hypogammaglobulinemia", "Ocrelizumab: Hypogamma"),
        ("Cladribine", "serious_respiratory_sepsis", "Cladribine: Pneum. / Sepsis"),
    ]

    ms_bg = df_dis[df_dis["stratum_type"] == "ms_vs_rest_background"].copy()
    ser_pct_map = df_coh.set_index("drug_name")["ms_serious_pct"].to_dict()

    y_b = np.arange(len(dil_targets))[::-1]
    xmin_b, xmax_b = 0.30, 32.0
    ax_b.axvline(1.0, color="#6b7280", ls="--", lw=0.95, zorder=1)
    style_log_xaxis(ax_b, xmin_b, xmax_b, [0.5, 1, 2, 5, 10, 20])
    ax_b.set_ylim(-0.65, len(dil_targets) - 0.35)
    ax_b.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    y_labels_b = []
    for idx_t, (dname, eid, lbl) in enumerate(dil_targets):
        yy = y_b[idx_t]
        r_all = ms_bg[(ms_bg["case_cohort"] == dname) & (ms_bg["endpoint_id"] == eid) & (ms_bg["severity_filter"] == "all_reports")].iloc[0]
        r_ser = ms_bg[(ms_bg["case_cohort"] == dname) & (ms_bg["endpoint_id"] == eid) & (ms_bg["severity_filter"] == "serious_only")].iloc[0]

        plot_clipped_ci_point(ax_b, yy + 0.16, r_all["ror"], r_all["ror_ci_lo"], r_all["ror_ci_hi"], xmin_b, xmax_b, color="#64748b", marker="o", markersize=5.0, mfc="white", lw=1.25)
        plot_clipped_ci_point(ax_b, yy - 0.16, r_ser["ror"], r_ser["ror_ci_lo"], r_ser["ror_ci_hi"], xmin_b, xmax_b, color="#b91c1c", marker="D", markersize=5.2, lw=1.45)

        ax_b.annotate(
            "",
            xy=(min(max(r_ser["ror"], xmin_b), xmax_b), yy - 0.16),
            xytext=(min(max(r_all["ror"], xmin_b), xmax_b), yy + 0.16),
            arrowprops=dict(arrowstyle="->", color="#9ca3af", lw=0.8),
            zorder=2,
        )
        spct = ser_pct_map[dname]
        y_labels_b.append(f"{lbl} ({spct:.0f}% ser.)")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(y_labels_b, fontsize=7.8)
    ax_b.set_xlabel("MS vs Rest-of-MS ROR (95% CI, log scale)")
    leg_b = [
        plt.Line2D([0], [0], marker="o", color="#64748b", mfc="white", lw=1.25, markersize=5.2, label="All MS Reports"),
        plt.Line2D([0], [0], marker="D", color="#b91c1c", mfc="#b91c1c", lw=1.45, markersize=5.2, label="serious:1 Restricted"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)
    ax_b.set_title("B. Non-Serious Dilution Diagnostic (All vs serious:1)", loc="left", pad=38)

    # --- Panel C: serious:1-Restricted MS Safety Profile Heatmap ---
    ax_c = fig.add_subplot(gs[1, :])
    drug_order = ["Ocrelizumab", "Ofatumumab", "Ublituximab", "Rituximab", "Cladribine", "Natalizumab", "Fingolimod"]
    ep_order = [
        ("hypogammaglobulinemia", "Hypogamma-\nglobulinemia"),
        ("serious_respiratory_sepsis", "Pneumonia /\nSepsis"),
        ("herpes_zoster", "Herpes\nZoster"),
        ("neutropenia", "Neutropenia"),
        ("lymphopenia", "Lymphopenia"),
        ("immune_colitis_ibd", "Immune\nColitis / IBD"),
        ("pml", "PML"),
        ("breast_cancer", "Breast\nMalignancy"),
        ("skin_malignancy", "Skin\nMalignancy"),
        ("hbv_reactivation", "Hepatitis B"),
        ("infusion_injection_anaphylaxis", "Infusion /\nAnaphylaxis"),
        ("bradycardia_macular_edema", "Bradycardia /\nMac. Edema"),
        ("fatal_outcome", "Fatal\nOutcome"),
    ]

    ser_bg = df_dis[df_dis["analysis_family"] == "ms_vs_bg_serious_only"].copy()
    mat_log2 = np.zeros((len(drug_order), len(ep_order)))
    mat_ror = np.zeros((len(drug_order), len(ep_order)))
    mat_stars = [["" for _ in range(len(ep_order))] for _ in range(len(drug_order))]
    mat_sig = np.zeros((len(drug_order), len(ep_order)), dtype=bool)

    for i, dn in enumerate(drug_order):
        for j, (eid, _) in enumerate(ep_order):
            r = ser_bg[(ser_bg["case_cohort"] == dn) & (ser_bg["endpoint_id"] == eid)].iloc[0]
            mat_ror[i, j] = float(r["ror"])
            mat_log2[i, j] = math.log2(max(float(r["ror"]), 1e-4))
            mat_stars[i][j] = fdr_stars(r)
            mat_sig[i, j] = is_fdr_sig(r)

    norm = TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=4.5)
    im = ax_c.imshow(mat_log2, cmap="RdBu_r", norm=norm, aspect="auto")

    for i in range(len(drug_order)):
        for j in range(len(ep_order)):
            rv = mat_ror[i, j]
            star = mat_stars[i][j]
            val_s = f"{rv:.1f}" if rv >= 10 else f"{rv:.2f}"
            txt = f"{val_s}\n{star}" if star else f"{val_s}"
            tcol = "white" if (mat_log2[i, j] > 2.2 or mat_log2[i, j] < -1.75) else "#111827"
            fw = "bold" if (rv >= 1.5 and mat_sig[i, j]) else "normal"
            ax_c.text(j, i, txt, ha="center", va="center", fontsize=7.5, color=tcol, fontweight=fw)

    n_map = df_coh.set_index("drug_name")["ms_serious_n"].to_dict()
    ax_c.set_yticks(np.arange(len(drug_order)))
    ax_c.set_yticklabels([f"{d} (N={int(n_map[d]):,})" for d in drug_order], fontsize=8.3, fontweight="bold")
    ax_c.set_xticks(np.arange(len(ep_order)))
    ax_c.set_xticklabels([e[1] for e in ep_order], fontsize=7.9)
    ax_c.set_title(
        f"C. MS serious:1-Restricted Disproportionality Matrix vs Rest-of-MS Background (Total MS={ms_all_tot:,}; serious:1={ms_ser_tot:,})",
        loc="left",
        pad=8,
    )
    cbar = fig.colorbar(im, ax=ax_c, fraction=0.018, pad=0.015)
    cbar.set_label(r"$\log_2(\mathrm{ROR})$ vs Rest-of-MS (0 = null)", fontsize=8.2)

    nat_pml = float(ser_bg[(ser_bg["case_cohort"] == "Natalizumab") & (ser_bg["endpoint_id"] == "pml")]["ror"].iloc[0])
    fin_bm = float(ser_bg[(ser_bg["case_cohort"] == "Fingolimod") & (ser_bg["endpoint_id"] == "bradycardia_macular_edema")]["ror"].iloc[0])
    fin_sk = float(ser_bg[(ser_bg["case_cohort"] == "Fingolimod") & (ser_bg["endpoint_id"] == "skin_malignancy")]["ror"].iloc[0])
    cd20_names = list(df_coh[df_coh["drug_class"].str.contains("Anti-CD20", case=False, na=False)]["drug_name"])
    col_vals = ser_bg[(ser_bg["case_cohort"].isin(cd20_names)) & (ser_bg["endpoint_id"] == "immune_colitis_ibd")]["ror"]
    neu_vals = ser_bg[(ser_bg["case_cohort"].isin(cd20_names)) & (ser_bg["endpoint_id"] == "neutropenia")]["ror"]

    fig.suptitle(
        f"MS-Indication-Stratified OpenFDA FAERS Surveillance Through {max_rec} ({len(df_coh)} High-Efficacy DMTs)",
        fontsize=12.0,
        fontweight="bold",
        y=0.968,
    )
    footer2 = textwrap.fill(
        f"Panel C stars denote two-sided exact Fisher BH-FDR significance within MS serious:1 (* q<0.05, ** q<0.01, *** q<0.001). "
        f"Positive controls: Natalizumab{EN_DASH}PML (ROR {nat_pml:.1f}), Fingolimod{EN_DASH}Bradycardia/Macular Edema ({fin_bm:.1f}), Fingolimod{EN_DASH}Skin Malignancy ({fin_sk:.2f}). "
        f"Under serious:1, ublituximab colitis/IBD and pneumonia/sepsis are newly unmasked alongside FDR-significant class-wide anti-CD20 colitis/IBD (ROR {col_vals.min():.2f}{EN_DASH}{col_vals.max():.2f}) and neutropenia ({neu_vals.min():.2f}{EN_DASH}{neu_vals.max():.2f}).",
        width=168,
    )
    fig.text(0.5, 0.014, footer2, ha="center", va="bottom", fontsize=7.5, color="#4b5563")
    fig.savefig(FIG_DIR / "fig2_faers_velocity_dilution_heatmap.png", dpi=300)
    plt.close(fig)
    print("[Fig 2] Saved figures/fig2_faers_velocity_dilution_heatmap.png")


# ==============================================================================
# FIGURE 3: Disjoint serious:1 Head-to-Head + Indication Shift + Co-Med Forensics
# ==============================================================================
def make_fig3() -> None:
    df_dis = pd.read_csv(ROOT / "faers_ms_disproportionality_results.csv")
    df_ddi = pd.read_csv(ROOT / "faers_ms_ddi_switch_results.csv")

    fig = plt.figure(figsize=(17.6, 10.4))
    outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[0.96, 1.04], wspace=0.48, left=0.145, right=0.985, top=0.90, bottom=0.10)

    # --- Panel A: Disjoint H2H & Same-Drug Indication Shift (serious:1) ---
    sub_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[1.05, 0.98], wspace=0.03)
    ax_a = fig.add_subplot(sub_a[0, 0])
    ax_at = fig.add_subplot(sub_a[0, 1])

    panel_a_specs = [
        ("HEADER", "Ocrelizumab vs Ofatumumab (MS serious:1)", "", "", "#1e3a8a"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "infusion_injection_anaphylaxis", "Infusion / Anaphylaxis", "#1d4ed8"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "herpes_zoster", "Herpes Zoster", "#1d4ed8"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "fatal_outcome", "Fatal Outcome", "#1d4ed8"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "hypogammaglobulinemia", "Hypogammaglobulinemia", "#1d4ed8"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "immune_colitis_ibd", "Immune Colitis / IBD", "#1d4ed8"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "breast_cancer", "Breast Malignancy", "#1d4ed8"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "serious_respiratory_sepsis", "Pneumonia / Sepsis", "#1d4ed8"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Ofatumumab", "neutropenia", "Neutropenia", "#1d4ed8"),
        ("HEADER", "Ocrelizumab vs Cladribine (MS serious:1)", "", "", "#9a3412"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Cladribine", "infusion_injection_anaphylaxis", "Infusion / Anaphylaxis", "#c2410c"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Cladribine", "hypogammaglobulinemia", "Hypogammaglobulinemia", "#c2410c"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Cladribine", "pml", "PML", "#c2410c"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Cladribine", "herpes_zoster", "Herpes Zoster", "#c2410c"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Cladribine", "immune_colitis_ibd", "Immune Colitis / IBD", "#c2410c"),
        ("ms_h2h_serious_only", "Ocrelizumab vs Cladribine", "lymphopenia", "Lymphopenia (Clad. ↑)", "#c2410c"),
        ("HEADER", "Rituximab Shift: MS-only vs Lymphoma/CLL", "", "", "#5b21b6"),
        ("indication_shift_serious_only", "Rituximab MS-only vs Lymphoma_CLL_Broad", "breast_cancer", "Breast Cancer (sex ratio)", "#7c3aed"),
        ("indication_shift_serious_only", "Rituximab MS-only vs Lymphoma_CLL_Broad", "hypogammaglobulinemia", "Hypogammaglobulinemia", "#7c3aed"),
        ("indication_shift_serious_only", "Rituximab MS-only vs Lymphoma_CLL_Broad", "pml", "PML", "#7c3aed"),
        ("indication_shift_serious_only", "Rituximab MS-only vs Lymphoma_CLL_Broad", "neutropenia", "Neutropenia (chemo)", "#7c3aed"),
        ("indication_shift_serious_only", "Rituximab MS-only vs Lymphoma_CLL_Broad", "fatal_outcome", "Fatal Outcome", "#7c3aed"),
        ("indication_shift_serious_only", "Rituximab MS-only vs Lymphoma_CLL_Broad", "hbv_reactivation", "Hepatitis B Reactivation", "#7c3aed"),
    ]

    ya = np.arange(len(panel_a_specs))[::-1]
    xmin_a, xmax_a = 0.02, 40.0
    ax_a.axvline(1.0, color="#6b7280", ls="--", lw=0.95, zorder=1)
    style_log_xaxis(ax_a, xmin_a, xmax_a, [0.05, 0.2, 0.5, 1, 2, 5, 15, 35])
    ax_a.set_ylim(-0.7, len(panel_a_specs) - 0.1)
    ax_a.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    ax_a.set_zorder(2)
    ax_at.set_zorder(1)
    ax_at.patch.set_visible(False)
    ax_at.set_xlim(0, 1)
    ax_at.set_ylim(-0.7, len(panel_a_specs) - 0.1)
    ax_at.axis("off")
    ax_at.text(0.02, len(panel_a_specs) - 0.25, "ROR (95% CI)", fontsize=7.6, fontweight="bold", color="#374151")
    ax_at.text(0.67, len(panel_a_specs) - 0.25, r"$q_{\mathrm{BH}}$", fontsize=8.0, fontweight="bold", color="#374151")

    yt_a_pos, yt_a_lbl = [], []
    for idx_r, (fam, clbl, eid, disp, col) in enumerate(panel_a_specs):
        yy = ya[idx_r]
        if fam == "HEADER":
            ax_a.axhspan(yy - 0.42, yy + 0.42, color="#f3f4f6", zorder=0)
            ax_at.axhspan(yy - 0.42, yy + 0.42, color="#f3f4f6", zorder=0)
            ax_a.text(xmin_a * 1.08, yy, clbl, fontsize=7.7, fontweight="bold", color=col, va="center", ha="left", clip_on=False)
            continue

        row = df_dis[(df_dis["analysis_family"] == fam) & (df_dis["comparison_label"] == clbl) & (df_dis["endpoint_id"] == eid)].iloc[0]
        plot_clipped_ci_point(ax_a, yy, float(row["ror"]), float(row["ror_ci_lo"]), float(row["ror_ci_hi"]), xmin_a, xmax_a, color=col, marker="D", markersize=4.6, lw=1.35)
        or_s = fmt_or_ci(float(row["ror"]), float(row["ror_ci_lo"]), float(row["ror_ci_hi"]))
        q_s = fmt_p(float(row["q_bh"]) if pd.notna(row["q_bh"]) else float("nan"), str(row["q_bh_display"]))
        sig = is_fdr_sig(row)
        ax_at.text(0.02, yy, or_s, fontsize=7.2, color="#111827" if sig else "#4b5563", fontweight="bold" if sig else "normal", va="center")
        ax_at.text(0.67, yy, q_s, fontsize=7.0, color="#111827" if sig else "#6b7280", fontweight="bold" if sig else "normal", va="center")
        yt_a_pos.append(yy)
        yt_a_lbl.append(disp)

    ax_a.set_yticks(yt_a_pos)
    ax_a.set_yticklabels(yt_a_lbl, fontsize=7.8)
    ax_a.set_xlabel("Disjoint serious:1 ROR (log scale)")
    ax_a.set_title("A. Disjoint Head-to-Head & Same-Drug Indication Shift", loc="left", pad=10, fontsize=9.8)

    # --- Panel B: Co-Medication & Sequential-Switch Forensics (All vs serious:1) ---
    sub_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.02, 1.04], wspace=0.03)
    ax_b = fig.add_subplot(sub_b[0, 0])
    ax_bt = fig.add_subplot(sub_b[0, 1])

    panel_b_specs = [
        ("HEADER", "Natalizumab Co-Reporting (PML / Fatal)", "", "", "#991b1b"),
        ("Cladribine", "natalizumab", "pml", "Cladribine + Nataliz. → PML", "#b91c1c"),
        ("Ocrelizumab", "natalizumab", "pml", "Ocrelizumab + Nataliz. → PML", "#b91c1c"),
        ("Ofatumumab", "natalizumab", "pml", "Ofatumumab + Nataliz. → PML", "#b91c1c"),
        ("Fingolimod", "natalizumab", "pml", "Fingolimod + Nataliz. → PML", "#b91c1c"),
        ("Rituximab", "natalizumab", "pml", "Rituximab + Nataliz. → PML", "#b91c1c"),
        ("Ocrelizumab", "natalizumab", "fatal_outcome", "Ocrelizumab + Nataliz. → Fatal", "#b91c1c"),
        ("Rituximab", "natalizumab", "fatal_outcome", "Rituximab + Nataliz. → Fatal", "#b91c1c"),
        ("HEADER", "IVIG Replacement (Humoral Immunodeficiency)", "", "", "#1e40af"),
        ("Ocrelizumab", "immunoglobulin_ivig", "hypogammaglobulinemia", "Ocrelizumab + IVIG → Hypogamma", "#1d4ed8"),
        ("Ofatumumab", "immunoglobulin_ivig", "hypogammaglobulinemia", "Ofatumumab + IVIG → Hypogamma", "#1d4ed8"),
        ("Ocrelizumab", "immunoglobulin_ivig", "serious_respiratory_sepsis", "Ocrelizumab + IVIG → Pneum./Sep.", "#1d4ed8"),
        ("HEADER", "S1P Modulator Co-Reporting (Lymphopenia / PML)", "", "", "#0f766e"),
        ("Ocrelizumab", "s1p_modulators", "lymphopenia", "Ocrelizumab + S1P → Lymphopenia", "#0f766e"),
        ("Ofatumumab", "s1p_modulators", "lymphopenia", "Ofatumumab + S1P → Lymphopenia", "#0f766e"),
        ("Rituximab", "s1p_modulators", "lymphopenia", "Rituximab + S1P → Lymphopenia", "#0f766e"),
        ("Ocrelizumab", "s1p_modulators", "pml", "Ocrelizumab + S1P → PML", "#0f766e"),
        ("Rituximab", "s1p_modulators", "pml", "Rituximab + S1P → PML", "#0f766e"),
        ("HEADER", "Systemic Corticosteroids & Antivirals (VZV)", "", "", "#9a3412"),
        ("Fingolimod", "systemic_corticosteroids", "herpes_zoster", "Fingolimod + OCS → Zoster", "#c2410c"),
        ("Fingolimod", "systemic_corticosteroids", "serious_respiratory_sepsis", "Fingolimod + OCS → Pneum./Sep.", "#c2410c"),
        ("Ocrelizumab", "systemic_corticosteroids", "serious_respiratory_sepsis", "Ocrelizumab + OCS → Pneum./Sep.", "#c2410c"),
        ("Ocrelizumab", "antivirals_vzv", "herpes_zoster", "Ocrelizumab + Antivirals → Zoster", "#c2410c"),
    ]

    yb = np.arange(len(panel_b_specs))[::-1]
    xmin_b, xmax_b = 0.5, 600.0
    ax_b.axvline(1.0, color="#6b7280", ls="--", lw=0.95, zorder=1)
    style_log_xaxis(ax_b, xmin_b, xmax_b, [0.5, 1, 2, 5, 15, 50, 150, 500])
    ax_b.set_ylim(-0.7, len(panel_b_specs) - 0.1)
    ax_b.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    ax_b.set_zorder(2)
    ax_bt.set_zorder(1)
    ax_bt.patch.set_visible(False)
    ax_bt.set_xlim(0, 1)
    ax_bt.set_ylim(-0.7, len(panel_b_specs) - 0.1)
    ax_bt.axis("off")
    ax_bt.text(0.02, len(panel_b_specs) - 0.25, "serious:1 ROR (95% CI)", fontsize=7.6, fontweight="bold", color="#374151")
    ax_bt.text(0.71, len(panel_b_specs) - 0.25, r"$q_{\mathrm{BH}}$", fontsize=8.0, fontweight="bold", color="#374151")

    yt_b_pos, yt_b_lbl = [], []
    for idx_r, (dname, cid, eid, disp, col) in enumerate(panel_b_specs):
        yy = yb[idx_r]
        if dname == "HEADER":
            ax_b.axhspan(yy - 0.42, yy + 0.42, color="#f3f4f6", zorder=0)
            ax_bt.axhspan(yy - 0.42, yy + 0.42, color="#f3f4f6", zorder=0)
            ax_b.text(xmin_b * 1.06, yy, cid, fontsize=7.7, fontweight="bold", color=col, va="center", ha="left", clip_on=False)
            continue

        r_all = df_ddi[(df_ddi["index_drug"] == dname) & (df_ddi["comed_id"] == cid) & (df_ddi["endpoint_id"] == eid) & (df_ddi["severity_filter"] == "all_reports")].iloc[0]
        r_ser = df_ddi[(df_ddi["index_drug"] == dname) & (df_ddi["comed_id"] == cid) & (df_ddi["endpoint_id"] == eid) & (df_ddi["severity_filter"] == "serious_only")].iloc[0]

        plot_clipped_ci_point(ax_b, yy + 0.16, float(r_all["ror"]), float(r_all["ror_ci_lo"]), float(r_all["ror_ci_hi"]), xmin_b, xmax_b, color="#6b7280", marker="o", markersize=4.1, mfc="white", lw=1.0)
        plot_clipped_ci_point(ax_b, yy - 0.16, float(r_ser["ror"]), float(r_ser["ror_ci_lo"]), float(r_ser["ror_ci_hi"]), xmin_b, xmax_b, color=col, marker="D", markersize=4.4, lw=1.35)

        or_s = fmt_or_ci(float(r_ser["ror"]), float(r_ser["ror_ci_lo"]), float(r_ser["ror_ci_hi"]))
        q_s = fmt_p(float(r_ser["q_bh"]) if pd.notna(r_ser["q_bh"]) else float("nan"), str(r_ser["q_bh_display"]))
        sig = is_fdr_sig(r_ser)
        ax_bt.text(0.02, yy, or_s, fontsize=7.1, color="#111827" if sig else "#4b5563", fontweight="bold" if sig else "normal", va="center")
        ax_bt.text(0.71, yy, q_s, fontsize=7.0, color="#111827" if sig else "#6b7280", fontweight="bold" if sig else "normal", va="center")
        yt_b_pos.append(yy)
        yt_b_lbl.append(disp)

    ax_b.set_yticks(yt_b_pos)
    ax_b.set_yticklabels(yt_b_lbl, fontsize=7.5)
    ax_b.set_xlabel("Disjoint Co-Reported vs Non-Co-Reported ROR (log scale)")
    leg_b = [
        plt.Line2D([0], [0], marker="o", color="#6b7280", mfc="white", lw=1.0, markersize=4.6, label="All Reports (○)"),
        plt.Line2D([0], [0], marker="D", color="#111827", mfc="#111827", lw=1.35, markersize=4.6, label="serious:1 (◆)"),
    ]
    ax_b.legend(handles=leg_b, loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.5)
    ax_b.set_title("B. Co-Medication & Sequential-Switch Forensics (All vs serious:1)", loc="left", pad=10, fontsize=9.8)

    fig.suptitle(
        "Disjoint Head-to-Head MS Contrasts, Same-Drug Indication Shift, and Sequential-Switch / Co-Medication Forensics",
        fontsize=12.0,
        fontweight="bold",
        y=0.964,
    )
    footer3 = textwrap.fill(
        "All contrasts use strictly disjoint MS cohorts (co-reported overlap excluded in Panel A; with vs without co-drug in Panel B). "
        "Outward arrows indicate 95% CIs extending beyond plotted axis bounds (exact bounds appear in right tabular columns). "
        "FAERS lacks start/washout timestamps; co-reporting reflects concomitant exposure, switch carry-over, or therapeutic co-prescription without establishing temporal causality.",
        width=175,
    )
    fig.text(0.5, 0.016, footer3, ha="center", va="bottom", fontsize=7.5, color="#4b5563")
    fig.savefig(FIG_DIR / "fig3_h2h_indication_ddi_forensics.png", dpi=300)
    plt.close(fig)
    print("[Fig 3] Saved figures/fig3_h2h_indication_ddi_forensics.png")


# ==============================================================================
# FIGURE 4: 100% CSV-Driven 2025-2026 FDA USPI Matrix + Union Query-Capture Audit
# ==============================================================================
def make_fig4() -> None:
    df_lbl = pd.read_csv(ROOT / "fda_label_audit_ms_dmt.csv")
    df_coh = pd.read_csv(ROOT / "faers_ms_cohort_counts.csv")
    df_dis = pd.read_csv(ROOT / "faers_ms_disproportionality_results.csv")
    ser_bg = df_dis[df_dis["analysis_family"] == "ms_vs_bg_serious_only"]

    # Dynamically identify anti-CD20 molecules from cohort metadata
    cd20_drugs = list(df_coh[df_coh["drug_class"].str.contains("Anti-CD20", case=False, na=False)]["drug_name"])
    cd20_lbl_mask = df_lbl["generic"].apply(lambda g: any(dn.lower() in str(g).lower() for dn in cd20_drugs))
    df_cd20_lbl = df_lbl[cd20_lbl_mask]

    fig = plt.figure(figsize=(16.4, 7.8))
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.88, 1.0], wspace=0.28, left=0.175, right=0.975, top=0.86, bottom=0.20)

    ax_a = fig.add_subplot(gs[0, 0])
    # (score_col, tier_col, display_label, is_bool, linked_faers_endpoint)
    score_cols = [
        ("has_boxed_warning", "", "Any Boxed\nWarning", True, None),
        ("pml_score", "pml_tier", "PML", False, "pml"),
        ("hypogammaglobulinemia_score", "hypogammaglobulinemia_tier", "Hypogamma /\nIgG Reduct.", False, "hypogammaglobulinemia"),
        ("immune_colitis_score", "immune_colitis_tier", "Immune\nColitis", False, "immune_colitis_ibd"),
        ("breast_cancer_score", "breast_cancer_tier", "Breast\nCancer", False, "breast_cancer"),
        ("malignancy_score", "malignancy_tier", "Malignancy\nWarning", False, None),
        ("hbv_reactivation_score", "hbv_reactivation_tier", "HBV\nReactivation", False, "hbv_reactivation"),
        ("herpes_zoster_score", "herpes_zoster_tier", "Herpes\nZoster", False, "herpes_zoster"),
        ("neutropenia_score", "neutropenia_tier", "Neutropenia /\nNeutrophils", False, "neutropenia"),
        ("infusion_injection_score", "infusion_injection_tier", "Infusion /\nInjection Rxn", False, "infusion_injection_anaphylaxis"),
    ]

    tier_colors = {3: "#991b1b", 2: "#f59e0b", 1: "#93c5fd", 0: "#f3f4f6"}
    tier_txt_col = {3: "white", 2: "#111827", 1: "#1e3a8a", 0: "#9ca3af"}
    tier_label_map = {
        "Boxed Warning": "BOXED",
        "Warnings & Precautions": "W&P",
        "Adverse Reactions / Postmarketing": "AR/PM",
        "Clinical Pharmacology": "Clin. Ph.",
        "Other Section Only": "Other",
        "Not Mentioned": "None",
    }

    n_rows = len(df_lbl)
    n_cols = len(score_cols)
    ax_a.set_xlim(-0.5, n_cols - 0.5)
    ax_a.set_ylim(-0.5, n_rows - 0.5)

    for i, (_, r) in enumerate(df_lbl.iterrows()):
        y = n_rows - 1 - i
        for j, (col_name, tier_col, _, is_bool, _) in enumerate(score_cols):
            if is_bool:
                sc = 3 if bool(r[col_name]) else 0
                txt = "YES" if sc == 3 else "No"
            else:
                sc = int(r[col_name]) if pd.notna(r[col_name]) else 0
                t_raw = str(r[tier_col]) if (tier_col and pd.notna(r[tier_col])) else "Not Mentioned"
                txt = tier_label_map.get(t_raw, "None")

            rect = mpatches.FancyBboxPatch(
                (j - 0.45, y - 0.41),
                0.90,
                0.82,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor=tier_colors[sc],
                edgecolor="#d1d5db" if sc == 0 else "white",
                linewidth=0.9,
            )
            ax_a.add_patch(rect)
            ax_a.text(j, y, txt, ha="center", va="center", fontsize=7.4, fontweight="bold" if sc >= 2 else "normal", color=tier_txt_col[sc])

    # Dynamically detect anti-CD20 USPI divergence columns where >=1 anti-CD20 discloses (>0)
    # and >=1 omits (==0) AND all anti-CD20 mAbs show FDR-significant serious:1 FAERS enrichment
    hl_cols: list[tuple[int, str, str, list[str], list[str], float, float]] = []
    for j, (col_name, _, disp_lbl, is_bool, faers_ep) in enumerate(score_cols):
        if is_bool or not faers_ep:
            continue
        scores_cd20 = df_cd20_lbl[col_name].fillna(0).astype(int)
        has_disclosure = (scores_cd20 > 0).any()
        lacks_disclosure = (scores_cd20 == 0).any()
        if not (has_disclosure and lacks_disclosure):
            continue
        ep_sub = ser_bg[(ser_bg["case_cohort"].isin(cd20_drugs)) & (ser_bg["endpoint_id"] == faers_ep)]
        if len(ep_sub) == len(cd20_drugs) and all((ep_sub["ror"] > 1.0) & ep_sub.apply(is_fdr_sig, axis=1)):
            inc_prods = [str(x).split(" (")[0] for x in df_cd20_lbl[scores_cd20 > 0]["display_name"]]
            om_prods = [str(x).split(" (")[0] for x in df_cd20_lbl[scores_cd20 == 0]["display_name"]]
            hl_cols.append((j, disp_lbl.replace("\n", " "), faers_ep, inc_prods, om_prods, float(ep_sub["ror"].min()), float(ep_sub["ror"].max())))

    for j_hl, *_ in hl_cols:
        hl = mpatches.Rectangle((j_hl - 0.48, -0.47), 0.96, n_rows - 0.06, fill=False, edgecolor="#111827", lw=1.4, ls="--", zorder=5)
        ax_a.add_patch(hl)

    ax_a.set_yticks(np.arange(n_rows)[::-1])
    ax_a.set_yticklabels([f"{r['display_name']}\n(eff. {r['effective_time']})" for _, r in df_lbl.iterrows()], fontsize=8.0)
    ax_a.set_xticks(np.arange(n_cols))
    ax_a.set_xticklabels([c[2] for c in score_cols], fontsize=7.7)
    ax_a.tick_params(length=0)
    for sp in ax_a.spines.values():
        sp.set_visible(False)

    leg_patches = [
        mpatches.Patch(facecolor="#991b1b", label="Boxed Warning (BOXED)"),
        mpatches.Patch(facecolor="#f59e0b", label="Warnings & Precautions (W&P)"),
        mpatches.Patch(facecolor="#93c5fd", label="AR / Postmarketing / Clin. Pharm. (AR/PM, Clin. Ph.)"),
        mpatches.Patch(facecolor="#f3f4f6", edgecolor="#d1d5db", label="Not Mentioned (None)"),
    ]
    ax_a.legend(handles=leg_patches, loc="upper center", bbox_to_anchor=(0.5, -0.115), ncol=4, frameon=False, fontsize=7.4)

    eff_years = sorted({int(str(x)[:4]) for x in df_lbl["effective_time"].dropna() if len(str(x)) >= 4})
    yr_span = f"{eff_years[0]}{EN_DASH}{eff_years[-1]}" if len(eff_years) > 1 else str(eff_years[0])
    ax_a.set_title(f"A. Live {yr_span} FDA USPI Safety Disclosure Matrix (Dynamic SPL Parse)", loc="left", pad=10, fontsize=10.1)

    ax_b = fig.add_subplot(gs[0, 1])
    df_c = df_coh.sort_values("global_missed_by_generic_pct", ascending=True).reset_index(drop=True)
    yb = np.arange(len(df_c))
    h = 0.36

    ax_b.barh(yb + h / 2, df_c["global_missed_by_generic_pct"], height=h, color="#1d4ed8", label="Global FAERS (% missed)")
    ax_b.barh(yb - h / 2, df_c["ms_missed_by_generic_pct"], height=h, color="#0f766e", label="MS-Restricted (% missed)")

    max_pct = max(float(df_c["global_missed_by_generic_pct"].max()), float(df_c["ms_missed_by_generic_pct"].max()))
    ax_b.set_xlim(0, max_pct * 1.40)

    for idx_b, row in df_c.iterrows():
        gp = float(row["global_missed_by_generic_pct"])
        gn = int(row["global_missed_by_generic_n"])
        mp = float(row["ms_missed_by_generic_pct"])
        mn = int(row["ms_missed_by_generic_n"])
        ax_b.text(gp + max_pct * 0.02, idx_b + h / 2, f"{gp:.1f}% ({gn:,})", va="center", fontsize=7.4, color="#1e3a8a", fontweight="bold" if gp >= 2.0 else "normal")
        ax_b.text(mp + max_pct * 0.02, idx_b - h / 2, f"{mp:.1f}% ({mn:,})", va="center", fontsize=7.4, color="#0f766e", fontweight="bold" if mp >= 2.0 else "normal")

    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(df_c["drug_name"], fontsize=8.4, fontweight="bold")
    ax_b.set_xlabel("Reports Missed by generic_name Alone (%)")
    ax_b.grid(axis="x", color="#e5e7eb", lw=0.6, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)
    ax_b.set_title("B. OpenFDA Union vs generic_name Capture Audit", loc="left", pad=10, fontsize=10.1)

    lbl_upd = str(df_lbl["openfda_last_updated"].iloc[0])
    fig.suptitle(
        f"Regulatory Labeling Asymmetries (OpenFDA USPI Snapshot {lbl_upd}) & Pharmacovigilance Query-Capture Audit",
        fontsize=11.8,
        fontweight="bold",
        y=0.955,
    )
    hl_descs = [
        f"{lbl} (disclosed in {', '.join(inc)}; absent in {', '.join(om)}; serious:1 anti-CD20 FAERS ROR {rmin:.2f}{EN_DASH}{rmax:.2f})"
        for _, lbl, _, inc, om, rmin, rmax in hl_cols
    ]
    footer4 = textwrap.fill(
        "Dashed outlines in Panel A dynamically mark domains with class-wide FDR-significant serious:1 anti-CD20 FAERS enrichment yet divergent anti-CD20 USPI coverage: "
        + "; ".join(hl_descs)
        + ". Panel B quantifies exact reports missed when querying openfda.generic_name without brand/medicinalproduct union clauses.",
        width=168,
    )
    fig.text(0.5, 0.014, footer4, ha="center", va="bottom", fontsize=7.4, color="#4b5563")
    fig.savefig(FIG_DIR / "fig4_fda_uspi_and_capture_audit.png", dpi=300)
    plt.close(fig)
    print("[Fig 4] Saved figures/fig4_fda_uspi_and_capture_audit.png")


def main() -> None:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()


if __name__ == "__main__":
    main()
