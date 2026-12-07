"""Render four 300-DPI publication figures directly from tracked CSV tables with zero hardcoded result numbers."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import AllChem, Draw, rdCoordGen, rdDepictor, rdFMCS
from scipy.stats import spearmanr

rdDepictor.SetPreferCoordGen(True)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

TEAL = "#087c73"
NAVY = "#2c5282"
RUST = "#ae582e"
GOLD = "#b7791f"
PLUM = "#7c3aed"
FOREST = "#2f7d4d"
CRIMSON = "#b91c1c"
STEEL = "#4a6572"
PALE_STEEL = "#c4d1db"
INK = "#233642"
GRAY = "#52606c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.2,
    "axes.titlesize": 12.6,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 11.2,
    "xtick.labelsize": 10.3,
    "ytick.labelsize": 10.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#acb6bd",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.axisbelow": True,
    "legend.frameon": False,
})


def read(name, **kw):
    return pd.read_csv(ROOT / name, **kw)


def fmt_signed(val: float, digits: int = 2) -> str:
    sign = "+" if val >= 0 else "−"
    return f"{sign}{abs(val):.{digits}f}"


def fmt_minus(val: float, digits: int = 3) -> str:
    return f"{val:.{digits}f}".replace("-", "−")


def save_fig(fig, filename):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / filename, dpi=300, facecolor="white")
    plt.close(fig)


def _parse_domain_bounds(cv_npc1: pd.DataFrame) -> dict[str, tuple[int, int, str]]:
    """Parse exact NPC1 domain intervals dynamically from npc1_domain column in tracked CSV."""
    bounds = {}
    for dom in cv_npc1["npc1_domain"].dropna().unique():
        m = re.search(r"^(.+?)\s*\((\d+)-(\d+)\)$", str(dom))
        if m:
            bounds[m.group(1).strip()] = (int(m.group(2)), int(m.group(3)), str(dom))
    return bounds


def _landmark_label(cv_npc1: pd.DataFrame, pos: int) -> str:
    """Build verified ClinVar landmark label dynamically from tracked CSV uniprot_change values."""
    sub = cv_npc1[(cv_npc1["uniprot_position"] == pos) & (cv_npc1["consequence_class"] == "missense")]
    if sub.empty:
        raise ValueError(f"No verified missense ClinVar allele found at NPC1 position {pos}")
    changes = sorted(sub["uniprot_change"].astype(str).unique())
    ref = changes[0][2:5]
    alts = [c[2 + 3 + len(str(pos)):] for c in changes]
    # Keep up to 2 most canonical missense alleles cleanly
    return f"{ref}{pos}{'/'.join(alts[:2])}"


def figure1_associations():
    g = read("npc1_genetic_variants.csv", low_memory=False)
    assoc = g[g.record == "association"].copy()
    cv = g[(g.record == "clinvar_variant") & (g.gene == "NPC1")].copy()

    ot_rel = str(assoc["ot_release"].dropna().iloc[0])
    n_panel_genes = int(assoc["gene"].nunique())

    # Panel A: Open Targets direct scores across NPC, LSD, and Cerebellar Ataxia (top 14 of panel)
    piv = assoc.pivot_table(index="gene", columns="disease_id", values="score", aggfunc="max").fillna(0.0)
    piv["max_s"] = piv.max(axis=1)
    n_top = 14
    piv = piv.sort_values(["MONDO_0018982", "max_s"], ascending=[True, True]).tail(n_top)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.9), gridspec_kw={"width_ratios": [1.06, 1.08]})
    fig.subplots_adjust(left=0.105, right=0.98, top=0.92, bottom=0.26, wspace=0.28)

    y = np.arange(len(piv), dtype=float)
    h = 0.26
    a.barh(y + h, piv["MONDO_0018982"], height=h, color=TEAL, label="Niemann-Pick type C (MONDO_0018982)")
    a.barh(y, piv["MONDO_0002561"], height=h, color=NAVY, label="Lysosomal storage disease (MONDO_0002561)")
    a.barh(y - h, piv["MONDO_0000437"], height=h, color=RUST, label="Cerebellar ataxia (MONDO_0000437)")
    a.set_yticks(y, piv.index, fontsize=10.2)
    a.set_xlim(0.0, 0.94)
    a.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    a.set_xlabel(f"Open Targets {ot_rel} direct score", fontsize=11.0)
    a.set_title(f"A.  Direct scores (top {n_top} of {n_panel_genes} panel genes)", pad=8)
    a.grid(axis="x", alpha=0.16)
    for i, gene in enumerate(piv.index):
        val = float(piv.loc[gene, "MONDO_0018982"])
        lsd = float(piv.loc[gene, "MONDO_0002561"])
        if val >= 0.03:
            y_off = i + h + (0.09 if lsd > val + 0.05 else 0.0)
            a.text(val + 0.015, y_off, f"{val:.3f}", va="center", fontsize=9.6, color=TEAL, fontweight="bold")
    a.legend(loc="upper center", bbox_to_anchor=(0.46, -0.17), ncol=1, fontsize=9.6)

    # Panel B: UniProt-verified NPC1 ClinVar P/LP alleles split by consequence_class
    cv["uniprot_position"] = pd.to_numeric(cv["uniprot_position"], errors="coerce")
    dom_bounds = _parse_domain_bounds(cv)
    max_pos = max(hi for _, hi, _ in dom_bounds.values())
    is_mis = cv["consequence_class"].astype(str) == "missense"
    bins = np.arange(0, max_pos + 42, 40)
    m_pos = cv.loc[is_mis, "uniprot_position"].dropna().to_numpy()
    nm_pos = cv.loc[~is_mis, "uniprot_position"].dropna().to_numpy()

    dom_styles = [
        ("NTD", "#e7f3f1", 0.75, "NTD"),
        ("MLD/Domain C", "#e9eff7", 0.75, "MLD / Domain C"),
        ("SSD/TM3-7", "#f7f0e2", 0.80, "SSD / TM3–7"),
        ("CTD/Domain I", "#f7e4df", 0.78, "CTD / Domain I"),
    ]
    for key, col, alpha, disp in dom_styles:
        lo, hi, _ = dom_bounds[key]
        b.axvspan(lo, hi, color=col, alpha=alpha, zorder=0, label=f"{disp} ({lo}–{hi})")

    b.hist(
        [m_pos, nm_pos], bins=bins, stacked=True, color=[NAVY, GOLD], edgecolor="white", linewidth=0.5,
        label=[f"Missense (n = {len(m_pos)})", f"Truncating / in-frame del (n = {len(nm_pos)})"], zorder=3,
    )

    ymax = float(np.histogram(cv["uniprot_position"].dropna(), bins=bins)[0].max()) + 14.0
    b.set_ylim(0, ymax)
    landmarks = [
        (177, STEEL, "left", 0.96),
        (518, NAVY, "right", 0.85),
        (775, RUST, "right", 0.96),
        (1007, PLUM, "right", 0.85),
        (1061, CRIMSON, "left", 0.96),
    ]
    for pos, col, ha, yf in landmarks:
        lbl = _landmark_label(cv, pos)
        b.axvline(pos, color=col, ls="--", lw=1.15, zorder=4)
        dx = 12 if ha == "left" else -10
        b.text(
            pos + dx, ymax * yf, lbl, fontsize=8.9, color=col, ha=ha, va="top",
            fontweight="bold" if pos == 1061 else "normal", zorder=6,
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.96},
        )

    b.set_xlim(0, max_pos + 22)
    b.set_xticks([0, 200, 400, 600, 800, 1000, 1200])
    b.set_xlabel(f"UniProt O15118 residue position (1–{max_pos:,} aa)", fontsize=11.0)
    b.set_ylabel("Strict ClinVar P/LP alleles / 40-aa bin", fontsize=11.0)
    b.set_title(f"B.  UniProt-verified NPC1 alleles (n = {len(cv)})", pad=8)
    b.grid(axis="y", alpha=0.16)
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, fontsize=9.2)

    save_fig(fig, "figure1_associations.png")


def figure2_transcriptomics():
    hl = read("geo_npc1_headline.csv")
    ct = read("geo_npc1_contrasts.csv").set_index("contrast_id")
    au = read("geo_npc1_audit_results.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.8))
    fig.subplots_adjust(left=0.12, right=0.98, top=0.945, bottom=0.115, wspace=0.38, hspace=0.47)
    a, b, c, d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: GSE351603 NPC vs CTRL and NPC+Fingolimod vs NPC across 12 key panel genes
    genes_a = ["CCL2", "ABCA1", "NPC2", "IL6", "MAP1LC3B", "SQSTM1", "HMGCR", "LDLR", "NPC1", "HSPA5", "GRAMD1B", "HSPA1A"]
    s_dis = hl[hl.contrast_id == "GSE351603_NPC_vs_CTRL"].set_index("gene_symbol")
    s_fty = hl[hl.contrast_id == "GSE351603_NPC_FTY_vs_NPC"].set_index("gene_symbol")
    n_sig_dis = int(ct.loc["GSE351603_NPC_vs_CTRL", "n_sig_full_q05"])
    n_sig_fty = int(ct.loc["GSE351603_NPC_FTY_vs_NPC", "n_sig_full_q05"])
    n_sig_res = int(ct.loc["GSE351603_NPC_FTY_vs_CTRL", "n_sig_full_q05"])
    n_a_fib = int(ct.loc["GSE351603_NPC_vs_CTRL", "n_a"])
    n_b_fib = int(ct.loc["GSE351603_NPC_vs_CTRL", "n_b"])

    ya = np.arange(len(genes_a), dtype=float)
    for i, gene in enumerate(genes_a):
        r1 = s_dis.loc[gene]
        r2 = s_fty.loc[gene]
        a.errorbar(r1.log2fc, i - 0.17, xerr=[[r1.log2fc - r1.ci_lo], [r1.ci_hi - r1.log2fc]],
                   fmt="o", color=RUST, ecolor=RUST, capsize=2.4, ms=5.2, lw=1.35)
        a.errorbar(r2.log2fc, i + 0.17, xerr=[[r2.log2fc - r2.ci_lo], [r2.ci_hi - r2.log2fc]],
                   fmt="s", color=TEAL, ecolor=TEAL, capsize=2.4, ms=5.0, lw=1.35)
    a.axvline(0.0, lw=0.95, color=GRAY)
    a.set_yticks(ya, genes_a, fontsize=10.0)
    a.invert_yaxis()
    a.set_xlim(-2.6, 2.95)
    a.set_xticks([-2, -1, 0, 1, 2])
    a.set_xlabel(f"DESeq2 log₂FC (95% Welch CI; n = {n_a_fib} vs {n_b_fib})", fontsize=10.6)
    a.set_title("A.  GSE351603 fibroblasts (±25 nM fingolimod)", pad=7)
    a.grid(axis="x", alpha=0.16)
    a.plot([], [], "o", color=RUST, label=f"NPC vs CTRL ({n_sig_dis:,} q < 0.05)")
    a.plot([], [], "s", color=TEAL, label=f"NPC+FTY vs NPC ({n_sig_fty} q < 0.05)")
    a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, fontsize=9.2)

    # Panel B: GSE351603 genome-wide polarity scatter across q < 0.05 disease genes
    au_dis = au[au.contrast_id == "GSE351603_NPC_vs_CTRL"].set_index("gene_ix")
    au_fty = au[au.contrast_id == "GSE351603_NPC_FTY_vs_NPC"].set_index("gene_ix")
    both = au_dis[["log2fc", "q_value"]].merge(
        au_fty[["log2fc", "p_value"]], left_index=True, right_index=True, suffixes=("_dis", "_fty")
    ).dropna()
    sig_d = both[both["q_value"] < 0.05].copy()
    rho_sig = float(ct.loc["GSE351603_NPC_FTY_vs_NPC", "coupled_sig_rho"])
    rev_pct = float(ct.loc["GSE351603_NPC_FTY_vs_NPC", "coupled_opp_sign_pct"])
    dec_lo = float(ct.loc["GSE351603_NPC_FTY_vs_NPC", "decoupled_opp_sign_min_pct"])
    dec_hi = float(ct.loc["GSE351603_NPC_FTY_vs_NPC", "decoupled_opp_sign_max_pct"])

    b.axhline(0.0, color=GRAY, lw=0.85, ls="--", alpha=0.8)
    b.axvline(0.0, color=GRAY, lw=0.85, ls="--", alpha=0.8)
    b.scatter(sig_d["log2fc_dis"], sig_d["log2fc_fty"], s=5.5, color=PALE_STEEL, alpha=0.45, edgecolors="none", rasterized=True, zorder=1)
    hl_pts = [
        ("CCL2", TEAL, (0.45, -0.38), "left"),
        ("IL6", TEAL, (-0.38, -0.40), "right"),
        ("ABCA1", TEAL, (0.40, 0.28), "left"),
        ("GRAMD1B", TEAL, (-0.28, 0.36), "right"),
        ("LDLR", CRIMSON, (0.30, 0.25), "left"),
        ("HMGCR", CRIMSON, (0.35, -0.28), "left"),
        ("HSPA1A", RUST, (-0.35, -0.38), "right"),
    ]
    for gname, col, (dx, dy), ha in hl_pts:
        xd = float(s_dis.loc[gname, "log2fc"])
        yf = float(s_fty.loc[gname, "log2fc"])
        b.scatter([xd], [yf], s=42, color=col, edgecolor="white", linewidth=0.7, zorder=4)
        b.annotate(gname, xy=(xd, yf), xytext=(xd + dx, yf + dy), fontsize=9.4, color=col, fontweight="bold",
                   ha=ha, va="center", arrowprops={"arrowstyle": "-", "color": col, "lw": 0.8, "alpha": 0.85})
    b.set_xlim(-5.8, 5.8)
    b.set_ylim(-3.2, 2.8)
    b.set_xlabel("Disease shift: NPC vs CTRL (log₂FC)", fontsize=10.6)
    b.set_ylabel("Fingolimod: NPC+FTY vs NPC (log₂FC)", fontsize=10.6)
    b.set_title("B.  GSE351603 polarity vs sterol induction", pad=7)
    b.grid(alpha=0.14)
    b.text(
        0.025, 0.965,
        f"q < 0.05 disease genes (n = {len(sig_d):,}):\n"
        f"ρ = {fmt_minus(rho_sig, 3)} · {rev_pct:.1f}% opp. (decoupled {dec_lo:.1f}–{dec_hi:.1f}%)\n"
        f"Residual NPC+FTY vs CTRL: {n_sig_res:,} sig",
        transform=b.transAxes, ha="left", va="top", fontsize=8.8, color=INK, linespacing=1.24,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )
    b.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=TEAL, ms=6.5, label="Opposed by FTY"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=CRIMSON, ms=6.5, label="Amplified sterol"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=RUST, ms=6.5, label="Unchanged HSPA1A"),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=3, fontsize=9.0,
    )

    # Panel C: GSE328484 K562 CRISPRi LLOMe vs DMSO within sgNPC1 and sgNT
    genes_c = ["CSTB", "MYLIP", "CHMP2A", "TFG", "C18orf8", "SQSTM1", "TFEB", "TSG101", "VPS37A", "NPC1"]
    c_npc = hl[hl.contrast_id == "GSE328484_sgNPC1_LLOMe_vs_DMSO"].set_index("gene_symbol")
    c_nt = hl[hl.contrast_id == "GSE328484_sgNT_LLOMe_vs_DMSO"].set_index("gene_symbol")
    n_nt_guides = int(ct.loc["GSE328484_sgNPC1_LLOMe_vs_DMSO", "n_nt_guides"])
    yc = np.arange(len(genes_c), dtype=float)
    c_xmin, c_xmax = -3.6, 1.35
    for i, gene in enumerate(genes_c):
        for off, src, col, mk in [(-0.18, c_npc, TEAL, "o"), (0.18, c_nt, NAVY, "D")]:
            r = src.loc[gene]
            v, lo, hi = float(r.log2fc), float(r.ci_lo), float(r.ci_hi)
            if lo < c_xmin:
                c.errorbar(v, i + off, xerr=[[0.0], [hi - v]], fmt=mk, color=col, ecolor=col, capsize=2.3, ms=5.0, lw=1.35)
                c.annotate("", xy=(c_xmin + 0.05, i + off), xytext=(v, i + off),
                           arrowprops={"arrowstyle": "->,head_width=0.22,head_length=0.30", "color": col, "lw": 1.35})
                c.text(c_xmin + 0.12, i + off - 0.14, f"CI to {fmt_minus(lo, 2)}", ha="left", va="bottom", fontsize=8.8, color=col, fontweight="bold")
            else:
                c.errorbar(v, i + off, xerr=[[v - lo], [hi - v]], fmt=mk, color=col, ecolor=col, capsize=2.3, ms=5.0, lw=1.35)
    c.axvline(0.0, lw=0.95, color=GRAY)
    c.set_yticks(yc, genes_c, fontsize=10.0)
    c.invert_yaxis()
    c.set_xlim(c_xmin, c_xmax)
    c.set_xticks([-3, -2, -1, 0, 1])
    c.set_xlabel(f"Guide-level log₂FC vs {n_nt_guides:,} NT guides (95% CI)", fontsize=10.4)
    c.set_title("C.  LLOMe vs DMSO within sgNPC1 and sgNT", pad=7)
    c.grid(axis="x", alpha=0.16)
    c.plot([], [], "o", color=TEAL, label="sgNPC1: LLOMe vs DMSO")
    c.plot([], [], "D", color=NAVY, label="sgNT: LLOMe vs DMSO")
    c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, fontsize=9.2)

    # Panel D: GSE185644 human NPC1-iNSCs HDACi descriptive audit (n = 1 per arm; zero inferential CIs)
    genes_d = ["SNAP25", "ABCA1", "LAMP1", "MAP1LC3B", "SQSTM1", "HSPA5", "NPC1", "LDLR", "HSPA1A"]
    d_dis = hl[hl.contrast_id == "GSE185644_NPC_vs_WT"].set_index("gene_symbol")
    d_saha = hl[hl.contrast_id == "GSE185644_SAHA_vs_NPC"].set_index("gene_symbol")
    d_hnha = hl[hl.contrast_id == "GSE185644_HNHA_vs_NPC"].set_index("gene_symbol")
    n_a_insc = int(ct.loc["GSE185644_NPC_vs_WT", "n_a"])
    n_b_insc = int(ct.loc["GSE185644_NPC_vs_WT", "n_b"])
    yd = np.arange(len(genes_d), dtype=float)
    hd = 0.25
    d.barh(yd - hd, [float(d_dis.loc[g, "log2fc"]) for g in genes_d], height=hd, color=STEEL, label=f"NPC vs WT (n = {n_a_insc} vs {n_b_insc})")
    d.barh(yd, [float(d_saha.loc[g, "log2fc"]) for g in genes_d], height=hd, color=TEAL, label=f"SAHA vs NPC (n = {n_a_insc} vs {n_b_insc})")
    d.barh(yd + hd, [float(d_hnha.loc[g, "log2fc"]) for g in genes_d], height=hd, color=GOLD, label=f"HNHA vs NPC (n = {n_a_insc} vs {n_b_insc})")
    d.axvline(0.0, lw=0.95, color=GRAY)
    d.set_yticks(yd, genes_d, fontsize=10.0)
    d.invert_yaxis()
    d.set_xlim(-1.6, 5.45)
    d.set_xticks([-1, 0, 1, 2, 3, 4, 5])
    d.set_xlabel(f"DESeq2 log₂FC (descriptive; n = {n_a_insc}/arm)", fontsize=10.6)
    d.set_title("D.  GSE185644 iNSCs (descriptive audit)", pad=7)
    d.grid(axis="x", alpha=0.16)
    snap_saha = float(d_saha.loc["SNAP25", "log2fc"])
    snap_hnha = float(d_hnha.loc["SNAP25", "log2fc"])
    # Place +4.48 cleanly past SAHA bar and +2.32 shifted down below SAHA bar with crisp clearance
    d.text(snap_saha + 0.10, -0.02, f"+{snap_saha:.2f}", va="center", fontsize=9.4, color=TEAL, fontweight="bold")
    d.text(
        snap_hnha + 0.12, hd + 0.13, f"+{snap_hnha:.2f}", va="center", fontsize=9.4, color=GOLD, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
    )
    d.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2, fontsize=9.0)

    save_fig(fig, "figure2_transcriptomics.png")


def figure3_structures():
    summ = read("npc1_pdb_sasa_summary.csv")
    pock = read("npc1_pdb_pocket_residues.csv")
    cv = read("npc1_genetic_variants.csv", low_memory=False)
    cv_npc1 = cv[(cv.record == "clinvar_variant") & (cv.gene == "NPC1")].copy()
    cv_npc1["uniprot_position"] = pd.to_numeric(cv_npc1["uniprot_position"], errors="coerce")
    cv_npc1_pos = set(cv_npc1["uniprot_position"].dropna().astype(int))
    cv_npc1_mis = set(cv_npc1[cv_npc1["consequence_class"] == "missense"]["uniprot_position"].dropna().astype(int))

    sm = summ.set_index("entry_key")
    n_pdbs = int(summ["pdb"].nunique())
    n_common_fl = int(sm.loc["37LU_NPC2_interface", "common_fl_pos"])
    n_t_res = int(sm.loc["37LU_NPC2_interface", "matched_tunnel_res_count"])

    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.75), gridspec_kw={"width_ratios": [1.02, 1.24]})
    fig.subplots_adjust(left=0.175, right=0.985, top=0.92, bottom=0.275, wspace=0.31)

    # Panel A: Coordinate-completeness-matched central tunnel free SASA across 8 full-length cryo-EM states
    fl_order = [
        ("6W5T_pH55a_tunnel_CLR", "6W5T pH 5.5 conf a\n(tunnel CLR)"),
        ("6W5U_pH55b_tunnel_CLR", "6W5U pH 5.5 conf b\n(tunnel CLR)"),
        ("6W5V_NPC2_interface", "6W5V pH 5.5 + NPC2\n(tunnel CLR)"),
        ("37LU_NPC2_interface", "37LU pH 5.5 + NPC2\n(2026 JM046, empty)"),
        ("37LV_Sf9_pH55_apo", "37LV pH 5.5 Sf9\n(2026 apo, empty)"),
        ("6W5R_nanodisc_NTD_CLR", "6W5R nanodisc\n(pH 8.0, empty)"),
        ("6W5S_pH80_NTD_CLR", "6W5S GDN micelle\n(pH 8.0, empty)"),
        ("6UOX_QDG_tunnel", "6UOX + QDG blocker\n(tunnel wedged)"),
    ]
    ya = np.arange(len(fl_order), dtype=float)
    vals_a = [float(sm.loc[k, "matched_tunnel_free_sasa_960"]) for k, _ in fl_order]
    base_6w5t = float(sm.loc["6W5T_pH55a_tunnel_CLR", "matched_tunnel_free_sasa_960"])
    cols_a = [
        FOREST if k in ("37LU_NPC2_interface", "37LV_Sf9_pH55_apo")
        else (CRIMSON if k == "6UOX_QDG_tunnel" else (NAVY if "tunnel_CLR" in k or k == "6W5V_NPC2_interface" else STEEL))
        for k, _ in fl_order
    ]
    a.barh(ya, vals_a, color=cols_a, height=0.62)
    a.axvline(base_6w5t, color=NAVY, ls="--", lw=1.1, alpha=0.8)
    a.set_yticks(ya, [lbl for _, lbl in fl_order], fontsize=9.4)
    a.invert_yaxis()
    a.set_xlim(0, 2060)
    a.set_xticks([0, 400, 800, 1200, 1600])
    a.set_xlabel(f"Matched tunnel free SASA ({n_t_res} res / {n_common_fl:,} shared, Å²)", fontsize=10.4)
    a.set_title(f"A.  Sterol-tunnel expansion ({n_pdbs} PDBs audited)", pad=8)
    a.grid(axis="x", alpha=0.16)
    for i, (k, _) in enumerate(fl_order):
        v = vals_a[i]
        ratio = v / base_6w5t
        bold = k in ("37LU_NPC2_interface", "37LV_Sf9_pH55_apo", "6UOX_QDG_tunnel")
        a.text(v + 24, i, f"{v:,.0f} ({ratio:.2f}×)", va="center", fontsize=9.4, fontweight="bold" if bold else "normal")
    a.legend(
        handles=[
            Patch(facecolor=NAVY, label="Contracted pH 5.5 (CLR)"),
            Patch(facecolor=FOREST, label="2026 empty pH 5.5 (37LU/37LV)"),
            Patch(facecolor=STEEL, label="Empty pH 8.0 / nanodisc"),
            Patch(facecolor=CRIMSON, label="QDG tunnel-wedged (6UOX)"),
            Line2D([0], [0], color=NAVY, ls="--", lw=1.2, label=f"6W5T baseline ({base_6w5t:,.0f} Å²)"),
        ],
        loc="upper center", bbox_to_anchor=(0.42, -0.20), ncol=2, fontsize=9.0,
    )

    # Panel B: Luminal Domain C (MLD) residue-level competition derived dynamically from 37LU contacts (>1 A2)
    p37 = pock[(pock.entry_key == "37LU_NPC2_interface") & (pock.receptor_uniprot == "O15118")].set_index("uniprot_position")
    p6w = pock[(pock.entry_key == "6W5V_NPC2_interface") & (pock.receptor_uniprot == "O15118")].set_index("uniprot_position")
    p9n = pock[(pock.entry_key == "9NPR_RAVV_GP_MLD") & (pock.receptor_uniprot == "O15118")].set_index("uniprot_position")
    p9d = pock[(pock.entry_key == "9DZ2_SUDV_GP_MLD") & (pock.receptor_uniprot == "O15118")].set_index("uniprot_position")

    mld_lo, mld_hi, _ = _parse_domain_bounds(cv_npc1)["MLD/Domain C"]
    def mld_s(df_idx):
        return set(df_idx[(df_idx.index >= mld_lo) & (df_idx.index <= mld_hi) & (df_idx.delta_sasa_960 > 1.0)].index.astype(int))

    s37, s9n, s9d = mld_s(p37), mld_s(p9n), mld_s(p9d)
    mld_pos = sorted(s37)
    res_names = {p: f"{str(p37.loc[p, 'resname']).capitalize()}{p}" for p in mld_pos}

    def get_vals(df_idx):
        return [float(df_idx.loc[p, "delta_sasa_960"]) if p in df_idx.index else 0.0 for p in mld_pos]

    xb = np.arange(len(mld_pos), dtype=float)
    w = 0.20
    b.bar(xb - 1.5 * w, get_vals(p37), width=w, color=TEAL, label=f"37LU NPC2 ({sm.loc['37LU_NPC2_interface', 'receptor_delta_sasa_960']:.0f} Å²)")
    b.bar(xb - 0.5 * w, get_vals(p6w), width=w, color=NAVY, label=f"6W5V NPC2 ({sm.loc['6W5V_NPC2_interface', 'receptor_delta_sasa_960']:.0f} Å²)")
    b.bar(xb + 0.5 * w, get_vals(p9n), width=w, color=CRIMSON, label=f"9NPR RAVV GP ({sm.loc['9NPR_RAVV_GP_MLD', 'receptor_delta_sasa_960']:.0f} Å²)")
    b.bar(xb + 1.5 * w, get_vals(p9d), width=w, color=GOLD, label=f"9DZ2 SUDV GP ({sm.loc['9DZ2_SUDV_GP_MLD', 'receptor_delta_sasa_960']:.0f} Å²)")
    lbls_b = [
        f"{res_names[p]}*†" if (p in cv_npc1_pos and p in cv_npc1_mis)
        else (f"{res_names[p]}*" if p in cv_npc1_pos else res_names[p])
        for p in mld_pos
    ]
    b.set_xticks(xb, lbls_b, rotation=34, ha="right", fontsize=9.6)
    b.set_ylim(0, 268)
    b.set_yticks([0, 50, 100, 150, 200, 250])
    b.set_ylabel("Domain C residue burial, ΔSASA (Å²)", fontsize=10.6)
    b.set_title("B.  Domain C (MLD) NPC2 vs filovirus GP", pad=8)
    b.grid(axis="y", alpha=0.16)

    d_37_6w = 100.0 * (float(sm.loc["37LU_NPC2_interface", "receptor_delta_sasa_960"]) / float(sm.loc["6W5V_NPC2_interface", "receptor_delta_sasa_960"]) - 1.0)
    ctrl_diff = abs(float(sm.loc["37LU_NPC2_interface", "receptor_delta_sasa_960"]) - float(sm.loc["37LU_NPC2_matched_6W5V", "receptor_delta_sasa_960"]))
    ctrl_note = "matched ctrl equal" if ctrl_diff < 0.05 else f"matched ctrl Δ {ctrl_diff:.1f} Å²"
    n_37_cv = len(s37 & cv_npc1_pos)
    n_37_mis = len(s37 & cv_npc1_mis)
    b.text(
        0.015, 0.97,
        f"37LU vs 6W5V NPC2: +{d_37_6w:.1f}% ({ctrl_note})\n"
        f"Overlap with {len(s37)} 37LU NPC2 contacts (>1 Å²):\n"
        f"  9NPR RAVV GP: {len(s37 & s9n)}/{len(s37)} · 9DZ2 SUDV GP: {len(s37 & s9d)}/{len(s37)}\n"
        f"  * = ClinVar P/LP ({n_37_cv}/{len(s37)}); † = missense ({n_37_mis}/{len(s37)})",
        transform=b.transAxes, ha="left", va="top", fontsize=8.6, color=INK, linespacing=1.24,
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#f4f7f8", "edgecolor": "#cbd6dc"},
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=2, fontsize=9.1)

    save_fig(fig, "figure3_structures.png")


def _render_mol_img(smiles: str, ref_core_mol, core_smarts, highlight_core=None) -> Image.Image:
    """Render RDKit 2D molecule aligned onto a shared 2D steroid core template at large legible atom font size."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.GenerateDepictionMatching2DStructure(mol, ref_core_mol, refPatt=core_smarts)
    extras = []
    if highlight_core is not None:
        match = mol.GetSubstructMatch(highlight_core, useChirality=True)
        core_set = set(match)
        extras = [i for i in range(mol.GetNumAtoms()) if i not in core_set]
    drawer = Draw.rdMolDraw2D.MolDraw2DCairo(1200, 760)
    opt = drawer.drawOptions()
    opt.padding = 0.02
    opt.additionalAtomLabelPadding = 0.04
    opt.bondLineWidth = 4.6
    opt.minFontSize = 38
    opt.maxFontSize = 46
    colors = {i: (0.76, 0.91, 0.89) for i in extras}
    if extras:
        Draw.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=extras, highlightAtomColors=colors)
    else:
        Draw.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    img = Image.open(BytesIO(drawer.GetDrawingText())).convert("RGB")
    arr = np.asarray(img)
    nonwhite = np.where((arr < 252).any(axis=2))
    if len(nonwhite[0]) > 0:
        y0 = max(0, int(nonwhite[0].min()) - 28)
        y1 = min(img.height, int(nonwhite[0].max()) + 28)
        x0 = max(0, int(nonwhite[1].min()) - 24)
        x1 = min(img.width, int(nonwhite[1].max()) + 24)
        img = img.crop((x0, y0, x1, y1))
    return img


def _pad_uniform(images: list[Image.Image]) -> list[Image.Image]:
    """Pad cropped molecule drawings onto identical white canvases so Panel C1/C2/C3 share one uniform baseline and scale."""
    max_w = max(im.width for im in images)
    max_h = max(im.height for im in images)
    out = []
    for im in images:
        canvas = Image.new("RGB", (max_w, max_h), (255, 255, 255))
        canvas.paste(im, ((max_w - im.width) // 2, (max_h - im.height) // 2))
        out.append(canvas)
    return out


def figure4_chemistry():
    d = read("npc1_compound_candidates.csv")
    summ = read("npc1_pdb_sasa_summary.csv").set_index("entry_key")
    res_3gkj = float(summ.loc["3GKJ_NTD_HC3", "resolution_A"])

    order = [
        "miglustat", "levacetylleucine", "arimoclomol", "vorinostat",
        "fingolimod", "U18666A", "itraconazole", "QDG",
        "CLR", "HC3", "5alpha-25-HC",
        "NPC1-OPT-1", "NPC1-OPT-2", "NPC1-OPT-3",
        "NPC1-OPT-4", "NPC1-OPT-5", "NPC1-OPT-6",
    ]
    labels = {
        "miglustat": "Miglustat (Zavesca)", "levacetylleucine": "Levacetylleucine (Aqneursa)",
        "arimoclomol": "Arimoclomol (Miplyffa)", "vorinostat": "Vorinostat (SAHA)",
        "fingolimod": "Fingolimod (Gilenya)", "U18666A": "U18666A (free base)",
        "itraconazole": "Itraconazole‡", "QDG": "QDG (6UOX bromo-ITR)‡",
        "CLR": "CLR (3GKI cholesterol)", "HC3": "HC3 (3GKJ 25-HC parent)",
        "5alpha-25-HC": "5α-25-HC (Δ5-saturated)",
        "NPC1-OPT-1": "NPC1-OPT-1 (2-HO-acetamido)", "NPC1-OPT-2": "NPC1-OPT-2 (sulfamoyl)",
        "NPC1-OPT-3": "NPC1-OPT-3 (sulfamoylamino)", "NPC1-OPT-4": "NPC1-OPT-4 (sulfamoyloxy)",
        "NPC1-OPT-5": "NPC1-OPT-5 (2-NH2-acetamido)", "NPC1-OPT-6": "NPC1-OPT-6 (glycinamide-NH)",
    }
    sub = d.set_index("compound").loc[order].reset_index()
    opts = d[d.compound.str.startswith("NPC1-OPT-")].copy()
    n_opts = len(opts)
    ion_ver = str(d["ionization_version"].dropna().iloc[0])
    hc3_clogp = float(sub[sub.compound == "HC3"].cLogP.iloc[0])

    fig = plt.figure(figsize=(11.6, 8.95))
    gs_top = fig.add_gridspec(1, 2, left=0.25, right=0.985, top=0.955, bottom=0.45, wspace=0.14)
    gs_bot = fig.add_gridspec(1, 3, left=0.015, right=0.985, top=0.355, bottom=0.085, wspace=0.03)
    a = fig.add_subplot(gs_top[0, 0])
    b = fig.add_subplot(gs_top[0, 1])

    y = np.arange(len(sub), dtype=float)
    cols = []
    for c_name in sub.compound:
        if c_name in ("HC3", "5alpha-25-HC"):
            cols.append(FOREST)
        elif c_name.startswith("NPC1-OPT"):
            cols.append(TEAL)
        elif c_name in ("CLR", "QDG"):
            cols.append(NAVY)
        else:
            cols.append(STEEL)

    # Subtle alternating row bands across Panels A and B for unambiguous row alignment
    for i in range(0, len(sub), 2):
        a.axhspan(i - 0.5, i + 0.5, color="#f5f8f9", zorder=0)
        b.axhspan(i - 0.5, i + 0.5, color="#f5f8f9", zorder=0)

    # Panel A: cLogP with HC3 parent line & Lipinski cLogP = 5.0 cutoff
    a.barh(y, sub.cLogP, color=cols, height=0.66, zorder=2)
    a.axvline(0.0, color="#9aa7b0", lw=0.8)
    a.axvline(5.0, color=RUST, ls=":", lw=1.25, alpha=0.9)
    a.axvline(hc3_clogp, color=FOREST, ls="--", lw=1.15, alpha=0.85)
    a.set_yticks(y, [labels[c_name] for c_name in sub.compound], fontsize=9.6)
    a.invert_yaxis()
    a.set_xlim(-2.95, 8.85)
    a.set_xticks([-2, 0, 2, 4, 6, 8])
    a.set_xlabel("Calculated cLogP (Wildman–Crippen)", fontsize=10.6)
    a.set_title("A.  Lipophilicity & cLogP remediation", pad=7)
    a.grid(axis="x", alpha=0.15)
    for i, v in enumerate(sub.cLogP):
        fv = float(v)
        if fv < 0:
            a.text(fv - 0.16, i, fmt_minus(fv, 2), va="center", ha="right", fontsize=8.8, color=INK)
        elif 4.15 <= fv <= 4.95 or 6.10 <= fv <= 6.65:
            a.text(fv - 0.16, i, f"{fv:.2f}", va="center", ha="right", fontsize=8.8, color="white", fontweight="bold")
        else:
            a.text(
                fv + 0.10, i, f"{fv:.2f}", va="center", ha="left", fontsize=8.5, color=INK, zorder=5,
                bbox={"boxstyle": "square,pad=0.04", "facecolor": "white", "edgecolor": "none", "alpha": 0.88} if 5.3 <= fv <= 6.1 else None,
            )

    # Panel B: Dual-pH predicted charge (cytosolic pH 7.4 vs lysosomal pH 5.5) + TPSA readout
    b.axvline(0.0, color=GRAY, ls="-", lw=0.85, alpha=0.8)
    for i, (_, r) in enumerate(sub.iterrows()):
        q74 = float(r.mean_charge_pH74)
        q55 = float(r.mean_charge_pH55)
        tpsa = float(r.TPSA)
        col = cols[i]
        if abs(q55 - q74) >= 0.03:
            b.plot([q74, q55], [i, i], color=col, lw=2.0, zorder=2)
        b.scatter([q74], [i], s=44, facecolors="white", edgecolors=col, linewidths=1.4, zorder=3)
        b.scatter([q55], [i], s=44, color=col, zorder=4)
        b.text(1.16, i, f"TPSA {tpsa:5.1f}", va="center", ha="left", fontsize=8.8, color=GRAY)
    b.set_yticks(y, [""] * len(sub))
    b.invert_yaxis()
    b.set_xlim(-1.20, 2.02)
    b.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    b.set_xlabel(f"dimorphite-dl {ion_ver}: pH 7.4 (open) → pH 5.5 (filled)", fontsize=10.2)
    b.set_title("B.  Predicted charge shift & TPSA (Å²)", pad=7)
    b.grid(axis="x", alpha=0.15)

    # Panel C: 3-column RDKit 2D depictions with aligned steroid core orientation & uniform title baseline
    hc3 = d[d.compound == "HC3"].iloc[0]
    p5a = d[d.compound == "5alpha-25-HC"].iloc[0]
    opt1 = d[d.compound == "NPC1-OPT-1"].iloc[0]
    opt3 = d[d.compound == "NPC1-OPT-3"].iloc[0]

    m_hc3 = Chem.MolFromSmiles(hc3.smiles)
    ref_mol = Chem.MolFromSmiles(p5a.smiles)
    rdCoordGen.AddCoords(ref_mol)
    mcs = rdFMCS.FindMCS([m_hc3, ref_mol], bondCompare=rdFMCS.BondCompare.CompareAny, ringMatchesRingOnly=True)
    core_smarts = Chem.MolFromSmarts(mcs.smartsString)

    imgs = _pad_uniform([
        _render_mol_img(hc3.smiles, ref_mol, core_smarts, highlight_core=None),
        _render_mol_img(opt1.smiles, ref_mol, core_smarts, highlight_core=ref_mol),
        _render_mol_img(opt3.smiles, ref_mol, core_smarts, highlight_core=ref_mol),
    ])

    hc3_brenk = int(hc3.Brenk)
    opt1_q55 = float(opt1.mean_charge_pH55)
    opt3_c74 = fmt_signed(float(opt3.mean_charge_pH74), 2)
    opt3_c55 = fmt_signed(float(opt3.mean_charge_pH55), 2) if abs(float(opt3.mean_charge_pH55)) >= 0.005 else "0.00"

    titles_c = [
        f"C1. HC3 ({hc3.pdb} {res_3gkj:.2f} Å parent)\nMW {hc3.MW:.1f} · cLogP {hc3.cLogP:.2f} · {hc3_brenk} Brenk",
        f"C2. NPC1-OPT-1 (C26 2-HO-acetamido)\nMW {opt1.MW:.1f} · cLogP {opt1.cLogP:.2f} · charge {abs(opt1_q55):.2f}",
        f"C3. NPC1-OPT-3 (C26 sulfamoylamino)\nMW {opt3.MW:.1f} · cLogP {opt3.cLogP:.2f} · charge {opt3_c74}→{opt3_c55}",
    ]
    for ci, (im, ttl) in enumerate(zip(imgs, titles_c)):
        ax_c = fig.add_subplot(gs_bot[0, ci])
        ax_c.imshow(im)
        ax_c.set_axis_off()
        ax_c.set_title(ttl, loc="center", fontsize=10.0, fontweight="bold", pad=6, color=INK)

    fig.legend(
        handles=[
            Patch(facecolor=STEEL, label="Clinical / probe comparators"),
            Patch(facecolor=NAVY, label="Other crystal ligands (CLR / QDG)"),
            Patch(facecolor=FOREST, label="HC3 & 5α-25-HC core (3GKJ)"),
            Patch(facecolor=TEAL, label=f"C26 polar analogs (OPT-1–{n_opts})"),
            Line2D([0], [0], color=RUST, ls=":", lw=1.4, label="Lipinski cLogP 5.0 cutoff"),
            Line2D([0], [0], color=FOREST, ls="--", lw=1.3, label=f"HC3 parent cLogP ({hc3_clogp:.2f})"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=INK, ms=6.5, label="Cytosolic pH 7.4"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=INK, ms=6.5, label="Lysosomal pH 5.5 (‡ SMARTS artifact)"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 0.005), ncol=4, fontsize=8.9,
    )
    save_fig(fig, "figure4_chemistry.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=[1, 2, 3, 4])
    args = ap.parse_args()
    if 1 in args.only:
        figure1_associations()
    if 2 in args.only:
        figure2_transcriptomics()
    if 3 in args.only:
        figure3_structures()
    if 4 in args.only:
        figure4_chemistry()
    print("Generated requested figures:", args.only)


if __name__ == "__main__":
    main()
