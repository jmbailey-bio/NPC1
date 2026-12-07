"""Open Targets direct target-level genetics, UniProt-verified ClinVar alleles, and 2024-2026 human NPC1 functional genomics audit (GSE351603, GSE328484, GSE185644)."""
import gzip
import io
import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu, pearsonr, spearmanr, t as student_t

from primary import ROOT, eutil, fetch, uniprot_sequence

PANEL = [
    ("NPC1", "ENSG00000141458", "O15118", "Core sterol exporter"),
    ("NPC2", "ENSG00000119655", "P61916", "Core sterol exporter"),
    ("SCARB2", "ENSG00000138760", "Q14108", "Lysosomal lipid transport"),
    ("LAMP1", "ENSG00000185896", "P11279", "Lysosomal membrane"),
    ("LAMP2", "ENSG00000005893", "P13473", "Lysosomal membrane"),
    ("CTSD", "ENSG00000117984", "P07339", "Lysosomal hydrolase"),
    ("GBA1", "ENSG00000177628", "P04062", "Sphingolipid hydrolase"),
    ("SMPD1", "ENSG00000166311", "P17405", "Sphingolipid hydrolase"),
    ("TFEB", "ENSG00000112561", "P19484", "Lysosomal biogenesis"),
    ("SQSTM1", "ENSG00000161011", "Q13501", "Autophagy cargo"),
    ("BECN1", "ENSG00000126581", "Q14457", "Autophagy initiation"),
    ("MAP1LC3B", "ENSG00000140941", "Q9GZQ8", "Autophagy / ATG8"),
    ("SREBF2", "ENSG00000198911", "Q12772", "Cholesterol synthesis"),
    ("HMGCR", "ENSG00000113161", "P04035", "Cholesterol synthesis"),
    ("LDLR", "ENSG00000130164", "P01130", "Cholesterol uptake"),
    ("ABCA1", "ENSG00000165029", "O95477", "Cholesterol efflux"),
    ("INSIG1", "ENSG00000186480", "O15503", "Sterol sensing / ER"),
    ("OSBPL5", "ENSG00000021762", "Q9H0X9", "Sterol transfer"),
    ("STARD3", "ENSG00000131748", "Q14849", "Sterol transfer"),
    ("GRAMD1B", "ENSG00000023171", "Q3KR37", "Sterol transfer"),
    ("HSPA1A", "ENSG00000204389", "P0DMV8", "Chaperone / HSP70"),
    ("HSPA5", "ENSG00000044574", "P11021", "ER chaperone / UPR"),
    ("IL6", "ENSG00000136244", "P05231", "Neuroinflammation"),
    ("CCL2", "ENSG00000108691", "P13500", "Neuroinflammation"),
]
PANEL_GENES = [g for g, _, _, _ in PANEL]
PANEL_SET = set(PANEL_GENES)
PANEL_ENSEMBL_TO_SYM = {e: g for g, e, _, _ in PANEL}

# Core LASER/ESCRT & sgNPC1-LLOMe repair/sterol-sensitivity benchmark genes (PMID 42236937; reported separately from the pre-nominated 24-gene panel)
LASER_ESCRT_BENCHMARK = {
    "TFG", "TSG101", "VPS37A", "VPS28", "UBAP1", "MVB12A", "CHMP2A", "CHMP4B",
    "VPS4A", "PDCD6IP", "GABARAP", "ATG7", "ATG5", "ATG3", "CSTB", "MYLIP", "C18orf8", "SNAP25",
}

DISEASES = [
    ("MONDO_0018982", "Niemann-Pick disease type C"),
    ("MONDO_0002561", "lysosomal storage disease"),
    ("MONDO_0000437", "cerebellar ataxia"),
]

AA3 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E",
    "Gly": "G", "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F",
    "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*",
}
P_RE = re.compile(r"\(p\.([A-Z][a-z]{2})(\d+)((?:[A-Z][a-z]{2}|Ter|\*|fs|del|dup|ins)[^)]*)\)")


def classify_consequence(ref3: str, alt_full: str) -> str:
    if "fs" in alt_full or "Ter" in alt_full or "*" in alt_full:
        return "truncating"
    if re.fullmatch(r"[A-Z][a-z]{2}", alt_full) and alt_full != ref3:
        return "missense"
    if any(tok in alt_full for tok in ("del", "dup", "ins", "ext")):
        return "inframe_indel"
    return "other"


def npc1_domain(pos: int) -> str:
    if pos <= 24:
        return "Signal peptide (1-24)"
    if pos <= 264:
        return "NTD (25-264)"
    if pos <= 372:
        return "TM1-linker (265-372)"
    if pos <= 620:
        return "MLD/Domain C (373-620)"
    if pos <= 797:
        return "SSD/TM3-7 (621-797)"
    if pos <= 853:
        return "Cytosolic loop (798-853)"
    if pos <= 1097:
        return "CTD/Domain I (854-1097)"
    return "TM8-13/C-tail (1098-1278)"


def query_open_targets():
    """Query Open Targets direct target-disease scores (enableIndirect: false) directly by panel Ensembl IDs (zero pagination loss)."""
    q_ver = "query { meta { apiVersion { x y z } dataVersion { year month } } }"
    ver_obj = json.loads(fetch("https://api.platform.opentargets.org/api/v4/graphql", "ot/meta.json", post={"query": q_ver}).read_text())
    dv = ver_obj["data"]["meta"]["dataVersion"]
    release = f"{dv['year']}.{int(dv['month']):02d}"

    q_dis = """
    query($efoId: String!) {
      disease(efoId: $efoId) {
        id name
        associatedTargets(enableIndirect: false, page: {index: 0, size: 1}) { count }
      }
    }
    """
    dis_meta = {}
    for efo_id, fallback_name in DISEASES:
        d_obj = json.loads(fetch(
            "https://api.platform.opentargets.org/api/v4/graphql",
            f"ot/{efo_id}_meta.json",
            post={"query": q_dis, "variables": {"efoId": efo_id}},
        ).read_text())["data"]["disease"]
        dis_meta[efo_id] = (d_obj["name"] or fallback_name, int(d_obj["associatedTargets"]["count"]))

    q_targets = """
    query($ids: [String!]!) {
      targets(ensemblIds: $ids) {
        id approvedSymbol
        MONDO_0018982: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0018982", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
        MONDO_0002561: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0002561", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
        MONDO_0000437: associatedDiseases(enableIndirect: false, BFilter: "MONDO_0000437", page: {index: 0, size: 20}) {
          count rows { disease { id name } score datatypeScores { id score } }
        }
      }
    }
    """
    t_payload = json.loads(fetch(
        "https://api.platform.opentargets.org/api/v4/graphql",
        "ot/panel_targets_direct.json",
        post={"query": q_targets, "variables": {"ids": [ens for _, ens, _, _ in PANEL]}},
    ).read_text())
    t_by_ens = {t["id"]: t for t in t_payload["data"]["targets"]}

    rows = []
    for efo_id, _ in DISEASES:
        dis_name, total_direct = dis_meta[efo_id]
        for sym, ens, uni, cat in PANEL:
            t_rec = t_by_ens.get(ens, {})
            hits = [r for r in (t_rec.get(efo_id, {}).get("rows") or []) if r["disease"]["id"] == efo_id]
            has_row = len(hits) > 0
            if has_row:
                score = float(hits[0]["score"])
                dt_map = {x["id"]: float(x["score"]) for x in hits[0].get("datatypeScores", [])}
            else:
                score, dt_map = 0.0, {}
            rows.append({
                "record": "association",
                "gene": sym,
                "ensembl_id": ens,
                "uniprot": uni,
                "pathway_group": cat,
                "disease_id": efo_id,
                "disease_name": dis_name,
                "ot_release": release,
                "has_direct_row": has_row,
                "score": score,
                "genetic_association": dt_map.get("genetic_association", 0.0),
                "known_drug": dt_map.get("known_drug", 0.0),
                "literature": dt_map.get("literature", 0.0),
                "animal_model": dt_map.get("animal_model", 0.0),
                "total_disease_direct_targets": total_direct,
            })
    n_present = sum(1 for r in rows if r["has_direct_row"])
    print(f"Open Targets {release}: queried {len(PANEL)} Ensembl IDs x {len(DISEASES)} diseases ({n_present}/{len(rows)} direct rows, zero pagination loss).")
    return rows


def _is_strict_pathogenic(desc: str) -> bool:
    low = desc.strip().lower()
    if not low:
        return False
    if any(bad in low for bad in ("conflict", "uncertain", "benign")):
        return False
    head = low.split(";")[0].split(",")[0].strip()
    return head in {
        "pathogenic",
        "likely pathogenic",
        "pathogenic/likely pathogenic",
        "pathogenic/pathogenic",
    }


def _fetch_clinvar_esummary(sym: str, chunk: list[str], tag: str) -> dict:
    """Fetch ClinVar esummary with adaptive bisection if NCBI's 10 MB XML-to-JSON limit is exceeded; assert 'result' is always present."""
    es_path = eutil("esummary", f"clinvar/{sym}_sum50_{tag}.json", db="clinvar", id=",".join(chunk), retmode="json")
    payload = json.loads(es_path.read_text())
    if "result" in payload and isinstance(payload["result"], dict):
        return payload["result"]
    es_path.unlink(missing_ok=True)
    if len(chunk) <= 1:
        raise RuntimeError(f"ClinVar esummary missing 'result' for {sym} single ID {chunk}: {payload}")
    mid = len(chunk) // 2
    left = _fetch_clinvar_esummary(sym, chunk[:mid], f"{tag}a")
    right = _fetch_clinvar_esummary(sym, chunk[mid:], f"{tag}b")
    merged = {}
    merged.update(left)
    merged.update(right)
    return merged


def query_clinvar_verified():
    """Paginated ClinVar search (retmax=500, esummary chunk<=50 with adaptive bisection) for strict Pathogenic/Likely pathogenic germline alleles verified against UniProt."""
    rows = []
    for sym, ens, uni, cat in PANEL:
        seq = uniprot_sequence(uni)

        term = f'{sym}[gene] AND ("clinsig pathogenic"[Properties] OR "clinsig likely pathogenic"[Properties])'
        all_ids = []
        retstart = 0
        total_hits = None
        while True:
            sr = json.loads(eutil(
                "esearch", f"clinvar/{sym}_s{retstart}.json",
                db="clinvar", term=term, retmode="json", retmax=500, retstart=retstart,
            ).read_text())["esearchresult"]
            if total_hits is None:
                total_hits = int(sr["count"])
            ids = sr["idlist"]
            if not ids:
                break
            all_ids.extend(ids)
            retstart += len(ids)
            if retstart >= total_hits:
                break

        verified = []
        allowed_syms = {sym} if sym != "GBA1" else {"GBA1", "GBA"}
        chunk_size = 50
        for chunk_i in range(0, len(all_ids), chunk_size):
            chunk = all_ids[chunk_i : chunk_i + chunk_size]
            if not chunk:
                continue
            res = _fetch_clinvar_esummary(sym, chunk, str(chunk_i))
            for cid in chunk:
                rec = res.get(str(cid))
                if not isinstance(rec, dict):
                    continue
                gc = rec.get("germline_classification") or {}
                desc = (gc.get("description") or "").strip()
                if not _is_strict_pathogenic(desc):
                    continue
                rec_genes = {g.get("symbol") for g in rec.get("genes") or [] if isinstance(g, dict)}
                title = rec.get("title") or ""
                # Match exact transcript gene symbol in HGVS title (avoids excluding coding alleles overlapped by antisense LOC* loci such as GBA1/LOC106627981 while rejecting multi-gene CNVs)
                if not any(f"({s}):" in title for s in allowed_syms) or not (rec_genes & allowed_syms):
                    continue
                m = P_RE.search(title)
                if not m:
                    continue
                ref3, pos_s, alt_full = m.group(1), m.group(2), m.group(3)
                pos = int(pos_s)
                ref1 = AA3.get(ref3)
                if not ref1 or pos < 1 or pos > len(seq) or seq[pos - 1] != ref1:
                    continue
                cclass = classify_consequence(ref3, alt_full)
                traits = "; ".join(sorted({
                    t.get("trait_name", "")
                    for t in (gc.get("trait_set") or [])
                    if isinstance(t, dict) and t.get("trait_name") and t.get("trait_name").lower() != "not provided"
                }))
                verified.append({
                    "record": "clinvar_variant",
                    "gene": sym,
                    "ensembl_id": ens,
                    "uniprot": uni,
                    "pathway_group": cat,
                    "clinvar_total_hits": total_hits,
                    "clinvar_accession": rec.get("accession_version") or rec.get("accession") or "",
                    "variation_id": str(cid),
                    "clinical_significance": desc,
                    "review_status": gc.get("review_status") or "",
                    "uniprot_position": pos,
                    "uniprot_change": f"p.{ref3}{pos}{alt_full}",
                    "consequence_class": cclass,
                    "npc1_domain": npc1_domain(pos) if sym == "NPC1" else "",
                    "title": title,
                    "traits": traits,
                })
        dedup = {r["clinvar_accession"]: r for r in verified}
        dedup_list = sorted(dedup.values(), key=lambda x: (x["uniprot_position"], x["clinvar_accession"]))
        rows.extend(dedup_list)
        n_mis = sum(1 for r in dedup_list if r["consequence_class"] == "missense")
        n_tr = sum(1 for r in dedup_list if r["consequence_class"] == "truncating")
        n_ind = sum(1 for r in dedup_list if r["consequence_class"] == "inframe_indel")
        print(f"  ClinVar {sym} ({uni}, len={len(seq)}): {total_hits} raw hits -> {len(dedup_list)} strict UniProt-verified protein alleles (missense={n_mis}, truncating={n_tr}, inframe_indel={n_ind})")
    return rows


def deseq2_size_factors(counts: np.ndarray) -> tuple[np.ndarray, int]:
    """Exact upstream DESeq2 median-of-ratios size factors WITHOUT geometric-mean-1 rescaling."""
    pos_mask = np.all(counts > 0, axis=1)
    n_pos = int(pos_mask.sum())
    if n_pos < 10:
        raise ValueError(f"Too few strictly positive genes ({n_pos}) for DESeq2 size factors")
    sub = counts[pos_mask].astype(float)
    log_geo = np.mean(np.log(sub), axis=1, keepdims=True)
    ratios = np.exp(np.log(sub) - log_geo)
    sf = np.median(ratios, axis=0)
    return sf, n_pos


def welch_matrix_contrast(mat: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray, panel_mask: np.ndarray):
    """Vectorized Welch two-sided t-test, exact Welch-Satterthwaite 95% CIs, Mann-Whitney on panel, and BH FDR (full & panel)."""
    A = mat[:, idx_a].astype(float)
    B = mat[:, idx_b].astype(float)
    na, nb = A.shape[1], B.shape[1]
    ma = np.mean(A, axis=1)
    mb = np.mean(B, axis=1)
    diff = ma - mb
    va = np.var(A, axis=1, ddof=1)
    vb = np.var(B, axis=1, ddof=1)
    se2 = va / na + vb / nb
    zero_var = (se2 <= 0) | (~np.isfinite(se2))

    se = np.where(zero_var, np.nan, np.sqrt(se2))
    tstat = np.where(zero_var, np.nan, diff / se)
    num = se2 ** 2
    den = (va / na) ** 2 / max(na - 1, 1) + (vb / nb) ** 2 / max(nb - 1, 1)
    df = np.where((den > 0) & (~zero_var), num / np.where(den > 0, den, 1.0), np.nan)
    pval = np.full(len(diff), np.nan, dtype=float)
    valid = (~zero_var) & np.isfinite(df) & (df > 0)
    pval[valid] = 2.0 * student_t.sf(np.abs(tstat[valid]), df[valid])
    tcrit = np.full(len(diff), np.nan, dtype=float)
    tcrit[valid] = student_t.ppf(0.975, df[valid])
    ci_lo = np.where(valid, diff - tcrit * se, np.nan)
    ci_hi = np.where(valid, diff + tcrit * se, np.nan)

    q_full = np.full(len(diff), np.nan, dtype=float)
    if np.any(valid):
        q_full[valid] = false_discovery_control(pval[valid], method="bh")

    q_panel = np.full(len(diff), np.nan, dtype=float)
    p_valid = valid & panel_mask
    if np.any(p_valid):
        q_panel[p_valid] = false_discovery_control(pval[p_valid], method="bh")

    mw_p = np.full(len(diff), np.nan, dtype=float)
    for i in np.where(panel_mask & valid)[0]:
        mw_p[i] = float(mannwhitneyu(A[i], B[i], alternative="two-sided", method="exact").pvalue)

    return {
        "mean_a": ma, "mean_b": mb, "log2fc": diff, "ci_lo": ci_lo, "ci_hi": ci_hi,
        "p_value": pval, "q_value": q_full, "q_panel": q_panel, "mw_p": mw_p,
        "m_tested": int(valid.sum()), "m_panel": int(p_valid.sum()),
        "n_sig_full": int(np.sum(q_full[valid] < 0.05)) if np.any(valid) else 0,
        "n_sig_panel": int(np.sum(q_panel[p_valid] < 0.05)) if np.any(p_valid) else 0,
    }


def parse_geo_samples(gse: str) -> list[dict]:
    txt = fetch(
        f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=quick",
        f"geo/{gse}_gsms.soft",
    ).read_text(encoding="utf-8", errors="replace")
    samples = []
    for block in txt.split("^SAMPLE = ")[1:]:
        lines = block.splitlines()
        gsm = lines[0].strip()
        title = ""
        chars = []
        for ln in lines:
            if ln.startswith("!Sample_title = "):
                title = ln.split(" = ", 1)[1].strip()
            elif ln.startswith("!Sample_characteristics_ch1 = "):
                chars.append(ln.split(" = ", 1)[1].strip())
        samples.append({"series": gse, "gsm": gsm, "title": title, "characteristics": " | ".join(chars)})
    return samples


def audit_gse351603():
    """Audit GSE351603 (public 26 Oct 2026): human primary dermal fibroblasts (AG04438 WT vs GM18436 NPC1) +/- 25 nM Fingolimod (N = 12)."""
    samples = parse_geo_samples("GSE351603")
    raw_path = fetch(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE351nnn/GSE351603/suppl/GSE351603_NPC_Fingolimod_gene_counts.txt.gz",
        "geo/GSE351603_counts.txt.gz",
    )
    df = pd.read_csv(raw_path, sep="\t", compression="gzip")
    sample_cols = [
        "CTRL_1", "CTRL_2", "CTRL_3",
        "CTRL_FTY_1", "CTRL_FTY_2", "CTRL_FTY_3",
        "NPC_1", "NPC_2", "NPC_3",
        "NPC_FTY_1", "NPC_FTY_2", "NPC_FTY_3",
    ]
    counts = df[sample_cols].to_numpy(dtype=float)
    if not np.all(counts == np.floor(counts)):
        raise ValueError("GSE351603 counts contain non-integer values")
    sf, n_pos = deseq2_size_factors(counts)
    sf_gm = float(np.exp(np.mean(np.log(sf))))
    norm = counts / sf[None, :]
    log2_norm = np.log2(norm + 1.0)
    log2_raw = np.log2(counts + 1.0)

    # Annotate samples with library sums & size factors
    col_map = {
        "GSM10136588": ("CTRL_1", "CTRL"), "GSM10136589": ("CTRL_2", "CTRL"), "GSM10136590": ("CTRL_3", "CTRL"),
        "GSM10136591": ("CTRL_FTY_1", "CTRL_FTY"), "GSM10136592": ("CTRL_FTY_2", "CTRL_FTY"), "GSM10136593": ("CTRL_FTY_3", "CTRL_FTY"),
        "GSM10136594": ("NPC_1", "NPC"), "GSM10136595": ("NPC_2", "NPC"), "GSM10136596": ("NPC_3", "NPC"),
        "GSM10136597": ("NPC_FTY_1", "NPC_FTY"), "GSM10136598": ("NPC_FTY_2", "NPC_FTY"), "GSM10136599": ("NPC_FTY_3", "NPC_FTY"),
    }
    for s in samples:
        cname, grp = col_map[s["gsm"]]
        ci = sample_cols.index(cname)
        s["sample_label"] = cname
        s["group"] = grp
        s["library_total_reads"] = int(counts[:, ci].sum())
        s["deseq2_size_factor"] = float(sf[ci])

    # Build Ensembl/symbol map (resolve panel genes strictly by Ensembl ID first)
    ens_ids = df["gene_id"].astype(str).tolist()
    syms = [
        PANEL_ENSEMBL_TO_SYM.get(eid, str(gn) if pd.notna(gn) and str(gn) != "-" else eid)
        for eid, gn in zip(ens_ids, df["gene_name"])
    ]
    panel_mask = np.array([eid in PANEL_ENSEMBL_TO_SYM for eid in ens_ids], dtype=bool)
    expressed_mask = np.sum(counts, axis=1) > 0

    col_idx = {c: i for i, c in enumerate(sample_cols)}
    specs = [
        ("GSE351603_NPC_vs_CTRL", "NPC untreated vs CTRL untreated (GM18436 vs AG04438)", ["NPC_1", "NPC_2", "NPC_3"], ["CTRL_1", "CTRL_2", "CTRL_3"]),
        ("GSE351603_NPC_FTY_vs_NPC", "NPC + 25 nM Fingolimod vs NPC untreated (GM18436)", ["NPC_FTY_1", "NPC_FTY_2", "NPC_FTY_3"], ["NPC_1", "NPC_2", "NPC_3"]),
        ("GSE351603_CTRL_FTY_vs_CTRL", "CTRL + 25 nM Fingolimod vs CTRL untreated (AG04438)", ["CTRL_FTY_1", "CTRL_FTY_2", "CTRL_FTY_3"], ["CTRL_1", "CTRL_2", "CTRL_3"]),
        ("GSE351603_NPC_FTY_vs_CTRL", "NPC + 25 nM Fingolimod vs CTRL untreated (residual disease)", ["NPC_FTY_1", "NPC_FTY_2", "NPC_FTY_3"], ["CTRL_1", "CTRL_2", "CTRL_3"]),
    ]

    contrast_rows = []
    result_blocks = {}
    for cid, label, cols_a, cols_b in specs:
        ia = np.array([col_idx[c] for c in cols_a])
        ib = np.array([col_idx[c] for c in cols_b])
        res = welch_matrix_contrast(log2_norm, ia, ib, panel_mask)
        # Raw log2 sensitivity check across all valid rows
        raw_fc = np.mean(log2_raw[:, ia], axis=1) - np.mean(log2_raw[:, ib], axis=1)
        valid_mask = np.isfinite(res["p_value"])
        sens_rho = float(spearmanr(res["log2fc"][valid_mask], raw_fc[valid_mask]).statistic)
        contrast_rows.append({
            "contrast_id": cid,
            "series": "GSE351603",
            "assay": "Bulk RNA-seq (raw integer counts -> DESeq2 median-of-ratios log2(norm+1))",
            "label": label,
            "n_a": len(cols_a),
            "n_b": len(cols_b),
            "m_total_features": int(len(df)),
            "m_tested": res["m_tested"],
            "m_panel": res["m_panel"],
            "n_sig_full_q05": res["n_sig_full"],
            "n_sig_panel_q05": res["n_sig_panel"],
            "mw_exact_floor": 0.10,
            "deseq2_pos_genes": n_pos,
            "deseq2_sf_geomean": sf_gm,
            "raw_sensitivity_spearman_rho": sens_rho,
            "note": "Exact upstream DESeq2 size factors (no GM=1 rescaling); zero-variance rows set to NaN before BH FDR",
        })
        result_blocks[cid] = res

    # Quantify genome-wide Fingolimod rescue polarity vs NPC disease signature (coupled + decoupled hold-one-NPC-replicate-out)
    dis = result_blocks["GSE351603_NPC_vs_CTRL"]
    fty = result_blocks["GSE351603_NPC_FTY_vs_NPC"]
    both_valid = np.isfinite(dis["p_value"]) & np.isfinite(fty["p_value"])
    n_both_valid = int(both_valid.sum())
    sig_dis = both_valid & (dis["q_value"] < 0.05)
    rho_all = float(spearmanr(dis["log2fc"][both_valid], fty["log2fc"][both_valid]).statistic)
    rho_sig = float(spearmanr(dis["log2fc"][sig_dis], fty["log2fc"][sig_dis]).statistic) if sig_dis.sum() > 2 else float("nan")
    rev_frac = float(np.mean(np.sign(dis["log2fc"][sig_dis]) == -np.sign(fty["log2fc"][sig_dis]))) if sig_dis.sum() > 0 else float("nan")

    # Zero-leakage decoupled hold-one-NPC-replicate-out sensitivity (disease DEGs called on 2 NPC reps vs CTRL; FTY evaluated vs held-out 3rd NPC rep)
    npc_idxs = [col_idx[c] for c in ["NPC_1", "NPC_2", "NPC_3"]]
    ctrl_idxs = np.array([col_idx[c] for c in ["CTRL_1", "CTRL_2", "CTRL_3"]])
    fty_idxs = np.array([col_idx[c] for c in ["NPC_FTY_1", "NPC_FTY_2", "NPC_FTY_3"]])
    dec_rhos, dec_revs, dec_ns = [], [], []
    for k in range(3):
        held = np.array([npc_idxs[k]])
        rest = np.array([npc_idxs[j] for j in range(3) if j != k])
        d2 = welch_matrix_contrast(log2_norm, rest, ctrl_idxs, panel_mask)
        f1 = np.mean(log2_norm[:, fty_idxs], axis=1) - np.mean(log2_norm[:, held], axis=1)
        m_q05 = np.isfinite(d2["q_value"]) & (d2["q_value"] < 0.05)
        dec_ns.append(int(m_q05.sum()))
        dec_rhos.append(float(spearmanr(d2["log2fc"][m_q05], f1[m_q05]).statistic))
        dec_revs.append(100.0 * float(np.mean(np.sign(d2["log2fc"][m_q05]) == -np.sign(f1[m_q05]))))

    print(f"GSE351603: {len(df)} genes, {int(expressed_mask.sum())} expressed, DESeq2 pos={n_pos} (SF geomean={sf_gm:.4f})")
    print(f"  Disease vs Fingolimod polarity: shared_valid={n_both_valid}, genome-wide rho={rho_all:.4f}; coupled q<0.05 disease genes (n={int(sig_dis.sum())}) rho={rho_sig:.4f}, opposite-sign={100*rev_frac:.1f}%")
    print(f"  Decoupled hold-one-NPC-rep-out (zero-leakage 2-vs-3 q<0.05 n={dec_ns}): rho=[{min(dec_rhos):.4f}, {max(dec_rhos):.4f}], opposite-sign=[{min(dec_revs):.2f}%, {max(dec_revs):.2f}%]")
    for cr in contrast_rows:
        print(f"  {cr['contrast_id']}: m={cr['m_tested']} sig_full={cr['n_sig_full_q05']} sig_panel={cr['n_sig_panel_q05']}/{cr['m_panel']} raw_rho={cr['raw_sensitivity_spearman_rho']:.4f}")
        res = result_blocks[cr["contrast_id"]]
        for i in np.where(panel_mask)[0]:
            if np.isfinite(res["p_value"][i]) and (res["q_panel"][i] < 0.15 or syms[i] in {"NPC1", "NPC2", "LAMP1", "SQSTM1", "HMGCR", "LDLR", "SREBF2", "IL6", "CCL2", "HSPA5"}):
                print(f"    {syms[i]:10s} log2FC={res['log2fc'][i]:+.3f} [{res['ci_lo'][i]:+.3f}, {res['ci_hi'][i]:+.3f}] p={res['p_value'][i]:.3g} q={res['q_value'][i]:.3g} q_panel={res['q_panel'][i]:.3g} mw={res['mw_p'][i]:.3g}")

    # Export coupled and decoupled polarity metrics as numeric columns on GSE351603_NPC_FTY_vs_NPC
    for cr in contrast_rows:
        if cr["contrast_id"] == "GSE351603_NPC_FTY_vs_NPC":
            cr["shared_valid_vs_disease"] = n_both_valid
            cr["coupled_all_rho"] = rho_all
            cr["coupled_sig_n"] = int(sig_dis.sum())
            cr["coupled_sig_rho"] = rho_sig
            cr["coupled_opp_sign_pct"] = 100.0 * rev_frac
            cr["decoupled_rho_min"] = min(dec_rhos)
            cr["decoupled_rho_max"] = max(dec_rhos)
            cr["decoupled_opp_sign_min_pct"] = min(dec_revs)
            cr["decoupled_opp_sign_max_pct"] = max(dec_revs)
            cr["note"] += (
                f"; shared_valid={n_both_valid}; genome-wide rho={rho_all:.4f}; "
                f"coupled q<0.05 (n={int(sig_dis.sum())}) rho={rho_sig:.4f}, opp={100*rev_frac:.1f}%; "
                f"decoupled hold-one-NPC-rep-out opp={min(dec_revs):.1f}-{max(dec_revs):.1f}%, rho={min(dec_rhos):.3f} to {max(dec_rhos):.3f}"
            )

    return samples, contrast_rows, ens_ids, syms, panel_mask, expressed_mask, result_blocks


def audit_gse328484():
    """Audit GSE328484 (public 20 Apr 2026; PMID 42236937): genome-wide hCRISPRi-v2 sgRNA screen in K562 sgNT vs sgNPC1 x DMSO/LLOMe (N = 12)."""
    samples = parse_geo_samples("GSE328484")
    raw_path = fetch(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE328nnn/GSE328484/suppl/GSE328484_result.raw.filtered.csv.gz",
        "geo/GSE328484_crispri.tsv.gz",
    )
    df = pd.read_csv(raw_path, sep="\t", compression="gzip")

    # Map GEO samples to exact matrix columns
    col_info = {
        "K562_sgNT_T0_1_S7_clean_v2": ("GSM9684264", "sgNT_T0"),
        "K562_sgNT_T0_2_S8_clean_v2": ("GSM9684265", "sgNT_T0"),
        "K562_sgNT_DMSO_Rep_1_S5_clean_v2": ("GSM9684266", "sgNT_DMSO"),
        "K562_sgNT_DMSO_Rep_2_S6_clean_v2": ("GSM9684267", "sgNT_DMSO"),
        "K562_sgNT_LLOMe_Rep_1_S1_clean_v2": ("GSM9684268", "sgNT_LLOMe"),
        "K562_sgNT_LLOMe_Rep_2_S2_clean_v2": ("GSM9684269", "sgNT_LLOMe"),
        "K562_sgNPC1_T0_1_S15_clean_v2": ("GSM9684270", "sgNPC1_T0"),
        "K562_sgNPC1_T0_2_S16_clean_v2": ("GSM9684271", "sgNPC1_T0"),
        "K562_sgNPC1_DMSO_Rep_1_S11_clean_v2": ("GSM9684272", "sgNPC1_DMSO"),
        "K562_sgNPC1_DMSO_Rep_2_S12_clean_v2": ("GSM9684273", "sgNPC1_DMSO"),
        "K562_sgNPC1_LLOMe_Rep_1_S13_clean_v2": ("GSM9684274", "sgNPC1_LLOMe"),
        "K562_sgNPC1_LLOMe_Rep_2_S14_clean_v2": ("GSM9684275", "sgNPC1_LLOMe"),
    }
    gsm_to_col = {v[0]: (k, v[1]) for k, v in col_info.items()}
    count_cols = list(col_info.keys())
    counts = df[count_cols].to_numpy(dtype=float)
    totals = counts.sum(axis=0)
    cpm = counts * (1e6 / totals[None, :])
    log2_cpm = np.log2(cpm + 0.5)
    # Sensitivity check with DESeq2 median-of-ratios size factors
    sf, n_pos = deseq2_size_factors(counts)
    log2_deseq = np.log2(counts / sf[None, :] + 0.5)

    for s in samples:
        cname, grp = gsm_to_col[s["gsm"]]
        ci = count_cols.index(cname)
        s["sample_label"] = cname
        s["group"] = grp
        s["library_total_reads"] = int(totals[ci])
        s["deseq2_size_factor"] = float(sf[ci])

    ci_map = {c: i for i, c in enumerate(count_cols)}
    def grp_mean(mat, c1, c2):
        return 0.5 * (mat[:, ci_map[c1]] + mat[:, ci_map[c2]])

    # Replicate-to-replicate guide correlation for LLOMe-vs-DMSO phenotypes
    nt_r1 = log2_cpm[:, ci_map["K562_sgNT_LLOMe_Rep_1_S1_clean_v2"]] - log2_cpm[:, ci_map["K562_sgNT_DMSO_Rep_1_S5_clean_v2"]]
    nt_r2 = log2_cpm[:, ci_map["K562_sgNT_LLOMe_Rep_2_S2_clean_v2"]] - log2_cpm[:, ci_map["K562_sgNT_DMSO_Rep_2_S6_clean_v2"]]
    npc_r1 = log2_cpm[:, ci_map["K562_sgNPC1_LLOMe_Rep_1_S13_clean_v2"]] - log2_cpm[:, ci_map["K562_sgNPC1_DMSO_Rep_1_S11_clean_v2"]]
    npc_r2 = log2_cpm[:, ci_map["K562_sgNPC1_LLOMe_Rep_2_S14_clean_v2"]] - log2_cpm[:, ci_map["K562_sgNPC1_DMSO_Rep_2_S12_clean_v2"]]
    rep_r_nt = float(pearsonr(nt_r1, nt_r2).statistic)
    rep_r_npc = float(pearsonr(npc_r1, npc_r2).statistic)

    # Guide-level contrasts (CPM + DESeq2 sensitivity)
    def build_phenotypes(mat):
        sgnt_t0 = grp_mean(mat, "K562_sgNT_T0_1_S7_clean_v2", "K562_sgNT_T0_2_S8_clean_v2")
        sgnt_dmso = grp_mean(mat, "K562_sgNT_DMSO_Rep_1_S5_clean_v2", "K562_sgNT_DMSO_Rep_2_S6_clean_v2")
        sgnt_llome = grp_mean(mat, "K562_sgNT_LLOMe_Rep_1_S1_clean_v2", "K562_sgNT_LLOMe_Rep_2_S2_clean_v2")
        sgnpc_t0 = grp_mean(mat, "K562_sgNPC1_T0_1_S15_clean_v2", "K562_sgNPC1_T0_2_S16_clean_v2")
        sgnpc_dmso = grp_mean(mat, "K562_sgNPC1_DMSO_Rep_1_S11_clean_v2", "K562_sgNPC1_DMSO_Rep_2_S12_clean_v2")
        sgnpc_llome = grp_mean(mat, "K562_sgNPC1_LLOMe_Rep_1_S13_clean_v2", "K562_sgNPC1_LLOMe_Rep_2_S14_clean_v2")
        return {
            "GSE328484_sgNPC1_LLOMe_vs_DMSO": (sgnpc_llome, sgnpc_dmso, sgnpc_llome - sgnpc_dmso),
            "GSE328484_sgNT_LLOMe_vs_DMSO": (sgnt_llome, sgnt_dmso, sgnt_llome - sgnt_dmso),
            "GSE328484_sgNPC1_x_LLOMe_interaction": (sgnpc_llome - sgnpc_dmso, sgnt_llome - sgnt_dmso, (sgnpc_llome - sgnpc_dmso) - (sgnt_llome - sgnt_dmso)),
            "GSE328484_sgNPC1_vs_sgNT_DMSO_growth": (sgnpc_dmso - sgnpc_t0, sgnt_dmso - sgnt_t0, (sgnpc_dmso - sgnpc_t0) - (sgnt_dmso - sgnt_t0)),
        }

    pheno_cpm = build_phenotypes(log2_cpm)
    pheno_deseq = build_phenotypes(log2_deseq)

    guide_genes = df["Guide RNA"].astype(str).str.split("_").str[0].to_numpy()
    # Normalize historical GBA -> GBA1 alias for panel alignment
    guide_genes = np.where(guide_genes == "GBA", "GBA1", guide_genes)
    nt_mask = guide_genes == "non-targeting"
    n_nt = int(nt_mask.sum())

    gene_to_idx = defaultdict(list)
    for idx, g in enumerate(guide_genes):
        if g != "non-targeting":
            gene_to_idx[g].append(idx)
    genes_sorted = sorted(gene_to_idx.keys())
    panel_mask = np.array([g in PANEL_SET for g in genes_sorted], dtype=bool)
    gene_indices = [np.array(gene_to_idx[g], dtype=int) for g in genes_sorted]

    contrast_labels = {
        "GSE328484_sgNPC1_LLOMe_vs_DMSO": "K562 sgNPC1: 1 mM LLOMe (12 h) vs DMSO (guide-level vs 1,895 non-targeting controls)",
        "GSE328484_sgNT_LLOMe_vs_DMSO": "K562 sgNT: 1 mM LLOMe (12 h) vs DMSO (guide-level vs 1,895 non-targeting controls)",
        "GSE328484_sgNPC1_x_LLOMe_interaction": "K562 genetic interaction: (sgNPC1 LLOMe-DMSO) minus (sgNT LLOMe-DMSO)",
        "GSE328484_sgNPC1_vs_sgNT_DMSO_growth": "K562 baseline growth interaction: (sgNPC1 DMSO-T0) minus (sgNT DMSO-T0)",
    }

    guide_counts = np.array([len(idxs) for idxs in gene_indices], dtype=int)
    print(f"GSE328484 guide distribution: {len(genes_sorted)} genes; k=5 for {int((guide_counts == 5).sum())} genes; range {int(guide_counts.min())}-{int(guide_counts.max())}; k>=2 for {int((guide_counts >= 2).sum())} genes")

    contrast_rows = []
    result_blocks = {}
    for cid, label in contrast_labels.items():
        val_a, val_b, diff_g = pheno_cpm[cid]
        _, _, diff_deseq = pheno_deseq[cid]
        # Center guide-level phenotype consistently on the non-targeting control mean so point estimate, Welch t-test, and 95% CI share the exact same estimator (m_g - nt_mean)
        nt_mean_raw = float(np.mean(diff_g[nt_mask]))
        diff_c = diff_g - nt_mean_raw
        nt_vals = diff_c[nt_mask]
        nt_var = float(np.var(nt_vals, ddof=1))

        nt_mean_d = float(np.mean(diff_deseq[nt_mask]))
        diff_deseq_c = diff_deseq - nt_mean_d

        ng = len(genes_sorted)
        mean_a = np.empty(ng, dtype=float)
        mean_b = np.empty(ng, dtype=float)
        g_lfc = np.empty(ng, dtype=float)
        g_lfc_deseq = np.empty(ng, dtype=float)
        ci_lo = np.full(ng, np.nan, dtype=float)
        ci_hi = np.full(ng, np.nan, dtype=float)
        pval = np.full(ng, np.nan, dtype=float)
        mw_p = np.full(ng, np.nan, dtype=float)

        for gi, idxs in enumerate(gene_indices):
            sub = diff_c[idxs]
            k = len(idxs)
            mean_a[gi] = float(np.mean(val_a[idxs]))
            mean_b[gi] = float(np.mean(val_b[idxs]))
            est = float(np.mean(sub))  # equals mean(diff_g[idxs]) - mean(diff_g[nt_mask])
            g_lfc[gi] = est
            g_lfc_deseq[gi] = float(np.mean(diff_deseq_c[idxs]))
            if k >= 2:
                v_g = float(np.var(sub, ddof=1))
                se2 = v_g / k + nt_var / n_nt
                if se2 > 0 and np.isfinite(se2):
                    se = np.sqrt(se2)
                    tstat = est / se
                    num = se2 ** 2
                    den = (v_g / k) ** 2 / (k - 1) + (nt_var / n_nt) ** 2 / (n_nt - 1)
                    if den > 0:
                        df_w = num / den
                        pval[gi] = float(2.0 * student_t.sf(abs(tstat), df_w))
                        tc = float(student_t.ppf(0.975, df_w))
                        ci_lo[gi] = est - tc * se
                        ci_hi[gi] = est + tc * se
                mw_p[gi] = float(mannwhitneyu(sub, nt_vals, alternative="two-sided").pvalue)

        valid = np.isfinite(pval)
        q_full = np.full(ng, np.nan, dtype=float)
        q_full[valid] = false_discovery_control(pval[valid], method="bh")
        q_panel = np.full(ng, np.nan, dtype=float)
        p_valid = valid & panel_mask
        if np.any(p_valid):
            q_panel[p_valid] = false_discovery_control(pval[p_valid], method="bh")
        mw_valid = np.isfinite(mw_p)
        mw_q_full = np.full(ng, np.nan, dtype=float)
        if np.any(mw_valid):
            mw_q_full[mw_valid] = false_discovery_control(mw_p[mw_valid], method="bh")
        n_sig_mw_full = int(np.sum(mw_q_full[mw_valid] < 0.05)) if np.any(mw_valid) else 0
        min_mw_q = float(np.nanmin(mw_q_full[mw_valid])) if np.any(mw_valid) else float("nan")

        sens_rho = float(spearmanr(g_lfc[valid], g_lfc_deseq[valid]).statistic)
        contrast_rows.append({
            "contrast_id": cid,
            "series": "GSE328484",
            "assay": "Genome-wide hCRISPRi-v2 sgRNA screen (103,073 guides; CPM log2+0.5 vs 1,895 non-targeting controls)",
            "label": label,
            "n_a": 2,
            "n_b": 2,
            "n_nt_guides": n_nt,
            "rep_guide_r_sgnt": rep_r_nt,
            "rep_guide_r_sgnpc1": rep_r_npc,
            "m_total_features": ng,
            "m_tested": int(valid.sum()),
            "m_panel": int(p_valid.sum()),
            "n_sig_full_q05": int(np.sum(q_full[valid] < 0.05)),
            "n_sig_panel_q05": int(np.sum(q_panel[p_valid] < 0.05)),
            "n_sig_mw_full_q05": n_sig_mw_full,
            "min_mw_q_full": min_mw_q,
            "mw_exact_floor": np.nan,
            "deseq2_pos_genes": n_pos,
            "deseq2_sf_geomean": float(np.exp(np.mean(np.log(sf)))),
            "raw_sensitivity_spearman_rho": sens_rho,
            "note": f"Non-targeting guides n={n_nt} (mean shift {nt_mean_raw:+.4f}); replicate guide r: sgNT={rep_r_nt:.3f}, sgNPC1={rep_r_npc:.3f}; estimator m_g-nt_mean; genome-wide MW BH-FDR sig={n_sig_mw_full} (min q={min_mw_q:.3f})",
        })
        result_blocks[cid] = {
            "mean_a": mean_a, "mean_b": mean_b, "log2fc": g_lfc, "ci_lo": ci_lo, "ci_hi": ci_hi,
            "p_value": pval, "q_value": q_full, "q_panel": q_panel, "mw_p": mw_p,
        }

        print(f"GSE328484 {cid}: m={int(valid.sum())} sig_full={int(np.sum(q_full[valid] < 0.05))} sig_mw_full={n_sig_mw_full} (min_mw_q={min_mw_q:.3f}) sig_panel={int(np.sum(q_panel[p_valid] < 0.05))}/{int(p_valid.sum())} deseq_rho={sens_rho:.4f}")
        # Print top depleted genes + LASER/ESCRT + significant panel genes
        order = np.argsort(np.where(np.isfinite(q_full), g_lfc, 0.0))
        top_hits = [(genes_sorted[i], g_lfc[i], pval[i], q_full[i]) for i in order[:10]]
        print("  Top depleted:", [(g, round(v, 3), f"{q:.2g}") for g, v, _, q in top_hits])
        for gchk in ["CSTB", "MYLIP", "C18orf8", "TFG", "TSG101", "VPS37A", "VPS28", "UBAP1", "CHMP2A", "CHMP4B", "ATG7", "ATG5", "NPC1", "NPC2", "LAMP1", "LAMP2", "TFEB", "SQSTM1", "MAP1LC3B", "SREBF2", "HMGCR", "LDLR", "SCARB2"]:
            if gchk in gene_to_idx:
                gi = genes_sorted.index(gchk)
                if q_full[gi] < 0.25 or gchk in {"CSTB", "MYLIP", "C18orf8", "CHMP2A", "TFG", "TSG101", "NPC1", "NPC2", "LAMP1", "TFEB", "SQSTM1", "MAP1LC3B"}:
                    print(f"    {gchk:10s} k={len(gene_to_idx[gchk]):2d} lfc={g_lfc[gi]:+.3f} [{ci_lo[gi]:+.3f}, {ci_hi[gi]:+.3f}] p={pval[gi]:.3g} q={q_full[gi]:.3g} qp={q_panel[gi]:.3g} mw={mw_p[gi]:.3g} mw_q={mw_q_full[gi]:.3g}")

    return samples, contrast_rows, genes_sorted, panel_mask, result_blocks


def audit_gse185644():
    """Audit GSE185644 (PMID 35384385): human WT vs NPC1-mutant iNSCs +/- HDACi (SAHA, HNHA); n = 1 per arm (descriptive only, zero inference)."""
    samples = parse_geo_samples("GSE185644")
    raw_path = fetch(
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE185nnn/GSE185644/suppl/GSE185644_Processed_data.xlsx",
        "geo/GSE185644_Processed_data.xlsx",
    )
    df = pd.read_excel(raw_path)
    # Deduplicate by Gene_Symbol keeping highest total Read_Count row
    rc_cols = ["WT-iNSC_Read_Count", "NPC-iNSC_Read_Count", "NPC-iNSC-Comp_S_Read_Count", "NPC-iNSC-Comp_H_Read_Count"]
    df["sym_clean"] = df["Gene_Symbol"].astype(str).str.strip().replace({"GBA": "GBA1"})
    df["_tot"] = df[rc_cols].sum(axis=1)
    df = df.sort_values("_tot", ascending=False).drop_duplicates(subset=["sym_clean"], keep="first").reset_index(drop=True)

    counts = df[rc_cols].to_numpy(dtype=float)
    sf, n_pos = deseq2_size_factors(counts)
    sf_gm = float(np.exp(np.mean(np.log(sf))))
    log2_norm = np.log2(counts / sf[None, :] + 1.0)
    log2_raw = np.log2(counts + 1.0)

    gsm_map = {
        "GSM5621092": ("WT-iNSC", "WT_iNSC", 0),
        "GSM5621093": ("NPC-iNSC", "NPC_iNSC", 1),
        "GSM5621094": ("NPC-iNSC+SAHA", "NPC_SAHA", 2),
        "GSM5621095": ("NPC-iNSC+HNHA", "NPC_HNHA", 3),
    }
    for s in samples:
        lbl, grp, ci = gsm_map[s["gsm"]]
        s["sample_label"] = lbl
        s["group"] = grp
        s["library_total_reads"] = int(counts[:, ci].sum())
        s["deseq2_size_factor"] = float(sf[ci])

    syms = df["sym_clean"].tolist()
    panel_mask = np.array([g in PANEL_SET for g in syms], dtype=bool)
    n_g = len(syms)
    nan_arr = np.full(n_g, np.nan, dtype=float)

    specs = [
        ("GSE185644_NPC_vs_WT", "NPC1-mutant iNSC vs WT iNSC (n = 1 vs 1; descriptive only)", 1, 0),
        ("GSE185644_SAHA_vs_NPC", "NPC1 iNSC + SAHA vs NPC1 iNSC untreated (n = 1 vs 1; descriptive only)", 2, 1),
        ("GSE185644_HNHA_vs_NPC", "NPC1 iNSC + HNHA vs NPC1 iNSC untreated (n = 1 vs 1; descriptive only)", 3, 1),
    ]
    contrast_rows = []
    result_blocks = {}
    for cid, label, ia, ib in specs:
        lfc = log2_norm[:, ia] - log2_norm[:, ib]
        raw_lfc = log2_raw[:, ia] - log2_raw[:, ib]
        sens_rho = float(spearmanr(lfc, raw_lfc).statistic)
        contrast_rows.append({
            "contrast_id": cid,
            "series": "GSE185644",
            "assay": "Bulk RNA-seq (iNSC raw counts -> DESeq2 median-of-ratios log2(norm+1); n = 1/arm)",
            "label": label,
            "n_a": 1,
            "n_b": 1,
            "m_total_features": n_g,
            "m_tested": 0,
            "m_panel": 0,
            "n_sig_full_q05": 0,
            "n_sig_panel_q05": 0,
            "mw_exact_floor": np.nan,
            "deseq2_pos_genes": n_pos,
            "deseq2_sf_geomean": sf_gm,
            "raw_sensitivity_spearman_rho": sens_rho,
            "note": "Single library per condition (n = 1); no hypothesis testing or CIs computed; directional audit only",
        })
        result_blocks[cid] = {
            "mean_a": log2_norm[:, ia], "mean_b": log2_norm[:, ib], "log2fc": lfc,
            "ci_lo": nan_arr.copy(), "ci_hi": nan_arr.copy(),
            "p_value": nan_arr.copy(), "q_value": nan_arr.copy(),
            "q_panel": nan_arr.copy(), "mw_p": nan_arr.copy(),
        }
        print(f"GSE185644 {cid}: n_genes={n_g} deseq_pos={n_pos} raw_rho={sens_rho:.4f}")
        for gchk in ["NPC1", "NPC2", "SNAP25", "LAMP1", "SQSTM1", "MAP1LC3B", "SREBF2", "HMGCR", "LDLR", "ABCA1", "HSPA1A", "HSPA5", "IL6", "CCL2"]:
            if gchk in syms:
                gi = syms.index(gchk)
                print(f"    {gchk:10s} log2FC={lfc[gi]:+.3f} (norm_a={log2_norm[gi, ia]:.2f}, norm_b={log2_norm[gi, ib]:.2f})")

    return samples, contrast_rows, syms, panel_mask, result_blocks


def main():
    ot_rows = query_open_targets()
    cv_rows = query_clinvar_verified()
    gv_df = pd.DataFrame(ot_rows + cv_rows)
    gv_df.to_csv(ROOT / "npc1_genetic_variants.csv", index=False, float_format="%.6g")

    s1, c1, ens1, syms1, pm1, exp1, rb1 = audit_gse351603()
    s2, c2, syms2, pm2, rb2 = audit_gse328484()
    s3, c3, syms3, pm3, rb3 = audit_gse185644()

    pd.DataFrame(s1 + s2 + s3).to_csv(ROOT / "geo_npc1_samples.csv", index=False, float_format="%.6g")
    pd.DataFrame(c1 + c2 + c3).to_csv(ROOT / "geo_npc1_contrasts.csv", index=False, float_format="%.6g")

    # Build unified feature table (geo_npc1_genes.csv) and compact normalized results (geo_npc1_audit_results.csv)
    gene_rows = []
    audit_frames = []
    headline_rows = []
    gene_ix = 0

    # 1. GSE351603 (keep expressed genes + all panel genes to keep CSV compact while retaining 100% tested genes)
    keep1 = np.where(exp1 | pm1)[0]
    gix1 = np.arange(gene_ix, gene_ix + len(keep1), dtype=int)
    for gi, orig_i in zip(gix1, keep1):
        gene_rows.append({
            "gene_ix": int(gi), "series": "GSE351603", "feature_id": ens1[orig_i],
            "gene_symbol": syms1[orig_i], "in_panel": bool(pm1[orig_i]),
            "in_laser_escrt": bool(syms1[orig_i] in LASER_ESCRT_BENCHMARK),
        })
    gene_ix += len(keep1)
    for cid, res in rb1.items():
        sub_df = pd.DataFrame({
            "contrast_id": cid, "gene_ix": gix1,
            "mean_a": res["mean_a"][keep1], "mean_b": res["mean_b"][keep1],
            "log2fc": res["log2fc"][keep1], "ci_lo": res["ci_lo"][keep1], "ci_hi": res["ci_hi"][keep1],
            "p_value": res["p_value"][keep1], "q_value": res["q_value"][keep1],
            "q_panel": res["q_panel"][keep1], "mw_p": res["mw_p"][keep1],
        })
        audit_frames.append(sub_df)
        for idx_pos, orig_i in enumerate(keep1):
            if pm1[orig_i] or syms1[orig_i] in LASER_ESCRT_BENCHMARK:
                headline_rows.append({
                    "series": "GSE351603", "contrast_id": cid, "feature_id": ens1[orig_i],
                    "gene_symbol": syms1[orig_i], "in_panel": bool(pm1[orig_i]),
                    "in_laser_escrt": bool(syms1[orig_i] in LASER_ESCRT_BENCHMARK),
                    "mean_a": res["mean_a"][orig_i], "mean_b": res["mean_b"][orig_i],
                    "log2fc": res["log2fc"][orig_i], "ci_lo": res["ci_lo"][orig_i], "ci_hi": res["ci_hi"][orig_i],
                    "p_value": res["p_value"][orig_i], "q_value": res["q_value"][orig_i],
                    "q_panel": res["q_panel"][orig_i], "mw_p": res["mw_p"][orig_i],
                })

    # 2. GSE328484 (all 18,788 targeted genes)
    gix2 = np.arange(gene_ix, gene_ix + len(syms2), dtype=int)
    for gi, sym in zip(gix2, syms2):
        gene_rows.append({
            "gene_ix": int(gi), "series": "GSE328484", "feature_id": sym,
            "gene_symbol": sym, "in_panel": bool(sym in PANEL_SET),
            "in_laser_escrt": bool(sym in LASER_ESCRT_BENCHMARK),
        })
    gene_ix += len(syms2)
    for cid, res in rb2.items():
        sub_df = pd.DataFrame({
            "contrast_id": cid, "gene_ix": gix2,
            "mean_a": res["mean_a"], "mean_b": res["mean_b"],
            "log2fc": res["log2fc"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
            "p_value": res["p_value"], "q_value": res["q_value"],
            "q_panel": res["q_panel"], "mw_p": res["mw_p"],
        })
        audit_frames.append(sub_df)
        for orig_i, sym in enumerate(syms2):
            if sym in PANEL_SET or sym in LASER_ESCRT_BENCHMARK or (np.isfinite(res["q_value"][orig_i]) and res["q_value"][orig_i] < 1e-4 and abs(res["log2fc"][orig_i]) >= 1.5):
                headline_rows.append({
                    "series": "GSE328484", "contrast_id": cid, "feature_id": sym,
                    "gene_symbol": sym, "in_panel": bool(sym in PANEL_SET),
                    "in_laser_escrt": bool(sym in LASER_ESCRT_BENCHMARK),
                    "mean_a": res["mean_a"][orig_i], "mean_b": res["mean_b"][orig_i],
                    "log2fc": res["log2fc"][orig_i], "ci_lo": res["ci_lo"][orig_i], "ci_hi": res["ci_hi"][orig_i],
                    "p_value": res["p_value"][orig_i], "q_value": res["q_value"][orig_i],
                    "q_panel": res["q_panel"][orig_i], "mw_p": res["mw_p"][orig_i],
                })

    # 3. GSE185644 (all 16,324 deduplicated genes)
    gix3 = np.arange(gene_ix, gene_ix + len(syms3), dtype=int)
    for gi, sym in zip(gix3, syms3):
        gene_rows.append({
            "gene_ix": int(gi), "series": "GSE185644", "feature_id": sym,
            "gene_symbol": sym, "in_panel": bool(sym in PANEL_SET),
            "in_laser_escrt": bool(sym in LASER_ESCRT_BENCHMARK),
        })
    gene_ix += len(syms3)
    for cid, res in rb3.items():
        sub_df = pd.DataFrame({
            "contrast_id": cid, "gene_ix": gix3,
            "mean_a": res["mean_a"], "mean_b": res["mean_b"],
            "log2fc": res["log2fc"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
            "p_value": res["p_value"], "q_value": res["q_value"],
            "q_panel": res["q_panel"], "mw_p": res["mw_p"],
        })
        audit_frames.append(sub_df)
        for orig_i, sym in enumerate(syms3):
            if sym in PANEL_SET or sym in LASER_ESCRT_BENCHMARK:
                headline_rows.append({
                    "series": "GSE185644", "contrast_id": cid, "feature_id": sym,
                    "gene_symbol": sym, "in_panel": bool(sym in PANEL_SET),
                    "in_laser_escrt": bool(sym in LASER_ESCRT_BENCHMARK),
                    "mean_a": res["mean_a"][orig_i], "mean_b": res["mean_b"][orig_i],
                    "log2fc": res["log2fc"][orig_i], "ci_lo": res["ci_lo"][orig_i], "ci_hi": res["ci_hi"][orig_i],
                    "p_value": res["p_value"][orig_i], "q_value": res["q_value"][orig_i],
                    "q_panel": res["q_panel"][orig_i], "mw_p": res["mw_p"][orig_i],
                })

    pd.DataFrame(gene_rows).to_csv(ROOT / "geo_npc1_genes.csv", index=False)
    pd.DataFrame(headline_rows).to_csv(ROOT / "geo_npc1_headline.csv", index=False, float_format="%.6g")
    full_audit = pd.concat(audit_frames, ignore_index=True)
    full_audit.to_csv(ROOT / "geo_npc1_audit_results.csv", index=False, float_format="%.6g")
    sz_mb = (ROOT / "geo_npc1_audit_results.csv").stat().st_size / (1024 * 1024)
    print(f"\nExported npc1_genetic_variants.csv ({len(gv_df)} rows), geo_npc1_genes.csv ({len(gene_rows)} rows), geo_npc1_headline.csv ({len(headline_rows)} rows), geo_npc1_audit_results.csv ({len(full_audit)} rows, {sz_mb:.2f} MB)")


if __name__ == "__main__":
    main()
