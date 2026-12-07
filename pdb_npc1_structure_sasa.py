"""Biological-assembly 960-point SASA analysis, coordinate-matched alternating-access neck remodeling, Domain C viral vs NPC2 competition, and exit-vector screen for human NPC1 (O15118) and NPC2 (P61916)."""
from collections import defaultdict
import json

import gemmi
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from primary import ROOT, fetch, table, uniprot_sequence

RADII = {
    "C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
    "F": 1.47, "CL": 1.75, "BR": 1.85, "SE": 1.90, "I": 1.98,
}

# Key pathogenic / structural landmark positions on UniProt O15118 (full-length human NPC1, 1,278 aa);
# residue identities are resolved dynamically from canonical UniProt O15118 sequence (never hardcoded).
NPC1_LANDMARK_POSITIONS = (
    42, 55, 79, 83, 86, 108, 111, 192, 200, 201, 202,
    377, 380, 381, 402, 421, 422, 423, 424, 425, 426, 428,
    499, 501, 502, 503, 504, 506, 528, 613, 617,
    684, 685, 688, 691, 754, 760, 865, 895, 942, 978, 1007, 1061, 1221,
)

STRUCTURES = [
    # Group A: Late-2026 PNAS alternating-access cryo-EM structures (released 2026-09-30; PMID 42837444)
    {
        "entry_key": "37LU_NPC2_interface", "pdb": "37LU", "group": "npc1_npc2_complex",
        "receptor_uniprot": "O15118", "partner": "P61916", "mode": "protein_interface", "assembly": "1",
        "note": "NPC1-NPC2 + bis-sterol JM046 (2x CLR modeled) at pH 5.5 (3.2 A; 2026-09-30; PMID 42837444); empty central tunnel, expanded neck",
    },
    {
        "entry_key": "37LU_NTD_CLR", "pdb": "37LU", "group": "sterol_ntd",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 1410),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "37LU NPC1 NTD sterol moiety (A:1410 CLR of JM046) at pH 5.5 (3.2 A)",
    },
    {
        "entry_key": "37LU_NPC2_CLR", "pdb": "37LU", "group": "sterol_npc2",
        "receptor_uniprot": "P61916", "partner": "CLR", "partner_chain_seq": ("D1", 202),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "37LU NPC2 sterol moiety (D:202 CLR of JM046) at pH 5.5 (3.2 A)",
    },
    {
        "entry_key": "37LV_Sf9_pH55_apo", "pdb": "37LV", "group": "tunnel_states",
        "receptor_uniprot": "O15118", "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "note": "Sf9 cholesterol-depleted NPC1 at pH 5.5 (3.1 A; 2026-09-30; PMID 42837444); empty tunnel, expanded neck + POV",
    },
    # Group B: Canonical 2020 pH-dependent cryo-EM spectrum (PMID 32544384) & itraconazole tunnel blocker (PMID 31919352)
    {
        "entry_key": "6W5V_NPC2_interface", "pdb": "6W5V", "group": "npc1_npc2_complex",
        "receptor_uniprot": "O15118", "partner": "P61916", "mode": "protein_interface", "assembly": "1",
        "note": "Canonical NPC1-NPC2 complex at pH 5.5 (4.0 A; PMID 32544384); tunnel CLR occupied, contracted neck",
    },
    {
        "entry_key": "6W5V_tunnel_CLR", "pdb": "6W5V", "group": "tunnel_states",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 1420),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "6W5V central sterol-tunnel cholesterol (A:1420 CLR; 4.0 A; pH 5.5)",
    },
    {
        "entry_key": "6W5V_NTD_CLR", "pdb": "6W5V", "group": "sterol_ntd",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 1419),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "6W5V NPC1 NTD cholesterol (A:1419 CLR; 4.0 A; pH 5.5)",
    },
    {
        "entry_key": "6W5S_pH80_NTD_CLR", "pdb": "6W5S", "group": "tunnel_states",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 1420),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "NPC1 in GDN micelles at pH 8.0 (3.0 A; PMID 32544384); empty tunnel, expanded neck + POV",
    },
    {
        "entry_key": "6W5T_pH55a_tunnel_CLR", "pdb": "6W5T", "group": "tunnel_states",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 1421),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "NPC1 in GDN micelles at pH 5.5 conf a (3.7 A; PMID 32544384); tunnel CLR occupied",
    },
    {
        "entry_key": "6W5U_pH55b_tunnel_CLR", "pdb": "6W5U", "group": "tunnel_states",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 1420),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "NPC1 in GDN micelles at pH 5.5 conf b (3.9 A; PMID 32544384); tunnel CLR occupied",
    },
    {
        "entry_key": "6W5R_nanodisc_NTD_CLR", "pdb": "6W5R", "group": "tunnel_states",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 1420),
        "mode": "ligand_burial", "assembly": "1", "run_rays": False,
        "note": "NPC1 in lipid nanodisc at pH 8.0 (3.6 A; PMID 32544384); NTD CLR only, empty tunnel",
    },
    {
        "entry_key": "6UOX_QDG_tunnel", "pdb": "6UOX", "group": "tunnel_states",
        "receptor_uniprot": "O15118", "partner": "QDG", "partner_chain_seq": ("A1", 1314),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "NPC1 + bromo-itraconazole (QDG) central tunnel blocker (4.02 A; PMID 31919352)",
    },
    # Group C: Ultra-high-resolution NTD sterol crystal complexes (1.60-1.80 A; PMID 19563754)
    {
        "entry_key": "3GKI_NTD_CLR", "pdb": "3GKI", "group": "sterol_ntd",
        "receptor_uniprot": "O15118", "partner": "CLR", "partner_chain_seq": ("A1", 253),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "NPC1 NTD + cholesterol (CLR; X-ray 1.80 A; PMID 19563754)",
    },
    {
        "entry_key": "3GKJ_NTD_HC3", "pdb": "3GKJ", "group": "sterol_ntd",
        "receptor_uniprot": "O15118", "partner": "HC3", "partner_chain_seq": ("A1", 253),
        "mode": "ligand_burial", "assembly": "1", "run_rays": True,
        "note": "NPC1 NTD + 25-hydroxycholesterol (HC3; X-ray 1.60 A; PMID 19563754); focal high-res parent",
    },
    # Group D: Luminal Domain C (MLD) apo vs 2025-2026 filovirus GP competition
    {
        "entry_key": "8EUS_MLD_apo", "pdb": "8EUS", "group": "mld_epitopes",
        "receptor_uniprot": "O15118", "partner": "none", "mode": "monomer_surface", "assembly": "1",
        "note": "Apo NPC1 luminal Domain C (MLD; X-ray 2.30 A; PMID 36748341)",
    },
    {
        "entry_key": "9NPR_RAVV_GP_MLD", "pdb": "9NPR", "group": "mld_epitopes",
        "receptor_uniprot": "O15118", "partner": "nonreceptor", "restrict_receptor_chain": "G1",
        "mode": "protein_interface", "assembly": "1",
        "note": "Marburg/Ravn virus GP + human NPC1 Domain C (3.53 A; released 2025-12-31; Nature May 2026 PMID 41813895)",
    },
    {
        "entry_key": "9DZ2_SUDV_GP_MLD", "pdb": "9DZ2", "group": "mld_epitopes",
        "receptor_uniprot": "O15118", "partner": "nonreceptor", "restrict_receptor_chain": "C1",
        "mode": "protein_interface", "assembly": "1",
        "note": "Sudan ebolavirus GP + human NPC1 Domain C (3.31 A; Commun Biol Feb 2025 PMID 39894818)",
    },
]

FULL_LENGTH_KEYS = [
    "37LU_NPC2_interface", "37LV_Sf9_pH55_apo", "6W5V_NPC2_interface",
    "6W5S_pH80_NTD_CLR", "6W5T_pH55a_tunnel_CLR", "6W5U_pH55b_tunnel_CLR",
    "6W5R_nanodisc_NTD_CLR", "6UOX_QDG_tunnel",
]


def sphere(n):
    k = np.arange(n)
    z = 1 - 2 * (k + 0.5) / n
    theta = k * np.pi * (3 - np.sqrt(5))
    radius = np.sqrt(np.maximum(0, 1 - z * z))
    return np.column_stack((radius * np.cos(theta), radius * np.sin(theta), z))


SPHERES = {160: sphere(160), 960: sphere(960)}


def load(pid):
    path = fetch(f"https://files.rcsb.org/download/{pid}.cif.gz", f"structures/{pid}.cif.gz")
    block = gemmi.cif.read(str(path)).sole_block()
    return block, gemmi.make_structure_from_block(block)


def meta(pid):
    return json.loads(fetch(f"https://data.rcsb.org/rest/v1/core/entry/{pid}", f"structures/{pid}.json").read_text())


def sequence(accession):
    return uniprot_sequence(accession)


def residue_map(block, accession):
    mapped = {}
    for row in table(block, "_struct_ref_seq."):
        if row.get("pdbx_db_accession") != accession:
            continue
        beg, end = int(row["seq_align_beg"]), int(row["seq_align_end"])
        db, db_end = int(row["db_align_beg"]), int(row["db_align_end"])
        if db_end - db != end - beg:
            raise ValueError((accession, row))
        strand = row["pdbx_strand_id"]
        for seq in range(beg, end + 1):
            mapped[(strand, seq)] = db + (seq - beg)
    if not mapped:
        raise ValueError(f"No _struct_ref_seq rows for {accession}")
    return mapped


def entity_map(model, strand_map):
    out = {}
    for chain in model:
        for res in chain:
            uni = strand_map.get((chain.name, res.label_seq))
            if uni is not None:
                out[(res.entity_id, res.label_seq)] = uni
    if not out:
        raise ValueError("Chain mapping did not transfer onto entity sequence numbers")
    return out


def chosen_atoms(res):
    weights = defaultdict(float)
    for atom in res:
        if atom.altloc != "\x00":
            weights[atom.altloc] += atom.occ
    alt = sorted(weights, key=lambda key: (-weights[key], key))[0] if weights else ""
    picked = []
    for atom in res:
        if atom.is_hydrogen() or atom.occ <= 0:
            continue
        if atom.altloc not in ("\x00", alt):
            continue
        element = atom.element.name.upper()
        if element not in RADII:
            continue
        picked.append(atom)
    return picked


def xyz(atom):
    return np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)


def areas(counts, radii, n_points):
    return 4.0 * np.pi * (radii ** 2) * counts / n_points


def sasa_subset(all_xyz, all_r, eval_idx):
    """Exact Shrake-Rupley SASA for indices eval_idx in presence of all_xyz/all_r."""
    tree = cKDTree(all_xyz)
    max_r = float(all_r.max())
    eval_idx = np.asarray(eval_idx, dtype=int)
    res = {}
    for n_points, points in SPHERES.items():
        free = np.empty(len(eval_idx), dtype=int)
        for pos, i in enumerate(eval_idx):
            shell = all_xyz[i] + points * all_r[i]
            near = [j for j in tree.query_ball_point(all_xyz[i], all_r[i] + max_r) if j != i]
            free[pos] = len(points) if not near else int((cdist(shell, all_xyz[near]) >= all_r[near]).all(1).sum())
        res[n_points] = areas(free, all_r[eval_idx], n_points)
    return res


def sasa_delta_fast(target_xyz, target_r, other_xyz, other_r, force_free_idx=None):
    """Exact Shrake-Rupley free, bound, and delta SASA. Atoms outside partner contact sphere have exact delta=0."""
    n_t = len(target_xyz)
    o_tree = cKDTree(other_xyz)
    o_max = float(other_r.max())
    t_max = float(target_r.max())
    # Only target atoms whose inflated sphere intersects any partner inflated sphere can have delta != 0
    near_o_lists = o_tree.query_ball_point(target_xyz, target_r + o_max)
    contact_mask = np.array([len(lst) > 0 for lst in near_o_lists], dtype=bool)
    eval_mask = contact_mask.copy()
    if force_free_idx is not None:
        eval_mask[force_free_idx] = True
    eval_idx = np.where(eval_mask)[0]

    both_xyz = np.vstack([target_xyz, other_xyz])
    both_r = np.concatenate([target_r, other_r])
    t_tree = cKDTree(target_xyz)
    b_tree = cKDTree(both_xyz)
    b_max = max(t_max, o_max)

    res = {}
    for n_points, points in SPHERES.items():
        fa = np.zeros(n_t, dtype=float)
        ba = np.zeros(n_t, dtype=float)
        da = np.zeros(n_t, dtype=float)
        for i in eval_idx:
            shell = target_xyz[i] + points * target_r[i]
            t_near = [j for j in t_tree.query_ball_point(target_xyz[i], target_r[i] + t_max) if j != i]
            f_cnt = len(points) if not t_near else int((cdist(shell, target_xyz[t_near]) >= target_r[t_near]).all(1).sum())
            f_val = float(4.0 * np.pi * (target_r[i] ** 2) * f_cnt / n_points)
            fa[i] = f_val
            if contact_mask[i]:
                b_near = [j for j in b_tree.query_ball_point(target_xyz[i], target_r[i] + b_max) if j != i]
                b_cnt = len(points) if not b_near else int((cdist(shell, both_xyz[b_near]) >= both_r[b_near]).all(1).sum())
                b_val = float(4.0 * np.pi * (target_r[i] ** 2) * b_cnt / n_points)
                ba[i] = b_val
                da[i] = f_val - b_val
            else:
                ba[i] = f_val
                da[i] = 0.0
        res[n_points] = (fa, ba, da)
    return res


def fit(x, y):
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    sign = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, sign]) @ vt


def ray_directions(comp, names, points):
    block = gemmi.cif.read(str(fetch(
        f"https://files.rcsb.org/ligands/download/{comp}.cif", f"structures/{comp}.cif"
    ))).sole_block()
    ideal = {
        row["atom_id"]: np.array([float(row["pdbx_model_Cartn_" + axis + "_ideal"]) for axis in "xyz"])
        for row in table(block, "_chem_comp_atom.")
    }
    graph = defaultdict(set)
    for row in table(block, "_chem_comp_bond."):
        a, b = row["atom_id_1"], row["atom_id_2"]
        graph[a].add(b)
        graph[b].add(a)
    observed = dict(zip(names, points))
    out = defaultdict(list)
    for atom in names:
        neighbors = sorted(graph[atom] & observed.keys())
        frame = [atom] + neighbors
        if len(frame) < 3 and neighbors:
            frame += sorted((graph[neighbors[0]] & observed.keys()) - set(frame))
        if len(frame) < 3:
            continue
        rotation = fit(np.array([ideal[k] for k in frame]), np.array([observed[k] for k in frame]))
        for hydrogen in sorted(graph[atom]):
            if hydrogen.startswith("H") and hydrogen in ideal:
                vector = (ideal[hydrogen] - ideal[atom]) @ rotation
                nrm = np.linalg.norm(vector)
                if nrm > 0:
                    out[atom].append((hydrogen, vector / nrm))
    return out


def extract_polymer_atoms(pid, asm_name, uni_acc, allowed_uniprot=None, restrict_chain=None):
    block, structure = load(pid)
    assembly = next(item for item in structure.assemblies if item.name == asm_name)
    model = gemmi.make_assembly(assembly, structure[0], gemmi.HowToNameCopiedChain.AddNumber)
    uni_of = entity_map(structure[0], residue_map(block, uni_acc))
    rec_entities = {entity for (entity, _), _ in uni_of.items()}
    atoms_out = []
    for ch in model:
        if restrict_chain is not None and ch.name != restrict_chain:
            continue
        for res in ch:
            if res.entity_type != gemmi.EntityType.Polymer or res.entity_id not in rec_entities:
                continue
            u = uni_of.get((res.entity_id, res.label_seq))
            if u is None:
                continue
            if allowed_uniprot is not None and u not in allowed_uniprot:
                continue
            for atom in chosen_atoms(res):
                atoms_out.append({
                    "xyz": xyz(atom),
                    "element": atom.element.name.upper(),
                    "chain": ch.name,
                    "auth": str(res.seqid.num),
                    "resname": res.name,
                    "atom": atom.name,
                    "uniprot": u,
                })
    return atoms_out


def collect(spec, ref_seqs, eval_uniprot_set=None, allowed_uniprot_filter=None):
    pid = spec["pdb"]
    uni_acc = spec["receptor_uniprot"]
    ref_seq = ref_seqs[uni_acc]
    block, structure = load(pid)
    info = meta(pid)
    assembly = next(item for item in structure.assemblies if item.name == spec["assembly"])
    model = gemmi.make_assembly(assembly, structure[0], gemmi.HowToNameCopiedChain.AddNumber)
    strand_map = residue_map(block, uni_acc)
    uni_of = entity_map(structure[0], strand_map)
    receptor_entities = {entity for (entity, _), _ in uni_of.items()}

    partner_uni_of = {}
    partner_entities = set()
    if spec["mode"] == "protein_interface" and spec["partner"] != "nonreceptor":
        p_strand = residue_map(block, spec["partner"])
        partner_uni_of = entity_map(structure[0], p_strand)
        partner_entities = {entity for (entity, _), _ in partner_uni_of.items()}

    aa_map = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
        "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
        "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "MSE": "M",
    }
    mismatch_pos = set()
    for ch in structure[0]:
        for res in ch:
            u = uni_of.get((res.entity_id, res.label_seq))
            if u is not None and res.name in aa_map and ref_seq[u - 1] != aa_map[res.name]:
                mismatch_pos.add(f"{ref_seq[u - 1]}{u}{aa_map[res.name]}")

    mode = spec["mode"]
    # Crystal symmetry-mate contact check for X-ray ligand complexes
    sym_contacts = 0
    if mode == "ligand_burial" and "X-RAY" in (info["rcsb_entry_info"].get("experimental_method") or "").upper():
        ns = gemmi.NeighborSearch(structure[0], structure.cell, 4.5).populate()
        sym_set = set()
        for ch in structure[0]:
            for res in ch:
                if res.name == spec["partner"]:
                    for a in chosen_atoms(res):
                        for mark in ns.find_atoms(a.pos, "\0", radius=4.5):
                            if mark.image_idx != 0:
                                cra = mark.to_cra(structure[0])
                                if cra.residue.entity_type == gemmi.EntityType.Polymer:
                                    sym_set.add((mark.image_idx, cra.chain.name, str(cra.residue.seqid)))
        sym_contacts = len(sym_set)

    restrict_rec = spec.get("restrict_receptor_chain")
    p_cs = spec.get("partner_chain_seq")
    receptor, partner = [], []
    for chain in model:
        for res in chain:
            atoms = chosen_atoms(res)
            if not atoms:
                continue
            uni = uni_of.get((res.entity_id, res.label_seq))
            is_poly_rec = res.entity_id in receptor_entities and res.entity_type == gemmi.EntityType.Polymer
            if restrict_rec is not None and is_poly_rec and chain.name != restrict_rec:
                is_poly_rec = False
            if allowed_uniprot_filter is not None and is_poly_rec and uni not in allowed_uniprot_filter:
                continue
            is_receptor = False
            is_partner = False
            if mode == "ligand_burial":
                is_receptor = is_poly_rec
                if p_cs is not None:
                    is_partner = (res.name == spec["partner"] and chain.name == p_cs[0] and res.seqid.num == p_cs[1])
                else:
                    is_partner = (res.name == spec["partner"])
            elif mode == "protein_interface":
                is_receptor = is_poly_rec
                if spec["partner"] == "nonreceptor":
                    is_partner = res.entity_type == gemmi.EntityType.Polymer and res.entity_id not in receptor_entities
                else:
                    is_partner = res.entity_type == gemmi.EntityType.Polymer and res.entity_id in partner_entities
            elif mode == "monomer_surface":
                is_receptor = is_poly_rec
            bucket = receptor if is_receptor else partner if is_partner else None
            if bucket is None:
                continue
            p_uni = partner_uni_of.get((res.entity_id, res.label_seq)) if is_partner else None
            for atom in atoms:
                bucket.append({
                    "xyz": xyz(atom),
                    "element": atom.element.name.upper(),
                    "chain": chain.name,
                    "auth": str(res.seqid.num),
                    "label": res.label_seq,
                    "resname": res.name,
                    "atom": atom.name,
                    "uniprot": uni if is_receptor else p_uni,
                    "entity": res.entity_id,
                })
    if not receptor:
        raise ValueError(f"{spec['entry_key']} missing receptor atoms")
    if mode != "monomer_surface" and not partner:
        raise ValueError(f"{spec['entry_key']} missing partner atoms")

    rec_xyz = np.stack([a["xyz"] for a in receptor])
    rec_r = np.array([RADII[a["element"]] + 1.4 for a in receptor])
    rec_chains = sorted({a["chain"] for a in receptor})
    present_u = {a["uniprot"] for a in receptor if a["uniprot"] is not None}
    cit = info.get("rcsb_primary_citation") or {}
    j_abbrev = cit.get("rcsb_journal_abbrev") or ""

    summary = {
        "entry_key": spec["entry_key"],
        "pdb": pid,
        "group": spec["group"],
        "sasa_mode": mode,
        "title": info["struct"]["title"],
        "method": info["rcsb_entry_info"]["experimental_method"],
        "resolution_A": info["rcsb_entry_info"]["resolution_combined"][0],
        "release_date": info["rcsb_accession_info"]["initial_release_date"][:10],
        "rcsb_citation_journal": j_abbrev,
        "receptor_uniprot": uni_acc,
        "partner": spec["partner"],
        "assembly": assembly.name,
        "assembly_description": assembly.oligomeric_details,
        "receptor_chains": ",".join(rec_chains),
        "n_receptor_chains": len(rec_chains),
        "receptor_atoms": len(receptor),
        "partner_atoms": len(partner),
        "mapped_residues": len(present_u),
        "crystal_sym_contacts_4p5A": sym_contacts,
        "mutations_vs_uniprot": ",".join(sorted(mismatch_pos)),
        "note": spec["note"],
    }

    force_idx = None
    if eval_uniprot_set is not None:
        force_idx = np.array([i for i, a in enumerate(receptor) if a["uniprot"] in eval_uniprot_set], dtype=int)

    atom_rows = []
    residue_map_out = {}

    if mode == "monomer_surface":
        e_idx = force_idx if (force_idx is not None and len(force_idx) > 0) else np.arange(len(receptor))
        rec_free = sasa_subset(rec_xyz, rec_r, e_idx)
        for n_pts in (160, 960):
            full_fa = np.zeros(len(receptor), dtype=float)
            full_fa[e_idx] = rec_free[n_pts]
            summary[f"receptor_free_sasa_{n_pts}"] = float(full_fa.sum())
            summary[f"receptor_delta_sasa_{n_pts}"] = 0.0
            summary[f"delta_sasa_{n_pts}"] = 0.0
            for atom, fv in zip(receptor, full_fa):
                atom[f"free_sasa_{n_pts}"] = float(fv)
                atom[f"bound_sasa_{n_pts}"] = float(fv)
                atom[f"delta_sasa_{n_pts}"] = 0.0
        summary["receptor_sasa_sensitivity_A2"] = summary["receptor_free_sasa_960"] - summary["receptor_free_sasa_160"]
        summary["sasa_sensitivity_A2"] = summary["receptor_sasa_sensitivity_A2"]
    else:
        par_xyz = np.stack([a["xyz"] for a in partner])
        par_r = np.array([RADII[a["element"]] + 1.4 for a in partner])
        rec_sasa = sasa_delta_fast(rec_xyz, rec_r, par_xyz, par_r, force_free_idx=force_idx)
        for n_pts in (160, 960):
            fa, ba, da = rec_sasa[n_pts]
            summary[f"receptor_free_sasa_{n_pts}"] = float(fa.sum())
            summary[f"receptor_delta_sasa_{n_pts}"] = float(da.sum())
            for atom, fv, bv, dv in zip(receptor, fa, ba, da):
                atom[f"free_sasa_{n_pts}"] = float(fv)
                atom[f"bound_sasa_{n_pts}"] = float(bv)
                atom[f"delta_sasa_{n_pts}"] = float(dv)
        summary["receptor_sasa_sensitivity_A2"] = summary["receptor_delta_sasa_960"] - summary["receptor_delta_sasa_160"]

        if mode == "protein_interface":
            summary["delta_sasa_160"] = summary["receptor_delta_sasa_160"]
            summary["delta_sasa_960"] = summary["receptor_delta_sasa_960"]
            summary["sasa_sensitivity_A2"] = summary["receptor_sasa_sensitivity_A2"]
            # Also compute partner burial (e.g. NPC2 buried surface area)
            par_sasa = sasa_delta_fast(par_xyz, par_r, rec_xyz, rec_r)
            summary["partner_delta_sasa_160"] = float(par_sasa[160][2].sum())
            summary["partner_delta_sasa_960"] = float(par_sasa[960][2].sum())
            summary["total_interface_bsa_960"] = 0.5 * (summary["receptor_delta_sasa_960"] + summary["partner_delta_sasa_960"])
        else:
            lig_sasa = sasa_delta_fast(par_xyz, par_r, rec_xyz, rec_r, force_free_idx=np.arange(len(partner)))
            for n_pts in (160, 960):
                fa, ba, da = lig_sasa[n_pts]
                summary[f"free_sasa_{n_pts}"] = float(fa.sum())
                summary[f"bound_sasa_{n_pts}"] = float(ba.sum())
                summary[f"delta_sasa_{n_pts}"] = float(da.sum())
                summary[f"burial_pct_{n_pts}"] = 100.0 * summary[f"delta_sasa_{n_pts}"] / summary[f"free_sasa_{n_pts}"]
                for atom, bi, di in zip(partner, ba, da):
                    atom[f"bound_sasa_{n_pts}"] = float(bi)
                    atom[f"delta_sasa_{n_pts}"] = float(di)
            summary["sasa_sensitivity_A2"] = summary["delta_sasa_960"] - summary["delta_sasa_160"]
            summary["burial_pct_sensitivity"] = summary["burial_pct_960"] - summary["burial_pct_160"]

            groups = defaultdict(list)
            for index, atom in enumerate(partner):
                groups[(atom["chain"], atom["auth"])].append(index)
                atom_rows.append({
                    "record": "atom", "entry_key": spec["entry_key"], "pdb": pid,
                    "chain": atom["chain"], "auth_seq": atom["auth"], "resname": atom["resname"],
                    "atom": atom["atom"], "element": atom["element"], "uniprot_position": "",
                    "delta_sasa_160": atom["delta_sasa_160"], "delta_sasa_960": atom["delta_sasa_960"],
                    "bound_sasa_160": atom["bound_sasa_160"], "bound_sasa_960": atom["bound_sasa_960"],
                })

            if spec.get("run_rays"):
                protein_tree = cKDTree(rec_xyz)
                ch_passed = ch_screened = 0
                xh_passed = xh_screened = 0
                best_ch = None
                best_xh = None
                for indexes in groups.values():
                    names = [partner[i]["atom"] for i in indexes]
                    directions = ray_directions(spec["partner"], names, par_xyz[indexes])
                    for index in indexes:
                        atom = partner[index]
                        if atom["element"] not in ("C", "N", "O"):
                            continue
                        rtype = f"{atom['element']}-H"
                        for hydrogen, vector in directions.get(atom["atom"], []):
                            probes = atom["xyz"] + np.array([1.5, 3.0, 4.5])[:, None] * vector
                            clear = protein_tree.query(probes)[0]
                            ok = bool(np.min(clear) >= 2.20)
                            xh_screened += 1
                            xh_passed += int(ok)
                            if atom["element"] == "C":
                                ch_screened += 1
                                ch_passed += int(ok)
                            row = {
                                "record": "ray", "entry_key": spec["entry_key"], "pdb": pid,
                                "chain": atom["chain"], "auth_seq": atom["auth"],
                                "resname": atom["resname"], "atom": atom["atom"], "element": atom["element"],
                                "ray_type": rtype, "hydrogen": hydrogen,
                                "d15": float(clear[0]), "d30": float(clear[1]), "d45": float(clear[2]),
                                "minimum_clearance_A": float(np.min(clear)),
                                "pass_clear": ok, "bound_sasa_160": atom["bound_sasa_160"],
                                "bound_sasa_960": atom["bound_sasa_960"],
                            }
                            atom_rows.append(row)
                            if ok and atom["bound_sasa_960"] > 0:
                                if best_xh is None or row["minimum_clearance_A"] > best_xh["minimum_clearance_A"]:
                                    best_xh = row
                                if atom["element"] == "C" and (best_ch is None or row["minimum_clearance_A"] > best_ch["minimum_clearance_A"]):
                                    best_ch = row
                summary["ch_rays_screened"] = ch_screened
                summary["ch_rays_passed"] = ch_passed
                summary["xh_rays_screened"] = xh_screened
                summary["xh_rays_passed"] = xh_passed
                if best_ch is not None:
                    summary["best_ch_ray_atom"] = best_ch["atom"]
                    summary["best_ch_ray_hydrogen"] = best_ch["hydrogen"]
                    summary["best_ch_ray_clearance_A"] = best_ch["minimum_clearance_A"]
                    summary["best_ch_ray_bound_sasa_960"] = best_ch["bound_sasa_960"]
                if best_xh is not None:
                    summary["best_xh_ray_atom"] = best_xh["atom"]
                    summary["best_xh_ray_type"] = best_xh["ray_type"]
                    summary["best_xh_ray_hydrogen"] = best_xh["hydrogen"]
                    summary["best_xh_ray_clearance_A"] = best_xh["minimum_clearance_A"]
                    summary["best_xh_ray_bound_sasa_960"] = best_xh["bound_sasa_960"]

    for atom in receptor:
        if atom["uniprot"] is None:
            continue
        key = (atom["chain"], atom["uniprot"], atom["resname"])
        row = residue_map_out.setdefault(key, {
            "entry_key": spec["entry_key"], "pdb": pid, "group": spec["group"],
            "receptor_uniprot": uni_acc, "chain": atom["chain"],
            "uniprot_position": atom["uniprot"], "resname": atom["resname"],
            "free_sasa_160": 0.0, "free_sasa_960": 0.0,
            "bound_sasa_160": 0.0, "bound_sasa_960": 0.0,
            "delta_sasa_160": 0.0, "delta_sasa_960": 0.0,
        })
        row["free_sasa_160"] += atom["free_sasa_160"]
        row["free_sasa_960"] += atom["free_sasa_960"]
        row["bound_sasa_160"] += atom["bound_sasa_160"]
        row["bound_sasa_960"] += atom["bound_sasa_960"]
        row["delta_sasa_160"] += atom["delta_sasa_160"]
        row["delta_sasa_960"] += atom["delta_sasa_960"]
        if mode == "protein_interface" and atom["delta_sasa_960"] > 0:
            atom_rows.append({
                "record": "atom", "entry_key": spec["entry_key"], "pdb": pid,
                "chain": atom["chain"], "auth_seq": atom["auth"], "resname": atom["resname"],
                "atom": atom["atom"], "element": atom["element"], "uniprot_position": atom["uniprot"],
                "delta_sasa_160": atom["delta_sasa_160"], "delta_sasa_960": atom["delta_sasa_960"],
                "bound_sasa_160": atom["bound_sasa_160"], "bound_sasa_960": atom["bound_sasa_960"],
            })

    return summary, atom_rows, list(residue_map_out.values()), present_u


def compute_neck_shifts(ref_pid="6W5V", targets=("37LU", "37LV", "6W5S", "6W5T", "6W5U", "6UOX"), tunnel_pos=()):
    """Rigid-core Kabsch alignment of contracted pH 5.5 6W5V onto each full-length state (aligned on MLD+CTD rigid core) to measure neck-tunnel displacements."""
    def get_ca_heavy(pid):
        atoms = extract_polymer_atoms(pid, "1", "O15118")
        ca, heavy = {}, defaultdict(dict)
        for a in atoms:
            u = a["uniprot"]
            heavy[u][a["atom"]] = a["xyz"]
            if a["atom"] == "CA":
                ca[u] = a["xyz"]
        return ca, heavy

    ref_ca, ref_heavy = get_ca_heavy(ref_pid)
    # Rigid MLD/CTD luminal scaffold away from flexible NTD & mobile SSD loops (410-585, 890-1070)
    core_pos = list(range(410, 586)) + list(range(890, 1071))
    rows = []
    for tpid in targets:
        t_ca, t_heavy = get_ca_heavy(tpid)
        common = [p for p in core_pos if p in ref_ca and p in t_ca]
        X = np.stack([ref_ca[p] for p in common])
        Y = np.stack([t_ca[p] for p in common])
        xm, ym = X.mean(0), Y.mean(0)
        R = fit(X - xm, Y - ym)
        core_rmsd = float(np.sqrt((((X - xm) @ R - (Y - ym)) ** 2).sum(1).mean()))
        for u in sorted(tunnel_pos):
            if u not in ref_heavy or u not in t_heavy:
                continue
            shared = sorted(set(ref_heavy[u]) & set(t_heavy[u]))
            if not shared:
                continue
            xa = np.stack([ref_heavy[u][k] for k in shared])
            ya = np.stack([t_heavy[u][k] for k in shared])
            xa_al = (xa - xm) @ R + ym
            dists = np.linalg.norm(xa_al - ya, axis=1)
            ca_shift = float(np.linalg.norm(((ref_ca[u] - xm) @ R + ym) - t_ca[u]))
            mi = int(np.argmax(dists))
            rows.append({
                "ref_pdb": ref_pid, "target_pdb": tpid, "core_ca_rmsd_A": core_rmsd,
                "uniprot_position": u, "ca_shift_A": ca_shift,
                "heavy_rmsd_A": float(np.sqrt((dists ** 2).mean())),
                "max_atom_shift_A": float(dists[mi]), "max_shift_atom": shared[mi],
            })
    return pd.DataFrame(rows)


def main():
    ref_seqs = {"O15118": sequence("O15118"), "P61916": sequence("P61916")}
    summaries, atoms, residues = [], [], []
    present_by_key = {}

    # Pass 1: Run all 17 primary evaluations
    for spec in STRUCTURES:
        print("structure", spec["entry_key"], flush=True)
        summary, atom_rows, res_rows, pres = collect(spec, ref_seqs)
        summaries.append(summary)
        atoms.extend(atom_rows)
        residues.extend(res_rows)
        present_by_key[spec["entry_key"]] = pres
        msg = f"  delta_960={summary['delta_sasa_960']:.2f} A2 (sens={summary['sasa_sensitivity_A2']:+.2f}) rec_delta_960={summary['receptor_delta_sasa_960']:.2f} A2"
        if "burial_pct_960" in summary:
            msg += f" burial={summary['burial_pct_960']:.2f}% (160d={summary['burial_pct_sensitivity']:+.2f}pp)"
        if "xh_rays_screened" in summary:
            msg += (
                f" C-H={summary['ch_rays_passed']}/{summary['ch_rays_screened']}"
                f" X-H={summary['xh_rays_passed']}/{summary['xh_rays_screened']}"
                f" best_xh={summary.get('best_xh_ray_atom')}-{summary.get('best_xh_ray_hydrogen')} ({summary.get('best_xh_ray_clearance_A', 0):.3f}A)"
            )
        print(msg, flush=True)

    # Pass 2: Coordinate-completeness-matched NPC1-NPC2 interface control (37LU restricted to exact O15118 positions resolved in 6W5V)
    common_37lu_6w5v = present_by_key["37LU_NPC2_interface"] & present_by_key["6W5V_NPC2_interface"]
    spec_matched = dict(STRUCTURES[0])
    spec_matched["entry_key"] = "37LU_NPC2_matched_6W5V"
    spec_matched["note"] = f"Coordinate-completeness-matched 37LU NPC1-NPC2 control ({len(common_37lu_6w5v)} shared O15118 residues with 6W5V)"
    print("structure", spec_matched["entry_key"], flush=True)
    m_sum, m_atoms, m_res, _ = collect(spec_matched, ref_seqs, allowed_uniprot_filter=common_37lu_6w5v)
    summaries.append(m_sum)
    atoms.extend(m_atoms)
    residues.extend(m_res)
    print(f"  matched delta_960={m_sum['delta_sasa_960']:.2f} A2 (partner={m_sum['partner_delta_sasa_960']:.2f} A2, BSA={m_sum['total_interface_bsa_960']:.2f} A2)")

    # Pass 3: Coordinate-completeness-matched central sterol-tunnel/neck exposure across all 8 full-length cryo-EM structures
    rf_init = pd.DataFrame(residues)
    clr_tunnel_pos = set(rf_init[(rf_init.entry_key == "6W5V_tunnel_CLR") & (rf_init.delta_sasa_960 > 1.0)].uniprot_position)
    qdg_tunnel_pos = set(rf_init[(rf_init.entry_key == "6UOX_QDG_tunnel") & (rf_init.delta_sasa_960 > 1.0)].uniprot_position)
    tunnel_union = clr_tunnel_pos | qdg_tunnel_pos
    common_fl_pos = set.intersection(*(present_by_key[k] for k in FULL_LENGTH_KEYS))
    tunnel_matched = sorted(tunnel_union & common_fl_pos)
    print(f"\nCentral tunnel contact sets (>1 A2): 6W5V_CLR={len(clr_tunnel_pos)}, 6UOX_QDG={len(qdg_tunnel_pos)}, overlap={len(clr_tunnel_pos & qdg_tunnel_pos)}, union={len(tunnel_union)}, matched_across_8_FL={len(tunnel_matched)} (shared FL residues={len(common_fl_pos)})")

    # Compute exact ligand-ablated free SASA of the matched tunnel set on matched-coordinate models across all 8 full-length PDBs
    fl_pdbs = [
        ("37LU_NPC2_interface", "37LU"),
        ("37LV_Sf9_pH55_apo", "37LV"),
        ("6W5V_NPC2_interface", "6W5V"),
        ("6W5S_pH80_NTD_CLR", "6W5S"),
        ("6W5T_pH55a_tunnel_CLR", "6W5T"),
        ("6W5U_pH55b_tunnel_CLR", "6W5U"),
        ("6W5R_nanodisc_NTD_CLR", "6W5R"),
        ("6UOX_QDG_tunnel", "6UOX"),
    ]
    tunnel_set = set(tunnel_matched)
    tunnel_sasa_by_key = {}
    tunnel_res_free = {}
    for ekey, pid in fl_pdbs:
        fl_atoms = extract_polymer_atoms(pid, "1", "O15118", allowed_uniprot=common_fl_pos)
        all_xyz = np.stack([a["xyz"] for a in fl_atoms])
        all_r = np.array([RADII[a["element"]] + 1.4 for a in fl_atoms])
        eval_idx = np.array([i for i, a in enumerate(fl_atoms) if a["uniprot"] in tunnel_set], dtype=int)
        sub_sasa = sasa_subset(all_xyz, all_r, eval_idx)
        s960 = float(sub_sasa[960].sum())
        s160 = float(sub_sasa[160].sum())
        tunnel_sasa_by_key[ekey] = (s960, s160)
        # Per-residue matched tunnel free SASA
        per_r = defaultdict(float)
        for pos_i, val in zip(eval_idx, sub_sasa[960]):
            per_r[fl_atoms[pos_i]["uniprot"]] += float(val)
        tunnel_res_free[ekey] = dict(per_r)
        print(f"  Matched-coord tunnel free SASA ({len(tunnel_matched)} res) {ekey:24s}: 960={s960:.2f} A2 (160={s160:.2f}, d={s960 - s160:+.2f})")

    # Attach matched tunnel exposure & shared full-length coordinate count onto summary records
    for s in summaries:
        ek = s["entry_key"]
        if ek in tunnel_sasa_by_key:
            s["common_fl_pos"] = len(common_fl_pos)
            s["matched_tunnel_res_count"] = len(tunnel_matched)
            s["matched_tunnel_free_sasa_960"] = tunnel_sasa_by_key[ek][0]
            s["matched_tunnel_free_sasa_160"] = tunnel_sasa_by_key[ek][1]

    # Compute Kabsch neck-tunnel shifts relative to contracted pH 5.5 6W5V
    shifts = compute_neck_shifts("6W5V", ("37LU", "37LV", "6W5S", "6W5T", "6W5U", "6UOX"), tunnel_pos=tunnel_matched)
    shift_lookup = shifts.set_index(["target_pdb", "uniprot_position"]).to_dict("index")
    for s in summaries:
        sub = shifts[shifts.target_pdb == s["pdb"]]
        if not sub.empty and s["entry_key"] in tunnel_sasa_by_key:
            top = sub.sort_values("max_atom_shift_A", ascending=False).iloc[0]
            s["vs6W5V_core_ca_rmsd_A"] = float(top["core_ca_rmsd_A"])
            s["vs6W5V_top_tunnel_shift_pos"] = int(top["uniprot_position"])
            s["vs6W5V_top_tunnel_shift_A"] = float(top["max_atom_shift_A"])
            s["vs6W5V_top_tunnel_shift_atom"] = str(top["max_shift_atom"])

    # Attach matched tunnel free SASA and shifts onto residue table
    res_index = {(r["entry_key"], r["uniprot_position"]): r for r in residues}
    for ekey, per_r in tunnel_res_free.items():
        pid = ekey.split("_")[0]
        for u, fv in per_r.items():
            rec = res_index.get((ekey, u))
            if rec is not None:
                rec["matched_tunnel_free_sasa_960"] = fv
            else:
                rec = {
                    "entry_key": ekey, "pdb": pid, "group": "tunnel_states",
                    "receptor_uniprot": "O15118", "chain": "A1",
                    "uniprot_position": u, "resname": "",
                    "free_sasa_160": 0.0, "free_sasa_960": 0.0,
                    "bound_sasa_160": 0.0, "bound_sasa_960": 0.0,
                    "delta_sasa_160": 0.0, "delta_sasa_960": 0.0,
                    "matched_tunnel_free_sasa_960": fv,
                }
                residues.append(rec)
                res_index[(ekey, u)] = rec
    for r in residues:
        if r["receptor_uniprot"] == "O15118":
            sh = shift_lookup.get((r["pdb"], r["uniprot_position"]))
            if sh:
                r["vs6W5V_ca_shift_A"] = sh["ca_shift_A"]
                r["vs6W5V_max_shift_A"] = sh["max_atom_shift_A"]
                r["vs6W5V_max_shift_atom"] = sh["max_shift_atom"]

    sf = pd.DataFrame(summaries)
    o15118_seq = ref_seqs["O15118"]
    npc1_landmarks_verified = {pos: o15118_seq[pos - 1] for pos in NPC1_LANDMARK_POSITIONS}
    rf = pd.DataFrame(residues)
    rf["is_tunnel_clr"] = (rf["receptor_uniprot"] == "O15118") & rf["uniprot_position"].isin(clr_tunnel_pos)
    rf["is_tunnel_qdg"] = (rf["receptor_uniprot"] == "O15118") & rf["uniprot_position"].isin(qdg_tunnel_pos)
    rf["is_landmark"] = (rf["receptor_uniprot"] == "O15118") & rf["uniprot_position"].isin(npc1_landmarks_verified)

    # Check 960 vs 160 macro rank invariance with explicit near-tie tolerance AND per-residue near-tie swaps
    def check_rank_invariance(df_sub, col960, col160, id_col, tol):
        s960 = df_sub.sort_values(col960, ascending=False).reset_index(drop=True)
        s160 = df_sub.sort_values(col160, ascending=False).reset_index(drop=True)
        r960 = list(s960[id_col])
        r160 = list(s160[id_col])
        pos160 = {k: i for i, k in enumerate(r160)}
        nontie_inversions = []
        vals960 = dict(zip(s960[id_col], s960[col960]))
        for i in range(len(r960)):
            for j in range(i + 1, len(r960)):
                a, b = r960[i], r960[j]
                if pos160[a] > pos160[b] and abs(vals960[a] - vals960[b]) > tol:
                    nontie_inversions.append((a, b, round(vals960[a] - vals960[b], 3)))
        return r960, r160, nontie_inversions

    lig_sf = sf[sf.sasa_mode == "ligand_burial"].copy()
    r960, r160, lig_inv = check_rank_invariance(lig_sf, "burial_pct_960", "burial_pct_160", "entry_key", tol=1.0)
    print(f"\nLigand burial_pct rank 960 vs 160 exact_identical={r960 == r160} | inversions_gt_1pp={lig_inv}")
    print(f"  960: {r960}")
    if r960 != r160:
        print(f"  160: {r160}")
    if_sf = sf[sf.sasa_mode == "protein_interface"].copy()
    ir960, ir160, if_inv = check_rank_invariance(if_sf, "receptor_delta_sasa_960", "receptor_delta_sasa_160", "entry_key", tol=5.0)
    print(f"Interface delta_sasa rank 960 vs 160 exact_identical={ir960 == ir160} | inversions_gt_5A2={if_inv}: {ir960}")

    # Check per-residue top-10 swaps on key interfaces/pockets with tolerance=5.0 A2
    for ck in ("37LU_NPC2_interface", "6W5V_NPC2_interface", "9NPR_RAVV_GP_MLD", "3GKJ_NTD_HC3", "6UOX_QDG_tunnel"):
        sub = rf[(rf.entry_key == ck) & (rf.delta_sasa_960 > 1.0)]
        t960 = list(sub.sort_values("delta_sasa_960", ascending=False).uniprot_position.head(10))
        t160 = list(sub.sort_values("delta_sasa_160", ascending=False).uniprot_position.head(10))
        _, _, r_inv = check_rank_invariance(sub, "delta_sasa_960", "delta_sasa_160", "uniprot_position", tol=5.0)
        print(f"  Per-residue top-10 {ck}: exact_identical={t960 == t160} | inversions_gt_5A2={len(r_inv)} | 960={t960[:6]} | 160={t160[:6]}")

    # Domain C (MLD 373-620) interface competition: NPC2 (37LU, 6W5V) vs RAVV GP (9NPR) vs SUDV GP (9DZ2)
    def mld_set(ekey, cut=1.0):
        s = rf[(rf.entry_key == ekey) & (rf.receptor_uniprot == "O15118") & (rf.uniprot_position >= 373) & (rf.uniprot_position <= 620) & (rf.delta_sasa_960 > cut)]
        return set(s.uniprot_position)

    s_37lu_mld = mld_set("37LU_NPC2_interface")
    s_6w5v_mld = mld_set("6W5V_NPC2_interface")
    s_9npr_mld = mld_set("9NPR_RAVV_GP_MLD")
    s_9dz2_mld = mld_set("9DZ2_SUDV_GP_MLD")
    print("\nDomain C (MLD 373-620) interface competition (>1 A2):")
    print(f"  37LU_NPC2={len(s_37lu_mld)} {[(p, o15118_seq[p-1]) for p in sorted(s_37lu_mld)]}")
    print(f"  6W5V_NPC2={len(s_6w5v_mld)}, 9NPR_RAVV={len(s_9npr_mld)}, 9DZ2_SUDV={len(s_9dz2_mld)}")
    print(f"  37LU & 6W5V={len(s_37lu_mld & s_6w5v_mld)} | 37LU & 9NPR={len(s_37lu_mld & s_9npr_mld)} {sorted(s_37lu_mld & s_9npr_mld)}")
    print(f"  37LU & 9DZ2={len(s_37lu_mld & s_9dz2_mld)} {sorted(s_37lu_mld & s_9dz2_mld)} | 9NPR & 9DZ2={len(s_9npr_mld & s_9dz2_mld)}")

    # Keep pocket/interface/landmark/tunnel residues in exported residue CSV
    rf_out = rf[
        (rf["delta_sasa_960"] > 0) | (rf["delta_sasa_160"] > 0)
        | rf["is_tunnel_clr"] | rf["is_tunnel_qdg"] | rf["is_landmark"]
        | rf["matched_tunnel_free_sasa_960"].notna()
    ].copy()

    sf.to_csv(ROOT / "npc1_pdb_sasa_summary.csv", index=False, float_format="%.6g")
    pd.DataFrame(atoms).to_csv(ROOT / "npc1_pdb_atom_sasa.csv", index=False, float_format="%.6g")
    rf_out.to_csv(ROOT / "npc1_pdb_pocket_residues.csv", index=False, float_format="%.6g")
    print(f"\nExported {len(sf)} summaries, {len(atoms)} atom/ray rows, {len(rf_out)} pocket/interface residue rows.")
    print("\nTop Kabsch shifts (6W5V -> 37LU & 37LV & 6W5S & 6UOX) across matched tunnel residues:")
    for tpid in ("37LU", "37LV", "6W5S", "6UOX"):
        sub = shifts[shifts.target_pdb == tpid].sort_values("max_atom_shift_A", ascending=False).head(5)
        print(f"  6W5V -> {tpid} (core RMSD {sub.core_ca_rmsd_A.iloc[0]:.2f} A):", [(f"{o15118_seq[int(r.uniprot_position)-1]}{int(r.uniprot_position)}", r.max_shift_atom, round(r.max_atom_shift_A, 2), round(r.ca_shift_A, 2)) for _, r in sub.iterrows()])


if __name__ == "__main__":
    main()
