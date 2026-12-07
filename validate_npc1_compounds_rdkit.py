"""Canonical RDKit descriptors, dual-pH (cytosolic pH 7.4 vs lysosomal pH 5.5) dimorphite-dl 2.1.0 ionization, and six 5alpha-25-HC C26 exit-vector designs."""
import json
from importlib.metadata import version

import gemmi
import numpy as np
import pandas as pd
from dimorphite_dl.protonate.detect import ProtonationSiteDetector
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

from primary import ROOT, fetch, table

CLINICAL = [
    ("arimoclomol", "FDA-approved HSP co-inducer (Miplyffa, with miglustat)"),
    ("levacetylleucine", "FDA-approved modified amino acid (Aqneursa)"),
    ("miglustat", "Substrate-reduction glucosylceramide synthase inhibitor (Zavesca)"),
    ("fingolimod", "S1PR modulator / GSE351603 fibroblast comparator (Gilenya)"),
    ("itraconazole", "Lysosomotropic sterol-tunnel inhibitor comparator"),
    ("U18666A", "Cationic amphiphilic NPC1 blocker tool compound (desalted free base)"),
    ("vorinostat", "HDAC inhibitor / GSE185644 iNSC & NCT02124083 comparator"),
]

CRYSTAL_LIGANDS = [
    ("HC3", "3GKJ", "Co-crystallized 25-hydroxycholesterol in NPC1 NTD (1.60 A X-ray; focal parent)"),
    ("CLR", "3GKI", "Co-crystallized cholesterol in NPC1 NTD (1.80 A X-ray) & 37LU/6W5V"),
    ("QDG", "6UOX", "Co-crystallized bromo-itraconazole in NPC1 central tunnel (4.02 A cryo-EM)"),
]

# Six polar C26-substituents on 5alpha-dihydro-25-HC (3GKJ C26-H262 exit vector, 3.212 A, 8.55 A2):
# all preserve 8 crystal stereocenters + 3D-derived (5S,25R), MW < 500, cLogP < 5.0, 0 Lipinski flags, 0 alerts
FRAGMENTS = [
    ("NC(=O)CO", "2-hydroxyacetamido"),
    ("S(=O)(=O)N", "sulfamoyl"),
    ("NS(=O)(=O)N", "sulfamoylamino"),
    ("OS(=O)(=O)N", "sulfamoyloxy"),
    ("NC(=O)CN", "2-aminoacetamido"),
    ("NCC(=O)N", "(2-amino-2-oxoethyl)amino"),
]


def alerts(mol, name):
    params = FilterCatalogParams()
    params.AddCatalog(getattr(params.FilterCatalogs, name))
    return [hit.GetDescription() for hit in FilterCatalog(params).GetMatches(mol)]


def ionization_at_ph(mol, ph: float) -> tuple[float, list[dict], list[str]]:
    """Compute dimorphite-dl class-mean charge with functional-group mono-ionization deduplication for sulfamides and explicit heuristic caveats."""
    hydrogenated = Chem.AddHs(mol)
    charge = float(Chem.GetFormalCharge(mol))
    seen = set()
    seen_sulfonyl_s = set()
    sites = []
    caveats = []
    n_subst_azole = 0
    for site in ProtonationSiteDetector()._detect_all_sites_in_molecule(hydrogenated):
        for pka in site.pkas:
            idx = site.idxs_match[pka.idx_site]
            if idx in seen:
                continue
            seen.add(idx)
            atom = mol.GetAtomWithIdx(idx)
            # Deduplicate per sulfonyl group so a single sulfamide (-NH-SO2-NH2) is at most mono-ionized
            if site.name == "*Sulfonamide":
                s_nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetSymbol() == "S"]
                if s_nbrs:
                    s_idx = s_nbrs[0]
                    if s_idx in seen_sulfonyl_s:
                        caveats.append("Sulfamide deduplicated to mono-ionization per sulfonyl group (avoiding raw double-counting of both N atoms)")
                        continue
                    seen_sulfonyl_s.add(s_idx)
                    caveats.append("Generic *Sulfonamide class-mean pKa 7.92 heuristic (not measured aliphatic sulfamide/sulfamate pKa)")
            if site.name == "Aromatic_nitrogen_unprotonated" and atom.GetSymbol() == "N" and atom.GetDegree() >= 3:
                n_subst_azole += 1
            if site.name == "Amines_primary_secondary_tertiary":
                caveats.append("Shared generic Amines_primary_secondary_tertiary class-mean pKa 8.16 rule")
            basic = atom.GetSymbol() == "N" and "*" not in site.name
            shift = (ph - pka.mean) if basic else (pka.mean - ph)
            fraction = 1.0 / (1.0 + 10.0 ** np.clip(shift, -300, 300))
            charge += (fraction if basic else -fraction) - atom.GetFormalCharge()
            sites.append({
                "atom": idx, "element": atom.GetSymbol(), "rule": site.name,
                "kind": "base" if basic else "acid", "class_mean_pKa": pka.mean,
                "fraction_ionized": round(float(fraction), 6),
            })
    if n_subst_azole > 0:
        caveats.append(
            f"SMARTS summation artifact: sums {len(sites)} weak generic N sites including {n_subst_azole} non-basic degree-3 substituted azole N (not physical azole protonation)"
        )
    # Deduplicate caveat strings preserving order
    caveats = list(dict.fromkeys(caveats))
    return charge, sites, caveats


def descriptors(name, smiles, source, desalt=False, **fields):
    raw = Chem.MolFromSmiles(smiles)
    if raw is None:
        raise ValueError(f"{name} SMILES failed to parse")
    frags = Chem.GetMolFrags(raw, asMols=True)
    if len(frags) > 1:
        if not desalt:
            raise ValueError(f"{name} SMILES is disconnected")
        raw = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    # Round-trip canonicalization before all descriptor calculations
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(raw))
    canon = Chem.MolToSmiles(mol)
    q74, sites74, caveats = ionization_at_ph(mol, 7.4)
    q55, _, _ = ionization_at_ph(mol, 5.5)
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    pains, brenk = [alerts(mol, key) for key in ("PAINS", "BRENK")]
    mw = Descriptors.MolWt(mol)
    clogp = Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    lip_flags = int(mw > 500) + int(clogp > 5) + int(hbd > 5) + int(hba > 10)
    return {
        "compound": name, "source": source, "smiles": canon,
        "MW": mw, "cLogP": clogp,
        "TPSA": rdMolDescriptors.CalcTPSA(mol), "HBD": hbd,
        "HBA": hba, "rotatable_bonds": Lipinski.NumRotatableBonds(mol),
        "fraction_sp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "PAINS": len(pains), "Brenk": len(brenk), "alert_names": " | ".join(pains + brenk),
        "stereocenters": json.dumps(centers), "independent_sites_pH74": json.dumps(sites74),
        "ionization_version": version("dimorphite-dl"),
        "mean_charge_pH74": q74,
        "mean_charge_pH55": q55,
        "delta_charge_lysosomal": q55 - q74,
        "ionization_caveat": "; ".join(caveats),
        "lipinski_mw_over_500": bool(mw > 500),
        "lipinski_clogp_over_5": bool(clogp > 5),
        "lipinski_violations": lip_flags,
        **fields,
    }


def build_5alpha_hc3_template(anchor: str, hydrogen: str):
    """Build 5alpha-dihydro-25-HC directly from 3GKJ crystal coordinates, saturating C5=C6 to trans-A/B 5alpha-H (clears Brenk isolated_alkene) and deriving exact 3D C25 chirality for C26 substitution."""
    ccd_block = gemmi.cif.read(str(fetch(
        "https://files.rcsb.org/ligands/download/HC3.cif", "structures/HC3.cif"
    ))).sole_block()
    atoms = table(ccd_block, "_chem_comp_atom.")
    bonds = table(ccd_block, "_chem_comp_bond.")
    if not any({r["atom_id_1"], r["atom_id_2"]} == {anchor, hydrogen} for r in bonds):
        raise ValueError(f"HC3 has no bond {anchor}-{hydrogen}")

    pdb_block = gemmi.cif.read(str(fetch(
        "https://files.rcsb.org/download/3GKJ.cif.gz", "structures/3GKJ.cif.gz"
    ))).sole_block()
    st = gemmi.make_structure_from_block(pdb_block)
    hc3_res = next(res for ch in st[0] for res in ch if res.name == "HC3")
    obs_xyz = {a.name: np.array([a.pos.x, a.pos.y, a.pos.z], dtype=float) for a in hc3_res if not a.is_hydrogen()}

    heavy = [a for a in atoms if a["type_symbol"].upper() != "H"]
    h_names = [a["atom_id"] for a in heavy]
    rw = Chem.RWMol()
    conf = Chem.Conformer(len(h_names))
    for i, a in enumerate(heavy):
        ra = Chem.Atom(a["type_symbol"].capitalize())
        ra.SetFormalCharge(int(a["charge"]))
        ra.SetProp("ccd_atom", a["atom_id"])
        rw.AddAtom(ra)
        conf.SetAtomPosition(i, [float(v) for v in obs_xyz[a["atom_id"]]])
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    for b in bonds:
        a1, a2 = b["atom_id_1"], b["atom_id_2"]
        if a1 in h_names and a2 in h_names:
            bt = Chem.BondType.SINGLE if {a1, a2} == {"C5", "C6"} else order[b["value_order"]]
            rw.AddBond(h_names.index(a1), h_names.index(a2), bt)
    rw.AddConformer(conf)

    c5_idx = h_names.index("C5")
    c25_idx = h_names.index("C25")
    anchor_idx = h_names.index(anchor)
    # Place explicit 5alpha-H trans to C10->C19 methyl vector, plus a dummy substituent along C25->anchor to assign 3GKJ 3D C25 CIP
    v_up = obs_xyz["C19"] - obs_xyz["C10"]
    v_up = v_up / np.linalg.norm(v_up)
    h5_i = rw.AddAtom(Chem.Atom(1))
    rw.AddBond(c5_idx, h5_i, Chem.BondType.SINGLE)
    rw.GetConformer().SetAtomPosition(h5_i, [float(v) for v in (obs_xyz["C5"] - 1.09 * v_up)])

    dum_i = rw.AddAtom(Chem.Atom(8))
    rw.AddBond(anchor_idx, dum_i, Chem.BondType.SINGLE)
    v_ext = obs_xyz[anchor] - obs_xyz["C25"]
    v_ext = v_ext / np.linalg.norm(v_ext)
    rw.GetConformer().SetAtomPosition(dum_i, [float(v) for v in (obs_xyz[anchor] + 1.43 * v_ext)])

    ref_m = rw.GetMol()
    Chem.SanitizeMol(ref_m)
    Chem.AssignAtomChiralTagsFromStructure(ref_m)
    c25_tag = ref_m.GetAtomWithIdx(c25_idx).GetChiralTag()

    rw0 = Chem.RWMol(ref_m)
    rw0.RemoveAtom(dum_i)
    parent = Chem.RemoveHs(rw0.GetMol())
    Chem.SanitizeMol(parent)
    return parent, anchor_idx, c25_idx, c25_tag


def substitute(parent, anchor_idx, c25_idx, c25_tag, fragment):
    added = Chem.MolFromSmiles(fragment)
    if added is None:
        raise ValueError(fragment)
    edited = Chem.RWMol(Chem.CombineMols(parent, added))
    edited.AddBond(anchor_idx, parent.GetNumAtoms(), Chem.BondType.SINGLE)
    edited.GetAtomWithIdx(c25_idx).SetChiralTag(c25_tag)
    mol = edited.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(mol)


def main():
    rows = []
    for name, cat in CLINICAL:
        slug = name.replace(" ", "%20")
        url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{slug}/property/IsomericSMILES,SMILES/JSON"
        payload = json.loads(fetch(url, f"chemistry/{name}.json").read_text())
        prop = payload["PropertyTable"]["Properties"][0]
        smiles = prop.get("IsomericSMILES") or prop["SMILES"]
        rows.append(descriptors(
            name, smiles, f"https://pubchem.ncbi.nlm.nih.gov/compound/{prop['CID']}",
            desalt=(name == "U18666A"), category=cat, pdb="",
        ))

    for comp_id, pdb_id, cat in CRYSTAL_LIGANDS:
        comp = json.loads(fetch(
            f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}", f"structures/{comp_id}.json"
        ).read_text())
        desc_block = comp["rcsb_chem_comp_descriptor"]
        parent_smiles = desc_block.get("SMILES_stereo") or desc_block["SMILES"]
        rows.append(descriptors(
            comp_id, parent_smiles, f"https://data.rcsb.org/rest/v1/core/chemcomp/{comp_id}",
            category=cat, pdb=pdb_id,
        ))

    rays = pd.read_csv(ROOT / "npc1_pdb_atom_sasa.csv")
    rays_3gkj = rays[
        (rays.record == "ray") & (rays.entry_key == "3GKJ_NTD_HC3")
        & (rays.pass_clear == True) & (rays.bound_sasa_960 > 0)
    ].sort_values("minimum_clearance_A", ascending=False)
    if rays_3gkj.empty:
        raise ValueError("No passing solvent-exposed ray on 3GKJ HC3")

    host = rays_3gkj.iloc[0]
    parent_5a, anchor_idx, c25_idx, c25_tag = build_5alpha_hc3_template(str(host.atom), str(host.hydrogen))
    rows.append(descriptors(
        "5alpha-25-HC", Chem.MolToSmiles(parent_5a),
        "Delta5(6)-saturated 5alpha-cholestane-3beta,25-diol core derived from 3GKJ HC3 (resolves Brenk isolated_alkene; cLogP 6.504 -> 6.584)",
        category="Alert-free saturated parent template", pdb="3GKJ",
        parent_atom=str(host.atom), parent_hydrogen=str(host.hydrogen),
        parent_ray_type=str(host.ray_type),
        parent_min_clearance_A=float(host.minimum_clearance_A),
        parent_bound_sasa_960=float(host.bound_sasa_960),
    ))

    built = []
    for idx_f, (fragment, frag_label) in enumerate(FRAGMENTS, 1):
        product = substitute(parent_5a, anchor_idx, c25_idx, c25_tag, fragment)
        row = descriptors(
            f"NPC1-OPT-{idx_f}", product,
            f"C26-H262 ({host.ray_type}, 3.212 A, 8.55 A2) polar substitution on 5alpha-25-HC (3GKJ 3D-derived 25R)",
            category="Computational substitution", pdb="3GKJ",
            parent_atom=str(host.atom), parent_hydrogen=str(host.hydrogen),
            parent_ray_type=str(host.ray_type),
            parent_min_clearance_A=float(host.minimum_clearance_A),
            parent_bound_sasa_960=float(host.bound_sasa_960),
            fragment=fragment, fragment_name=frag_label,
        )
        if row["PAINS"] or row["Brenk"]:
            raise ValueError(f"Alert triggered on {frag_label}: {row['alert_names']}")
        if "?" in row["stereocenters"]:
            raise ValueError(f"Unassigned stereocenter on {frag_label}: {row['stereocenters']}")
        if row["lipinski_violations"] > 0:
            raise ValueError(f"Lipinski violation on {frag_label}: MW={row['MW']} cLogP={row['cLogP']}")
        mol = Chem.MolFromSmiles(row["smiles"])
        if not mol.HasSubstructMatch(parent_5a, useChirality=True):
            raise ValueError(f"Chiral substructure mismatch on {frag_label}")
        built.append(row)

    rows.extend(built)
    out = pd.DataFrame(rows)
    if out.smiles.duplicated().any():
        raise ValueError("Canonical SMILES are not unique")
    out.to_csv(ROOT / "npc1_compound_candidates.csv", index=False, float_format="%.6g")
    print(f"Selected 3GKJ exit vector: {host.atom}-{host.hydrogen} ({host.ray_type}, clearance {host.minimum_clearance_A:.3f} A, bound_sasa_960 {host.bound_sasa_960:.2f} A2)")
    print(out[[
        "compound", "pdb", "MW", "cLogP", "TPSA", "HBD", "HBA",
        "PAINS", "Brenk", "mean_charge_pH74", "mean_charge_pH55",
        "delta_charge_lysosomal", "lipinski_violations", "alert_names",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
