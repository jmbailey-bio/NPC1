# Niemann-Pick disease type C (`NPC1`) translational pharmacology

Passed internal AI review (2026-12-07).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24946398.svg)](https://doi.org/10.5281/zenodo.24946398)
[![Source and artifact checks](https://github.com/jmbailey-bio/NPC1/actions/workflows/verify.yml/badge.svg)](https://github.com/jmbailey-bio/NPC1/actions/workflows/verify.yml)

This preprint integrates published clinical estimands in Niemann-Pick disease type C (NPC) with four primary public-data audits: direct target-level Open Targets 26.09 associations (zero pagination loss across all 24 pre-nominated Ensembl IDs) and UniProt-verified ClinVar alleles across 24 sterol-trafficking and lysosomal genes (582 `NPC1` alleles—202 missense, 373 truncating, 7 in-frame deletions—mapped onto `O15118` structural domains, plus 118 `LAMP2` alleles via adaptive <=50-ID chunks); three 2024–2026 human GEO functional genomics cohorts (`GSE351603` GM18436 patient fibroblast fingolimod RNA-seq with coupled and zero-leakage decoupled hold-one-NPC-replicate-out polarity, `GSE328484` K562 hCRISPRi-v2 `sgNPC1` vs `sgNT` LLOMe lysosomal-damage screen, and `GSE185644` iNSC HDAC-inhibitor descriptive audit); biological-assembly 960-point SASA analysis across 13 human `NPC1`/`NPC2` structures (18 evaluations including late-2026 `PDB 37LU`/`37LV`, coordinate-completeness-matched central-tunnel controls across 1,158 shared residues, `PDB 6UOX` bromo-itraconazole tunnel overlap, and Domain C competition against `PDB 9NPR`/`9DZ2` filovirus glycoproteins); and dual-pH (`pH 7.4` vs `pH 5.5`) `dimorphite-dl` 2.1.0 ionization audit plus six stereodefined `(5S,25R)`, alert-free, Lipinski-compliant `5alpha-25-HC` polar substitutions along the `PDB 3GKJ` `C26-H262` exit vector. The six `NPC1-OPT` analogs are untested computational graph edits, not docked poses or assayed binders. The OpenFDA probe on 7 December 2026 returned HTTP 429 (`OVER_RATE_LIMIT`, `Retry-After` 30,065 seconds), archived in `openfda_rate_limit_status.json`; this archive contains no FAERS report counts.

[Read the manuscript](NPC1_Translational_Pharmacology_Preprint.pdf) or [inspect its Markdown source](NPC1_Translational_Pharmacology_Preprint.md). Zenodo DOI: [10.5281/zenodo.24946398](https://doi.org/10.5281/zenodo.24946398). Code archive: [jmbailey-bio/NPC1](https://github.com/jmbailey-bio/NPC1).

## Reproduce the analyses

From this directory, use Python 3.12, `uv`, `curl`, and a local installation of Chrome or Chromium. Analysis scripts cache public primary responses under `.cache/`. Figures read the tracked CSV tables directly. Set `CHROME_BIN` if Chrome is not on the default path, and set `OPENFDA_API_KEY` if the unauthenticated OpenFDA quota is exhausted.

```sh
uv run --python 3.12 clinical_sources.py
uv run --python 3.12 geo_npc1_genomics_audit.py
uv run --python 3.12 faers_npc1_analysis.py --self-test
uv run --python 3.12 faers_npc1_analysis.py
uv run --python 3.12 pdb_npc1_structure_sasa.py
uv run --python 3.12 validate_npc1_compounds_rdkit.py
uv run --python 3.12 make_npc1_figures.py
uv run --python 3.12 build_pdf.py
```

Dependencies are declared in `pyproject.toml` (pinning `dimorphite-dl==2.1.0`; `uv.lock` is gitignored). `primary.py` is the shared atomic download helper. `faers_npc1_analysis.py --self-test` verifies all 12 offline OpenFDA client branches.

## Analysis tables

| Files | Contents |
| --- | --- |
| [Literature](npc1_primary_literature.csv) | PubMed identifiers, DOIs, volume/issue metadata, exact publication/online dates (PubMed XML + Crossref backfill), and 8 verified ClinicalTrials.gov records for 28 primary papers |
| [Genetics](npc1_genetic_variants.csv) · [Samples](geo_npc1_samples.csv) · [Contrasts](geo_npc1_contrasts.csv) · [Genes](geo_npc1_genes.csv) · [Headline](geo_npc1_headline.csv) | Open Targets 26.09 direct target-level scores (`enableIndirect: false`, zero pagination loss), UniProt-verified ClinVar alleles with `consequence_class` (582 `NPC1`, 54 `NPC2`, 311 `GBA1`, 118 `LAMP2`), sample provenance across 3 GEO cohorts, contrast denominators (including decoupled GSE351603 polarity and GSE328484 replicate correlations and genome-wide MW BH-FDR), and panel/LASER-ESCRT headline summaries |
| [Full functional genomics results](geo_npc1_audit_results.csv) | Full-matrix contrasts for `GSE351603`, `GSE328484`, and `GSE185644` indexed by `contrast_id` and `gene_ix` (20.99 MB, zero dropped tested genes) |
| [FAERS script](faers_npc1_analysis.py) · [Rate-limit log](openfda_rate_limit_status.json) | 12-branch OpenFDA client, deduplication, NPC therapy/fingolimod comparators, and live HTTP 429 snapshot |
| [Structure summary](npc1_pdb_sasa_summary.csv) · [Atoms and rays](npc1_pdb_atom_sasa.csv) · [Pocket residues](npc1_pdb_pocket_residues.csv) | Biological-assembly 960- and 160-point SASA across 13 human `NPC1`/`NPC2` PDB entries (18 evaluations including coordinate-matched tunnel and interface controls), Kabsch SSD/gate shifts, Domain C competition, and C–H/X–H exit-vector clearance |
| [Compounds](npc1_compound_candidates.csv) | Canonical SMILES, RDKit descriptors, PAINS/Brenk alerts, `(5S,25R)` stereochemistry, and `dimorphite-dl` 2.1.0 dual-pH (pH 7.4 and pH 5.5) ionization states with explicit SMARTS caveats and sulfamide mono-ionization deduplication |
| [Figure 1](figures/figure1_associations.png) · [Figure 2](figures/figure2_transcriptomics.png) · [Figure 3](figures/figure3_structures.png) · [Figure 4](figures/figure4_chemistry.png) | Sequential 300-DPI publication figures rendered directly from tracked CSVs |

Blank inference cells indicate zero-variance or unreplicated (`n = 1`) contrasts. Filter `npc1_pdb_atom_sasa.csv` to `record=atom` before summing areas; rows marked `ray` are geometric clearance checks.

Jacob M. Bailey · Independent Researcher · ORCID 0009-0000-6433-5772
