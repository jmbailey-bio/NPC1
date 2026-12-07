"""Local, atomic snapshots of public primary-source responses."""
from pathlib import Path
import json
import os
import subprocess
import tempfile
import time
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
EUTIL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def fetch(url, name, post=None):
    f = CACHE / name
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() or f.stat().st_size == 0:
        with tempfile.NamedTemporaryFile(dir=f.parent, delete=False) as tmp:
            path = Path(tmp.name)
        try:
            if url.startswith(EUTIL) or "pubchem.ncbi.nlm.nih.gov" in url:
                time.sleep(0.45)
            args = [
                "curl", "-fsSL", "--http1.1", "--connect-timeout", "20", "--max-time", "300",
                "--retry", "5", "--retry-delay", "2", "--retry-all-errors",
            ]
            if post is not None:
                args += ["-H", "Content-Type: application/json", "--data-binary", json.dumps(post)]
            subprocess.run([*args, url, "-o", str(path)], check=True)
            os.replace(path, f)
        finally:
            path.unlink(missing_ok=True)
    return f


def eutil(endpoint, name, **params):
    return fetch(EUTIL + endpoint + ".fcgi?" + urlencode(params), name)


def esearch(db, term, name, limit=500):
    data = json.loads(eutil("esearch", name, db=db, term=term, retmode="json", retmax=limit).read_text())["esearchresult"]
    if data.get("errorlist") or data.get("error"):
        raise ValueError(data)
    return data["idlist"]


def table(block, category):
    cols = block.get_mmcif_category(category)
    if not cols:
        return []
    return [dict(zip(cols, row)) for row in zip(*cols.values())]


def uniprot_sequence(accession: str) -> str:
    """Fetch canonical UniProtKB sequence via EMBL-EBI Proteins API (with rest.uniprot.org fallback)."""
    try:
        data = json.loads(fetch(
            f"https://www.ebi.ac.uk/proteins/api/proteins/{accession}.json",
            f"uniprot/{accession}_ebi.json",
        ).read_text())
        return data["sequence"]["sequence"]
    except Exception:
        data = json.loads(fetch(
            f"https://rest.uniprot.org/uniprotkb/{accession}.json",
            f"uniprot/{accession}.json",
        ).read_text())
        return data["sequence"]["value"]
