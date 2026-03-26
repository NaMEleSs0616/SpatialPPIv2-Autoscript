# =============================================================================
# PDB Downloader — RCSB first, AlphaFold fallback
# Input  : cleaned_node.csv (name, type)
# Output : /pdbs/<GENE>.pdb for each protein
# =============================================================================

import os
import time
import requests
import pandas as pd

PDB_DIR = "pdbs"
os.makedirs(PDB_DIR, exist_ok=True)

node_df = pd.read_csv("cleaned_node.csv")
manifest = pd.read_csv("pdb_manifest.csv")
failed = manifest[manifest["status"] == "failed"]["gene"].tolist()
proteins = failed  # only retry these

# ── Helpers ──────────────────────────────────────────────────────────────────

def gene_to_pdb_id(gene_name):
    """Query RCSB search API to find a PDB ID from a gene name."""
    url = "https://search.rcsb.org/rcsbsearch/v2/query"
    query = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_gene_name.value",
                "operator": "exact_match",
                "value": gene_name
            }
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 1}}
    }
    try:
        r = requests.post(url, json=query, timeout=10)
        results = r.json().get("result_set", [])
        if results:
            return results[0]["identifier"]
    except Exception:
        pass
    return None


def download_rcsb(pdb_id, out_path):
    """Download a PDB file from RCSB."""
    url = f"https://files.rcsb.org/download/{pdb_id}.pdb"
    r = requests.get(url, timeout=15)
    if r.status_code == 200:
        with open(out_path, "w") as f:
            f.write(r.text)
        return True
    return False


def gene_to_uniprot(gene_name):
    """Map gene name to UniProt accession — tries reviewed entries first."""
    for query in [
        f"gene_exact:{gene_name} AND organism_id:9606 AND reviewed:true",
        f"gene_exact:{gene_name} AND organism_id:9606",
        f"gene:{gene_name} AND organism_id:9606 AND reviewed:true",
    ]:
        url = (
            f"https://rest.uniprot.org/uniprotkb/search"
            f"?query={query}&fields=accession&format=tsv&size=1"
        )
        try:
            r = requests.get(url, timeout=10)
            lines = r.text.strip().split("\n")
            if len(lines) > 1:
                return lines[1].strip()
        except Exception:
            pass
    return None


def download_alphafold(uniprot_id, out_path):
    """Download predicted structure from AlphaFold DB, using latest version."""
    # First check the API for the current latest version
    try:
        api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"
        r = requests.get(api_url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            version = data[0].get("latestVersion", 4)
        else:
            version = 4  # fallback guess
    except Exception:
        version = 4

    url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot_id}-F1-model_v{version}.pdb"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            with open(out_path, "w") as f:
                f.write(r.text)
            return True
    except Exception:
        pass
    return False

def safe_get(url, retries=3, **kwargs):
    for i in range(retries):
        try:
            r = requests.get(url, **kwargs)
            if r.status_code == 200:
                return r
        except Exception:
            time.sleep(1)
    return None

# ── Main download loop ────────────────────────────────────────────────────────

results = []

for gene in proteins:
    out_path = os.path.join(PDB_DIR, f"{gene}.pdb")

    if os.path.exists(out_path):
        print(f"[SKIP]    {gene} — already downloaded")
        results.append({"gene": gene, "source": "cached", "status": "ok"})
        continue

    # Try RCSB first
    pdb_id = gene_to_pdb_id(gene)
    if pdb_id and download_rcsb(pdb_id, out_path):
        print(f"[RCSB]    {gene} → {pdb_id}")
        results.append({"gene": gene, "source": "RCSB", "pdb_id": pdb_id, "status": "ok"})
        time.sleep(0.3)
        continue

    # Fallback to AlphaFold
    uniprot_id = gene_to_uniprot(gene)
    if uniprot_id and download_alphafold(uniprot_id, out_path):
        print(f"[AlphaFold] {gene} → {uniprot_id}")
        results.append({"gene": gene, "source": "AlphaFold", "uniprot_id": uniprot_id, "status": "ok"})
        time.sleep(0.3)
        continue

    # Failed
    print(f"[FAILED]  {gene} — not found on RCSB or AlphaFold")
    results.append({"gene": gene, "source": "none", "status": "failed"})

# Save download manifest
manifest = pd.DataFrame(results)
manifest.to_csv("pdb_manifest.csv", index=False)
print(f"\nDone. {len(manifest[manifest.status == 'ok'])} / {len(proteins)} downloaded.")