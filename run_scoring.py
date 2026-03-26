import os
import torch
import pandas as pd
from utils.model import getModel
from utils.dataset import build_data
from utils.tool import getConfig, extractPDB, Embed

PDB_DIR  = "pdbs"
EDGE_CSV = "cleaned_edge.csv"
OUT_CSV  = "ppi_scores.csv"
DEVICE   = "cpu"

# Load model ONCE
print("Loading model...")
device = torch.device(DEVICE)
embedder = Embed("Rostlab/prot_t5_xl_uniref50", device)
cfg = getConfig("config/default.yaml")
cfg["basic"]["num_features"] = embedder.featureLen
model = getModel(cfg, ckpt="checkpoint/SpatialPPIv2_ProtT5.ckpt").to(device)
model.eval()
print("Model loaded. Starting scoring...")

edge_df = pd.read_csv(EDGE_CSV)

if os.path.exists(OUT_CSV):
    done_df = pd.read_csv(OUT_CSV)
    done_pairs = set(zip(done_df["source"], done_df["target"]))
    results = done_df.to_dict("records")
    print("Resuming: " + str(len(done_pairs)) + " done, " + str(len(edge_df) - len(done_pairs)) + " remaining")
else:
    done_pairs = set()
    results = []

total = len(edge_df)
for i, row in edge_df.iterrows():
    bait = row["source"]
    prey = row["target"]
    if (bait, prey) in done_pairs:
        continue
    bait_pdb = os.path.join(PDB_DIR, bait + ".pdb")
    prey_pdb = os.path.join(PDB_DIR, prey + ".pdb")
    if not os.path.exists(bait_pdb):
        print("[" + str(i+1) + "/" + str(total) + "] [MISSING] " + bait + ".pdb")
        results.append({**row, "spatial_score": None, "status": "missing_bait_pdb"})
    elif not os.path.exists(prey_pdb):
        print("[" + str(i+1) + "/" + str(total) + "] [MISSING] " + prey + ".pdb")
        results.append({**row, "spatial_score": None, "status": "missing_prey_pdb"})
    else:
        try:
            seq_a, coord_a = extractPDB(bait_pdb, "first")
            seq_b, coord_b = extractPDB(prey_pdb, "first")
            input_data = build_data(
                node_feature=torch.cat([embedder.encode(i) for i in [seq_a, seq_b]]),
                coords=[coord_a, coord_b],
            ).to(device)
            with torch.no_grad():
                score = model(input_data).cpu().tolist()[0]
            print("[" + str(i+1) + "/" + str(total) + "] " + bait + " x " + prey + " -> " + str(round(score, 4)))
            results.append({**row, "spatial_score": score, "status": "ok"})
        except Exception as e:
            print("[" + str(i+1) + "/" + str(total) + "] [ERROR] " + bait + " x " + prey + " - " + str(e))
            results.append({**row, "spatial_score": None, "status": "error: " + str(e)})
    pd.DataFrame(results).to_csv(OUT_CSV, index=False)

done = len([r for r in results if r.get("status") == "ok"])
print("Done. " + str(done) + "/" + str(total) + " scored. Saved to " + OUT_CSV)