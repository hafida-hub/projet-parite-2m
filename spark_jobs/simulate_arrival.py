import argparse, glob, os, shutil, time

p = argparse.ArgumentParser()
p.add_argument("--delay", type=float, default=3, help="secondes entre deux lots")
args = p.parse_args()

SRC, DST, TMP = "data/lots", "data/stream_input", "data/.tmp_lots"
os.makedirs(DST, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

fichiers = sorted(glob.glob(f"{SRC}/lot_*.csv"))
for i, f in enumerate(fichiers, 1):
    nom = os.path.basename(f)
    shutil.copy(f, f"{TMP}/{nom}")
    os.replace(f"{TMP}/{nom}", f"{DST}/{nom}")  # dépôt atomique : Spark ne lit jamais un fichier à moitié écrit
    print(f"[{i}/{len(fichiers)}] déposé : {nom}", flush=True)
    time.sleep(args.delay)

print("Fin de l'envoi.")
