import os
import pandas as pd

SRC = "data/raw/chroniques_2m_utf8.csv"
OUT = "data/lots"
NOMS = ["id", "titre_support", "titre", "programme_id", "diffusion_id",
        "diff_heure_prevue", "publication", "sur_titre", "sur_original",
        "trad_fr", "heure_diffusion", "homme", "femme",
        "duree_homme", "duree_femme", "duree", "identifiant_2m"]

os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(SRC, sep=";", dtype=str, header=0, names=NOMS, encoding="utf-8")
df = df.drop(columns=["sur_original"])
df = df.sort_values(["publication", "heure_diffusion"])

n = 0
for jour, g in df.groupby("publication"):
    g.to_csv(f"{OUT}/lot_{jour}.csv", sep=";", index=False)
    n += 1

print(f"{n} lots créés dans {OUT}, {len(df)} lignes au total")
