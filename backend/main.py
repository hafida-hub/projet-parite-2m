import math
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pyspark.ml import PipelineModel
from pyspark.sql import Row, SparkSession

RACINE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def chemin(*p):
    return os.path.join(RACINE, *p)


JOURS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
CLASSES = ["dominante_masculine", "equilibre", "dominante_feminine"]
LIBELLES = {"dominante_masculine": "Dominante masculine (moins de 35 % de parole féminine)",
            "equilibre": "Équilibré (35 à 65 %)",
            "dominante_feminine": "Dominante féminine (plus de 65 %)"}
# Noms des clusters : correspondent à l'ajustement actuel (k=4, seed=42).
# Si tu relances clustering.py, vérifie-les avec /profils.
NOMS_STRUCT = {0: "Brèves à un seul intervenant", 1: "Grands formats / magazines",
               2: "Séquences de soirée, plusieurs intervenants",
               3: "Séquences de mi-journée, plusieurs intervenants"}
NOMS_PARITE = {0: "Séquences 100 % féminines", 1: "Séquences 100 % masculines",
               2: "Séquences mixtes", 3: "Longs formats"}

etat = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    spark = (SparkSession.builder.appName("api-parite-2m").master("local[2]")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.ui.port", "4050")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    full = (spark.read.parquet(chemin("data", "processed", "silver"))
            .join(spark.read.parquet(chemin("data", "processed", "clusters")), "id").cache())
    full.createOrReplaceTempView("chroniques")
    etat["spark"] = spark
    etat["titres"] = {r[0] for r in spark.sql("SELECT DISTINCT titre_groupe FROM chroniques").collect()}
    etat["modeles"] = {
        "reg_A": PipelineModel.load(chemin("models", "reg_A_composition_connue_RandomForest")),
        "clf_A": PipelineModel.load(chemin("models", "clf_A_composition_connue_LogisticRegression")),
        "reg_B": PipelineModel.load(chemin("models", "reg_B1_sans_composition_RandomForest")),
        "clf_B": PipelineModel.load(chemin("models", "clf_B1_sans_composition_RandomForest")),
    }
    yield
    spark.stop()


app = FastAPI(title="API Parité 2M (backend Spark)", lifespan=lifespan)


def sql(requete: str):
    return [r.asDict() for r in etat["spark"].sql(requete).collect()]


@app.get("/health")
def health():
    return {"statut": "ok", "spark": etat["spark"].version}


@app.get("/meta")
def meta():
    return {"titres": sorted(etat["titres"]), "jours": JOURS, "classes": CLASSES}


@app.get("/ingestion")
def ingestion():
    b = etat["spark"].read.parquet(chemin("data", "processed", "bronze"))
    b.createOrReplaceTempView("bronze_live")
    return sql("""SELECT COUNT(*) AS lignes, COUNT(DISTINCT publication) AS jours,
                         MIN(publication) AS debut, MAX(publication) AS fin FROM bronze_live""")[0]


@app.get("/indicateurs")
def indicateurs():
    taux = "ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct"
    return {
        "global": sql(f"""SELECT COUNT(*) AS sequences, COUNT(DISTINCT diffusion_id) AS diffusions,
            ROUND(SUM(duree_parole) / 3600, 1) AS heures_parole, {taux},
            ROUND(100 * SUM(femme) / SUM(nb_intervenants), 1) AS taux_intervenantes_pct,
            ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sequences_sans_femme
            FROM chroniques""")[0],
        "par_titre": sql(f"""SELECT titre_groupe, COUNT(*) AS sequences,
            ROUND(SUM(duree_parole) / 3600, 1) AS heures_parole, {taux},
            ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sans_femme
            FROM chroniques GROUP BY titre_groupe ORDER BY taux_parole_femmes_pct DESC"""),
        "par_jour": sql(f"""SELECT jour_semaine, jour_nom, COUNT(*) AS sequences, {taux}
            FROM chroniques GROUP BY jour_semaine, jour_nom ORDER BY jour_semaine"""),
        "par_creneau": sql(f"""SELECT creneau, COUNT(*) AS sequences, {taux}
            FROM chroniques GROUP BY creneau ORDER BY sequences DESC"""),
        "par_mois": sql(f"""SELECT mois, COUNT(*) AS sequences, {taux}
            FROM chroniques GROUP BY mois ORDER BY mois"""),
    }


def profils_de(col, noms):
    lignes = sql(f"""SELECT {col} AS cluster, COUNT(*) AS n,
        ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct,
        ROUND(AVG(duree_parole), 0) AS duree_moy_s, ROUND(AVG(nb_intervenants), 1) AS interv_moy,
        ROUND(AVG(min_prevue) / 60, 1) AS heure_moy,
        ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_f_pct,
        ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sans_femme
        FROM chroniques GROUP BY {col} ORDER BY {col}""")
    for l in lignes:
        l["profil"] = noms.get(l["cluster"], f"Cluster {l['cluster']}")
    return lignes


@app.get("/profils")
def profils():
    return {"structurel": profils_de("cluster_struct", NOMS_STRUCT),
            "parite": profils_de("cluster_parite", NOMS_PARITE)}


@app.get("/alertes")
def alertes(seuil: float = 30.0, min_sequences: int = 10):
    combos = sql(f"""SELECT titre_groupe, jour_nom, creneau, COUNT(*) AS sequences,
        ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct,
        ROUND(100 * AVG(CASE WHEN classe_parite = 'dominante_masculine' THEN 1 ELSE 0 END), 1) AS pct_dom_masculine,
        ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sans_femme
        FROM chroniques GROUP BY titre_groupe, jour_nom, creneau
        HAVING COUNT(*) >= {int(min_sequences)}
           AND 100 * SUM(duree_femme) / SUM(duree_parole) < {float(seuil)}
        ORDER BY taux_parole_femmes_pct ASC LIMIT 20""")
    diffusions = sql("""SELECT diffusion_id, FIRST(titre) AS titre, FIRST(publication) AS publication,
        COUNT(*) AS nb_sequences, SUM(duree_parole) AS duree_parole_s,
        ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct
        FROM chroniques GROUP BY diffusion_id HAVING COUNT(*) >= 3
        ORDER BY taux_parole_femmes_pct ASC, duree_parole_s DESC LIMIT 10""")
    return {"seuil_pct": seuil, "min_sequences": min_sequences,
            "combinaisons_a_risque": combos, "diffusions_les_moins_paritaires": diffusions}


class Entree(BaseModel):
    titre: str
    heure_prevue: str = Field(pattern=r"^([01]?\d|2[0-3]):[0-5]\d$")
    jour: str
    nb_hommes: int | None = Field(default=None, ge=0, le=60)
    nb_femmes: int | None = Field(default=None, ge=0, le=60)
    nb_intervenants: int | None = Field(default=None, ge=1, le=100)


@app.post("/predire")
def predire(e: Entree):
    if e.jour not in JOURS:
        raise HTTPException(422, f"jour doit être l'un de : {JOURS}")
    titre = e.titre if e.titre in etat["titres"] else "Autres"
    h, m = e.heure_prevue.split(":")
    minutes = int(h) * 60 + int(m)
    creneau = ("matin" if minutes < 720 else "midi" if minutes < 900
               else "apres_midi" if minutes < 1140 else "soiree")
    base = dict(titre_groupe=titre, creneau=creneau, jour_nom=e.jour)
    avertissement = None

    if e.nb_hommes is not None and e.nb_femmes is not None:
        total = e.nb_hommes + e.nb_femmes
        if total == 0:
            raise HTTPException(422, "Il faut au moins un intervenant.")
        mode = "A_composition_connue"
        reg, clf = etat["modeles"]["reg_A"], etat["modeles"]["clf_A"]
        ligne = Row(**base, homme=e.nb_hommes, femme=e.nb_femmes,
                    part_intervenantes=e.nb_femmes / total)
        if e.nb_hommes == 0 or e.nb_femmes == 0:
            avertissement = ("Plateau 100 % masculin ou 100 % féminin : la part de parole "
                             "est alors quasi déterminée (0 % ou 100 %).")
    elif e.nb_intervenants is not None:
        mode = "B1_sans_composition"
        reg, clf = etat["modeles"]["reg_B"], etat["modeles"]["clf_B"]
        ligne = Row(**base, log_nb_interv=math.log1p(e.nb_intervenants))
        if e.nb_intervenants == 1:
            avertissement = ("Un seul intervenant : le résultat dépend de son genre, inconnu ici "
                             "(erreur moyenne d'environ 0,38). Renseigne la composition pour "
                             "une prédiction fiable.")
    else:
        raise HTTPException(422, "Renseigne nb_hommes et nb_femmes (mode A) "
                                 "ou nb_intervenants (mode B).")

    df = etat["spark"].createDataFrame([ligne])
    part = reg.transform(df).select("prediction").first()[0]
    c = clf.transform(df).select("prediction", "probability").first()
    classe = CLASSES[int(c["prediction"])]
    return {
        "mode": mode,
        "creneau": creneau,
        "titre_utilise": titre,
        "part_parole_femmes_predite": round(max(0.0, min(1.0, float(part))), 3),
        "classe": classe,
        "libelle": LIBELLES[classe],
        "probabilites": {CLASSES[i]: round(float(p), 3) for i, p in enumerate(c["probability"])},
        "avertissement": avertissement,
    }
