from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder.appName("preprocessing-2m").master("local[*]")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

# ---------- 1. BRONZE -> SILVER ----------
bronze = spark.read.parquet("data/processed/bronze").dropDuplicates(["id"])
bronze.createOrReplaceTempView("bronze")
print("Lignes bronze :", bronze.count())

silver = spark.sql("""
WITH base AS (
    SELECT id, diffusion_id, programme_id, identifiant_2m, titre, publication,
           homme, femme, duree_homme, duree_femme,
           duree_homme + duree_femme AS duree_parole,
           CAST(split(diff_heure_prevue, ':')[0] AS INT) * 60
             + CAST(split(diff_heure_prevue, ':')[1] AS INT) AS min_prevue,
           CAST(split(heure_diffusion, ':')[0] AS INT) * 60
             + CAST(split(heure_diffusion, ':')[1] AS INT) AS min_reelle
    FROM bronze
    WHERE duree_homme + duree_femme > 0 AND homme + femme > 0
),
freq AS (
    SELECT titre, COUNT(*) AS n_titre FROM base GROUP BY titre
),
corrige AS (
    SELECT b.*, f.n_titre,
           CASE WHEN b.min_reelle - b.min_prevue < -45 THEN 1 ELSE 0 END AS fuseau_corrige,
           ((dayofweek(b.publication) + 5) % 7) + 1 AS jour_semaine
    FROM base b JOIN freq f ON b.titre = f.titre
)
SELECT id, diffusion_id, programme_id, identifiant_2m, publication,
       date_format(publication, 'yyyy-MM') AS mois,
       titre,
       CASE WHEN n_titre >= 25 THEN titre ELSE 'Autres' END AS titre_groupe,
       jour_semaine,
       elt(jour_semaine, 'Lundi','Mardi','Mercredi','Jeudi','Vendredi','Samedi','Dimanche') AS jour_nom,
       CASE WHEN jour_semaine >= 6 THEN 1 ELSE 0 END AS weekend,
       min_prevue,
       CASE WHEN min_prevue < 720  THEN 'matin'
            WHEN min_prevue < 900  THEN 'midi'
            WHEN min_prevue < 1140 THEN 'apres_midi'
            ELSE 'soiree' END AS creneau,
       homme, femme, homme + femme AS nb_intervenants,
       duree_homme, duree_femme, duree_parole,
       LN(1 + duree_parole) AS log_duree,
       duree_femme / duree_parole AS part_femmes,
       femme / (homme + femme)   AS part_intervenantes,
       fuseau_corrige,
       min_reelle + 60 * fuseau_corrige - min_prevue AS retard_min,
       CASE WHEN ABS(min_reelle + 60 * fuseau_corrige - min_prevue) > 180
            THEN 1 ELSE 0 END AS retard_aberrant
FROM corrige
""")

silver = (silver
    .withColumn("classe_parite",
                F.when(F.col("part_femmes") < 0.35, "dominante_masculine")
                 .when(F.col("part_femmes") <= 0.65, "equilibre")
                 .otherwise("dominante_feminine"))
    # split train/test PAR DIFFUSION : une diffusion n'est jamais à la fois dans train et test
    .withColumn("split", F.when(F.expr("pmod(hash(diffusion_id), 5) = 0"), "test")
                          .otherwise("train")))

silver.write.mode("overwrite").parquet("data/processed/silver")
silver = spark.read.parquet("data/processed/silver").cache()
silver.createOrReplaceTempView("chroniques")

# ---------- 2. CONTRÔLES QUALITÉ ----------
print("\n=== Contrôles qualité ===")
print("Lignes silver :", silver.count())
print("Lignes avec correction de fuseau :", silver.filter("fuseau_corrige = 1").count())
print("Retards aberrants (> 3 h) :", silver.filter("retard_aberrant = 1").count())
silver.filter("retard_aberrant = 1").select("id", "titre", "publication", "min_prevue", "retard_min").show(truncate=False)
silver.select("retard_min").describe().show()
silver.groupBy("split").agg(F.count("*").alias("sequences"),
                            F.countDistinct("diffusion_id").alias("diffusions")).show()
chevauch = (silver.filter("split='train'").select("diffusion_id")
            .intersect(silver.filter("split='test'").select("diffusion_id")).count())
print("Diffusions présentes dans train ET test (doit être 0) :", chevauch)
silver.groupBy("split", "classe_parite").count().orderBy("split", "classe_parite").show()

# ---------- 3. REQUÊTES SPARK SQL (agrégations) ----------
def run(nom, titre, sql):
    print(f"\n=== {nom} : {titre} ===")
    df = spark.sql(sql)
    df.show(30, truncate=False)
    df.write.mode("overwrite").parquet(f"data/processed/agg/{nom}")

run("q1_global", "Vue d'ensemble", """
SELECT COUNT(*) AS sequences,
       COUNT(DISTINCT diffusion_id) AS diffusions,
       ROUND(SUM(duree_parole) / 3600, 1) AS heures_parole,
       ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct,
       ROUND(100 * SUM(femme) / SUM(nb_intervenants), 1) AS taux_intervenantes_pct,
       ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sequences_sans_femme
FROM chroniques
""")

run("q2_par_titre", "Parité et volume d'antenne par émission", """
SELECT titre_groupe,
       COUNT(*) AS sequences,
       ROUND(SUM(duree_parole) / 3600, 1) AS heures_parole,
       ROUND(AVG(duree_parole), 0) AS duree_moy_s,
       ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct,
       ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sans_femme
FROM chroniques
GROUP BY titre_groupe
ORDER BY sequences DESC
""")

run("q3_par_jour", "Parité par jour de la semaine", """
SELECT jour_semaine, jour_nom, COUNT(*) AS sequences,
       ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct,
       ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sans_femme
FROM chroniques
GROUP BY jour_semaine, jour_nom
ORDER BY jour_semaine
""")

run("q4_par_creneau", "Parité par créneau horaire", """
SELECT creneau, COUNT(*) AS sequences,
       ROUND(SUM(duree_parole) / 3600, 1) AS heures_parole,
       ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct
FROM chroniques
GROUP BY creneau
ORDER BY sequences DESC
""")

run("q5_par_mois", "Évolution janvier / février", """
SELECT mois, COUNT(*) AS sequences,
       ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct,
       ROUND(100 * SUM(femme) / SUM(nb_intervenants), 1) AS taux_intervenantes_pct
FROM chroniques
GROUP BY mois
ORDER BY mois
""")

run("q6_diffusions", "Niveau diffusion (agrégation des séquences)", """
SELECT diffusion_id, FIRST(titre) AS titre, FIRST(publication) AS publication,
       COUNT(*) AS nb_sequences, SUM(nb_intervenants) AS nb_intervenants,
       SUM(duree_parole) AS duree_parole_s,
       ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct
FROM chroniques
GROUP BY diffusion_id
""")
spark.read.parquet("data/processed/agg/q6_diffusions").createOrReplaceTempView("diffusions")

run("q6b_diffusions_desequilibrees", "10 diffusions (>= 3 séquences) les moins paritaires", """
SELECT * FROM diffusions
WHERE nb_sequences >= 3
ORDER BY taux_parole_femmes_pct ASC, duree_parole_s DESC
LIMIT 10
""")

run("q7_retards", "Retards de diffusion par émission (aberrants exclus)", """
SELECT titre_groupe, COUNT(*) AS sequences,
       ROUND(AVG(retard_min), 1) AS retard_moyen_min,
       percentile_approx(retard_min, 0.5) AS retard_median_min,
       ROUND(100 * AVG(CASE WHEN retard_min > 10 THEN 1 ELSE 0 END), 1) AS pct_retard_sup_10min,
       ROUND(100 * AVG(fuseau_corrige), 1) AS pct_fuseau_corrige
FROM chroniques
WHERE retard_aberrant = 0
GROUP BY titre_groupe
ORDER BY retard_moyen_min DESC
""")

run("q8_classement", "Classement des émissions par taux de parole des femmes (fenêtre)", """
SELECT titre_groupe, sequences, taux_parole_femmes_pct,
       RANK() OVER (ORDER BY taux_parole_femmes_pct DESC) AS rang
FROM (SELECT titre_groupe, COUNT(*) AS sequences,
             ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_femmes_pct
      FROM chroniques GROUP BY titre_groupe HAVING COUNT(*) >= 30)
ORDER BY rang
""")

run("q9_classes_par_titre", "Répartition des classes de parité par émission", """
SELECT titre_groupe,
       SUM(CASE WHEN classe_parite = 'dominante_masculine' THEN 1 ELSE 0 END) AS dom_masculine,
       SUM(CASE WHEN classe_parite = 'equilibre' THEN 1 ELSE 0 END) AS equilibre,
       SUM(CASE WHEN classe_parite = 'dominante_feminine' THEN 1 ELSE 0 END) AS dom_feminine
FROM chroniques
GROUP BY titre_groupe
ORDER BY dom_masculine + equilibre + dom_feminine DESC
""")

spark.stop()
