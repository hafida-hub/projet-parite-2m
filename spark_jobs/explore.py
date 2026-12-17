from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (SparkSession.builder
         .appName("explore-2m")
         .master("local[*]")
         .config("spark.ui.showConsoleProgress", "false")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

NOMS = ["id", "titre_support", "titre", "programme_id", "diffusion_id",
        "diff_heure_prevue", "publication", "sur_titre", "sur_original",
        "trad_fr", "heure_diffusion", "homme", "femme",
        "duree_homme", "duree_femme", "duree", "identifiant_2m"]

df = (spark.read
      .option("header", True)
      .option("sep", ";")
      .option("encoding", "UTF-8")
      .option("inferSchema", True)
      .csv("data/raw/chroniques_2m_utf8.csv")
      .toDF(*NOMS)          # renomme les 17 colonnes
      .drop("sur_original"))  # corrompue, inutilisable

print("=== Nombre de lignes ===")
print(df.count())

print("\n=== Schéma ===")
df.printSchema()

print("\n=== Aperçu ===")
df.show(10, truncate=False)

print("\n=== Statistiques numériques ===")
df.select("homme", "femme", "duree_homme", "duree_femme", "duree").describe().show()

print("\n=== Valeurs nulles / vides par colonne ===")
df.select([F.sum((F.col(c).isNull() | (F.trim(F.col(c).cast("string")) == "")).cast("int")).alias(c)
           for c in df.columns]).show(truncate=False)

print("\n=== Doublons sur id ===")
print(df.count() - df.dropDuplicates(["id"]).count())

print("\n=== Titres (top 20) ===")
df.groupBy("titre").count().orderBy(F.desc("count")).show(20, truncate=False)

print("\n=== Période couverte ===")
df.select(F.min("publication").alias("debut"), F.max("publication").alias("fin")).show()

print("\n=== Contrôle : duree_homme + duree_femme = duree ? ===")
df.select(
    F.sum((F.col("duree_homme") + F.col("duree_femme") == F.col("duree")).cast("int")).alias("coherent"),
    F.sum((F.col("duree_homme") + F.col("duree_femme") != F.col("duree")).cast("int")).alias("incoherent")
).show()

print("\n=== Intervenants et durées à zéro ===")
df.select(
    F.sum(((F.col("homme") == 0) & (F.col("femme") == 0)).cast("int")).alias("aucun_intervenant"),
    F.sum((F.col("femme") == 0).cast("int")).alias("sans_femme"),
    F.sum((F.col("homme") == 0).cast("int")).alias("sans_homme"),
    F.sum((F.col("duree") == 0).cast("int")).alias("duree_zero")
).show()

print("\n=== Écart heure réelle - heure prévue (en minutes) ===")
ecart = (F.unix_timestamp("heure_diffusion", "HH:mm:ss")
         - F.unix_timestamp("diff_heure_prevue", "HH:mm:ss")) / 60
df.withColumn("ecart_min", ecart).groupBy("ecart_min").count() \
  .orderBy(F.desc("count")).show(15)

print("\n=== Part de parole des femmes (hors duree = 0) ===")
df.filter(F.col("duree") > 0) \
  .select((F.col("duree_femme") / F.col("duree")).alias("part_femmes")) \
  .describe().show()

spark.stop()

