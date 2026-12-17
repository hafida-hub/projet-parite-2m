from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder.appName("explore2-2m").master("local[*]")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

NOMS = ["id", "titre_support", "titre", "programme_id", "diffusion_id",
        "diff_heure_prevue", "publication", "sur_titre", "sur_original",
        "trad_fr", "heure_diffusion", "homme", "femme",
        "duree_homme", "duree_femme", "duree", "identifiant_2m"]

df = (spark.read.option("header", True).option("sep", ";")
      .option("encoding", "UTF-8").csv("data/raw/chroniques_2m_utf8.csv")  # tout en texte
      .toDF(*NOMS).drop("sur_original", "trad_fr"))

for c in ["homme", "femme", "duree_homme", "duree_femme", "duree"]:
    df = df.withColumn(c, F.col(c).cast("int"))

def minutes(c):
    t = F.split(F.col(c), ":")
    return t[0].cast("int") * 60 + t[1].cast("int")

df = (df.withColumn("ecart_min", minutes("heure_diffusion") - minutes("diff_heure_prevue"))
        .withColumn("part_femmes", F.col("duree_femme") / F.col("duree")))

print("=== 1. Les 83 lignes incohérentes (duree != duree_homme + duree_femme) ===")
inc = df.filter(F.col("duree_homme") + F.col("duree_femme") != F.col("duree"))
inc.select("titre", "homme", "femme", "duree_homme", "duree_femme", "duree",
           (F.col("duree") - F.col("duree_homme") - F.col("duree_femme")).alias("diff")) \
   .show(15, truncate=False)
inc.groupBy("titre").count().orderBy(F.desc("count")).show(10, truncate=False)

print("=== 2. Répartition de la part de parole des femmes ===")
df.select(F.when(F.col("part_femmes") == 0, "0 : aucune parole femme")
           .when(F.col("part_femmes") < 0.35, "]0 ; 35%[")
           .when(F.col("part_femmes") <= 0.65, "[35% ; 65%]")
           .when(F.col("part_femmes") < 1, "]65% ; 100%[")
           .otherwise("100 : que des femmes").alias("tranche")) \
  .groupBy("tranche").count().orderBy("tranche").show(truncate=False)

print("=== 3. Taille des diffusions ===")
print("diffusion_id distincts :", df.select("diffusion_id").distinct().count())
df.groupBy("diffusion_id").count().select(
    F.min("count").alias("min"), F.avg("count").alias("moy"), F.max("count").alias("max")).show()

print("=== 4. Décalages horaires : valeurs < -45 min par titre ===")
df.filter(F.col("ecart_min") < -45).groupBy("titre", "ecart_min").count() \
  .orderBy(F.desc("count")).show(15, truncate=False)

print("=== 5. Liste complète des titres (effectifs) ===")
df.groupBy("titre").agg(F.count("*").alias("n"),
                        F.round(F.avg("part_femmes"), 2).alias("part_f_moy"),
                        F.round(F.avg("duree"), 0).alias("duree_moy")) \
  .orderBy(F.desc("n")).show(40, truncate=False)

spark.stop()
