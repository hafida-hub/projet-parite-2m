from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder.appName("analyse-reg").master("local[*]")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

pred = spark.read.parquet("data/processed/pred_reg").filter("modele = 'RandomForest'")
meta = spark.read.parquet("data/processed/silver").select("id", "nb_intervenants", "homme", "femme")
d = (pred.join(meta, "id")
     .withColumn("err", F.col("prediction") - F.col("reel"))
     .withColumn("tranche", F.when(F.col("nb_intervenants") == 1, "1_intervenant")
                             .when(F.col("nb_intervenants") <= 3, "2-3_intervenants")
                             .otherwise("4+_intervenants")))

print("=== Erreur du Random Forest selon le nombre d'intervenants (test) ===")
d.groupBy("scenario", "tranche").agg(
    F.count("*").alias("n"),
    F.round(F.sqrt(F.avg(F.col("err") ** 2)), 3).alias("rmse"),
    F.round(F.avg(F.abs("err")), 3).alias("mae"),
    F.round(F.avg("reel"), 2).alias("part_f_moy_reelle")
).orderBy("scenario", "tranche").show(truncate=False)

print("=== Scénario A : séquences mixtes (au moins 1 homme ET 1 femme) vs mécaniques ===")
(d.filter("scenario = 'A_composition_connue'")
  .withColumn("type", F.when((F.col("homme") > 0) & (F.col("femme") > 0), "mixte")
                       .otherwise("mecanique_0_ou_1"))
  .groupBy("type").agg(F.count("*").alias("n"),
                       F.round(F.sqrt(F.avg(F.col("err") ** 2)), 3).alias("rmse"),
                       F.round(F.avg(F.abs("err")), 3).alias("mae")).show(truncate=False))
spark.stop()
