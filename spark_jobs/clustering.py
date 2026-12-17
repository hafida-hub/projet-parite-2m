import argparse
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

p = argparse.ArgumentParser()
p.add_argument("--k-struct", type=int, default=0)
p.add_argument("--k-parite", type=int, default=0)
args = p.parse_args()

spark = (SparkSession.builder.appName("clustering-2m").master("local[*]")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = (spark.read.parquet("data/processed/silver")
      .withColumn("log_nb_interv", F.log1p("nb_intervenants"))
      .withColumn("heure", F.col("min_prevue") / 60.0))
train = df.filter("split = 'train'").cache()
test = df.filter("split = 'test'").cache()

VARIANTES = {
    "struct": ["log_duree", "log_nb_interv", "heure"],
    "parite": ["part_femmes", "part_intervenantes", "log_duree", "log_nb_interv"],
}

def pipeline(cols, k):
    return Pipeline(stages=[
        VectorAssembler(inputCols=cols, outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True),
        KMeans(k=k, seed=42, maxIter=50, featuresCol="features", predictionCol="cluster"),
    ])

ev = ClusteringEvaluator(featuresCol="features", predictionCol="cluster",
                         metricName="silhouette", distanceMeasure="squaredEuclidean")

def scan(nom, cols):
    print(f"\n=== Choix de k : variante '{nom}' ({', '.join(cols)}) ===")
    print(" k | coût (coude) | silhouette train | silhouette test")
    for k in range(2, 9):
        m = pipeline(cols, k).fit(train)
        cout = m.stages[-1].summary.trainingCost
        print(f"{k:2d} | {cout:12.1f} | {ev.evaluate(m.transform(train)):16.3f} | "
              f"{ev.evaluate(m.transform(test)):15.3f}")

if not (args.k_struct and args.k_parite):
    for nom, cols in VARIANTES.items():
        scan(nom, cols)
    print("\nChoisis k puis relance : python spark_jobs/clustering.py --k-struct K1 --k-parite K2")
else:
    ks = {"struct": args.k_struct, "parite": args.k_parite}
    res = df.select("id")
    for nom, cols in VARIANTES.items():
        m = pipeline(cols, ks[nom]).fit(train)
        m.write().overwrite().save(f"models/kmeans_{nom}")
        pred = m.transform(df).select("id", F.col("cluster").alias(f"cluster_{nom}"))
        res = res.join(pred, "id")
    res.write.mode("overwrite").parquet("data/processed/clusters")

    full = df.join(spark.read.parquet("data/processed/clusters"), "id").cache()
    full.createOrReplaceTempView("full")
    for nom in VARIANTES:
        c = f"cluster_{nom}"
        print(f"\n=== Profils : variante '{nom}' (k = {ks[nom]}) ===")
        spark.sql(f"""
            SELECT {c} AS cluster, COUNT(*) AS n,
                   ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct,
                   ROUND(AVG(duree_parole), 0) AS duree_moy_s,
                   ROUND(AVG(nb_intervenants), 1) AS interv_moy,
                   ROUND(AVG(min_prevue) / 60, 1) AS heure_moy,
                   ROUND(100 * SUM(duree_femme) / SUM(duree_parole), 1) AS taux_parole_f_pct,
                   ROUND(100 * AVG(CASE WHEN femme = 0 THEN 1 ELSE 0 END), 1) AS pct_sans_femme,
                   ROUND(100 * AVG(CASE WHEN homme = 0 THEN 1 ELSE 0 END), 1) AS pct_sans_homme
            FROM full GROUP BY {c} ORDER BY {c}
        """).show(truncate=False)
        print(f"--- Titres par cluster ({nom}) ---")
        full.crosstab("titre_groupe", c).orderBy("titre_groupe_" + c).show(20, truncate=False)

spark.stop()
