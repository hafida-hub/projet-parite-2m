from functools import reduce
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = (SparkSession.builder.appName("regression-2m").master("local[*]")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

LABEL = "part_femmes"
clusters = spark.read.parquet("data/processed/clusters").select("id", "cluster_struct")
df = (spark.read.parquet("data/processed/silver").join(clusters, "id")
      .withColumn("cluster_struct", F.col("cluster_struct").cast("string"))
      .withColumn("log_nb_interv", F.log1p("nb_intervenants"))
      .withColumn("fold", F.expr("pmod(hash(diffusion_id, 7), 3)")))  # plis groupés par diffusion
train = df.filter("split = 'train'").cache()
test = df.filter("split = 'test'").cache()
print("train :", train.count(), "séquences | test :", test.count(), "séquences")

SCEN = {
    "A_composition_connue": dict(cat=["titre_groupe", "creneau", "jour_nom"],
                                 num=["homme", "femme", "part_intervenantes"]),
    "B1_sans_composition": dict(cat=["titre_groupe", "creneau", "jour_nom"],
                                num=["log_nb_interv"]),
    "B2_duree_et_profil": dict(cat=["titre_groupe", "creneau", "jour_nom", "cluster_struct"],
                               num=["log_nb_interv", "log_duree"]),
}

def prepro(cat, num):
    idx = [StringIndexer(inputCol=c, outputCol=c + "_i", handleInvalid="keep") for c in cat]
    ohe = OneHotEncoder(inputCols=[c + "_i" for c in cat],
                        outputCols=[c + "_v" for c in cat], handleInvalid="keep")
    asm = VectorAssembler(inputCols=[c + "_v" for c in cat] + num, outputCol="features")
    return idx + [ohe, asm]

def modeles():
    lr = LinearRegression(labelCol=LABEL, featuresCol="features")
    rf = RandomForestRegressor(labelCol=LABEL, featuresCol="features", seed=42)
    gbt = GBTRegressor(labelCol=LABEL, featuresCol="features", seed=42)
    return {
        "LinearRegression": (lr, ParamGridBuilder().addGrid(lr.regParam, [0.0, 0.01, 0.1]).build()),
        "RandomForest": (rf, ParamGridBuilder().addGrid(rf.numTrees, [50, 100])
                                               .addGrid(rf.maxDepth, [5, 8]).build()),
        "GBT": (gbt, ParamGridBuilder().addGrid(gbt.maxIter, [30, 60])
                                       .addGrid(gbt.maxDepth, [3, 5]).build()),
    }

def borner(col="prediction"):
    return F.greatest(F.lit(0.0), F.least(F.lit(1.0), F.col(col)))

def evaluer(pred):
    p = pred.withColumn("prediction", borner())
    ev = RegressionEvaluator(labelCol=LABEL, predictionCol="prediction")
    return tuple(ev.setMetricName(m).evaluate(p) for m in ("rmse", "mae", "r2"))

resultats = []

# ---- Baselines ----
moy = train.agg(F.avg(LABEL)).first()[0]
resultats.append(("-", "Baseline : moyenne globale", None) + evaluer(test.withColumn("prediction", F.lit(moy))))
par_titre = train.groupBy("titre_groupe").agg(F.avg(LABEL).alias("p_titre"))
bt = (test.join(par_titre, "titre_groupe", "left")
          .withColumn("prediction", F.coalesce("p_titre", F.lit(moy))))
resultats.append(("-", "Baseline : moyenne par titre", None) + evaluer(bt))

# ---- Modèles MLlib ----
preds = []
for scen, cfg in SCEN.items():
    for nom, (est, grille) in modeles().items():
        pipe = Pipeline(stages=prepro(cfg["cat"], cfg["num"]) + [est])
        cv = CrossValidator(estimator=pipe, estimatorParamMaps=grille,
                            evaluator=RegressionEvaluator(labelCol=LABEL, metricName="rmse"),
                            numFolds=3, foldCol="fold", parallelism=2, seed=42)
        cvm = cv.fit(train)
        best = cvm.bestModel
        best.write().overwrite().save(f"models/reg_{scen}_{nom}")
        pred = best.transform(test)
        resultats.append((scen, nom, min(cvm.avgMetrics)) + evaluer(pred))
        preds.append(pred.select("id", F.lit(scen).alias("scenario"), F.lit(nom).alias("modele"),
                                 borner().alias("prediction"), F.col(LABEL).alias("reel")))
        print(f"  fait : {scen} / {nom}", flush=True)

print("\n=== Résultats (test = diffusions jamais vues) ===")
print(f"{'Scénario':22s} {'Modèle':30s} {'RMSE CV':>8s} {'RMSE test':>10s} {'MAE test':>9s} {'R2 test':>8s}")
for scen, nom, cv_rmse, rmse, mae, r2 in resultats:
    cvs = f"{cv_rmse:8.3f}" if cv_rmse is not None else f"{'-':>8s}"
    print(f"{scen:22s} {nom:30s} {cvs} {rmse:10.3f} {mae:9.3f} {r2:8.3f}")

reduce(lambda a, b: a.unionByName(b), preds).write.mode("overwrite").parquet("data/processed/pred_reg")
spark.stop()
