from functools import reduce
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier,
                                       DecisionTreeClassifier)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

spark = (SparkSession.builder.appName("classification-2m").master("local[*]")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.ui.showConsoleProgress", "false").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

CLASSES = ["dominante_masculine", "equilibre", "dominante_feminine"]   # 0, 1, 2
clusters = spark.read.parquet("data/processed/clusters").select("id", "cluster_struct")
df = (spark.read.parquet("data/processed/silver").join(clusters, "id")
      .withColumn("cluster_struct", F.col("cluster_struct").cast("string"))
      .withColumn("log_nb_interv", F.log1p("nb_intervenants"))
      .withColumn("fold", F.expr("pmod(hash(diffusion_id, 7), 3)"))
      .withColumn("label", F.when(F.col("classe_parite") == CLASSES[0], 0.0)
                            .when(F.col("classe_parite") == CLASSES[1], 1.0)
                            .otherwise(2.0)))
train = df.filter("split = 'train'")
test = df.filter("split = 'test'").cache()

# Poids de classe (inverse de la fréquence), calculés sur le train uniquement
n = train.count()
freq = {r["label"]: r["count"] for r in train.groupBy("label").count().collect()}
w = {c: n / (3.0 * freq[c]) for c in (0.0, 1.0, 2.0)}
print("Effectifs train :", {CLASSES[int(k)]: v for k, v in freq.items()}, flush=True)
train = (train.withColumn("poids", F.when(F.col("label") == 0.0, w[0.0])
                                    .when(F.col("label") == 1.0, w[1.0]).otherwise(w[2.0]))
              .cache())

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
    kw = dict(labelCol="label", featuresCol="features", weightCol="poids")
    lr = LogisticRegression(family="multinomial", maxIter=100, **kw)
    rf = RandomForestClassifier(seed=42, **kw)
    dt = DecisionTreeClassifier(seed=42, **kw)
    return {
        "LogisticRegression": (lr, ParamGridBuilder().addGrid(lr.regParam, [0.0, 0.01, 0.1]).build()),
        "RandomForest": (rf, ParamGridBuilder().addGrid(rf.numTrees, [50, 100])
                                               .addGrid(rf.maxDepth, [5, 8]).build()),
        "DecisionTree": (dt, ParamGridBuilder().addGrid(dt.maxDepth, [3, 5, 8]).build()),
    }

def evaluer(pred):
    ev = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    acc = ev.setMetricName("accuracy").evaluate(pred)
    f1w = ev.setMetricName("f1").evaluate(pred)
    f1c = [ev.setMetricName("fMeasureByLabel").setMetricLabel(float(i)).evaluate(pred) for i in range(3)]
    return acc, f1w, sum(f1c) / 3.0, f1c[1]      # accuracy, F1 pondéré, F1 macro, F1 « équilibré »

resultats = []

# ---- Baselines ----
maj = max(freq, key=freq.get)
resultats.append(("-", "Baseline : classe majoritaire", None)
                 + evaluer(test.withColumn("prediction", F.lit(float(maj)))))
mode_titre = (train.groupBy("titre_groupe", "label").count()
              .withColumn("rang", F.row_number().over(
                  Window.partitionBy("titre_groupe").orderBy(F.desc("count"))))
              .filter("rang = 1").select("titre_groupe", F.col("label").alias("p_titre")))
bt = (test.join(mode_titre, "titre_groupe", "left")
          .withColumn("prediction", F.coalesce("p_titre", F.lit(float(maj)))))
resultats.append(("-", "Baseline : classe majoritaire par titre", None) + evaluer(bt))

# ---- Régression seuillée (Random Forest de l'étape 5) ----
reg = spark.read.parquet("data/processed/pred_reg").filter("modele = 'RandomForest'")
for scen in SCEN:
    r = (reg.filter(F.col("scenario") == scen)
            .withColumn("prediction", F.when(F.col("prediction") < 0.35, 0.0)
                                       .when(F.col("prediction") <= 0.65, 1.0).otherwise(2.0))
            .join(test.select("id", "label"), "id"))
    resultats.append((scen, "Régression RF seuillée", None) + evaluer(r))

# ---- Classifieurs MLlib ----
preds = []
for scen, cfg in SCEN.items():
    for nom, (est, grille) in modeles().items():
        pipe = Pipeline(stages=prepro(cfg["cat"], cfg["num"]) + [est])
        cv = CrossValidator(estimator=pipe, estimatorParamMaps=grille,
                            evaluator=MulticlassClassificationEvaluator(labelCol="label", metricName="f1"),
                            numFolds=3, foldCol="fold", parallelism=2, seed=42)
        cvm = cv.fit(train)
        best = cvm.bestModel
        best.write().overwrite().save(f"models/clf_{scen}_{nom}")
        pred = best.transform(test)
        resultats.append((scen, nom, max(cvm.avgMetrics)) + evaluer(pred))
        preds.append(pred.select("id", F.lit(scen).alias("scenario"), F.lit(nom).alias("modele"),
                                 "prediction", "label"))
        print(f"  fait : {scen} / {nom}", flush=True)
        if nom == "RandomForest":
            print(f"\nMatrice de confusion {scen} / RandomForest "
                  f"(lignes = réel, colonnes = prédit ; 0 dom. masculine, 1 équilibré, 2 dom. féminine)")
            (pred.groupBy("label").pivot("prediction", [0.0, 1.0, 2.0]).count()
                 .na.fill(0).orderBy("label").show())

print("\n=== Résultats (test = diffusions jamais vues) ===")
print(f"{'Scénario':22s} {'Modèle':40s} {'F1 CV':>6s} {'Accuracy':>9s} {'F1 pond.':>9s} {'F1 macro':>9s} {'F1 équil.':>9s}")
for scen, nom, cvf, acc, f1w, f1m, f1e in resultats:
    cvs = f"{cvf:6.3f}" if cvf is not None else f"{'-':>6s}"
    print(f"{scen:22s} {nom:40s} {cvs} {acc:9.3f} {f1w:9.3f} {f1m:9.3f} {f1e:9.3f}")

reduce(lambda a, b: a.unionByName(b), preds).write.mode("overwrite").parquet("data/processed/pred_clf")
spark.stop()
