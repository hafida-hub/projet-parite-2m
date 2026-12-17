from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (StructType, StructField, StringType,
                               IntegerType, DateType)

spark = (SparkSession.builder.appName("streaming-2m").master("local[*]")
         .config("spark.sql.shuffle.partitions", "4")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

schema = StructType([
    StructField("id", IntegerType()),
    StructField("titre_support", StringType()),
    StructField("titre", StringType()),
    StructField("programme_id", IntegerType()),
    StructField("diffusion_id", IntegerType()),
    StructField("diff_heure_prevue", StringType()),   # "HH:mm:ss" gardé en texte
    StructField("publication", DateType()),
    StructField("sur_titre", StringType()),
    StructField("trad_fr", StringType()),
    StructField("heure_diffusion", StringType()),     # "HH:mm:ss" gardé en texte
    StructField("homme", IntegerType()),
    StructField("femme", IntegerType()),
    StructField("duree_homme", IntegerType()),
    StructField("duree_femme", IntegerType()),
    StructField("duree", IntegerType()),
    StructField("identifiant_2m", IntegerType()),
])

flux = (spark.readStream
        .schema(schema)
        .option("header", True)
        .option("sep", ";")
        .option("multiLine", True)
        .option("escape", '"')
        .option("maxFilesPerTrigger", 1)      # un lot (un jour) à la fois
        .csv("data/stream_input")
        .withColumn("ingested_at", F.current_timestamp()))

total = {"lignes": 0}

def traiter_lot(batch_df, batch_id):
    n = batch_df.count()
    if n == 0:
        return
    total["lignes"] += n
    batch_df.write.mode("append").parquet("data/processed/bronze")
    j = batch_df.agg(F.min("publication"), F.max("publication")).first()
    print(f"[micro-lot {batch_id}] {n} lignes | jour {j[0]} | cumul : {total['lignes']}", flush=True)

requete = (flux.writeStream
           .foreachBatch(traiter_lot)
           .option("checkpointLocation", "data/checkpoints/bronze")
           .trigger(processingTime="3 seconds")
           .start())

print("Streaming démarré, en attente de fichiers dans data/stream_input ... (Ctrl+C pour arrêter)")
try:
    requete.awaitTermination()
except KeyboardInterrupt:
    pass
finally:
    requete.stop()
    spark.stop()
