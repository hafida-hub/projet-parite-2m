import shutil

chemin = "spark_jobs/preprocessing.py"
shutil.copy(chemin, chemin + ".bak")  # sauvegarde

src = open(chemin, encoding="utf-8").read().replace("\r\n", "\n")

# --- Modif 1 : colonne retard_aberrant dans la requête silver ---
a1 = "min_reelle + 60 * fuseau_corrige - min_prevue AS retard_min\nFROM corrige"
n1 = ("min_reelle + 60 * fuseau_corrige - min_prevue AS retard_min,\n"
      "       CASE WHEN ABS(min_reelle + 60 * fuseau_corrige - min_prevue) > 180\n"
      "            THEN 1 ELSE 0 END AS retard_aberrant\n"
      "FROM corrige")
assert src.count(a1) == 1, "Modif 1 : texte introuvable"
src = src.replace(a1, n1)

# --- Modif 2 : affichage des retards aberrants ---
a2 = 'print("Lignes avec correction de fuseau :", silver.filter("fuseau_corrige = 1").count())\n'
n2 = a2 + (
    'print("Retards aberrants (> 3 h) :", silver.filter("retard_aberrant = 1").count())\n'
    'silver.filter("retard_aberrant = 1").select("id", "titre", "publication", "min_prevue", "retard_min").show(truncate=False)\n'
)
assert src.count(a2) == 1, "Modif 2 : texte introuvable"
src = src.replace(a2, n2)

# --- Modif 3 : nouvelle requête q7 (médiane, aberrants exclus) ---
debut = src.index('run("q7_retards"')
fin = src.index('""")', debut) + 4
q7 = '''run("q7_retards", "Retards de diffusion par émission (aberrants exclus)", """
SELECT titre_groupe, COUNT(*) AS sequences,
       ROUND(AVG(retard_min), 1) AS retard_moyen_min,
       percentile_approx(retard_min, 0.5) AS retard_median_min,
       ROUND(100 * AVG(CASE WHEN retard_min > 10 THEN 1 ELSE 0 END), 1) AS pct_retard_sup_10min,
       ROUND(100 * AVG(fuseau_corrige), 1) AS pct_fuseau_corrige
FROM chroniques
WHERE retard_aberrant = 0
GROUP BY titre_groupe
ORDER BY retard_moyen_min DESC
""")'''
src = src[:debut] + q7 + src[fin:]

open(chemin, "w", encoding="utf-8").write(src)
print("Patch appliqué (sauvegarde : spark_jobs/preprocessing.py.bak)")
