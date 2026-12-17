import datetime
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://localhost:8000")
COURT = {"dominante_masculine": "Dominante masculine", "equilibre": "Équilibré",
         "dominante_feminine": "Dominante féminine"}

st.set_page_config(page_title="Parité à l'antenne - 2M", page_icon="📺", layout="wide")


@st.cache_data(ttl=60, show_spinner="Calcul Spark en cours...")
def get(chemin, **params):
    r = requests.get(f"{API}{chemin}", params=params, timeout=180)
    r.raise_for_status()
    return r.json()


def post(chemin, payload):
    r = requests.post(f"{API}{chemin}", json=payload, timeout=180)
    if r.status_code != 200:
        raise RuntimeError(str(r.json().get("detail", r.text)))
    return r.json()


try:
    meta = get("/meta")
except Exception:
    st.error("API injoignable. Lance d'abord le backend : "
             "`uvicorn backend.main:app --port 8000`.")
    st.stop()

# ---------------- Barre latérale ----------------
st.sidebar.title("📺 Parité à l'antenne : 2M")
st.sidebar.caption("Janvier-février 2022 · Spark Streaming, Spark SQL, MLlib")
page = st.sidebar.radio("Navigation", ["Vue d'ensemble", "Profils d'émissions",
                                       "Simulateur", "Alertes"])
with st.sidebar.expander("Ingestion (streaming)", expanded=True):
    if st.button("Actualiser"):
        st.cache_data.clear()
    ing = get("/ingestion")
    st.metric("Séquences ingérées", ing["lignes"])
    st.caption(f"{ing['jours']} jours · du {ing['debut']} au {ing['fin']}")

# ---------------- Vue d'ensemble ----------------
if page == "Vue d'ensemble":
    st.title("Vue d'ensemble : la parité dans les programmes d'information de 2M")
    ind = get("/indicateurs")
    g = ind["global"]
    k = st.columns(5)
    k[0].metric("Séquences", f"{g['sequences']:,}".replace(",", " "))
    k[1].metric("Diffusions", g["diffusions"])
    k[2].metric("Heures de parole", g["heures_parole"])
    k[3].metric("Parole des femmes", f"{g['taux_parole_femmes_pct']} %")
    k[4].metric("Séquences sans femme", f"{g['pct_sequences_sans_femme']} %")
    st.caption(f"Les femmes représentent {g['taux_intervenantes_pct']} % des intervenants "
               f"et {g['taux_parole_femmes_pct']} % du temps de parole.")

    st.subheader("Part de parole des femmes par émission (%)")
    t = pd.DataFrame(ind["par_titre"]).sort_values("taux_parole_femmes_pct")
    fig = px.bar(t, x="taux_parole_femmes_pct", y="titre_groupe", orientation="h",
                 text_auto=True, hover_data=["sequences", "heures_parole", "pct_sans_femme"],
                 labels={"taux_parole_femmes_pct": "Parole des femmes (%)", "titre_groupe": ""})
    fig.add_vline(x=g["taux_parole_femmes_pct"], line_dash="dash", annotation_text="moyenne")
    fig.update_xaxes(range=[0, 100])
    st.plotly_chart(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Par jour de la semaine")
        fig = px.bar(pd.DataFrame(ind["par_jour"]), x="jour_nom", y="taux_parole_femmes_pct",
                     text_auto=True, category_orders={"jour_nom": meta["jours"]},
                     labels={"jour_nom": "", "taux_parole_femmes_pct": "Parole des femmes (%)"})
        fig.add_hline(y=g["taux_parole_femmes_pct"], line_dash="dash")
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig)
    with c2:
        st.subheader("Par créneau horaire")
        fig = px.bar(pd.DataFrame(ind["par_creneau"]), x="creneau", y="taux_parole_femmes_pct",
                     text_auto=True, hover_data=["sequences"],
                     category_orders={"creneau": ["matin", "midi", "apres_midi", "soiree"]},
                     labels={"creneau": "", "taux_parole_femmes_pct": "Parole des femmes (%)"})
        fig.add_hline(y=g["taux_parole_femmes_pct"], line_dash="dash")
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig)

    st.subheader("Évolution mensuelle")
    st.dataframe(pd.DataFrame(ind["par_mois"]).rename(columns={
        "mois": "Mois", "sequences": "Séquences", "taux_parole_femmes_pct": "Parole des femmes (%)"}),
        hide_index=True)
    st.subheader("Détail par émission")
    st.dataframe(t.sort_values("sequences", ascending=False).rename(columns={
        "titre_groupe": "Émission", "sequences": "Séquences", "heures_parole": "Heures de parole",
        "taux_parole_femmes_pct": "Parole des femmes (%)", "pct_sans_femme": "Séquences sans femme (%)"}),
        hide_index=True)

# ---------------- Profils ----------------
elif page == "Profils d'émissions":
    st.title("Profils d'émissions (K-Means, Spark MLlib)")
    pr = get("/profils")
    textes = {"structurel": "Segmentation sur la durée, le nombre d'intervenants et l'heure. "
                            "Elle ne contient pas la parité : elle sert de variable aux modèles.",
              "parite": "Segmentation sur la part de parole et d'intervenantes des femmes, "
                        "la durée et le nombre d'intervenants. Elle sert à décrire, pas à prédire."}
    onglets = st.tabs(["Profil structurel", "Profil de parité"])
    for onglet, cle in zip(onglets, ["structurel", "parite"]):
        with onglet:
            st.write(textes[cle])
            d = pd.DataFrame(pr[cle])
            c1, c2 = st.columns(2)
            with c1:
                fig = px.bar(d, x="profil", y="pct", text_auto=True,
                             labels={"profil": "", "pct": "Part des séquences (%)"})
                st.plotly_chart(fig)
            with c2:
                fig = px.bar(d, x="profil", y="taux_parole_f_pct", text_auto=True,
                             labels={"profil": "", "taux_parole_f_pct": "Parole des femmes (%)"})
                fig.update_yaxes(range=[0, 100])
                st.plotly_chart(fig)
            st.dataframe(d.rename(columns={
                "cluster": "Cluster", "profil": "Profil", "n": "Séquences", "pct": "Part (%)",
                "duree_moy_s": "Durée moy. (s)", "interv_moy": "Intervenants moy.",
                "heure_moy": "Heure moy.", "taux_parole_f_pct": "Parole des femmes (%)",
                "pct_sans_femme": "Sans femme (%)"}), hide_index=True)

# ---------------- Simulateur ----------------
elif page == "Simulateur":
    st.title("Simulateur : anticiper la parité avant la diffusion")
    mode = st.radio("Que connais-tu du plateau ?",
                    ["Je connais la composition (hommes / femmes)",
                     "Je connais seulement le nombre d'intervenants"], horizontal=True)
    composition = mode.startswith("Je connais la")
    with st.form("simulateur"):
        c1, c2 = st.columns(2)
        with c1:
            titres = meta["titres"]
            titre = st.selectbox("Émission", titres,
                                 index=titres.index("Info Soir") if "Info Soir" in titres else 0)
            jour = st.selectbox("Jour", meta["jours"], index=5)
            heure = st.time_input("Heure prévue", value=datetime.time(20, 15))
        with c2:
            if composition:
                nh = st.number_input("Nombre d'hommes", 0, 60, 2)
                nf = st.number_input("Nombre de femmes", 0, 60, 1)
            else:
                ni = st.number_input("Nombre d'intervenants", 1, 100, 3)
        envoi = st.form_submit_button("Prédire", type="primary")

    if envoi:
        payload = {"titre": titre, "jour": jour, "heure_prevue": heure.strftime("%H:%M")}
        if composition:
            payload.update(nb_hommes=int(nh), nb_femmes=int(nf))
        else:
            payload.update(nb_intervenants=int(ni))
        try:
            res = post("/predire", payload)
        except Exception as e:
            st.error(f"Erreur : {e}")
            st.stop()

        a, b = st.columns(2)
        a.metric("Part de parole des femmes prédite",
                 f"{res['part_parole_femmes_predite'] * 100:.0f} %")
        b.metric("Mode", "A : composition connue" if composition else "B : composition inconnue")
        {"dominante_masculine": st.warning, "equilibre": st.success,
         "dominante_feminine": st.info}[res["classe"]](f"**{res['libelle']}**")
        if res["avertissement"]:
            st.warning(res["avertissement"])

        p = pd.DataFrame({"Classe": [COURT[c] for c in res["probabilites"]],
                          "Probabilité": list(res["probabilites"].values())})
        fig = px.bar(p, x="Classe", y="Probabilité", text_auto=".2f", range_y=[0, 1])
        st.plotly_chart(fig)
        tri = sorted(res["probabilites"].values(), reverse=True)
        if tri[0] - tri[1] < 0.10:
            st.info("Décision incertaine : les deux classes les plus probables sont proches. "
                    "Lis les probabilités plutôt que la seule classe.")
        if not composition:
            st.caption("Sans la composition, la part prédite est une moyenne : avec un seul "
                       "intervenant, la vraie valeur est 0 % ou 100 %.")

# ---------------- Alertes ----------------
else:
    st.title("Alertes : où la parité est la plus faible")
    c1, c2 = st.columns(2)
    seuil = c1.slider("Seuil de parole féminine (%)", 10, 50, 30)
    mini = c2.slider("Nombre minimal de séquences", 5, 50, 10)
    al = get("/alertes", seuil=seuil, min_sequences=mini)

    st.subheader("Combinaisons émission × jour × créneau à risque")
    combos = pd.DataFrame(al["combinaisons_a_risque"])
    if combos.empty:
        st.success("Aucune combinaison ne passe sous ce seuil.")
    else:
        st.dataframe(combos.rename(columns={
            "titre_groupe": "Émission", "jour_nom": "Jour", "creneau": "Créneau",
            "sequences": "Séquences", "taux_parole_femmes_pct": "Parole des femmes (%)",
            "pct_dom_masculine": "Dominante masculine (%)", "pct_sans_femme": "Sans femme (%)"}),
            hide_index=True)
    st.subheader("Diffusions les moins paritaires (au moins 3 séquences)")
    st.dataframe(pd.DataFrame(al["diffusions_les_moins_paritaires"]).rename(columns={
        "diffusion_id": "Diffusion", "titre": "Émission", "publication": "Date",
        "nb_sequences": "Séquences", "duree_parole_s": "Parole (s)",
        "taux_parole_femmes_pct": "Parole des femmes (%)"}), hide_index=True)
