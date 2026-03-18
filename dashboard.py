# ============================================================
# Cette version contient des commentaires plus détaillés pour expliquer :
# - le rôle de chaque grande section
# - la logique métier derrière les visualisations
# - les points intéressants à mentionner à l'oral
# ============================================================

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path

st.set_page_config(
    page_title="NextBuy Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path("datasets")
ACCENT = "#4F8CFF"
ACCENT_2 = "#22C55E"
ACCENT_3 = "#F59E0B"
ACCENT_4 = "#EF4444"
TXT = "#E5E7EB"
GRID = "rgba(148,163,184,0.18)"

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top left, rgba(79,140,255,0.08), transparent 22%),
                radial-gradient(circle at top right, rgba(34,197,94,0.06), transparent 20%),
                linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
    color: #e5e7eb;
}
.hero-box {
    background: linear-gradient(135deg, rgba(79,140,255,0.22) 0%, rgba(15,23,42,0.96) 45%, rgba(34,197,94,0.15) 100%);
    padding: 30px;
    border-radius: 24px;
    color: white;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.38);
    margin-bottom: 18px;
}
.section-card {
    background: rgba(15, 23, 42, 0.76);
    backdrop-filter: blur(8px);
    border-radius: 20px;
    padding: 16px 16px 8px 16px;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 10px 28px rgba(2, 6, 23, 0.25);
    margin-bottom: 18px;
}
[data-testid="stMetric"] {
    background: linear-gradient(180deg, rgba(30,41,59,0.92) 0%, rgba(15,23,42,0.92) 100%);
    border: 1px solid rgba(255,255,255,0.07);
    padding: 12px 14px;
    border-radius: 18px;
}
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
    color: #f8fafc;
}
.stButton > button {
    width: 100%;
    border-radius: 14px;
    border: 1px solid rgba(255,255,255,0.10);
    background: linear-gradient(180deg, rgba(30,41,59,0.95) 0%, rgba(15,23,42,0.95) 100%);
    color: #f8fafc;
    padding: 0.7rem 1rem;
    font-weight: 600;
    transition: all 0.15s ease-in-out;
}
.stButton > button:hover {
    border-color: rgba(79,140,255,0.60);
    box-shadow: 0 0 0 1px rgba(79,140,255,0.35) inset;
    transform: translateY(-1px);
}
.footer-box {
    background: rgba(15, 23, 42, 0.76);
    border-radius: 18px;
    padding: 14px 18px;
    margin-top: 16px;
    border: 1px solid rgba(255,255,255,0.08);
}
.small-muted {
    color: #94a3b8;
    font-size: 0.92rem;
}
</style>
""", unsafe_allow_html=True)


def themed_layout(fig, height=420, legend=False):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TXT, size=13),
        title_font=dict(size=20, color="#F8FAFC"),
        margin=dict(l=10, r=10, t=56, b=16),
        height=height,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.25,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(color=TXT),
        ) if legend else dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(color=TXT),
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


@st.cache_data(show_spinner=False)
# Chargement des données depuis le dossier datasets
# Ici, on lit les fichiers bruts du projet Instacart / NextBuy.
# L'objectif est de récupérer les informations de commandes, produits,
# rayons et départements avant de les croiser pour l'analyse.
def load_data():
    orders = pd.read_csv(DATA_DIR / "orders.csv")
    products = pd.read_csv(DATA_DIR / "products.csv")
    aisles = pd.read_csv(DATA_DIR / "aisles.csv")
    departments = pd.read_csv(DATA_DIR / "departments.csv")

    if (DATA_DIR / "order_products.csv").exists():
        order_products = pd.read_csv(DATA_DIR / "order_products.csv")
    else:
        order_products = pd.read_csv(DATA_DIR / "order_products__prior.csv")

    df = order_products.merge(orders, on="order_id", how="left")
    df = df.merge(products, on="product_id", how="left")
    df = df.merge(aisles, on="aisle_id", how="left")
    df = df.merge(departments, on="department_id", how="left")
    return df, orders, order_products, products, aisles, departments


@st.cache_data(show_spinner=False)
# Création de variables explicatives sur le comportement des utilisateurs
# Cette étape sert à transformer les données brutes en indicateurs métier :
# fréquence d'achat, taille moyenne du panier, rythme de commande,
# diversité des produits achetés, etc.
# Ce sont ces variables qui permettent ensuite de mieux comprendre les profils clients.
def build_user_features(df, orders):
    basket_per_order = df.groupby(["user_id", "order_id"]).size().reset_index(name="basket_size")
    avg_basket = basket_per_order.groupby("user_id")["basket_size"].mean().rename("avg_basket_size")
    total_orders = orders.groupby("user_id")["order_id"].nunique().rename("total_orders")
    avg_days = orders.groupby("user_id")["days_since_prior_order"].mean().fillna(0).rename("avg_days_between_orders")
    reorder_rate = df.groupby("user_id")["reordered"].mean().rename("user_reorder_rate")
    avg_hour = orders.groupby("user_id")["order_hour_of_day"].mean().rename("avg_order_hour")
    unique_products = df.groupby("user_id")["product_id"].nunique().rename("unique_products")
    return pd.concat([total_orders, avg_basket, avg_days, reorder_rate, avg_hour, unique_products], axis=1).fillna(0).reset_index()


def safe_metric(value):
    if pd.isna(value):
        return "N/A"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}".replace(",", " ")
    if isinstance(value, (float, np.floating)):
        return f"{value:,.2f}".replace(",", " ")
    return str(value)


def segment_users_from_orders(orders):
    user_total_orders = orders.groupby("user_id")["order_id"].nunique()
    q1, q2 = user_total_orders.quantile([0.33, 0.66]).values

    def segment(n):
        if n <= q1:
            return "Occasionnel"
        if n <= q2:
            return "Régulier"
        return "Très régulier"

    return user_total_orders.apply(segment).rename("segment")


if not DATA_DIR.exists():
    st.error("Le dossier `datasets/` est introuvable.")
    st.stop()

try:
    df, orders, order_products, products, aisles, departments = load_data()
except Exception as e:
    st.error(f"Erreur de chargement : {e}")
    st.stop()

user_df = build_user_features(df, orders)
user_segments = segment_users_from_orders(orders)

# Navigation state
if "page" not in st.session_state:
    st.session_state.page = "Accueil"

st.markdown("""
<div class="hero-box">
    <div style="font-size:2.15rem;font-weight:800;margin-bottom:0.30rem;">🛒 NextBuy Dashboard</div>
    <div style="font-size:1rem;opacity:0.92;max-width:900px;line-height:1.5;">
        Interface retail claire et moderne, pensée pour le mode sombre. Les fichiers sont lus directement depuis <b>datasets/</b>.
    </div>
</div>
""", unsafe_allow_html=True)

# Home info preserved
# Affichage des indicateurs clés (KPI globaux)
# Cette vue d'ensemble permet de résumer rapidement l'activité du supermarché :
# combien de clients, combien de commandes, combien de produits
# et quel est le niveau moyen de réachat.
# En soutenance, cette section sert à poser le contexte business avant d'entrer dans le détail.
st.subheader("📌 Vue d’ensemble")
c1, c2, c3, c4 = st.columns(4)
basket_size = df.groupby("order_id").size()
with c1:
    st.metric("Clients uniques", safe_metric(df["user_id"].nunique()))
with c2:
    st.metric("Commandes", safe_metric(df["order_id"].nunique()))
with c3:
    st.metric("Produits", safe_metric(df["product_id"].nunique()))
with c4:
    st.metric("Taux moyen de réachat", f'{df["reordered"].mean():.2%}')
c5, c6, c7, c8 = st.columns(4)
with c5:
    st.metric("Taille moyenne panier", safe_metric(basket_size.mean()))
with c6:
    st.metric("Départements", safe_metric(df["department"].nunique()))
with c7:
    st.metric("Aisles", safe_metric(df["aisle"].nunique()))
with c8:
    st.metric("Heure moyenne d’achat", safe_metric(orders["order_hour_of_day"].mean()))

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown("### Navigation")
n1, n2, n3, n4, n5, n6 = st.columns(6)
with n1:
    if st.button("🏠 Accueil"):
        st.session_state.page = "Accueil"
with n2:
    if st.button("📊 Business"):
        st.session_state.page = "Business Insights"
with n3:
    if st.button("🕒 Temporalité"):
        st.session_state.page = "Temporalité"
with n4:
    if st.button("🔁 Réachat"):
        st.session_state.page = "Réachat"
with n5:
    if st.button("👥 Clients"):
        st.session_state.page = "Clients"
with n6:
    if st.button("📁 Analyse CSV"):
        st.session_state.page = "Analyse CSV"
st.markdown('</div>', unsafe_allow_html=True)

page = st.session_state.page

if page == "Accueil":
    left, right = st.columns([1.1, 1])

    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Ce que propose le dashboard")
        st.markdown("""
- vue d’ensemble des KPIs retail  
- analyse des produits, départements et aisles  
- lecture des pics de commande selon le jour et l’heure  
- exploration du réachat  
- segmentation simple des clients  
- exploration rapide des tables CSV
        """)
        st.markdown('<p class="small-muted">Tous les fichiers sont lus automatiquement dans le dossier <code>datasets/</code>.</p>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Fichiers attendus")
        st.code(
"""datasets/
├── orders.csv
├── order_products.csv   # ou order_products__prior.csv
├── products.csv
├── aisles.csv
└── departments.csv""")
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Business Insights":
    a, b = st.columns([1.15, 1])

    with a:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        # Identification des produits les plus achetés
        # On cherche ici les produits qui génèrent le plus de volume.
        # Ce sont souvent des produits d'appel ou des incontournables du panier,
        # utiles pour la gestion des stocks, le merchandising
        # et la mise en avant commerciale.
        top_products = df["product_name"].value_counts().head(10).sort_values(ascending=True)
        fig = px.bar(
            x=top_products.values,
            y=top_products.index,
            orientation="h",
            text=top_products.values,
            labels={"x": "Nombre d’achats", "y": ""},
            title="Top produits",
        )
        fig.update_traces(marker_color=ACCENT, textposition="outside", cliponaxis=False)
        themed_layout(fig, 460)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with b:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        dept_sales = df["department"].value_counts().head(10).reset_index()
        dept_sales.columns = ["department", "count"]
        fig = px.pie(
            dept_sales,
            names="department",
            values="count",
            hole=0.35,
            title="Répartition des ventes par département",
        )
        fig.update_traces(
            textinfo="percent+label",
            textfont=dict(color="#F8FAFC", size=12),
            marker=dict(line=dict(color="rgba(15,23,42,0.9)", width=2))
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=TXT),
            margin=dict(l=10, r=10, t=56, b=16),
            height=460,
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    aisle_sales = df["aisle"].value_counts().head(10).sort_values(ascending=True)
    fig = px.bar(
        x=aisle_sales.values,
        y=aisle_sales.index,
        orientation="h",
        text=aisle_sales.values,
        labels={"x": "Nombre d’achats", "y": ""},
        title="Top aisles",
    )
    fig.update_traces(marker_color=ACCENT_2, textposition="outside", cliponaxis=False)
    themed_layout(fig, 480)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif page == "Temporalité":
    l, r = st.columns(2)

    with l:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        # Analyse temporelle : distribution des commandes par heure
        # Cette analyse permet d'identifier les pics d'activité dans la journée.
        # C'est utile pour parler de staffing, de logistique,
        # ou encore de créneaux idéaux pour pousser des promotions.
        orders_by_hour = orders.groupby("order_hour_of_day").size().reset_index(name="count")
        fig = px.area(
            orders_by_hour,
            x="order_hour_of_day",
            y="count",
            markers=True,
            labels={"order_hour_of_day": "Heure", "count": "Nombre de commandes"},
            title="Volume de commandes par heure",
        )
        fig.update_traces(line_color=ACCENT, marker_color=ACCENT, fillcolor="rgba(79,140,255,0.25)")
        themed_layout(fig, 420)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with r:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        day_map = {0: "Dimanche", 1: "Lundi", 2: "Mardi", 3: "Mercredi", 4: "Jeudi", 5: "Vendredi", 6: "Samedi"}
        orders_day = orders.groupby("order_dow").size().reset_index(name="count")
        orders_day["jour"] = orders_day["order_dow"].map(day_map)
        fig = px.bar(
            orders_day,
            x="jour",
            y="count",
            color="count",
            color_continuous_scale=["#1d4ed8", "#60a5fa", "#22c55e"],
            title="Volume de commandes par jour",
        )
        fig.update_layout(coloraxis_showscale=False)
        themed_layout(fig, 420)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    tmp_orders = orders.dropna(subset=["order_dow", "order_hour_of_day"]).copy()
    tmp_orders["order_dow"] = tmp_orders["order_dow"].astype(int)
    tmp_orders["order_hour_of_day"] = tmp_orders["order_hour_of_day"].astype(int)
    # Création d'une heatmap jour × heure
    # La heatmap croise deux dimensions temporelles :
    # - le jour de la semaine
    # - l'heure de la journée
    # Le but est de repérer les zones de forte intensité de commandes,
    # donc les moments où la demande est la plus forte.
    pivot = tmp_orders.pivot_table(index="order_dow", columns="order_hour_of_day", values="order_id", aggfunc="count", fill_value=0).sort_index().reindex(columns=list(range(24)), fill_value=0)
    pivot.index = [day_map.get(idx, idx) for idx in pivot.index]
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale=[[0.0, "#0f172a"], [0.2, "#1d4ed8"], [0.5, "#38bdf8"], [0.75, "#22c55e"], [1.0, "#f59e0b"]],
        labels=dict(x="Heure", y="Jour", color="Commandes"),
        title="Heatmap jour × heure",
    )
    themed_layout(fig, 500)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif page == "Réachat":
    l, r = st.columns(2)

    with l:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        # On évite les produits artificiellement à 100% de réachat en imposant
        # un volume minimum d'achats. Sinon, un produit acheté très peu de fois
        # peut apparaître à tort comme "parfaitement" réacheté.
        # Calcul du taux de réachat et du volume de ventes par produit
        # On combine deux informations :
        # 1) le nombre total d'achats du produit
        # 2) son taux moyen de réachat
        # Cela évite de survaloriser un produit très peu acheté mais affiché artificiellement à 100% de réachat.
        # En soutenance, tu peux expliquer que ce filtre améliore la fiabilité de l'analyse.
        product_stats = df.groupby("product_name").agg(
            total_orders=("order_id", "count"),
            reorder_rate=("reordered", "mean"),
        ).reset_index()

        min_orders = max(20, int(product_stats["total_orders"].quantile(0.75) * 0.05))
        filtered_products = product_stats[product_stats["total_orders"] >= min_orders].copy()

        top_reorder_products = (
            filtered_products
            .sort_values(["reorder_rate", "total_orders"], ascending=[False, False])
            .head(10)
            .sort_values("reorder_rate", ascending=True)
        )

        fig = px.bar(
            top_reorder_products,
            x="reorder_rate",
            y="product_name",
            orientation="h",
            text=top_reorder_products["reorder_rate"].map(lambda v: f"{v:.1%}"),
            hover_data={"total_orders": True, "reorder_rate": ":.2%"},
            labels={"reorder_rate": "Taux de réachat", "product_name": ""},
            title="Produits les plus réachetés (volume minimum inclus)",
        )
        fig.update_traces(marker_color=ACCENT_3, textposition="outside", cliponaxis=False)
        themed_layout(fig, 460)
        st.caption(f"Filtre appliqué : au moins {min_orders} achats pour éviter les faux 100%.")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with r:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        reorder_days = (
            df.dropna(subset=["days_since_prior_order"])
            .assign(days_since_prior_order=lambda x: x["days_since_prior_order"].astype(int))
            .groupby("days_since_prior_order")["reordered"]
            .mean()
            .reset_index()
        )
        fig = px.line(
            reorder_days,
            x="days_since_prior_order",
            y="reordered",
            markers=True,
            labels={"days_since_prior_order": "Jours", "reordered": "Probabilité de réachat"},
            title="Réachat vs délai",
        )
        fig.update_traces(line_color=ACCENT_4, marker_color=ACCENT_4)
        themed_layout(fig, 460)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    tmp = df.merge(user_segments, left_on="user_id", right_index=True, how="left")
    regular_reorders = tmp[(tmp["segment"].isin(["Régulier", "Très régulier"])) & (tmp["reordered"] == 1)]
    top_regular_products = regular_reorders["product_name"].value_counts().head(10).sort_values(ascending=True)
    fig = px.bar(
        x=top_regular_products.values,
        y=top_regular_products.index,
        orientation="h",
        text=top_regular_products.values,
        labels={"x": "Nombre de réachats", "y": ""},
        title="Produits réachetés par les clients réguliers",
    )
    fig.update_traces(marker_color="#8B5CF6", textposition="outside", cliponaxis=False)
    themed_layout(fig, 470)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

elif page == "Clients":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    # Ajout des segments clients (occasionnel / régulier / très régulier)
# On segmente les clients selon leur volume de commandes.
# Cela permet de comparer les comportements entre profils :
# les clients occasionnels, les réguliers et les très réguliers.
# Cette logique est très utile pour la fidélisation et le ciblage marketing.
    client_df = user_df.merge(user_segments, left_on="user_id", right_index=True, how="left")
    seg_count = client_df["segment"].value_counts().reset_index()
    seg_count.columns = ["segment", "count"]
    fig = px.bar(
        seg_count,
        x="segment",
        y="count",
        color="segment",
        color_discrete_map={"Occasionnel": "#64748B", "Régulier": "#4F8CFF", "Très régulier": "#22C55E"},
        text="count",
        title="Répartition des segments clients",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    themed_layout(fig, 420)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    l, r = st.columns(2)
    with l:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        basket_seg = df.merge(user_segments, left_on="user_id", right_index=True, how="left")
        basket_seg = basket_seg.groupby(["segment", "order_id"]).size().reset_index(name="basket_size")
        basket_mean = basket_seg.groupby("segment")["basket_size"].mean().reset_index()
        fig = px.bar(
            basket_mean,
            x="segment",
            y="basket_size",
            color="segment",
            color_discrete_map={"Occasionnel": "#64748B", "Régulier": "#4F8CFF", "Très régulier": "#22C55E"},
            text=basket_mean["basket_size"].round(2),
            title="Taille moyenne du panier",
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        themed_layout(fig, 420)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with r:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        reorder_seg = df.merge(user_segments, left_on="user_id", right_index=True, how="left").groupby("segment")["reordered"].mean().reset_index()
        fig = px.bar(
            reorder_seg,
            x="segment",
            y="reordered",
            color="segment",
            color_discrete_map={"Occasionnel": "#64748B", "Régulier": "#4F8CFF", "Très régulier": "#22C55E"},
            text=[f"{v:.1%}" for v in reorder_seg["reordered"]],
            title="Réachat moyen par segment",
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        themed_layout(fig, 420)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

elif page == "Analyse CSV":
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    # Sélection d'un dataset pour exploration
# Cette partie sert à inspecter rapidement les fichiers sources.
# C'est utile pour vérifier la structure des données,
# détecter les colonnes numériques disponibles
# et proposer un histogramme simple pour la compréhension du dataset.
    table_name = st.selectbox("Choisir un dataset", ["orders", "order_products", "products", "aisles", "departments"])
    table_map = {
        "orders": orders,
        "order_products": order_products,
        "products": products,
        "aisles": aisles,
        "departments": departments,
    }
    current_df = table_map[table_name]

    c1, c2 = st.columns([1.05, 1])
    with c1:
        st.dataframe(current_df.head(20), use_container_width=True)
    with c2:
        info_df = pd.DataFrame({
            "colonne": current_df.columns,
            "dtype": current_df.dtypes.astype(str).values,
            "nulls": current_df.isna().sum().values,
            "uniques": [current_df[c].nunique(dropna=True) for c in current_df.columns],
        })
        st.dataframe(info_df, use_container_width=True)

    num_cols = current_df.select_dtypes(include=["number"]).columns.tolist()
    if num_cols:
        selected_num_col = st.selectbox("Variable numérique à visualiser", num_cols)
        fig = px.histogram(
            current_df.dropna(subset=[selected_num_col]),
            x=selected_num_col,
            nbins=30,
            color_discrete_sequence=[ACCENT],
            title=f"Histogramme de {selected_num_col} ({table_name})",
        )
        themed_layout(fig, 430)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Ce dataset ne contient pas de variable numérique exploitable en histogramme.")
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("""
<div class="footer-box">
    <b>Conseil d’utilisation</b><br>
    Mets les CSV dans <code>datasets/</code>, puis lance <code>streamlit run dashboard_v4.py</code>.
</div>
""", unsafe_allow_html=True)
