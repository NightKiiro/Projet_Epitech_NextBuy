# 🛒 NextBuy – De la donnée brute à la décision stratégique

## 🎯 Présentation du projet

**NextBuy** est un projet de Data Science appliqué au secteur de la grande distribution.  
L'objectif est d'analyser le comportement d'achat des clients d'une chaîne de supermarchés afin d'extraire des insights business exploitables et de construire des modèles prédictifs.

Le projet comprend :

- L'exploration et le nettoyage des données transactionnelles
- Une analyse exploratoire (EDA) structurée autour de questions business
- La création de features et la modélisation (prédiction du réachat, segmentation client)
- L'évaluation et la comparaison de plusieurs modèles de Machine Learning
- Un dashboard interactif avec Streamlit pour visualiser les KPIs

## 📁 Structure du Projet
.  
├── dashboard.py  
├── datasets  
│   ├── aisles.csv  
│   ├── departments.csv  
│   ├── order_products.csv  
│   ├── orders.csv  
│   └── products.csv  
├── nextbuy.pdf  
├── notebook_final.ipynb  
└── requirements.txt  


## 🚀 Installation et Lancement

### Prérequis

- Python 3.8 ou supérieur
- `pip` (gestionnaire de paquets Python)

### Installation

1. **Cloner le dépôt**
   ```bash
   git clone git@github.com:EpitechBachelorPromo2028/B-DAT-201-MAR-2-1-nextbuy-1.git
   ```

2. **Créer un Environnement Virtuel et y accéder**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # Sur Windows : venv\Scripts\activate
   ```

3. **Installer les dépendances**
   ```bash
   pip install -r requirements.txt
   ```

### Lancement du Dashboard

```bash
streamlit run dashboard.py
```
- Ouvrez votre navigateur à l'adresse : ``http://localhost:8501``

### Exécution du Notebook

Pour exécuter le notebook ``notebook_final.ipynb``, lancez VS Code ou Jupyter, ouvrez le fichier et exécutez "Run All" pour reproduire l'analyse complète.

## 🔍 Fonctionnalités
### Analyse Exploratoire (EDA)

8 questions business explorées et visualisées :

- Quels sont les produits best-sellers ?
- Quand les clients commandent-ils le plus (jour/heure) ?
- Quels départements ont le plus fort taux de réachat ?
- Quelles paires de produits sont le plus souvent achetées ensemble ?
- etc.

### Modélisation

Prédiction du réachat avec deux modèles :

- Régression Logistique (baseline)
  - HistGradientBoostingClassifier
- Segmentation client avec l'algorithme K-Means

### Dashboard Interactif

- Vue d'ensemble des KPIs
- Navigation par onglets thématiques :
  - Business Insights
  - Temporalité
  - Réachat
  - Clients
  - Analyse CSV

## 🛠 Technologies Utilisées

- Manipulation de données : pandas, numpy
- Visualisation : matplotlib, plotly
- Machine Learning : scikit-learn
- Dashboard : streamlit
- Environnement : Jupyter Notebook

### Gestion de projet

- Git - Version control
- GitHub - Hébergement et collaboration

## 📊 Résultats Clés

- Les produits les plus achetés sont très concentrés (ex : bananes, eau, lait)
- Les pics d'achats surviennent principalement le week-end
- Le modèle HistGradientBoosting surpasse la régression logistique
- 6 profils clients distincts ont été identifiés via clustering

## 👥 Contributeurs

Ce projet a été développé dans le cadre du projet NextBuy à EPITECH par une équipe composée de REGNIER Alexia, PHILLIPON Lorenzo, RUYSSEN Loïc.
