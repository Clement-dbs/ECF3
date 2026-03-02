# ECF - MACHINE LEARNING SUPERVISÉ - Scikit-learn + Spark MLlib

## CONTEXTE

En tant que Data Analyst chez TeleCom+. Le département Customer Success souhaite construire un modèle prédictif pour identifier les clients à risque de départ. 

Chaque client perdu = 500€ de perte mensuelle.

Dataset : 7043 clients avec 21 variables. Taux de churn : 14%

Objectif : Comparer deux approches ML (Scikit-learn vs Spark MLlib) et recommander la meilleure pour production.

**Bonus défi :** Implémenter la même solution en Spark pour traiter des données à l'échelle Big Data.

---

## DONNÉES

Fichier fourni : `03_DONNEES.csv`

**Contient :**
- 7043 clients
- 21 variables
- Pas de valeurs manquantes
- Prêt à utiliser

**Variables explicatives (20) :**
- Démographiques : gender, SeniorCitizen, Partner, Dependents, tenure
- Contrat : Contract, PhoneService, MultipleLines
- Services Internet : InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies
- Facturation : InternetCharges, MonthlyCharges, TotalCharges

**Target (1) :**
- Churn : Yes/No (26.5% churn)

---

## Architecture du projet

```
ECF_3/
├─ figures/
│  ├─ distribution_churn.png
│  ├─ heatmap_hyperparametres.png
│  ├─ matrice_confusion_lr_optimisee.png
│  ├─ matrice_confusion_spark.png
│  ├─ matrices_confusion_spark.png
│  ├─ metrics_models.png
│  ├─ metrics_spark.png
│  ├─ top_10_features.png
│  ├─ top_20_montlycharges.png
│  └─ top_20_tenures.png
├─ notebooks/
│  ├─ 01_scikit_learn.ipynb
│  └─ 02_spark_mllib.ipynb
├─ data/
│  └─ 03_DONNEES.csv
├─ rapports/
│  ├─ rapport.md
│  ├─ sklearn_predictions_test.csv
│  ├─ spark_mllib_predictions_test.csv
│  ├─ sklearn_model_metrics.json
│  ├─ spark_mllib_model_metrics.json
│  ├─ telecom+_churn_sklearn_model.pkl
│  ├─ telecom+_churn_spark_model.pkl
│  └─ feature_importance.csv
└─ README.md

```

# Installation

Assurez vous d'avoir un environnement stable python (3.11)

```
python -m venv .venv
.venv/Script/activate.ps1
pip install -r requirements.txt
```

# Machine Learning avec Scikit-learn

### 1. EXPLORATION ET PRÉPARATION

- Charger les données et afficher info/describe
- Analyser la distribution de Churn
- Identifier et traiter les valeurs manquantes
- Encoder les variables catégorielles (One-hot encoding)
- Normaliser les variables numériques (StandardScaler)

### 2. MODÉLISATION

- Split train/test (70/30, stratify=y, seed=42)
- Entraîner 3 modèles :
  - Logistic Regression
  - Random Forest
  - Gradient Boosting
- Calculer accuracy, precision, recall, f1-score pour chaque
- Sélectionner le meilleur modèle

### 3. ÉVALUATION ET INTERPRÉTATION

- Afficher matrice de confusion du meilleur modèle
- Extraire et visualiser les 10 features les plus importantes
- Cross-validation (5-fold)
- GridSearchCV pour optimisation hyperparamètres

### 4. RECOMMANDATIONS MÉTIER

- Identifier les 20 clients avec probabilité churn > 80%
- Analyser leurs profils (Contract, InternetService, tenure, MonthlyCharges)
- Proposer 3 actions de rétention
- Estimer ROI (coût action vs économie)

# Machine Learning avec Spark ML Lib

### 5a. SETUP SPARK
- Initialiser SparkSession
- Charger CSV dans DataFrame Spark
- Afficher schema et statistics

### 5b. Préparation Spark
- StringIndexer pour variables catégorielles
- VectorAssembler pour features
- StandardScaler pour normalisation
- Pipeline Spark

### 5c. Modélisation Spark
- LogisticRegression (Spark MLlib)
- RandomForestClassifier (Spark MLlib)
- Entraîner sur données distribuées
- Évaluer (accuracy, f1-score)

### 5d. Comparaison Scikit-learn vs Spark
- Tableau comparatif : Performance, Temps exécution, Scalabilité
- Insights : Quand utiliser Spark vs Scikit-learn ?
- Recommandations pour production

---

## LIVRABLES

1. **Notebook Jupyter** : Sections 1-4 (Scikit-learn)
   - Code exécutable, commenté, avec visualisations
2. **Rapport** (2-3 pages) : Résumé, méthodo, résultats, recommandations
3. **Fichiers de résultats** : predictions_test.csv, model_metrics.json, feature_importance.csv
4. **Notebook Spark** : Section 5 (Spark MLlib)
   - Code PySpark 
   - Comparaison avec Scikit-learn

