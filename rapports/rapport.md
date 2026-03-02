# RAPPORT ECF 3 - MACHINE LEARNING SUPERVISÉ - Scikit-learn + Spark MLlib
 

# Introduction - Prédiction de Churn Client - TeleCom+
L'objectif de ce projet est de développer un modèle de machine learning capable de prédire le churn d'un client. 

Le churn correspond à la résiliation d'un client

# 1 - SK LEARN

## 1.1 - Distribution de la variable cible (churn)

![Distribution Churn](../figures/distribution_churn.png)

L'histogramme indique la répartition des clients ayant résilié leur contrat et ceux toujours fidèle

On observe que la majorité des clients est toujours fidèle
et qu'une minorité de clients à résilité son abonnement

On constate un déséquilibre très important entre les classes.
Il faut donc prendre en compte que l'accuracy ne sera pas une valeur à maximiser durant l'entrainement du modele

## 1.2 - Metriques des modèles

![Metrics](../figures/metrics_models.png)

Après avoir effectué un train/test (70/30) sur mon dataset et sur les 3 modèles de classification : 
  - Logistic Regression
  - Random Forest
  - Gradient Boosting

J'ai généré 4 histogrammes pour analyser les métriques de chacun.

Grâce à cette visualition, on constate que le **GradientBoostingClassifier** domine les autres modèles

J'avais donc initialement décidé de le designer comme modèle d'entrainement.


## 1.3 - Matrice de confusion

![Matrice de confusion](../figures/matrices_confusion.png)

Pour rappel la matrice de confusion permet d’évaluer les performances du modèle de classification 
en comparant les prédictions aux valeurs réelles.

Elle se compose de quatre éléments :

- **Vrais négatifs (TN)** : clients correctement prédits comme ne churnant pas  
- **Vrais positifs (TP)** : clients correctement prédits comme churnant  
- **Faux positifs (FP)** : clients prédits comme churnant alors qu’ils ne churnent pas  
- **Faux négatifs (FN)** : clients prédits comme ne churnant pas alors qu’ils churnent  

On sait aussi qu'une matrice dominée par les valeurs sur la diagonale principale (TP - TN) indique 
que le modèle effectue de bonnes prédictions.

J'étais donc inialement parti sur le modele **Gradient Boosting Classifier**, mais au regard des résultats de la matrice de confusion sur le **Logistic Regression Classifier**, j'ai décidé de porter mon choix définitif sur ce dernier.

En effet, la quantitée de TN est clairement supérieur sur ce modèle, par rapport à ses voisins

## 1.4 - Visualiser les 10 features les plus importantes
![Top 10 features](../figures/top_10_features.png)
Le modèle retenu est donc le **Logistic Regression Classifier**

Le graphique permet de montrer les features les plus importantes.

On constate que la feature la plus importante concerne les
abonnées dont leur contrat est en month-to-month

# 1.5 - Optimisation d'hyperparamètres

![Matrice de confusion optimisé](../figures/matrice_confusion_lr_optimisee.png)

Après avoir utilisé un **GridSearch** pour pouvoir optimiser les paramètres du **Logistic Regression Classifier**, j'ai pu optimiser le modele d'entrainement et affiner mes résultats, on constate une legère amélioration des catégories TN-TP

J'utilise **StratifiedKFold** pour mon **GridSearch** étant donné le déséquilibre important des classes.

J'opte également pour un scoring à **recall**, car pour rappel : **chaque client perdu = 500€ de perte mensuelle**, on cherche donc à optimiser le recall ici .

## 1.6 - Heamap des meilleurs paramètres

![heatmap meilleurs parametres](../figures/heatmap_hyperparametres.png)

La heatmap indique les meilleurs paramètres à utiliser

Au regard de la heatmap, les meilleurs paramètres sont : 
  - C : 1
  - penalty : l1
  - solver : liblinear ou saga


# 1.7 - Identifier les 20 clients avec probabilité churn > 80%

![top 20 clients churn](../figures/top_20_tenures.png)
Graphique contenant le top 20 des clients les plus à risque de résilier leur abonnement, en fonction de leur ancienneté en tant que contractant.

On constate que la plupart n'a pas une très longue durée de contrat

Cela dit ce seul graphique ne permet pas de déterminer les plus à risque de churn

![top 20 clients churn](../figures/top_20_montlycharges.png)

Graphique contenant le top 20 des clients les plus à risque de résilier leur abonnement, en fonction de leur charge mensuel

On constate que beaucoup paie un tarif très élevé (100+ euros par mois)

Ce graphique permet de mieux comprendre pourquoi ces clients ont un risque élevé de churn

## Conclusion et proposition de rétention

Le modèle présente des performances satisfaisantes et permet d'identifier les clients à risque de churn.

Les clients ayant des contrats mensuels étant les plus exposés au churn, il serait pertinent de mettre en place des actions de relance régulières ou de proposer des offres 
se dirigeant vers des engagements longue durée.

Pour les clients disposant de contrats élevés, des offres promotionnelles pourraient être proposées afin d’augmenter fidélisation.

Enfin, le développement de nouveaux services pourrait permettre d’améliorer l’expérience client et de renforcer leur fidélité.

# 2 - SPARK MLLIB