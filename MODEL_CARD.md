# Model Card — Telco Customer Churn

## 1. Présentation

Cette Model Card décrit le modèle de Machine Learning développé pour prédire le risque de résiliation des clients d'un opérateur télécom.

L'objectif du modèle est d'identifier les clients susceptibles de quitter l'opérateur afin d'aider une équipe de rétention à prioriser ses actions de fidélisation.

Le problème traité est un problème de **classification binaire**, dont la variable cible est `Churn`.

Le modèle final est une **Logistic Regression**, optimisée avec **Optuna** et calibrée avec la méthode **Sigmoid / Platt Scaling**.

---

## 2. Utilisation prévue

Le modèle est destiné à aider une équipe de rétention à identifier les clients présentant un risque élevé de churn.

Il permet de :

* prioriser les actions de fidélisation ;
* identifier les clients présentant un risque de résiliation ;
* concentrer les efforts de rétention sur les clients les plus susceptibles de churner.

Le modèle constitue un **outil d'aide à la décision** et ne doit pas être considéré comme une certitude concernant la résiliation future d'un client.

---

## 3. Données et variable cible

Le projet utilise des données relatives aux clients d'un opérateur télécom.

La variable cible est :

`Churn`

Elle indique si le client a résilié son abonnement.

La variable `customerID` est exclue des variables utilisées pour l'entraînement du modèle.

Les données sont préparées et transformées dans le pipeline de Machine Learning avant d'être transmises au modèle.

Le prétraitement permet notamment de transformer les variables catégorielles et numériques afin de produire les variables utilisées par le modèle final.

---

## 4. Modèle final

Le modèle sélectionné en M3 puis optimisé en M4 est :

**Logistic Regression**

La calibration des probabilités est réalisée avec :

**Sigmoid / Platt Scaling**

L'optimisation des hyperparamètres a été réalisée avec **Optuna** sur :

**60 essais**

Le meilleur Recall moyen obtenu lors de la validation croisée pendant l'optimisation est :

**Recall CV = 0.8388**

---

## 5. Performances sur le jeu de test

Les performances obtenues avec le modèle optimisé sur le jeu de test sont :

| Métrique    | Valeur |
| ----------- | -----: |
| Recall      | 0.8556 |
| F1-score    | 0.5920 |
| ROC-AUC     | 0.8175 |
| Brier score | 0.2020 |

Après calibration des probabilités :

| Métrique    | Valeur |
| ----------- | -----: |
| Brier score | 0.1476 |
| ROC-AUC     | 0.8131 |

La calibration a permis d'améliorer le **Brier score**, ce qui indique une amélioration de la qualité des probabilités prédites.

Le ROC-AUC après calibration est légèrement inférieur à celui obtenu avant calibration. La calibration est principalement utilisée ici pour améliorer la qualité des probabilités, et non pour augmenter nécessairement le pouvoir discriminant du modèle.

---

## 6. Seuil de décision métier

Le seuil de décision retenu pour le déploiement est :

**0.09**

Le seuil classique de 0.5 n'est donc pas utilisé.

Ce choix est lié aux coûts métier associés aux erreurs de classification :

* Faux négatif (FN) : **200 €**
* Faux positif (FP) : **20 €**

Le coût d'un faux négatif est donc dix fois supérieur à celui d'un faux positif.

Le seuil de **0.09** permet ainsi de favoriser la détection des clients susceptibles de churner, même si cela peut entraîner davantage de faux positifs.

Le seuil utilisé par l'API est sauvegardé dans :

`artifacts/threshold.json`

---

## 7. Interprétabilité avec SHAP

L'interprétation du modèle a été réalisée avec **SHAP**.

L'analyse de l'importance globale réalisée dans le notebook M4 montre notamment les variables suivantes parmi les variables les plus importantes :

* `num__tenure`
* `num__MonthlyCharges`
* `cat__PaperlessBilling_No`
* `num__SeniorCitizen`

Dans les résultats obtenus, `num__tenure` présente la plus forte importance SHAP globale, avec une valeur moyenne absolue de SHAP d'environ **0.7077**.

La variable `num__MonthlyCharges` arrive ensuite avec une importance moyenne absolue d'environ **0.4223**.

SHAP permet également d'expliquer individuellement les prédictions du modèle en indiquant quelles variables contribuent à augmenter ou à diminuer la prédiction.

---

## 8. Artefacts du modèle

Les principaux artefacts produits par le projet sont :

`artifacts/final_model.joblib`

Contient le modèle final sauvegardé.

`artifacts/threshold.json`

Contient le seuil de décision ainsi que les coûts associés aux faux positifs et aux faux négatifs.

`artifacts/model_metadata.json`

Contient les métadonnées du modèle, notamment le nom du modèle, la méthode de calibration, le seuil et les informations relatives à l'optimisation.

---

## 9. Déploiement

Le modèle final est exposé via une API REST développée avec **FastAPI**.

Les endpoints disponibles sont :

| Méthode | Endpoint      | Description                          |
| ------- | ------------- | ------------------------------------ |
| GET     | `/health`     | Vérifie l'état de l'API et du modèle |
| GET     | `/model-info` | Retourne les informations du modèle  |
| POST    | `/predict`    | Effectue une prédiction de churn     |

L'API retourne notamment, pour une prédiction :

* la probabilité de churn ;
* la classe prédite ;
* l'indication `Yes` ou `No` ;
* le seuil utilisé pour la décision.

---

## 10. Tests

L'API et les fonctionnalités principales du projet ont été testées avec **pytest**.

Le résultat obtenu est :

**8 tests réussis sur 8**

Les tests vérifient notamment :

* le fonctionnement de l'endpoint `/health` ;
* les informations retournées par `/model-info` ;
* le fonctionnement de `/predict` ;
* la validité de la probabilité retournée ;
* la validité du seuil ;
* la cohérence des prédictions ;
* la gestion des valeurs manquantes ;
* la présence des variables attendues.

---

## 11. Limites et risques

Le modèle ne garantit pas qu'un client va réellement résilier son abonnement.

Il fournit une estimation du risque de churn à partir des données disponibles lors de la prédiction.

Les performances du modèle peuvent évoluer en fonction de plusieurs facteurs :

* évolution du comportement des clients ;
* modification de la population étudiée ;
* changement des offres commerciales ;
* évolution des habitudes de consommation ;
* dégradation de la qualité des données ;
* dérive des variables d'entrée.

Le modèle doit donc être considéré comme un **outil d'aide à la décision** et non comme un système permettant de déterminer avec certitude qu'un client va résilier.

Les décisions commerciales finales doivent rester sous la responsabilité des équipes concernées.

---

## 12. Monitoring et maintenance

Le modèle doit faire l'objet d'un suivi régulier après son déploiement.

Le monitoring doit notamment permettre de surveiller :

* la qualité des données reçues par l'API ;
* les valeurs manquantes ;
* les distributions des variables d'entrée ;
* les éventuelles dérives des données ;
* la distribution des probabilités prédites ;
* l'évolution des performances lorsque les vraies valeurs de `Churn` deviennent disponibles ;
* la fréquence des prédictions positives.

Les modalités détaillées de monitoring sont décrites dans le fichier :

`MONITORING.md`

Une réévaluation ou un réentraînement du modèle peut être envisagé lorsqu'une dégradation significative des performances ou une dérive importante des données est observée.

---

## 13. Résumé

| Élément          | Valeur                  |
| ---------------- | ----------------------- |
| Problème         | Classification binaire  |
| Variable cible   | `Churn`                 |
| Modèle final     | Logistic Regression     |
| Calibration      | Sigmoid / Platt Scaling |
| Optimisation     | Optuna                  |
| Nombre d'essais  | 60                      |
| Recall CV        | 0.8388                  |
| Recall test      | 0.8556                  |
| F1-score test    | 0.5920                  |
| ROC-AUC test     | 0.8175                  |
| Seuil métier     | 0.09                    |
| Coût FN          | 200 €                   |
| Coût FP          | 20 €                    |
| Tests            | 8/8 réussis             |
| API              | FastAPI                 |
| Interprétabilité | SHAP                    |

---

## 14. Structure du projet

Les principaux éléments du projet sont organisés comme suit :

```text
projet_final_ml_supervise/
│
├── api/
│   └── app.py
│
├── artifacts/
│   ├── final_model.joblib
│   ├── model_metadata.json
│   └── threshold.json
│
├── Data/
│
├── notebooks/
│   ├── 00_Mission_0_Cadrage.ipynb
│   ├── 01_Mission_1_EDA.ipynb
│   ├── 02_Mission_2_Pipeline.ipynb
│   ├── 03_Mission_3_Modelisation.ipynb
│   ├── 04_Mission_4_Optimisation_SHAP.ipynb
│   └── 05_Mission_5_Deployment.ipynb
│
├── tests/
│   └── test_api.py
│
├── .gitignore
├── README.md
├── MODEL_CARD.md
└── MONITORING.md
```
