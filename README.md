# Telco Customer Churn — Machine Learning

## 1. Présentation du projet

Ce projet a pour objectif de prédire le risque de résiliation (`Churn`)
des clients d'un opérateur télécom.

L'objectif est d'identifier les clients susceptibles de quitter
l'opérateur afin d'aider une équipe de rétention à prioriser ses
actions de fidélisation.

Le projet couvre les différentes étapes d'un projet de Machine Learning :

- préparation et exploration des données ;
- modélisation ;
- comparaison de plusieurs modèles ;
- optimisation des hyperparamètres ;
- calibration des probabilités ;
- optimisation du seuil métier ;
- interprétabilité avec SHAP ;
- sauvegarde du modèle ;
- déploiement avec FastAPI ;
- tests automatisés avec pytest ;
- documentation et monitoring.

---

## 2. Données

Le projet utilise le jeu de données **Telco Customer Churn**.

La variable cible est `Churn`, qui indique si un client a résilié
son abonnement.

La variable `customerID` est exclue des variables utilisées pour
l'entraînement du modèle car elle constitue un identifiant client.

Les données contiennent des variables numériques et catégorielles
décrivant notamment :

- l'ancienneté du client (`tenure`) ;
- les charges mensuelles (`MonthlyCharges`) ;
- les charges totales (`TotalCharges`) ;
- le type de contrat (`Contract`) ;
- le type de service Internet (`InternetService`) ;
- les services souscrits ;
- le mode de paiement ;
- certaines caractéristiques du client.

La préparation des données utilise notamment :

- l'imputation médiane pour les variables numériques ;
- la standardisation des variables numériques ;
- l'imputation par la modalité la plus fréquente pour les variables
  catégorielles ;
- le One-Hot Encoding des variables catégorielles.

Les transformations apprises sont intégrées dans un pipeline afin
d'éviter les fuites de données.

---

## 3. Modèle final

Le modèle sélectionné en M3 et optimisé en M4 est :

**Logistic Regression**

Le modèle utilise une calibration des probabilités avec :

**Sigmoid / Platt Scaling**

L'optimisation des hyperparamètres a été réalisée avec **Optuna**
sur 60 essais.

Le meilleur Recall moyen obtenu en validation croisée pendant
l'optimisation est :

**Recall CV = 0.8388**

---

## 4. Performances du modèle

Les performances du modèle optimisé sur le jeu de test sont :

| Métrique | Valeur |
|---|---:|
| Recall | 0.8556 |
| F1-score | 0.5920 |
| ROC-AUC | 0.8175 |
| Brier score | 0.2020 |

Après calibration des probabilités :

| Métrique | Valeur |
|---|---:|
| Brier score | 0.1476 |
| ROC-AUC | 0.8131 |

La calibration améliore le Brier score, ce qui indique une meilleure
qualité des probabilités prédites.

---

## 5. Seuil métier

Le seuil de décision final utilisé par le modèle est :

**0.09**

Ce seuil est inférieur au seuil classique de 0.5.

Ce choix s'explique par les coûts métier associés aux erreurs :

- Faux négatif (FN) : **200 €**
- Faux positif (FP) : **20 €**

Un faux négatif est donc dix fois plus coûteux qu'un faux positif.

Le seuil de 0.09 permet ainsi de favoriser la détection des clients
susceptibles de churner.

---

## 6. Artefacts du modèle

Les principaux artefacts sont :

- `artifacts/final_model.joblib` : modèle final ;
- `artifacts/threshold.json` : seuil métier et coûts ;
- `artifacts/model_metadata.json` : métadonnées du modèle.

Le modèle final a été sérialisé avec `joblib`.

Après rechargement du modèle, les prédictions ont été vérifiées afin
de s'assurer qu'elles restent identiques.

---

## 7. API FastAPI

Le modèle final est exposé via une API REST développée avec FastAPI.

### Endpoints

| Méthode | Endpoint | Description |
|---|---|---|
| GET | `/health` | Vérifie l'état de l'API et du modèle |
| GET | `/model-info` | Retourne les informations du modèle |
| POST | `/predict` | Effectue une prédiction de churn |

---

## 8. Accès à l'API

L'API est accessible à l'adresse :
http://127.0.0.1:8000 
La documentation interactive Swagger est disponible à :
http://127.0.0.1:8000/docs

---

## 9. Tests des endpoints avec curl
Vérification de l'état de l'API
curl http://127.0.0.1:8000/health

## 10. Tests automatisés
Les tests automatisés sont réalisés avec `pytest`.
Pour lancer les tests :
pytest tests -v

## 11. Limites du modèle
Le modèle fournit une estimation du risque de churn et ne constitue
pas une certitude sur le comportement futur d'un client.
Les performances peuvent évoluer en fonction :
- de l'évolution du comportement des clients ;
- de changements dans les offres commerciales ;
- de changements dans la population étudiée ;
- de la qualité des nouvelles données ;
- de la dérive des variables d'entrée.
Le modèle doit donc être considéré comme un outil d'aide à la
décision et faire l'objet d'un suivi régulier.

## 12. Monitoring
Le modèle doit être surveillé régulièrement afin de détecter :
- le data drift ;
- le concept drift ;
- le performance drift ;
- les valeurs manquantes ;
- une baisse du Recall ;
- une baisse du F1-score ;
- une baisse du ROC-AUC ;
- une dégradation du Brier score ;
- une augmentation du coût métier.

Les performances de référence sont :

| Métrique | Valeur |
|---|---:|
| Recall | 0.8556 |
| F1-score | 0.5920 |
| ROC-AUC | 0.8175 |
| Brier score | 0.2020 |
Un outil open source tel qu'Evidently peut être utilisé pour
suivre les dérives des données et des performances.
En cas de dérive importante ou de baisse durable des performances,
les données doivent être analysées et un réentraînement du modèle
peut être envisagé.

