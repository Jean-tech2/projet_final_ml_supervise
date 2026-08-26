
---

# 2. `MODEL_CARD.md`

Voici le contenu pour ta **Model Card** :

```markdown
# Model Card — Telco Customer Churn

## 1. Présentation

Cette Model Card décrit le modèle de Machine Learning développé
pour prédire le risque de résiliation des clients d'un opérateur
télécom.

Le modèle final est une **Logistic Regression** optimisée avec
Optuna et calibrée avec la méthode **Sigmoid / Platt Scaling**.

---

## 2. Utilisation prévue

Le modèle est destiné à aider une équipe de rétention à identifier
les clients présentant un risque élevé de churn.

Il permet de prioriser les actions de fidélisation et de concentrer
les efforts sur les clients considérés comme les plus susceptibles
de résilier leur abonnement.

Le modèle constitue un outil d'aide à la décision.

---

## 3. Variable cible

La variable cible est :

`Churn`

Elle indique si le client a résilié son abonnement.

La variable `customerID` est exclue des variables utilisées pour
l'entraînement du modèle.

---

## 4. Modèle

Le modèle final est :

**Logistic Regression**

Calibration :

**Sigmoid / Platt Scaling**

L'optimisation des hyperparamètres a été réalisée avec Optuna.

Nombre d'essais :

**60**

Meilleur Recall moyen en validation croisée :

**0.8388**

---

## 5. Performances sur le jeu de test

Les performances obtenues avant calibration sont :

| Métrique | Valeur |
|---|---:|
| Recall | 0.8556 |
| F1-score | 0.5920 |
| ROC-AUC | 0.8175 |
| Brier score | 0.2020 |

Après calibration :

| Métrique | Valeur |
|---|---:|
| Brier score | 0.1476 |
| ROC-AUC | 0.8131 |

La calibration a permis d'améliorer le Brier score.

---

## 6. Seuil de décision

Le seuil de décision utilisé en production est :

**0.09**

Le seuil classique de 0.5 n'est donc pas utilisé.

Ce choix est lié aux coûts métier associés aux erreurs :

- Faux négatif : **200 €**
- Faux positif : **20 €**

Le faux négatif est donc dix fois plus coûteux que le faux positif.

Le seuil de 0.09 cherche ainsi à favoriser la détection des clients
susceptibles de churner.

---

## 7. Interprétabilité

L'interprétation du modèle a été réalisée avec SHAP.

L'analyse de l'importance globale montre notamment que les variables
suivantes jouent un rôle important dans les prédictions :

- `tenure`
- `MonthlyCharges`
- `PaperlessBilling`
- `SeniorCitizen`

La variable `tenure` est la variable présentant la plus forte
importance SHAP globale dans l'analyse réalisée.

SHAP permet également d'expliquer individuellement les prédictions
du modèle.

---

## 8. Déploiement

Le modèle final est sauvegardé dans :

`artifacts/final_model.joblib`

Le seuil métier est sauvegardé dans :

`artifacts/threshold.json`

Les métadonnées sont sauvegardées dans :

`artifacts/model_metadata.json`

Le modèle est exposé via une API FastAPI.

Les endpoints disponibles sont :

- `GET /health`
- `GET /model-info`
- `POST /predict`

---

## 9. Tests

Le modèle et l'API ont été testés avec pytest.

Résultat :

**8 tests réussis sur 8.**

Les tests vérifient notamment le fonctionnement de l'API,
la validité des probabilités, la validité du seuil et la cohérence
des prédictions.

---

## 10. Limites

Le modèle ne garantit pas qu'un client va réellement résilier.

Il fournit une estimation du risque à partir des données disponibles.

Les performances peuvent être affectées par :

- une évolution du comportement des clients ;
- une modification de la population étudiée ;
- des changements dans les offres commerciales ;
- une dégradation de la qualité des données ;
- une dérive des variables d'entrée.

Le modèle doit donc être considéré comme un outil d'aide à la
décision et faire l'objet d'un suivi régulier.