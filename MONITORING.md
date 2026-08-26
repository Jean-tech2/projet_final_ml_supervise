# Plan de monitoring — Telco Customer Churn

## 1. Data drift

Surveiller l'évolution des distributions des variables :

- tenure
- MonthlyCharges
- TotalCharges
- Contract
- InternetService
- PaymentMethod

## 2. Prediction drift

Surveiller :

- la proportion de prédictions Churn = Yes ;
- la distribution des probabilités ;
- la probabilité moyenne de churn.

## 3. Concept drift

Lorsque les vraies valeurs de Churn deviennent disponibles, comparer les performances actuelles avec celles observées pendant le développement.

## 4. Performance drift

Surveiller :

- Recall ;
- F1 ;
- ROC-AUC ;
- Brier Score ;
- coût métier.

## 5. Coût métier

Le coût métier est calculé selon :

`coût = 200 × FN + 20 × FP`

## 6. Fréquence

Une surveillance régulière est recommandée.

## 7. Action en cas d'alerte

1. Vérifier la qualité des nouvelles données.
2. Identifier les variables responsables.
3. Vérifier les performances.
4. Analyser le changement de population.
5. Envisager un réentraînement si nécessaire.