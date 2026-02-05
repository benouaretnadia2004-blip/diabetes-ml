import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt


# Chargement du dataset
data = pd.read_csv("diabetes.csv")
print("Aperçu initial :")
print(data.head())

# Remplacer les 0 par NA
cols_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data[cols_zero] = data[cols_zero].replace(0, np.nan)

print("\nValeurs manquantes après remplacement :")
print(data.isna().sum())

# Suppression colonnes trop incomplètes
data = data.drop(['SkinThickness', 'Insulin'], axis=1)

# Suppression lignes restantes
data = data.dropna(subset=['Glucose', 'BloodPressure', 'BMI'])
data = data.reset_index(drop=True)

print("\nDonnées après nettoyage :")
print(data.head())
print("\nNombre de valeurs manquantes après nettoyage final :")
print(data.isna().sum())
# VISUALISATION (EDA)

print("\nRésumé statistique :")
print(data.describe())

print("\nInfo dataset :")
print(data.info())

# Heatmap des NA
plt.figure(figsize=(8,5))
sns.heatmap(data.isna(), cbar=False)
plt.title("Valeurs manquantes")
plt.show()

# Distributions
data.hist(figsize=(12,10))
plt.suptitle("Distribution des variables")
plt.tight_layout()
plt.show()

# Boxplots
plt.figure(figsize=(12,8))
sns.boxplot(data=data)
plt.xticks(rotation=45)
plt.title("Boxplots")
plt.show()

# Corrélation
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Matrice de corrélation")
plt.show()

#  Définition X et y
X = data.drop('Outcome', axis=1)
y = data['Outcome']

from imblearn.over_sampling import SMOTE
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X, y)

print("\nTaille avant SMOTE :", X.shape)
print("Taille après SMOTE :", X_resampled.shape)
# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# Normalisation
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nTaille du train :", X_train.shape)
print("Taille du test :", X_test.shape)


# Importation du classificateur Arbre de Décision
from sklearn.tree import DecisionTreeClassifier

# Importation des métriques pour évaluer le modèle : accuracy, F1-score, matrice de confusion et rapport complet
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

# Importation de GridSearchCV pour optimiser les hyperparamètres
from sklearn.model_selection import GridSearchCV

# Définition de la grille des paramètres à tester pour l'arbre
param_grid = {
    "criterion": ["gini", "entropy"],  # Critère pour mesurer la qualité de la séparation
  #  gini Mesure l’impureté d’un nœud et entropy mesure le désordre dans les classes du nœud.
    "max_depth": [None, 3, 5, 7, 10, 15, 20]  # Profondeur maximale de l'arbre (None = pas de limite)
}

# Création de l'objet GridSearchCV pour tester toutes les combinaisons de paramètres
grid_dt = GridSearchCV(
    DecisionTreeClassifier(random_state=42),  # Classificateur à optimiser
    param_grid,  # Grille des paramètres
    cv=5,  # Validation croisée à 5 plis
    scoring="f1",  # Critère d’évaluation choisi : F1-score
    n_jobs=-1  # Utilisation de tous les cœurs pour accélérer le calcul
)

# Entraînement de GridSearchCV sur les données d'entraînement pour trouver les meilleurs paramètres
grid_dt.fit(X_train, y_train)

# Affichage des meilleurs paramètres trouvés par GridSearchCV
print("\n=== Meilleurs paramètres Decision Tree ===")
print(grid_dt.best_params_)

# Récupération du meilleur modèle entraîné avec les meilleurs paramètres
dt = grid_dt.best_estimator_

# Entraînement du modèle final sur toutes les données d'entraînement
dt.fit(X_train, y_train)

# Prédiction sur les données de test
y_pred_dt = dt.predict(X_test)

# Affichage des performances du modèle
print("\n=== Decision Tree ===")
print("Accuracy :", accuracy_score(y_test, y_pred_dt))  # Proportion de bonnes prédictions
print("F1-score :", f1_score(y_test, y_pred_dt))  # Équilibre entre précision et rappel
print("\nRapport :")
print(classification_report(y_test, y_pred_dt))  # Rapport détaillé avec précision, rappel et F1-score pour chaque classe

# Tracé de la matrice de confusion pour visualiser les erreurs de classification
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred_dt),
            annot=True, fmt="d", cmap="Purples")
plt.title("Confusion Matrix – Decision Tree")
plt.xlabel("Predicted")  # Axe X = classes prédites
plt.ylabel("Actual")     # Axe Y = classes réelles
plt.show()

# Récupération de l'importance de chaque variable dans l'arbre
importances = dt.feature_importances_
feature_names = X.columns  # Noms des colonnes/features

# Tracé d'un graphique pour visualiser l'importance de chaque variable
plt.figure(figsize=(7,5))
sns.barplot(x=importances, y=feature_names)
plt.title("Importance des variables")
plt.show()

#knn
#importer lalgo knn
from sklearn.neighbors import KNeighborsClassifier  
#Importe les métriques pour évaluer le modèle
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
# 10. Choix du meilleur k
# ------------------------------------
#On teste plusieurs valeurs de k pour savoir laquelle donne les meilleures performances.
k_values = [3, 5, 7, 9, 11]
accuracies = []   # #stocke l’accuracy pour chaque k
best_k = None #garde la meilleure valeur de k
best_acc = 0 #garde la meilleure accuracy trouvée

print("Test des valeurs de k :")
for k in k_values:
   # on crée un modèle KNN en fixant le nombre de voisins à k=3
    model = KNeighborsClassifier(n_neighbors=k) # creation du modele
    model.fit(X_train, y_train) #Entraînement du modèle sur les données d’apprentissage. 
    #On utilise le modèle pour prédire si les patients du test sont diabétiques ou non.
    pred = model.predict(X_test) 
    
    acc = accuracy_score(y_test, pred)# on calcule l'accuracy 
    accuracies.append(acc)    # <-- Save accuracy pour graphe accuracy vs K
    
    print(f"k={k} → Accuracy={acc}")

    if acc > best_acc:
        best_acc = acc
        best_k = k

print("\n Meilleur k =", best_k)

# ------------------------------------
# 11. Modèle final
# ------------------------------------
knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train, y_train)

pred_knn = knn.predict(X_test)

# ------------------------------------
# 12. Scores textuels
# ------------------------------------
print("\n Résultats finaux :")
print("Accuracy :", accuracy_score(y_test, pred_knn))
print("F1-score :", f1_score(y_test, pred_knn))

# Matrice de confusion
cm = confusion_matrix(y_test, pred_knn)
print("\n Matrice de confusion :")
print(cm)

# Rapport de classification
print("\n Rapport de classification :")
print(classification_report(y_test, pred_knn))

# ------------------------------------
# 13. Matrice de confusion (heatmap)
# ------------------------------------
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
plt.title("Matrice de confusion")
plt.xlabel("Prédictions")
plt.ylabel("Vérités")
plt.show()

# ------------------------------------
# 14. Courbe ROC + AUC
# ------------------------------------
y_prob = knn.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("Courbe ROC")
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.legend()
plt.show()

# ------------------------------------
# 15. Courbe Accuracy vs K
# ------------------------------------
plt.figure(figsize=(6, 4))
plt.plot(k_values, accuracies, marker="o")
plt.title("Accuracy en fonction de k")
plt.xlabel("Valeur de k")
plt.ylabel("Accuracy")
plt.grid(True)
plt.show()


from sklearn.svm import SVC
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve
)


from sklearn.model_selection import GridSearchCV

# Paramètres à tester
param_grid_svm = {
    "kernel": ["linear", "rbf", "poly", "sigmoid"],
    "C": [0.1, 1, 10, 50, 100],
    "gamma": ["scale", "auto"]
}

grid_svm = GridSearchCV(
    SVC(probability=True, random_state=42),
    param_grid_svm,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid_svm.fit(X_train, y_train)

print("\n=== Meilleurs paramètres SVM ===")
print(grid_svm.best_params_)

# Meilleur modèle SVM
svm_best = grid_svm.best_estimator_
svm_best.fit(X_train, y_train)

# Prédictions
y_pred_svm = svm_best.predict(X_test)
y_prob_svm = svm_best.predict_proba(X_test)[:,1]

# Performances
print("\n=== SVM ===")
print("Accuracy :", accuracy_score(y_test, y_pred_svm))
print("F1-score :", f1_score(y_test, y_pred_svm))
print("\nRapport :")
print(classification_report(y_test, y_pred_svm))

# Matrice de confusion
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred_svm), annot=True, fmt='d', cmap="Oranges")
plt.title("Confusion Matrix – SVM")
plt.xlabel("Predictions")
plt.ylabel("Actual")
plt.show()

# Courbe ROC + AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob_svm)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Courbe ROC – SVM")
plt.legend()
plt.show()



