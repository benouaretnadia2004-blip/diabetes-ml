# Importation des bibliothèques
import pandas as pd               # Pour manipuler les données sous forme de DataFrame
import numpy as np                # Pour les calculs numériques et les manipulations de données
from sklearn.model_selection import train_test_split  # Pour diviser les données en train et test
from sklearn.preprocessing import StandardScaler      # Pour normaliser/standardiser les variables
import seaborn as sns             # Pour la visualisation des données
import matplotlib.pyplot as plt   # Pour créer des graphiques

# Chargement du dataset
data = pd.read_csv("diabetes.csv")  # Lecture du fichier CSV contenant les données
print("Aperçu initial :")
print(data.head())                  # Affiche les 5 premières lignes pour avoir un aperçu du dataset
# Remplacer les 0 par NA
cols_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
data[cols_zero] = data[cols_zero].replace(0, np.nan)  # Les 0 dans ces colonnes sont remplacés par NaN
print("\nValeurs manquantes après remplacement :")
print(data.isna().sum())  # Affiche combien de valeurs manquantes il y a par colonne
# Suppression colonnes trop incomplètes
data = data.drop(['SkinThickness', 'Insulin'], axis=1)  # Supprime les colonnes trop de valeurs manquantes
# Suppression lignes restantes
data = data.dropna(subset=['Glucose', 'BloodPressure', 'BMI'])  # Supprime les lignes où ces colonnes ont NaN
data = data.reset_index(drop=True)  # Réinitialise l'index après suppression
print("\nDonnées après nettoyage :")
print(data.head())
print("\nNombre de valeurs manquantes après nettoyage final :")
print(data.isna().sum())
# VISUALISATION (EDA)
print("\nRésumé statistique :")
print(data.describe())  # Affiche statistiques descriptives pour chaque colonne

print("\nInfo dataset :")
print(data.info())      # Informations générales : type des colonnes et valeurs non-null
# Heatmap des NA
plt.figure(figsize=(8,5))
sns.heatmap(data.isna(), cbar=False)  # Visualisation des valeurs manquantes
plt.title("Valeurs manquantes")
plt.show()
# Distributions
data.hist(figsize=(12,10))  # Histogrammes de toutes les colonnes
plt.suptitle("Distribution des variables")
plt.tight_layout()
plt.show()

# Boxplots
plt.figure(figsize=(12,8))
sns.boxplot(data=data)       # Affiche la distribution et les outliers
plt.xticks(rotation=45)
plt.title("Boxplots")
plt.show()
# Corrélation
plt.figure(figsize=(10,8))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")  # Matrice de corrélation
plt.title("Matrice de corrélation")
plt.show()

# Définition X et y
X = data.drop('Outcome', axis=1)  # Variables explicatives
y = data['Outcome']               # Variable cible

from imblearn.over_sampling import SMOTE #  Les classes sont déséquilibrées (moins de diabétiques)
# SMOTE génère des échantillons synthétiques pour équilibrer le dataset.
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X, y)  # Rééquilibrage des classes avec SMOTE
print("\nTaille avant SMOTE :", X.shape)
print("Taille après SMOTE :", X_resampled.shape)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# Normalisation
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # Standardisation du train
X_test = scaler.transform(X_test)        # Application des mêmes transformations sur le test
print("\nTaille du train :", X_train.shape)
print("Taille du test :", X_test.shape)
# Import pour arbre de décision
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV
# Définition de la grille de paramètres
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [None, 3, 5, 7, 10, 15, 20]
}
grid_dt = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)
grid_dt.fit(X_train, y_train)
print("\n=== Meilleurs paramètres Decision Tree ===")
print(grid_dt.best_params_)

# meilleur modèle On récupère l’arbre optimal et on l’entraîne sur le dataset complet.
dt = grid_dt.best_estimator_
dt.fit(X_train, y_train)

# Prédictions
y_pred_dt = dt.predict(X_test)
# Performances
print("\n=== Decision Tree ===")
print("Accuracy :", accuracy_score(y_test, y_pred_dt))
print("F1-score :", f1_score(y_test, y_pred_dt))
print("\nRapport :")
print(classification_report(y_test, y_pred_dt))
# Matrice de confusion
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred_dt),
            annot=True, fmt="d", cmap="Purples")
plt.title("Confusion Matrix – Decision Tree")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
# Importance des features  Permet de voir quelles variables influencent le plus
 # la décision de l’arbre (glucose, BMI, âge, etc.).
importances = dt.feature_importances_
feature_names = X.columns

plt.figure(figsize=(7,5))
sns.barplot(x=importances, y=feature_names)
plt.title("Importance des variables")
plt.show()

