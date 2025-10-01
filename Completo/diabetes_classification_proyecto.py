# -*- coding: utf-8 -*-
"""Proyecto de ML - Clasificación de Diabetes

Predecir si un paciente tiene diabetes basado en medidas diagnósticas
"""

# 0. Pre-requisitos
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

assert sys.version_info >= (3, 7)

from packaging import version
import sklearn
assert version.parse(sklearn.__version__) >= version.parse("1.0.1")

# Configurar matplotlib para mostrar gráficos
plt.style.use('seaborn-v0_8')
np.random.seed(42)

"""# 1. Obteniendo los datos

*Proyecto de clasificación de diabetes. Su tarea es predecir si un paciente tiene diabetes 
basándose en medidas diagnósticas como glucosa, presión arterial, IMC, edad, etc.*

## Cargar los datos
"""

def load_diabetes_data():
    """Cargar datos de diabetes de indios Pima"""
    csv_path = Path("diabetes.csv")
    return pd.read_csv(csv_path)

diabetes = load_diabetes_data()

"""# 2. Verificando los Datos

## Revisando la estructura de los datos
"""

print("Primeras 5 filas del dataset:")
print(diabetes.head())

"""## Verificando el tipo de dato y los datos no nulos"""

print("\nInformación del dataset:")
diabetes.info()

"""## Analizando la distribución de clases"""

print("\nDistribución de la variable objetivo (Outcome):")
print(diabetes["Outcome"].value_counts())
print("\nProporción de clases:")
print(diabetes["Outcome"].value_counts(normalize=True))

"""## Describiendo las características

Descripción de las características numéricas:
"""

print("\nEstadísticas descriptivas:")
print(diabetes.describe())

"""Observamos que algunas variables tienen valores 0 que podrían ser problemáticos 
(como Glucose=0, BloodPressure=0, etc.)

## Histograma de distribuciones
"""

plt.rc('font', size=14)
plt.rc('axes', labelsize=14, titlesize=14)
plt.rc('legend', fontsize=14)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)

# Crear histogramas por clase
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
features = diabetes.columns[:-1]  # Todas excepto 'Outcome'

for i, feature in enumerate(features):
    row = i // 3
    col = i % 3
    
    # Histograma por clase
    diabetes[diabetes['Outcome'] == 0][feature].hist(alpha=0.5, label='No Diabetes', 
                                                     bins=20, ax=axes[row, col])
    diabetes[diabetes['Outcome'] == 1][feature].hist(alpha=0.5, label='Diabetes', 
                                                     bins=20, ax=axes[row, col])
    axes[row, col].set_title(feature)
    axes[row, col].legend()

plt.tight_layout()
plt.show()

"""Observaciones:
*   Glucose: Los diabéticos tienen valores más altos
*   BMI: Ligera diferencia entre clases
*   Age: Los diabéticos tienden a ser mayores
*   Insulin: Muchos valores en 0 (posibles valores faltantes)

# 3. Crear un Conjunto de Prueba (Test Set)

### Muestreo Aleatorio

Para asegurar reproducibilidad:
"""

np.random.seed(42)

from sklearn.model_selection import train_test_split

train_set, test_set = train_test_split(diabetes, test_size=0.2, random_state=42)

print(f"Conjunto de entrenamiento: {len(train_set)} muestras")
print(f"Conjunto de prueba: {len(test_set)} muestras")

"""### Muestreo Estratificado

Para mantener la proporción de clases:
"""

strat_train_set, strat_test_set = train_test_split(
    diabetes, test_size=0.2, stratify=diabetes["Outcome"], random_state=42)

"""Verificar la distribución estratificada:"""

print("Distribución en conjunto de entrenamiento:")
print(strat_train_set["Outcome"].value_counts(normalize=True))

print("\nDistribución en conjunto de prueba:")
print(strat_test_set["Outcome"].value_counts(normalize=True))

"""# 4. Análisis Exploratorio de Datos (EDA)

Trabajar solo con el conjunto de entrenamiento:
"""

diabetes_data = strat_train_set.copy()

"""## Análisis de Correlaciones"""

corr_matrix = diabetes_data.corr()

print("Correlación con Outcome:")
print(corr_matrix["Outcome"].sort_values(ascending=False))

"""## Visualización de Correlaciones"""

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
plt.title("Matriz de Correlación")
plt.tight_layout()
plt.show()

"""## Box Plots por Clase"""

fig, axes = plt.subplots(2, 4, figsize=(16, 8))
features = diabetes_data.columns[:-1]

for i, feature in enumerate(features):
    row = i // 4
    col = i % 4
    
    diabetes_data.boxplot(column=feature, by='Outcome', ax=axes[row, col])
    axes[row, col].set_title(f'{feature} by Diabetes Status')
    axes[row, col].set_xlabel('Outcome')

plt.tight_layout()
plt.show()

"""## Detección de Valores Anómalos (0s problemáticos)"""

# Identificar columnas que no deberían tener 0s
suspicious_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

print("Conteo de 0s en variables que no deberían tenerlos:")
for col in suspicious_zeros:
    zero_count = (diabetes_data[col] == 0).sum()
    print(f"{col}: {zero_count} valores en 0 ({zero_count/len(diabetes_data)*100:.1f}%)")

"""## Experimentando con Nuevas Características"""

print("Columnas disponibles:")
print(diabetes_data.columns.tolist())

# Crear nuevas características
diabetes_data["glucose_bmi"] = diabetes_data["Glucose"] * diabetes_data["BMI"]
diabetes_data["age_glucose"] = diabetes_data["Age"] * diabetes_data["Glucose"]
diabetes_data["insulin_glucose"] = diabetes_data["Insulin"] * diabetes_data["Glucose"]

# Recalcular correlaciones
corr_matrix = diabetes_data.corr()
print("\nCorrelación con Outcome (incluyendo nuevas features):")
print(corr_matrix["Outcome"].sort_values(ascending=False))

"""# 5. Preparar los datos para algoritmos de ML

Separar características y variable objetivo:
"""

diabetes_features = strat_train_set.drop("Outcome", axis=1)
diabetes_labels = strat_train_set["Outcome"].copy()

"""## Data Cleaning

### Manejo de valores 0 problemáticos"""

print("Valores faltantes por columna:")
print(diabetes_features.isnull().sum())

# Reemplazar 0s problemáticos con NaN para imputación
diabetes_features_clean = diabetes_features.copy()
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in zero_cols:
    diabetes_features_clean[col] = diabetes_features_clean[col].replace(0, np.nan)

print("\nValores NaN después de limpiar 0s problemáticos:")
print(diabetes_features_clean.isnull().sum())

"""### Imputación de Valores Faltantes"""

from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")
diabetes_features_imputed = imputer.fit_transform(diabetes_features_clean)

# Convertir de vuelta a DataFrame
diabetes_features_imputed = pd.DataFrame(
    diabetes_features_imputed, 
    columns=diabetes_features_clean.columns,
    index=diabetes_features_clean.index
)

print("Verificar que no hay valores faltantes:")
print(diabetes_features_imputed.isnull().sum())

"""## Escalado de Características"""

from sklearn.preprocessing import StandardScaler

std_scaler = StandardScaler()
diabetes_features_scaled = std_scaler.fit_transform(diabetes_features_imputed)

"""## Pipelines de Transformación"""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

# Pipeline completo para preprocessing
preprocessing_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

diabetes_prepared = preprocessing_pipeline.fit_transform(diabetes_features_clean)
print(f"Shape final después del preprocessing: {diabetes_prepared.shape}")

"""# 6. Selección y Entrenamiento de Modelos

## Entrenamiento y Evaluación en el Training Set"""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# Crear pipeline completo con preprocesamiento
def create_zero_replacement_pipeline():
    """Pipeline que maneja los 0s problemáticos"""
    features_clean = diabetes_features.copy()
    zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    for col in zero_cols:
        features_clean[col] = features_clean[col].replace(0, np.nan)
    
    return features_clean

# Regresión Logística
log_reg = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(random_state=42))
])

# Preparar datos limpios
features_for_training = create_zero_replacement_pipeline()
log_reg.fit(features_for_training, diabetes_labels)

"""Evaluar en el conjunto de entrenamiento:"""

diabetes_predictions = log_reg.predict(features_for_training)
diabetes_predictions_proba = log_reg.predict_proba(features_for_training)[:, 1]

print("Predicciones (primeras 10):", diabetes_predictions[:10])
print("Probabilidades (primeras 10):", diabetes_predictions_proba[:10].round(3))
print("Valores reales (primeras 10):", diabetes_labels.iloc[:10].values)

"""**Métricas de clasificación:**"""

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

accuracy = accuracy_score(diabetes_labels, diabetes_predictions)
precision = precision_score(diabetes_labels, diabetes_predictions)
recall = recall_score(diabetes_labels, diabetes_predictions)
f1 = f1_score(diabetes_labels, diabetes_predictions)

print(f"Accuracy: {accuracy:.3f}")
print(f"Precision: {precision:.3f}")
print(f"Recall: {recall:.3f}")
print(f"F1-Score: {f1:.3f}")

print("\nMatriz de Confusión:")
print(confusion_matrix(diabetes_labels, diabetes_predictions))

"""**Probar otros modelos:**"""

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Árbol de decisión
tree_clf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

tree_clf.fit(features_for_training, diabetes_labels)
tree_predictions = tree_clf.predict(features_for_training)
tree_accuracy = accuracy_score(diabetes_labels, tree_predictions)
print(f"\nÁrbol de Decisión - Accuracy: {tree_accuracy:.3f}")

# Random Forest
forest_clf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(random_state=42))
])

forest_clf.fit(features_for_training, diabetes_labels)
forest_predictions = forest_clf.predict(features_for_training)
forest_accuracy = accuracy_score(diabetes_labels, forest_predictions)
print(f"Random Forest - Accuracy: {forest_accuracy:.3f}")

# SVM
svm_clf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", SVC(random_state=42, probability=True))
])

svm_clf.fit(features_for_training, diabetes_labels)
svm_predictions = svm_clf.predict(features_for_training)
svm_accuracy = accuracy_score(diabetes_labels, svm_predictions)
print(f"SVM - Accuracy: {svm_accuracy:.3f}")

"""## Validación Cruzada"""

from sklearn.model_selection import cross_val_score

def display_scores(scores):
    print("Scores:", scores)
    print("Mean:", scores.mean())
    print("Standard deviation:", scores.std())

print("\n=== Validación Cruzada ===")

# Regresión Logística
log_scores = cross_val_score(log_reg, features_for_training, diabetes_labels,
                             scoring="accuracy", cv=10)
print("\nRegresión Logística:")
display_scores(log_scores)

# Random Forest
forest_scores = cross_val_score(forest_clf, features_for_training, diabetes_labels,
                                scoring="accuracy", cv=10)
print("\nRandom Forest:")
display_scores(forest_scores)

# F1 Score (importante para clases desbalanceadas)
print("\n=== F1 Score en Validación Cruzada ===")

log_f1_scores = cross_val_score(log_reg, features_for_training, diabetes_labels,
                                scoring="f1", cv=10)
print("\nRegresión Logística F1:")
display_scores(log_f1_scores)

forest_f1_scores = cross_val_score(forest_clf, features_for_training, diabetes_labels,
                                   scoring="f1", cv=10)
print("\nRandom Forest F1:")
display_scores(forest_f1_scores)

"""## Evaluación Final en Test Set"""

# Preparar test set (limpiar 0s problemáticos)
test_features = strat_test_set.drop("Outcome", axis=1).copy()
test_labels = strat_test_set["Outcome"].copy()

zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    test_features[col] = test_features[col].replace(0, np.nan)

# Evaluar mejor modelo (Random Forest)
final_predictions = forest_clf.predict(test_features)
final_predictions_proba = forest_clf.predict_proba(test_features)[:, 1]

# Métricas finales
final_accuracy = accuracy_score(test_labels, final_predictions)
final_precision = precision_score(test_labels, final_predictions)
final_recall = recall_score(test_labels, final_predictions)
final_f1 = f1_score(test_labels, final_predictions)

print(f"\n=== EVALUACIÓN FINAL ===")
print(f"Accuracy en Test Set: {final_accuracy:.3f}")
print(f"Precision en Test Set: {final_precision:.3f}")
print(f"Recall en Test Set: {final_recall:.3f}")
print(f"F1-Score en Test Set: {final_f1:.3f}")

print("\nMatriz de Confusión - Test Set:")
print(confusion_matrix(test_labels, final_predictions))

print("\nReporte de Clasificación - Test Set:")
print(classification_report(test_labels, final_predictions))

"""## Análisis de Importancia de Características"""

# Obtener importancias del Random Forest
importances = forest_clf.named_steps['classifier'].feature_importances_
feature_names = diabetes_features.columns

# Crear DataFrame para mejor visualización
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print("\n=== IMPORTANCIA DE CARACTERÍSTICAS ===")
print(feature_importance)

# Visualizar importancias
plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Importance')
plt.title('Feature Importances - Random Forest')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

"""## Curva ROC"""

from sklearn.metrics import roc_curve, auc

fpr, tpr, thresholds = roc_curve(test_labels, final_predictions_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.show()

print(f"AUC-ROC Score: {roc_auc:.3f}")

print("\n=== PROYECTO COMPLETADO ===")
print("El modelo Random Forest es el mejor con:")
print(f"- Accuracy: {final_accuracy:.3f}")
print(f"- F1-Score: {final_f1:.3f}")
print(f"- AUC-ROC: {roc_auc:.3f}")