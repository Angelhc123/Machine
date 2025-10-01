# -*- coding: utf-8 -*-
"""Proyecto de ML - Regresión de Seguros Médicos

Predecir el costo de seguros médicos basado en características demográficas y de salud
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

*Proyecto de predicción de costos de seguros médicos. Su tarea es predecir el costo del seguro médico 
basándose en características como edad, sexo, IMC, número de hijos, si fuma y región.*

## Cargar los datos
"""

def load_insurance_data():
    """Cargar datos de seguros médicos"""
    csv_path = Path("insurance.csv")
    return pd.read_csv(csv_path)

insurance = load_insurance_data()

"""# 2. Verificando los Datos

## Revisando la estructura de los datos
"""

print("Primeras 5 filas del dataset:")
print(insurance.head())

"""## Verificando el tipo de dato y los datos no nulos"""

print("\nInformación del dataset:")
insurance.info()

"""## Analizando los valores únicos de las características categóricas"""

print("\nValores únicos por columna categórica:")
categorical_cols = ['sex', 'smoker', 'region']
for col in categorical_cols:
    print(f"\n{col}:")
    print(insurance[col].value_counts())

"""## Describiendo las características

Descripción de las características numéricas:
"""

print("\nEstadísticas descriptivas:")
print(insurance.describe())

"""El costo de seguros va desde $1,121 hasta $63,770 con una media de $13,270.

## Histograma de distribuciones
"""

plt.rc('font', size=14)
plt.rc('axes', labelsize=14, titlesize=14)
plt.rc('legend', fontsize=14)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)

# Seleccionar solo columnas numéricas para histogramas
numeric_cols = insurance.select_dtypes(include=[np.number])
numeric_cols.hist(bins=50, figsize=(15, 10))
plt.suptitle("Distribución de Variables Numéricas", fontsize=16)
plt.tight_layout()
plt.show()

"""Observaciones:
*   Edad: Distribución uniforme entre 18-64 años
*   BMI: Distribución aproximadamente normal
*   Charges: Distribución con sesgo hacia la derecha (cola pesada)
*   Children: La mayoría tiene 0-2 hijos

# 3. Crear un Conjunto de Prueba (Test Set)

### Muestreo Aleatorio

Para asegurarnos de que los resultados son reproducibles:
"""

np.random.seed(42)

from sklearn.model_selection import train_test_split

train_set, test_set = train_test_split(insurance, test_size=0.2, random_state=42)

print(f"Conjunto de entrenamiento: {len(train_set)} muestras")
print(f"Conjunto de prueba: {len(test_set)} muestras")

"""### Muestreo Estratificado

Los fumadores tienen costos significativamente más altos. Vamos a asegurar representatividad:
"""

insurance["charges"].hist(bins=50, figsize=(8, 4))
plt.title("Distribución de Costos de Seguros")
plt.xlabel("Charges ($)")
plt.ylabel("Frequency")
plt.show()

# Crear categorías de costo para muestreo estratificado
insurance["cost_cat"] = pd.cut(insurance["charges"],
                               bins=[0., 10000, 20000, 30000, 50000, np.inf],
                               labels=[1, 2, 3, 4, 5])

insurance["cost_cat"].value_counts().sort_index().plot.bar(rot=0, grid=True)
plt.xlabel("Cost category")
plt.ylabel("Number of individuals")
plt.title("Distribución por Categoría de Costo")
plt.show()

strat_train_set, strat_test_set = train_test_split(
    insurance, test_size=0.2, stratify=insurance["cost_cat"], random_state=42)

"""Visualizar cómo fue la división estratificada."""

print("Proporción por categoría en test set:")
print(strat_test_set["cost_cat"].value_counts() / len(strat_test_set))

# Eliminar la columna auxiliar
for set_ in (strat_train_set, strat_test_set):
    set_.drop("cost_cat", axis=1, inplace=True)

"""# 4. Análisis Exploratorio de Datos (EDA)

Nos aseguramos de **solo** explorar el train-set:
"""

insurance_data = strat_train_set.copy()

"""## Análisis de Correlaciones"""

# Crear variables dummy para análisis de correlación
insurance_encoded = pd.get_dummies(insurance_data, drop_first=True)
corr_matrix = insurance_encoded.corr()

print("Correlación with charges:")
print(corr_matrix["charges"].sort_values(ascending=False))

"""## Visualización de Correlaciones"""

plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
plt.title("Matriz de Correlación")
plt.tight_layout()
plt.show()

"""## Scatter Plots de Variables Clave"""

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Age vs Charges
axes[0,0].scatter(insurance_data["age"], insurance_data["charges"], alpha=0.6)
axes[0,0].set_xlabel("Age")
axes[0,0].set_ylabel("Charges")
axes[0,0].set_title("Age vs Charges")

# BMI vs Charges
axes[0,1].scatter(insurance_data["bmi"], insurance_data["charges"], alpha=0.6)
axes[0,1].set_xlabel("BMI")
axes[0,1].set_ylabel("Charges")
axes[0,1].set_title("BMI vs Charges")

# Smoker vs Charges (boxplot)
insurance_data.boxplot(column='charges', by='smoker', ax=axes[1,0])
axes[1,0].set_title("Charges by Smoker Status")
axes[1,0].set_xlabel("Smoker")

# Children vs Charges (boxplot)
insurance_data.boxplot(column='charges', by='children', ax=axes[1,1])
axes[1,1].set_title("Charges by Number of Children")
axes[1,1].set_xlabel("Children")

plt.tight_layout()
plt.show()

"""## Experimentando con Combinaciones de Atributos"""

print("Columnas disponibles:")
print(insurance_data.columns.tolist())

# Crear nuevas características
insurance_data["age_bmi_interaction"] = insurance_data["age"] * insurance_data["bmi"]
insurance_data["smoker_age"] = insurance_data["age"] * (insurance_data["smoker"] == "yes").astype(int)

# Recalcular correlaciones
insurance_encoded = pd.get_dummies(insurance_data, drop_first=True)
corr_matrix = insurance_encoded.corr()
print("\nCorrelación con charges (incluyendo nuevas features):")
print(corr_matrix["charges"].sort_values(ascending=False))

"""# 5. Preparar los datos para algoritmos de ML

Separar características y variable objetivo:
"""

insurance_features = strat_train_set.drop("charges", axis=1)
insurance_labels = strat_train_set["charges"].copy()

"""## Data Cleaning

Verificar valores faltantes:
"""

print("Valores faltantes por columna:")
print(insurance_features.isnull().sum())

"""No hay valores faltantes en este dataset.

## Manejo de Variables Categóricas"""

insurance_cat = insurance_features[["sex", "smoker", "region"]]
print("Variables categóricas:")
print(insurance_cat.head())

"""### OneHotEncoder para variables nominales"""

from sklearn.preprocessing import OneHotEncoder

cat_encoder = OneHotEncoder(sparse_output=False)
insurance_cat_1hot = cat_encoder.fit_transform(insurance_cat)

print("Shape después de One-Hot Encoding:", insurance_cat_1hot.shape)
print("Nombres de características:")
print(cat_encoder.get_feature_names_out())

"""## Escalado de Características"""

from sklearn.preprocessing import StandardScaler

# Seleccionar variables numéricas
insurance_num = insurance_features.select_dtypes(include=[np.number])
print("Variables numéricas:", insurance_num.columns.tolist())

std_scaler = StandardScaler()
insurance_num_scaled = std_scaler.fit_transform(insurance_num)

"""## Pipelines de Transformación"""

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import make_column_selector

num_pipeline = Pipeline([
    ("scaler", StandardScaler()),
])

cat_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessing = ColumnTransformer([
    ("num", num_pipeline, make_column_selector(dtype_include=np.number)),
    ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
])

insurance_prepared = preprocessing.fit_transform(insurance_features)
print(f"Shape final después del preprocessing: {insurance_prepared.shape}")

"""# 6. Selección y Entrenamiento de Modelos

## Entrenamiento y Evaluación en el Training Set"""

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

lin_reg = make_pipeline(preprocessing, LinearRegression())
lin_reg.fit(insurance_features, insurance_labels)

"""Evaluar en algunas muestras de entrenamiento:"""

insurance_predictions = lin_reg.predict(insurance_features)
print("Predicciones (primeras 5):", insurance_predictions[:5].round(2))
print("Valores reales (primeras 5):", insurance_labels.iloc[:5].values)

"""Calcular errores:"""

error_ratios = insurance_predictions[:5] / insurance_labels.iloc[:5].values - 1
print("Errores relativos:", [f"{100 * ratio:.1f}%" for ratio in error_ratios])

"""**Error en entrenamiento - regresión lineal:**"""

from sklearn.metrics import mean_squared_error, root_mean_squared_error

lin_rmse = root_mean_squared_error(insurance_labels, insurance_predictions)
print(f"RMSE Regresión Lineal: ${lin_rmse:.2f}")

"""**Probar otros modelos:**"""

from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# Árbol de decisión
tree_reg = make_pipeline(preprocessing, DecisionTreeRegressor(random_state=42))
tree_reg.fit(insurance_features, insurance_labels)

tree_predictions = tree_reg.predict(insurance_features)
tree_rmse = root_mean_squared_error(insurance_labels, tree_predictions)
print(f"RMSE Árbol de Decisión: ${tree_rmse:.2f}")

# Random Forest
forest_reg = make_pipeline(preprocessing, RandomForestRegressor(random_state=42))
forest_reg.fit(insurance_features, insurance_labels)

forest_predictions = forest_reg.predict(insurance_features)
forest_rmse = root_mean_squared_error(insurance_labels, forest_predictions)
print(f"RMSE Random Forest: ${forest_rmse:.2f}")

"""## Validación Cruzada"""

from sklearn.model_selection import cross_val_score

def display_scores(scores):
    print("Scores:", scores)
    print("Mean:", scores.mean())
    print("Standard deviation:", scores.std())

print("\n=== Validación Cruzada ===")

# Regresión Lineal
lin_scores = cross_val_score(lin_reg, insurance_features, insurance_labels,
                             scoring="neg_root_mean_squared_error", cv=10)
print("\nRegresión Lineal:")
display_scores(-lin_scores)

# Random Forest
forest_scores = cross_val_score(forest_reg, insurance_features, insurance_labels,
                                scoring="neg_root_mean_squared_error", cv=10)
print("\nRandom Forest:")
display_scores(-forest_scores)

"""## Evaluación Final en Test Set"""

# Preparar test set
test_features = strat_test_set.drop("charges", axis=1)
test_labels = strat_test_set["charges"].copy()

# Evaluar mejor modelo
final_predictions = forest_reg.predict(test_features)
final_rmse = root_mean_squared_error(test_labels, final_predictions)

print(f"\n=== EVALUACIÓN FINAL ===")
print(f"RMSE en Test Set: ${final_rmse:.2f}")
print(f"Error relativo promedio: {final_rmse / test_labels.mean() * 100:.1f}%")

"""## Análisis de Importancia de Características"""

# Obtener importancias del Random Forest
feature_names = preprocessing.get_feature_names_out()
importances = forest_reg.named_steps['randomforestregressor'].feature_importances_

# Crear DataFrame para mejor visualización
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print("\n=== IMPORTANCIA DE CARACTERÍSTICAS ===")
print(feature_importance.head(10))

# Visualizar importancias
plt.figure(figsize=(10, 6))
plt.barh(feature_importance.head(10)['feature'], feature_importance.head(10)['importance'])
plt.xlabel('Importance')
plt.title('Top 10 Feature Importances')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\n=== PROYECTO COMPLETADO ===")
print("El modelo Random Forest es el mejor con un RMSE de ${:.2f}".format(final_rmse))