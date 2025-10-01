# -*- coding: utf-8 -*-
"""Proyecto de ML - Clasificación de Diabetes - Versión 1

Exploración inicial del dataset de diabetes para predecir si un paciente tiene diabetes
"""

# 0. Pre-requisitos

import sys

assert sys.version_info >= (3, 7)

from packaging import version
import sklearn

assert version.parse(sklearn.__version__) >= version.parse("1.0.1")

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

"""# 1. Obteniendo los datos

*Proyecto de diabetes de indios Pima. Su tarea es predecir si un paciente tiene diabetes 
basándose en medidas diagnósticas como glucosa, presión arterial, IMC, edad, etc.*

## Cargar los datos
"""

def load_diabetes_data():
    """Cargar datos de diabetes de indios Pima"""
    csv_path = Path("diabetes.csv")
    return pd.read_csv(csv_path)

diabetes = load_diabetes_data()

"""# 2. Verificando los Datos

# ============================================================================
# 1. ESTRUCTURA DE LOS DATOS - Revisando las primeras filas del dataset
# ============================================================================
"""

diabetes.head()

"""
# ============================================================================
# 2. INFORMACIÓN DEL DATASET - Verificando tipos de datos y valores no nulos
# ============================================================================
"""

diabetes.info()

"""
# ============================================================================
# 3. ESTADÍSTICAS DESCRIPTIVAS - Analizando distribuciones de las variables
# ============================================================================
"""

diabetes.describe()

"""
# ============================================================================
# 4. VISUALIZACIÓN DE DISTRIBUCIONES - Histogramas de todas las variables
# ============================================================================
"""

plt.rc('font', size=14)
plt.rc('axes', labelsize=14, titlesize=14)
plt.rc('legend', fontsize=14)
plt.rc('xtick', labelsize=10)
plt.rc('ytick', labelsize=10)

diabetes.hist(bins=50, figsize=(12, 8))
plt.show()