# -*- coding: utf-8 -*-
"""Proyecto de ML - Regresión de Seguros Médicos - Versión 1

Exploración inicial del dataset de seguros médicos para predecir costos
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

*Proyecto de seguros médicos. Su tarea es predecir el costo del seguro médico 
basándose en características como edad, sexo, IMC, número de hijos, si fuma y región.*

## Cargar los datos
"""

def load_insurance_data():
    """Cargar datos de seguros médicos"""
    csv_path = Path("insurance.csv")
    return pd.read_csv(csv_path)

insurance = load_insurance_data()

"""# 2. Verificando los Datos

# ============================================================================
# 1. ESTRUCTURA DE LOS DATOS - Revisando las primeras filas del dataset
# ============================================================================
"""

insurance.head()

"""
# ============================================================================
# 2. INFORMACIÓN DEL DATASET - Verificando tipos de datos y valores no nulos
# ============================================================================
"""

insurance.info()

"""
# ============================================================================
# 3. ESTADÍSTICAS DESCRIPTIVAS - Analizando distribuciones de las variables
# ============================================================================
"""

insurance.describe()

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

insurance.hist(bins=50, figsize=(12, 8))
plt.show()