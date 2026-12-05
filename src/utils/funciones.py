"""
Funciones auxiliares del proyecto de segmentación de profesionales tecnológicos.

Contiene:
- Definición de variables y orden de sus categorías.
- Pipeline de preprocesamiento + K-Means con codificación ordinal.
- Métricas de evaluación: V de Cramér, Silhouette con distancia Hamming,
  estabilidad mediante ARI.
- Gráfico de cuchillos (silhouette plot).
- Tamaño del efecto (d de Cohen) para comparar la satisfacción laboral.
- Asignación de perfiles a nuevos profesionales con el modelo de producción.
"""

from itertools import combinations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OrdinalEncoder

RANDOM_STATE = 42

VARIABLES = ['age_group', 'education', 'employment', 'org_size', 'years_code']

# Orden natural de las categorías de las variables ordinales.
# 'Other' (education) no tiene posición en la escala: se trata como
# desconocido y se imputa con la moda.
ORDEN_CATEGORIAS = {
    'age_group': ['Under 18', '18-24', '25-34', '35-44', '45-54', '55-64', '65+'],
    'years_code': ['0-2', '3-5', '6-11', '12-20', '21-29', '30+'],
    'org_size': ['Under 20', '20-99', '100-499', '500-999',
                 '1000-4999', '5000-9999', '10000+'],
    'education': ['No formal education', 'Primary', 'Secondary',
                  'University incomplete', 'Associate', 'Bachelor',
                  'Master', 'Professional or doctoral'],
}

VARIABLES_ORDINALES = list(ORDEN_CATEGORIAS.keys())


# ---------------------------------------------------------------------------
# Preprocesamiento y modelo
# ---------------------------------------------------------------------------

def construir_preprocesador():
    """Imputa por moda, codifica de forma ordinal y escala cada variable a [0, 1].

    - Variables ordinales: la distancia entre '25-34' y '35-44' es menor que
      entre '18-24' y '55-64', a diferencia del One-Hot Encoding.
    - employment: 0 = Employed, 1 = Self-employed.
    """
    ordinales = Pipeline([
        ('imputar_moda', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(
            categories=[ORDEN_CATEGORIAS[v] for v in VARIABLES_ORDINALES],
            handle_unknown='use_encoded_value',
            unknown_value=np.nan,
        )),
        # Categorías sin posición en la escala (education = 'Other')
        ('imputar_otros', SimpleImputer(strategy='most_frequent')),
        ('escalar', MinMaxScaler()),
    ])

    empleo = OrdinalEncoder(categories=[['Employed', 'Self-employed']])

    return ColumnTransformer(
        [('ordinales', ordinales, VARIABLES_ORDINALES),
         ('empleo', empleo, ['employment'])],
        verbose_feature_names_out=False,
    ).set_output(transform='pandas')


def construir_modelo(k, random_state=RANDOM_STATE):
    """Pipeline completo: preprocesamiento + K-Means."""
    return Pipeline([
        ('preprocesado', construir_preprocesador()),
        ('kmeans', KMeans(n_clusters=k, init='k-means++', n_init=10,
                          max_iter=300, random_state=random_state)),
    ])


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------

def cramers_v(x, y):
    """V de Cramér entre dos variables categóricas."""
    tabla = pd.crosstab(x, y)
    chi2 = chi2_contingency(tabla)[0]
    n = tabla.to_numpy().sum()
    filas, columnas = tabla.shape
    return np.sqrt(chi2 / (n * min(filas - 1, columnas - 1)))


def tabla_cramer(X_cat, labels):
    """V de Cramér de cada variable categórica con los clusters."""
    labels = pd.Series(np.asarray(labels), index=X_cat.index)
    return (
        pd.Series({v: cramers_v(X_cat[v], labels) for v in X_cat.columns},
                  name='cramers_v')
        .sort_values(ascending=False)
    )


def codificar_hamming(X_cat):
    """Codifica las categorías como enteros para calcular la distancia Hamming.

    Los valores nulos se tratan como una categoría más ('NA').
    """
    return np.column_stack([
        pd.factorize(X_cat[c].fillna('NA'), sort=True)[0] for c in X_cat.columns
    ])


def silhouette_hamming(X_cat, labels):
    """Silhouette con distancia Hamming: métrica común para comparar algoritmos."""
    return silhouette_score(codificar_hamming(X_cat), labels, metric='hamming')


def estabilidad_ari(ajustar_y_predecir, X, n_repeticiones=5, n_submuestra=40000,
                    n_evaluacion=20000, random_state=RANDOM_STATE):
    """Estabilidad de una segmentación mediante el Adjusted Rand Index.

    Se entrena el modelo en varias submuestras con semillas distintas y se
    predicen los clusters de un mismo conjunto de evaluación. Se compara cada
    par de particiones mediante el ARI.

    ajustar_y_predecir(X_sub, X_eval, semilla) -> etiquetas de X_eval

    Interpretación orientativa: > 0,8 estable; 0,5-0,8 moderada; < 0,5 inestable.
    """
    rng = np.random.default_rng(random_state)
    n = len(X)
    idx_eval = rng.choice(n, size=min(n_evaluacion, n), replace=False)
    X_eval = X.iloc[idx_eval] if hasattr(X, 'iloc') else X[idx_eval]

    particiones = []
    for semilla in range(n_repeticiones):
        idx_sub = rng.choice(n, size=min(n_submuestra, n), replace=False)
        X_sub = X.iloc[idx_sub] if hasattr(X, 'iloc') else X[idx_sub]
        particiones.append(np.asarray(ajustar_y_predecir(X_sub, X_eval, semilla)))

    aris = [adjusted_rand_score(a, b) for a, b in combinations(particiones, 2)]
    return {'ari_medio': float(np.mean(aris)), 'ari_minimo': float(np.min(aris))}


def distribucion_clusters(labels, nombres=None):
    """Número y porcentaje de observaciones por cluster."""
    s = pd.Series(np.asarray(labels))
    if nombres is not None:
        s = s.map(nombres)
    tabla = s.value_counts().sort_index().to_frame('registros')
    tabla['porcentaje'] = tabla['registros'] / tabla['registros'].sum() * 100
    return tabla


def perfil_categorias(X_cat, labels, variable):
    """Distribución porcentual de una variable dentro de cada cluster."""
    labels = pd.Series(np.asarray(labels), index=X_cat.index, name='cluster')
    tabla = pd.crosstab(labels, X_cat[variable], normalize='index') * 100
    if variable in ORDEN_CATEGORIAS:
        orden = [c for c in ORDEN_CATEGORIAS[variable] if c in tabla.columns]
        tabla = tabla[orden + [c for c in tabla.columns if c not in orden]]
    return tabla


# ---------------------------------------------------------------------------
# Visualización
# ---------------------------------------------------------------------------

def grafico_cuchillos(X, labels, ax, titulo, metric='euclidean'):
    """Gráfico de cuchillos (silhouette plot) de una segmentación."""
    labels = np.asarray(labels)
    valores = silhouette_samples(X, labels, metric=metric)
    media = valores.mean()
    y_inferior = 10
    clusters = np.unique(labels)

    for i, cluster_id in enumerate(clusters):
        valores_cluster = np.sort(valores[labels == cluster_id])
        y_superior = y_inferior + len(valores_cluster)
        color = plt.cm.Blues(0.35 + 0.6 * i / max(1, len(clusters) - 1))
        ax.fill_betweenx(np.arange(y_inferior, y_superior), 0, valores_cluster,
                         facecolor=color, edgecolor='none', alpha=0.85)
        ax.text(-0.08, y_inferior + 0.5 * len(valores_cluster), str(cluster_id))
        y_inferior = y_superior + 10

    ax.axvline(media, color='red', linestyle='--', label=f'Media: {media:.3f}')
    ax.set_title(titulo)
    ax.set_xlabel('Coeficiente silhouette')
    ax.set_xlim(-0.3, 1)
    ax.set_yticks([])
    ax.legend(loc='lower right')
    return media


# ---------------------------------------------------------------------------
# Análisis de la satisfacción laboral
# ---------------------------------------------------------------------------

def cohen_d(a, b):
    """d de Cohen (b - a) con desviación típica combinada.

    Interpretación orientativa: < 0,2 despreciable; 0,2 pequeño;
    0,5 mediano; 0,8 grande.
    """
    a = pd.Series(a).dropna()
    b = pd.Series(b).dropna()
    na, nb = len(a), len(b)
    sd = np.sqrt(((na - 1) * a.var() + (nb - 1) * b.var()) / (na + nb - 2))
    return (b.mean() - a.mean()) / sd


def interpretar_d(d):
    d = abs(d)
    if d < 0.2:
        return 'Despreciable'
    if d < 0.5:
        return 'Pequeño'
    if d < 0.8:
        return 'Mediano'
    return 'Grande'


# ---------------------------------------------------------------------------
# Producción
# ---------------------------------------------------------------------------

def asignar_perfil(df_nuevo, ruta_modelo):
    """Asigna un perfil profesional a nuevos registros.

    df_nuevo: DataFrame con las columnas de VARIABLES (admite nulos).
    ruta_modelo: archivo .pkl guardado en model/production.
    """
    paquete = joblib.load(ruta_modelo)
    modelo = paquete['modelo']
    clusters = modelo.predict(df_nuevo[paquete['variables']])
    resultado = df_nuevo.copy()
    resultado['cluster'] = clusters
    resultado['perfil'] = pd.Series(clusters, index=df_nuevo.index).map(
        paquete['nombres_perfiles'])
    return resultado
