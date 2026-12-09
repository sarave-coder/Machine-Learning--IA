# Perfiles tech y satisfacción laboral en la era de la IA

**Segmentación de profesionales tecnológicos mediante clustering y análisis de su satisfacción laboral antes y después de la expansión de la IA generativa.**

Proyecto individual del módulo de Machine Learning del Bootcamp de Data Science.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![scikit--learn](<https://img.shields.io/badge/scikit--learn-Pipeline%20%2B%20K--Means-orange>) ![Datos](<https://img.shields.io/badge/Datos-Stack%20Overflow%20Survey-lightgrey>)

---

## 🎯 El problema

La IA generativa ha llegado al trabajo de los profesionales tecnológicos en muy poco tiempo. Para una empresa, la pregunta útil no es solo *"¿usan IA?"*, sino:

- **¿Qué perfiles profesionales existen?**
- **¿Cómo de satisfecho está cada uno?**
- **¿Qué ha cambiado en cada perfil desde la llegada de la IA generativa?**

Responder a estas preguntas ayuda a retener talento y a diseñar políticas de personas por perfil (*People Analytics*).

**Enfoque de Machine Learning:** aprendizaje **no supervisado** (clustering) sobre variables categóricas del perfil profesional. Después se analiza la satisfacción laboral de cada perfil en dos periodos:

| Periodo           | Años            |
| ----------------- | ---------------- |
| **Pre-IA**  | 2018, 2019, 2020 |
| **Post-IA** | 2024, 2025, 2026 |

Los años 2021-2023 se excluyen por ser un periodo de transición: ChatGPT se lanzó a finales de 2022.

---

## 📊 Datos

- **Fuente:** [Stack Overflow Developer Survey](https://survey.stackoverflow.co/), ediciones de 2018, 2019, 2020, 2024, 2025 y 2026.
- **397.730 respuestas originales**, que tras la limpieza dejan **335.865 profesionales ocupados**.
- Equilibrado de periodos (*Random Undersampling* del Pre-IA): **240.302 registros**, divididos en train (192.241) y test (48.061) de forma estratificada por año.

**Variables del modelo:** `age_group`, `education`, `employment`, `org_size` y `years_code`.

**Variables de caracterización (no se usan para entrenar):** satisfacción laboral, uso de IA, salario y país.

> Los ficheros originales (`results.csv`) superan el límite de tamaño de GitHub y no se incluyen. Para reproducir la limpieza, descárgalos desde la web de la encuesta y guárdalos en `src/data/raw/<año>/results.csv`. Los datos ya procesados (`train.csv`, `test.csv`) sí están incluidos.

---

## 🛠️ Metodología

```
Limpieza y homogeneización → EDA → Preprocesamiento → Modelado → Validación → Análisis de resultados
```

1. **Homogeneización de 6 cuestionarios distintos:** rangos de edad, nivel educativo, tamaño de empresa, años programando y una escala de satisfacción común de 0 a 10.
2. **Preprocesamiento:** equilibrado de periodos, imputación por moda (ajustada solo con train) y codificación **ordinal** escalada a [0, 1].
3. **Modelos evaluados:** K-Means (One-Hot), DBSCAN, clustering jerárquico, K-Modes (Huang y Cao) y K-Means con codificación ordinal.
4. **Criterios de selección:** Silhouette Score, V de Cramér y, sobre todo, **estabilidad** de los perfiles (Adjusted Rand Index entre entrenamientos con distintas semillas y submuestras) y **sensibilidad a la imputación**.

### ¿Por qué K-Means con codificación ordinal?

![Comparación de modelos](resources/img/comparacion_modelos.png)

| Modelo                               | Silhouette (Hamming) | Estabilidad (ARI) | Robustez a la imputación (ARI) |
| ------------------------------------ | -------------------: | ----------------: | ------------------------------: |
| K-Means One-Hot (k = 6)              |                0,255 |              0,64 |                            0,84 |
| K-Modes Huang (k = 4)                |                0,163 |           0,26 ❌ |                         0,18 ❌ |
| K-Modes Cao (k = 4)                  |                0,073 |              1,00 |         — (64 % en un cluster) |
| **K-Means ordinal (k = 4)** ✅ |      **0,147** |    **0,94** |                  **0,83** |

K-Modes parecía el mejor candidato, pero **sus perfiles cambiaban al cambiar la semilla**. El modelo final:

- es estable;
- es robusto frente a la imputación de nulos;
- respeta el orden natural de las categorías (*25-34* está más cerca de *35-44* que de *55-64*);
- generaliza igual en test (Silhouette 0,347 en train y 0,348 en test).

---

## 👥 Resultados

### Cuatro perfiles profesionales

| Perfil                                  | Peso | Rasgos principales                                                           |
| --------------------------------------- | ---: | ---------------------------------------------------------------------------- |
| **Jóvenes en pymes**             | 41 % | 18-34 años, ≤ 11 años programando, empresas de menos de 500 empleados     |
| **Sénior en pymes**              | 21 % | 35 años o más, ≥ 12 años programando, empresas de menos de 500 empleados |
| **Profesionales de gran empresa** | 26 % | Organizaciones de 1.000 empleados o más                                     |
| **Autónomos**                    | 13 % | Por cuenta propia, estructuras de menos de 20 personas                       |

Los perfiles se definen por dos ejes: el **contexto laboral** (situación laboral y tamaño de empresa) y la **etapa profesional** (edad y años programando).

### Evolución de los perfiles

![Evolución de los perfiles](resources/img/evolucion_perfiles.png)

En el periodo Post-IA hay **menos jóvenes en pymes (−11,5 p.p.)** y **más sénior (+9,9 p.p.) y autónomos (+3,5 p.p.)**.

### Satisfacción laboral

⚠️ La escala de satisfacción cambió en el cuestionario justo entre ambos periodos (verbal en 2018-2020, de 0 a 10 en 2024-2026). Por eso se compara la **satisfacción relativa**: la puntuación estandarizada dentro de cada año.

![Satisfacción relativa](resources/img/satisfaccion_relativa.png)

- Los **autónomos** pasan a ser el perfil más satisfecho en el periodo Post-IA.
- Los **jóvenes en pymes** y los **profesionales de gran empresa** quedan por debajo de la media y empeoran ligeramente.
- Todas las diferencias tienen un tamaño del efecto pequeño (d de Cohen < 0,2).

### Uso de IA

![Uso de IA](resources/img/uso_ia.png)

Entre el **67 % y el 75 %** de cada perfil usa IA, pero **usarla no se asocia de forma significativa a una mayor satisfacción** dentro de ningún perfil.

### 💼 Qué significa para una empresa

- Priorizar la **retención de jóvenes en pymes y profesionales de gran empresa**, que suman cerca del 60 % de la muestra Post-IA.
- Estudiar las palancas del perfil más satisfecho, los **autónomos**: autonomía y flexibilidad.
- **Desplegar herramientas de IA no mejora por sí solo la satisfacción.**
- Diseñar políticas por perfil con el modelo en producción.

---

## 🚀 Uso del modelo

El modelo final es un `Pipeline` de scikit-learn (imputación → codificación ordinal → K-Means) guardado en `src/model/production/kmeans_ordinal_k4.pkl`. Admite valores nulos.

```python
import pandas as pd
from utils.funciones import asignar_perfil   # ejecutar desde src/

nuevos = pd.DataFrame({
    'age_group': ['25-34', '45-54'],
    'education': ['Bachelor', 'Master'],
    'employment': ['Employed', 'Employed'],
    'org_size': ['20-99', '100-499'],
    'years_code': ['3-5', '21-29'],
})

asignar_perfil(nuevos, 'model/production/kmeans_ordinal_k4.pkl')
# → Jóvenes en pymes, Sénior en pymes
```

---

## 📁 Estructura del repositorio

```
Machine-Learning--IA/
├── README.md
├── requirements.txt
├── resources/
│   ├── Memoria.docx                # Memoria del proyecto en Word
│   ├── img/                        # Figuras de resultados
│   │   ├── comparacion_modelos.png
│   │   ├── evolucion_perfiles.png
│   │   ├── satisfaccion_relativa.png
│   │   ├── seleccion_k.png
│   │   └── uso_ia.png
│   └── presentacion/
│       └── Presentacion_Perfiles_tech.pptx   # Presentación del proyecto
└── src/
    ├── memoria.ipynb               # Memoria del proyecto (resumen completo)
    ├── data/
    │   ├── train.csv
    │   ├── test.csv
    │   ├── processed/              # Datos intermedios y perfiles asignados
    │   └── raw/                    # Encuestas originales (no incluidas, ver "Datos")
    ├── notebooks/
    │   ├── data_cleaning.ipynb     # Limpieza y homogeneización
    │   ├── EDA.ipynb               # Análisis exploratorio
    │   ├── preprocessing.ipynb     # Equilibrado, train/test, imputación y codificación
    │   ├── modeling.ipynb          # Primera iteración de modelos
    │   └── modeling_v2.ipynb       # Robustez, modelo final, validación y resultados
    ├── utils/
    │   └── funciones.py            # Pipeline, métricas, gráficos y asignar_perfil()
    └── model/
        ├── kmeans_onehot_k6.pkl    # Comparativa: K-Means con One-Hot
        ├── kmodes_huang_k4.pkl     # Comparativa: K-Modes Huang
        ├── encoder_*.pkl           # Codificadores One-Hot (estrategias moda y mixta)
        ├── imputer_*.pkl           # Imputadores de nulos (moda, Unknown, education)
        └── production/
            └── kmeans_ordinal_k4.pkl   # Modelo final
```

---

## ▶️ Cómo ejecutarlo

```bash
git clone https://github.com/sarave-coder/Machine-Learning--IA.git
cd Machine-Learning--IA
pip install -r requirements.txt
```

- **Ver resultados:** abre `src/memoria.ipynb`. También está disponible en Word (`resources/Memoria.docx`), y la presentación del proyecto está en `resources/presentacion/`.
- **Reproducir el modelado:** ejecuta `src/notebooks/modeling_v2.ipynb`, que solo necesita los datos incluidos en el repositorio.
- **Reproducir todo desde cero:** descarga las encuestas en `src/data/raw/` y ejecuta los notebooks en orden: `data_cleaning` → `EDA` → `preprocessing` → `modeling` → `modeling_v2`.

---

## ⚠️ Limitaciones

- La separación entre clusters es moderada (Silhouette 0,35): los perfiles son segmentos analíticos, no grupos naturales nítidos.
- El cambio de escala de la satisfacción impide comparar niveles absolutos entre periodos.
- El 16 % de `org_size` está imputado.
- Las encuestas son transversales y voluntarias: los resultados son **descriptivos, no causales**, y no representan a todo el mercado laboral tecnológico.

## 🔭 Próximos pasos

- Incorporar país, salario y rol con algoritmos para datos mixtos (K-Prototypes).
- Imputar `org_size` según la situación laboral.
- Añadir las ediciones 2021-2023 para estudiar la transición.
- Crear un dashboard que asigne un perfil y muestre su posición relativa.

---

## 👩‍💻 Autora

**Sara Velasco Reguero** · [GitHub](https://github.com/sarave-coder)
