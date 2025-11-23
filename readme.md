# Optimización de Árbol de Decisión con Algoritmo Genético (PyGAD)
-Dairo Enrique Contreras Quintana

## 1. Descripción general

En este proyecto se utiliza un algoritmo genético (PyGAD) para optimizar los hiperparámetros de un clasificador de Árbol de Decisión (`DecisionTreeClassifier` de scikit-learn) en un problema de clasificación supervisada.  
El objetivo es maximizar la exactitud (accuracy) promedio mediante validación cruzada de 3 folds.

## 2. Clasificador elegido y justificación

Se eligió un **Árbol de Decisión** porque:

- Es un modelo muy rápido de entrenar y evaluar, ideal cuando se ejecuta dentro de un Algoritmo Genético (GA) que entrena cientos de modelos.
- Es interpretable y sirve como baseline sólido en muchos problemas de clasificación.
- Tiene pocos hiperparámetros clave que controlan directamente la complejidad del modelo, facilitando la optimización evolutiva.
- Consume menos tiempo que SVM y menos memoria que KNN durante la evaluación repetida del GA.

## 3. Hiperparámetros y rangos

Se optimizaron 3 hiperparámetros:

- `max_depth` ∈ **[1, 20]**
- `min_samples_split` ∈ **[2, 20]**
- `min_samples_leaf` ∈ **[1, 10]**

Estos se representaron como genes dentro de PyGAD mediante `gene_space`.

## 4. Validación cruzada y función objetivo

La función de fitness se definió como:

- El **promedio del accuracy en validación cruzada de 3 folds (3-Fold CV)**.
- Cuanto mayor es el accuracy, mejor es el fitness (PyGAD maximiza por defecto).

La CV se implementó usando `KFold` con `shuffle=True` y `random_state=42` para garantizar reproducibilidad.

## 5. Configuración de PyGAD

Principales parámetros utilizados:

- `num_generations`: **20**
- `sol_per_pop`: **10**
- `num_parents_mating`: **5**
- `parent_selection_type`: `"tournament"`
- `mutation_type`: `"random"`
- `mutation_probability`: **0.1**
- `gene_space`: rangos definidos para los 3 hiperparámetros

También se registró el mejor fitness por generación mediante `on_generation`.

## 6. Resultados preliminares

El GA encontró la siguiente mejor combinación de hiperparámetros:

- **max_depth:** 14  
- **min_samples_split:** 10  
- **min_samples_leaf:** 5  
- **Mejor Accuracy (CV 3-fold): 0.9420**

Archivos generados:

- `resultados_ga_decision_tree.csv` – historial del mejor individuo por generación  
- `mejor_solucion.txt` – hiperparámetros finales y accuracy

## 7. Problemas encontrados y posibles mejoras

- El fitness mejora rápido al principio y se estabiliza hacia la generación 6–8.
- Pocas generaciones ya bastaron para converger, pero podría explorarse:
  - Aumentar generaciones para ver si se supera el 0.9420.
  - Usar 5-fold CV para una evaluación más robusta (aunque más lenta).
  - Comparar el GA con otras técnicas como Random Search o Bayesian Optimization.

## 8. Cómo ejecutar

1. Abrir Google Colab y ejecutar:

   ```bash
   pip install pygad scikit-learn pandas
