# Detección de enfermedades en hojas de cítricos con visión por computadora y Machine Learning

🇦🇷 **Español** · 🇬🇧 [English below](#english)

Sistema que clasifica fotos de hojas de cítrico en **sana, cancrosis, HLB (greening) o mancha negra**. Primero extrae características de color, textura y manchas, y después las clasifica con modelos de **scikit-learn**. Trabajo final de Ingeniería en Informática (FICH – UNL).

![Ejemplos de fotos con el contorno detectado](resultados/6_ejemplos_de_fotos.png)

**Autores:** Manuel Cornalis, Felipe Barotto y Mario Tomás Torres.

## Pipeline

1. **Segmentación**: la hoja se separa del fondo y el color se corrige tomando el fondo como referencia de blanco.
2. **Extracción de 53 características**, medidas solo dentro de la hoja:
   histogramas HSV, estadísticos en espacio Lab, proporciones de color, textura **GLCM** y **LBP**, y métricas de manchas (cantidad, tamaño y halo amarillo).
3. **Clasificación**: StandardScaler y validación cruzada estratificada de 5 *folds* para comparar **SVM, Random Forest y k-NN**, con ajuste de hiperparámetros.
4. **Evaluación** sobre un conjunto de prueba separado (80/20 estratificado).

## Resultados (F1 macro)

| Modelo | F1 validación cruzada | F1 prueba | Exactitud prueba |
|---|---|---|---|
| SVM | 0.916 ± 0.011 | 0.897 | 0.898 |
| **Random Forest** | 0.914 ± 0.026 | **0.932** | **0.929** |
| k-NN | 0.862 ± 0.033 | 0.846 | 0.847 |

![Comparación de modelos](resultados/2_comparacion_modelos.png)

## Lo que lo hace distinto: calidad de datos

Antes de entrenar auditamos el dataset público y encontramos problemas que inflaban las métricas:

- **90 fotos duplicadas** (la misma hoja fotografiada dos veces). Si una copia queda en entrenamiento y la otra en prueba, hay *data leakage*.
- **7 hojas con dos etiquetas distintas**, que se descartaron.
- **Sesgo por el fondo**: un clasificador que mira *solo el fondo* llegaba a F1 0.89, porque cada clase se fotografió con otra luz. Por eso se mide únicamente dentro de la hoja y se corrige el color.

Además, un segundo modelo permite clasificar **dibujos hechos en Paint**: el sistema detecta solo si la imagen es una foto o un dibujo.

Todo el detalle (características, controles, limitaciones y cómo dibujar una hoja) está en [`DETALLE_TECNICO.md`](DETALLE_TECNICO.md).

## Cómo correrlo

```bash
pip install -r requirements.txt
python descargar_datos.py                       # descarga el dataset (≈67 MB) una sola vez
python entrenar_citricos.py                     # entrena y compara los modelos (~1 min)
python probar_citrico.py ejemplos/cancrosis.jpeg
```

**Datos:** Rauf, H. T. et al. (2019). *A citrus fruits and leaves dataset…* Data in Brief, 26. Mendeley Data, doi:10.17632/3f83gxmv57.2 (CC BY 4.0).

## Tecnologías

`Python` · `scikit-learn` · `OpenCV` · `scikit-image` · `pandas` · `NumPy` · `Matplotlib` · `Visión por computadora` · `Machine Learning`

---

<a id="english"></a>
## 🇬🇧 English

A computer-vision and machine-learning pipeline that classifies citrus leaf photos as **healthy, canker, HLB (greening) or black spot**. Final project, Computer Engineering at FICH – UNL.

**Pipeline:** leaf segmentation and background-based color correction → 53 hand-crafted features (HSV histograms, Lab statistics, color ratios, GLCM and LBP texture, lesion metrics) → SVM, Random Forest and k-NN compared with stratified 5-fold cross-validation and hyperparameter tuning. **Best test macro-F1: 0.93 (Random Forest).**

**Data quality work:** we found and removed 90 near-duplicate photos (train/test leakage) and 7 leaves with conflicting labels. We also showed that a background-only classifier scored F1 0.89, so all features are measured inside the leaf only. A second model can classify hand-drawn leaves. Full details are in `DETALLE_TECNICO.md` (Spanish).

**Authors:** Manuel Cornalis, Felipe Barotto and Mario Tomás Torres.
