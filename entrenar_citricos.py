from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import graficos
from caracteristicas import COLUMNAS_DIBUJO, leer_imagen, mascara_hoja
from datos import CLASES, DATOS, NOMBRE_ES, cargar_datos

SEMILLA = 67
MOSTRAR_VENTANA = True  
RESULTADOS = Path(__file__).parent / "resultados"
RESULTADOS.mkdir(exist_ok=True)


#carga de datos
(X_ent, y_ent), (X_prueba, y_prueba), archivos_prueba = cargar_datos(SEMILLA)
print(f"Características por foto: {X_ent.shape[1]}  |  Clases: {y_ent.nunique()}  |  "
      f"Entrenamiento: {len(y_ent)} fotos  |  Prueba: {len(y_prueba)} fotos\n")

# 2. normaliza llevar cada característica a media 0 y desvío 1
# (están en escalas muy distintas y el SVM y el k-NN miden distancias)
escalador = StandardScaler()
X_ent_esc = escalador.fit_transform(X_ent)        # aprende la escala y transforma entrenamiento
X_prueba_esc = escalador.transform(X_prueba)      # solo transforma prueba


modelos = {
    "SVM": SVC(C=10, gamma=0.01, kernel="rbf", class_weight="balanced", random_state=SEMILLA),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced", random_state=SEMILLA),
    "k-NN": KNeighborsClassifier(n_neighbors=5, weights="distance"),
}
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

# $$$$$$$$$$ validacion cruzada $$$$$$$$$$$$$
filas = []
cv_resultados = {}  # Diccionario para guardar datos para dsp graficar

print("$$ cross validation $$$")
for nombre, modelo in modelos.items():

    scores = cross_val_score(modelo, X_ent_esc, y_ent, cv=folds, scoring="f1_macro", n_jobs=-1)

    media = scores.mean()
    desvio = scores.std()

    cv_resultados[nombre] = {"media": media, "desvio": desvio}

    print(f"{nombre} -> F1 (CV): {media:.3f} ± {desvio:.3f}")

    filas.append({
        "modelo": nombre,
        "f1 (CV)": f"{media:.3f} ± {desvio:.3f}"
    })

comparacion = pd.DataFrame(filas)
print("\nResumen de validación cruzada:")
print(comparacion.to_string(index=False), "\n")

# $$$$$ evaluar en test set $$$$$$$$$$$$$
predicciones = {}
print("$$$ EVALUAR EN TEST $$$")
for i, (nombre, modelo) in enumerate(modelos.items()):

    modelo.fit(X_ent_esc, y_ent)

    preds = modelo.predict(X_prueba_esc)
    predicciones[nombre] = preds

    acc = accuracy_score(y_prueba, preds)
    rec = recall_score(y_prueba, preds, average="macro", zero_division=0)
    f1 = f1_score(y_prueba, preds, average="macro", zero_division=0)

    # Guardamos en la tabla
    filas[i]["exactitud (prueba)"] = round(acc, 3)
    filas[i]["sensibilidad (prueba)"] = round(rec, 3)
    filas[i]["f1 (prueba)"] = round(f1, 3)

    print(f"{nombre} -> Exactitud: {acc:.3f} | Sensibilidad: {rec:.3f} | F1: {f1:.3f}")

comparacion = pd.DataFrame(filas)
comparacion.to_csv(RESULTADOS / "comparacion_modelos.csv", index=False)
print("\nTabla comparativa guardada:")
print(comparacion[["modelo", "f1 (CV)", "exactitud (prueba)", "sensibilidad (prueba)", "f1 (prueba)"]].to_string(index=False), "\n")


svm = modelos["SVM"]
preds_svm = predicciones["SVM"]

clases_unicas = sorted(y_prueba.unique())

print("SVM - métricas por clase:")
print(f"{'Clase':<35} | {'Precisión':<10} | {'Sensibilidad':<12} | {'F1-score':<8}")
print("-" * 75)

for clase in clases_unicas:
    prec_clase = precision_score(y_prueba, preds_svm, labels=[clase], average="macro", zero_division=0)
    rec_clase = recall_score(y_prueba, preds_svm, labels=[clase], average="macro", zero_division=0)
    f1_clase = f1_score(y_prueba, preds_svm, labels=[clase], average="macro", zero_division=0)

    nombre_esp = NOMBRE_ES.get(clase, clase)
    print(f"{nombre_esp:<35} | {prec_clase:<10.3f} | {rec_clase:<12.3f} | {f1_clase:<8.3f}")

print("\n")

# ------------------------------------------ 6. Segundo SVM, para probar con dibujos
# Mismas fotos y misma división, pero solo con las características de color y manchas
# (COLUMNAS_DIBUJO). Lo usa probar_citrico.py cuando la imagen es un dibujo de Paint.
# Sigue aprendiendo de FOTOS REALES.
escalador_dib = StandardScaler()
X_ent_dib = escalador_dib.fit_transform(X_ent[COLUMNAS_DIBUJO])
X_prueba_dib = escalador_dib.transform(X_prueba[COLUMNAS_DIBUJO])

svm_dib = SVC(C=1, gamma="scale", kernel="rbf", class_weight="balanced", random_state=SEMILLA)
scores_dib = cross_val_score(svm_dib, X_ent_dib, y_ent, cv=folds, scoring="f1_macro", n_jobs=-1)
svm_dib.fit(X_ent_dib, y_ent)
f1_dib = f1_score(y_prueba, svm_dib.predict(X_prueba_dib), average="macro", zero_division=0)
print(f"SVM para dibujos (solo color y manchas, {len(COLUMNAS_DIBUJO)} características): "
      f"F1 (CV) {scores_dib.mean():.3f}  |  F1 (prueba) {f1_dib:.3f}\n")

# --------------------------------------------------------------- 7. Gráficos
fotos_prueba = [leer_imagen(DATOS / a) for a in archivos_prueba]
ejemplos = {c: [f for f, y in zip(fotos_prueba, y_prueba) if y == c][:7] for c in CLASES}

graficos.distribucion_clases(y_ent, y_prueba, NOMBRE_ES, RESULTADOS / "1_distribucion_clases.png")
graficos.comparacion_modelos(cv_resultados, y_prueba, predicciones, RESULTADOS / "2_comparacion_modelos.png")
graficos.f1_por_clase(y_prueba, predicciones, NOMBRE_ES, RESULTADOS / "3_f1_por_clase.png")
graficos.ejemplos_por_clase(ejemplos, NOMBRE_ES, RESULTADOS / "6_ejemplos_de_fotos.png", mascara_hoja)
graficos.errores(fotos_prueba, list(y_prueba), list(preds_svm), NOMBRE_ES,
                 RESULTADOS / "7_errores_svm.png")
graficos.matriz_confusion(y_prueba, preds_svm, CLASES, NOMBRE_ES,
                          RESULTADOS / "5_matriz_confusion_svm.png", cerrar=False)

# -------------------------------------------------------- 8. Guardar los modelos
# Guardamos un diccionario con el escalador y el modelo para procesar fotos nuevas
joblib.dump({"escalador": escalador, "modelo": svm}, RESULTADOS / "modelo_svm.joblib")
joblib.dump({"escalador": escalador_dib, "modelo": svm_dib}, RESULTADOS / "modelo_svm_dibujos.joblib")
print(f"Modelos, tabla comparativa y gráficos guardados en: {RESULTADOS}")

if MOSTRAR_VENTANA:
    print("Abriendo la matriz de confusión (cierren la ventana para terminar)...")
    graficos.plt.show()