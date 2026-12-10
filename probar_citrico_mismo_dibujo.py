
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from caracteristicas import (NOMBRES, corregir_color, es_dibujo,
                             extraer_caracteristicas, leer_imagen, mascara_hoja)
from datos import NOMBRE_ES

MOSTRAR_VENTANA = True
CARPETA = Path(__file__).parent
RESULTADOS = CARPETA / "resultados"

# qué color mide cada proporción y con qué color se dibuja la barra
COLORES = {"prop_verde_oscuro": ("verde oscuro", "#2f6b2f"),
           "prop_verde_claro": ("verde claro", "#7cc35a"),
           "prop_amarillo": ("amarillo", "#e0c23a"),
           "prop_marron": ("marrón", "#8a4a1a"),
           "prop_negro": ("muy oscuro", "#222222")}


def mostrar(img, mascara, ruta, clase, ranking, x, tipo):
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    a1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    a1.set_title(f"Tu imagen ({tipo})", fontsize=10)
    a1.axis("off")

    vista = cv2.cvtColor(corregir_color(img, mascara), cv2.COLOR_BGR2RGB)
    vista[mascara == 0] = 235
    a2.imshow(vista)
    a2.set_title("La hoja que analizó el sistema", fontsize=10)
    a2.axis("off")

    x = pd.Series(x, index=NOMBRES)
    nombres = [n for n, _ in COLORES.values()] + ["otros tonos"]
    valores = [x[c] * 100 for c in COLORES]
    valores.append(max(0, 100 - sum(valores)))      # lo que no entra en ningún grupo (p. ej. verde oliva)
    colores = [c for _, c in COLORES.values()] + ["#b5b3ad"]
    barras = a3.barh(nombres[::-1], valores[::-1], color=colores[::-1], height=0.6)
    a3.bar_label(barras, fmt="%.0f %%", padding=3, fontsize=8)
    a3.set_xlim(0, 100)
    a3.set_xlabel("% de la hoja")
    a3.set_title(f"Colores medidos  ·  manchas oscuras: {int(x['n_manchas'])}", fontsize=10)
    a3.spines[["top", "right"]].set_visible(False)

    fig.suptitle(f"Diagnóstico: {NOMBRE_ES[clase]}", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.885, "Ranking del SVM: " + "  >  ".join(NOMBRE_ES[c] for c in ranking.index),
             fontsize=9, color="#52514e")
    fig.text(0.01, 0.01, f"Archivo: {ruta.name}  ·  pruebita", fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    fig.savefig(RESULTADOS / "resultado_citrico.png", dpi=150)


if __name__ == "__main__":
    ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else CARPETA / "mi_hoja.png"
    if not ruta.exists():
        sys.exit(f"No encuentro la imagen {ruta}.")
    img = leer_imagen(ruta)
    mascara = mascara_hoja(img)
    if (mascara > 0).mean() < 0.03:
        sys.exit("No se encontró una hoja en la imagen: probá con una hoja más grande "
                 "sobre un fondo liso y claro.")
    x = pd.DataFrame([extraer_caracteristicas(img, mascara)], columns=NOMBRES)
    tipo = "dibujo" if es_dibujo(img, mascara) else "foto"      # solo para mostrarlo

    # Un único modelo para todo; "columnas" las guardó entrenar_citricos.py
    guardado = joblib.load(RESULTADOS / "modelo_svm.joblib")
    escalador, modelo, columnas = guardado["escalador"], guardado["modelo"], guardado["columnas"]

    x_esc = escalador.transform(x[columnas])          # solo transform, nunca fit
    clase = modelo.predict(x_esc)[0]
    puntajes = modelo.decision_function(x_esc)[0]
    ranking = pd.Series(puntajes, index=modelo.classes_).sort_values(ascending=False)

    print(f"\nImagen: {ruta}")
    print(f"Tipo: {tipo}  ->  mismo modelo para fotos y dibujos ({len(columnas)} características)")
    print(f"Diagnóstico: {NOMBRE_ES[clase]}\n")
    print("Ranking del SVM (puntaje más alto = más parecido):")
    for i, (c, p) in enumerate(ranking.items(), start=1):
        print(f"   {i}. {NOMBRE_ES[c]:<16s} puntaje {p:5.2f}")

    mostrar(img, mascara, ruta, clase, ranking, x.iloc[0].values, tipo)
    print(f"\nGráfico guardado en {RESULTADOS / 'resultado_citrico.png'}")
    if MOSTRAR_VENTANA:
        plt.show()