"""Entrena el clasificador de sentimientos usado por la app.

Réplica local del notebook `entrenamiento.ipynb` (Google Colab):
  - Amazon Fine Food Reviews (Kaggle) -> 3 clases balanceadas
  - TF-IDF (palabras 1-2) + LogisticRegression
  - Exporta modelo_sentimientos.joblib, métricas y figura de evaluación

Uso:
    python entrenar_modelo.py
    python entrenar_modelo.py --csv data/raw/Reviews.csv --muestra-por-clase 6000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from preprocesamiento import ETIQUETAS, etiqueta_desde_estrellas, limpiar_texto

RAIZ = Path(__file__).resolve().parent
SEMILLA = 42


def cargar_datos(ruta_csv: Path) -> pd.DataFrame:
    print(f"Leyendo {ruta_csv} ...")
    df = pd.read_csv(
        ruta_csv,
        usecols=["Score", "Summary", "Text"],
        dtype={"Summary": "string", "Text": "string", "Score": "int16"},
    )
    df = df.dropna(subset=["Text"])
    df["Score"] = df["Score"].astype(int)

    # Título + cuerpo: aporta contexto y vocabulario útil.
    df["resena"] = (
        df["Summary"].fillna("").astype(str)
        + ". "
        + df["Text"].fillna("").astype(str)
    )
    df["etiqueta"] = df["Score"].map(etiqueta_desde_estrellas)
    df = df[df["resena"].str.len() >= 20]
    print(f"Reseñas disponibles: {len(df):,}")
    print(df["etiqueta"].value_counts().to_string())
    return df


def muestra_balanceada(df: pd.DataFrame, por_clase: int) -> pd.DataFrame:
    partes = []
    for etiqueta in ETIQUETAS:
        subconjunto = df[df["etiqueta"] == etiqueta]
        n = min(por_clase, len(subconjunto))
        partes.append(subconjunto.sample(n=n, random_state=SEMILLA))
    muestra = pd.concat(partes).sample(frac=1, random_state=SEMILLA).reset_index(drop=True)
    print(f"\nMuestra balanceada: {len(muestra):,} reseñas")
    print(muestra["etiqueta"].value_counts().to_string())
    return muestra


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/raw/Reviews.csv")
    parser.add_argument("--muestra-por-clase", type=int, default=6000)
    parser.add_argument("--salida", default="modelo_sentimientos.joblib")
    args = parser.parse_args()

    ruta_csv = RAIZ / args.csv
    df = cargar_datos(ruta_csv)
    muestra = muestra_balanceada(df, args.muestra_por_clase)

    print("\nLimpiando texto ...")
    muestra["texto_limpio"] = muestra["resena"].map(limpiar_texto)
    muestra = muestra[muestra["texto_limpio"].str.len() >= 10]
    muestra = muestra.drop_duplicates(subset=["texto_limpio"]).reset_index(drop=True)
    print(f"Reseñas tras limpieza y deduplicado: {len(muestra):,}")

    X = muestra["texto_limpio"]
    y = muestra["etiqueta"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEMILLA, stratify=y
    )
    print(f"Entrenamiento: {len(X_train):,} | Prueba: {len(X_test):,}")

    modelo = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=60_000,
                    min_df=3,
                    sublinear_tf=True,
                ),
            ),
            (
                "clasificador",
                LogisticRegression(
                    C=4.0,
                    max_iter=1000,
                    solver="lbfgs",
                    random_state=SEMILLA,
                ),
            ),
        ]
    )

    print("\nEntrenando TF-IDF + LogisticRegression ...")
    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)
    exactitud = accuracy_score(y_test, y_pred)
    reporte = classification_report(
        y_test, y_pred, labels=ETIQUETAS, output_dict=True, zero_division=0
    )

    print(f"\nExactitud (accuracy): {exactitud:.4f}")
    print(
        classification_report(y_test, y_pred, labels=ETIQUETAS, digits=4, zero_division=0)
    )

    matriz = confusion_matrix(y_test, y_pred, labels=ETIQUETAS)
    print("Matriz de confusión")
    print(pd.DataFrame(matriz, index=ETIQUETAS, columns=ETIQUETAS).to_string())

    # ---------- Exportar modelo ----------
    ruta_modelo = RAIZ / args.salida
    joblib.dump(modelo, ruta_modelo, compress=3)
    tam_mb = ruta_modelo.stat().st_size / (1024**2)
    print(f"\nModelo guardado en {ruta_modelo.name} ({tam_mb:.2f} MB)")

    # ---------- Métricas en JSON ----------
    metricas = {
        "dataset": "Amazon Fine Food Reviews (Kaggle)",
        "registros_entrenamiento": int(len(X_train)),
        "registros_prueba": int(len(X_test)),
        "exactitud": round(float(exactitud), 4),
        "reporte_clasificacion": reporte,
        "matriz_confusion": {
            "etiquetas": ETIQUETAS,
            "matriz": matriz.tolist(),
        },
        "version_scikit_learn": sklearn.__version__,
        "semilla": SEMILLA,
        "ngramas": "(1, 2)",
        "max_features": 60_000,
    }
    (RAIZ / "docs").mkdir(exist_ok=True)
    with open(RAIZ / "docs" / "metricas.json", "w", encoding="utf-8") as archivo:
        json.dump(metricas, archivo, ensure_ascii=False, indent=2)

    # ---------- Figura con la evaluación ----------
    fig, (ax_matriz, ax_texto) = plt.subplots(
        1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1]}
    )
    fig.patch.set_facecolor("#f7f9fc")

    disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=ETIQUETAS)
    disp.plot(ax=ax_matriz, cmap="Blues", colorbar=False, values_format="d")
    ax_matriz.set_title("Matriz de confusión (conjunto de prueba)", fontsize=12, pad=12)
    ax_matriz.set_xlabel("Predicción")
    ax_matriz.set_ylabel("Real")

    ax_texto.axis("off")
    lineas = [
        "EVALUACIÓN DEL MODELO",
        "",
        f"Exactitud (accuracy): {exactitud:.2%}",
        f"Registros de prueba: {len(y_test):,}",
        "",
        "Reporte por clase",
        f"{'Clase':<12}{'Precisión':>11}{'Recall':>9}{'F1':>8}",
        "-" * 40,
    ]
    for etiqueta in ETIQUETAS:
        m = reporte[etiqueta]
        lineas.append(
            f"{etiqueta:<12}{m['precision']:>11.3f}{m['recall']:>9.3f}{m['f1-score']:>8.3f}"
        )
    lineas += ["", "Modelo: TF-IDF (1-2 gramas) + Regresión Logística"]
    ax_texto.text(
        0.02,
        0.95,
        "\n".join(lineas),
        va="top",
        ha="left",
        family="monospace",
        fontsize=11,
        linespacing=1.55,
        color="#1f2937",
    )

    fig.suptitle(
        "Clasificador de sentimientos — Amazon Fine Food Reviews",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    ruta_figura = RAIZ / "docs" / "metricas_colab.png"
    fig.savefig(ruta_figura, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Figura guardada en {ruta_figura}")

    # ---------- Pruebas rápidas ----------
    ejemplos = [
        "This product is absolutely amazing, I love it and will buy it again!",
        "Terrible quality, it arrived broken and tasted awful. Do not buy.",
        "It is okay, nothing special, but it does the job.",
    ]
    print("\nPruebas con reseñas nuevas:")
    for ejemplo in ejemplos:
        probabilidades = modelo.predict_proba([limpiar_texto(ejemplo)])[0]
        indice = int(np.argmax(probabilidades))
        print(
            f"  {ETIQUETAS[indice]:<8} ({probabilidades[indice]:.1%}) -> {ejemplo}"
        )


if __name__ == "__main__":
    main()
