"""Funciones de limpieza de texto compartidas por el entrenamiento y la app.

Mantener una única implementación evita diferencias entre el texto con el que
se entrenó el modelo y el texto que recibe en producción.
"""

from __future__ import annotations

import html
import re
import unicodedata

# Etiquetas en el orden que usa el modelo.
ETIQUETAS = ["Negativo", "Neutral", "Positivo"]


def limpiar_texto(texto: str) -> str:
    """Normaliza una reseña para el modelo TF-IDF.

    Pasos:
      1. Decodifica entidades HTML y elimina etiquetas.
      2. Pasa a minúsculas.
      3. Quita URLs y correos electrónicos.
      4. Elimina tildes y caracteres especiales (conserva ! y ? como señal).
      5. Colapsa espacios en blanco.
    """
    if not isinstance(texto, str):
        return ""

    texto = html.unescape(texto)
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = texto.lower()
    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
    texto = re.sub(r"\S+@\S+\.\S+", " ", texto)

    # Quita tildes: "excelente" y "excelénte" quedan iguales.
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(caracter for caracter in texto if not unicodedata.combining(caracter))

    # Conserva letras, números, signos de exclamación/interrogación y espacios.
    texto = re.sub(r"[^a-z0-9!?\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto


def etiqueta_desde_estrellas(score: int) -> str:
    """Mapea la calificación de Amazon (1-5) a tres clases de sentimiento."""
    if score <= 2:
        return "Negativo"
    if score == 3:
        return "Neutral"
    return "Positivo"
