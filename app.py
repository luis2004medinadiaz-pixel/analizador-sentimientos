"""Servicio web de análisis de sentimientos (NLP).

Aplicación Streamlit que carga un pipeline TF-IDF + Regresión Logística
entrenado con Amazon Fine Food Reviews y clasifica reseñas en:
Positivo, Neutral o Negativo.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st

from preprocesamiento import ETIQUETAS, limpiar_texto

RAIZ = Path(__file__).resolve().parent
RUTA_MODELO = RAIZ / "modelo_sentimientos.joblib"
RUTA_METRICAS = RAIZ / "docs" / "metricas.json"
URL_DATASET = "https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews"
# Reemplaza estos enlaces con los de tu repositorio y tu app desplegada.
URL_REPO = "https://github.com/luis2004medinadiaz-pixel/analizador-sentimientos"
URL_APP = "https://analizador-sentimientos.streamlit.app"

EJEMPLOS = {
    "😊 Positiva": (
        "These cookies are absolutely delicious! They arrived fresh, the packaging "
        "was perfect and my whole family loved them. I will definitely buy them again."
    ),
    "😞 Negativa": (
        "The coffee tasted stale and burnt, and the bag arrived completely damaged. "
        "Terrible quality for the price. I want my money back."
    ),
    "😐 Neutral": (
        "The product is okay. It does what it says, but the flavor is nothing special "
        "and the price seems a bit high for what you get."
    ),
}

ESTILOS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(99, 102, 241, 0.10), transparent 34%),
        radial-gradient(circle at 92% 8%, rgba(14, 165, 233, 0.10), transparent 30%),
        #f4f6fb;
}
.block-container { padding-top: 2.1rem; padding-bottom: 3rem; max-width: 1180px; }

.hero {
    background: linear-gradient(125deg, #111827 0%, #1e293b 48%, #312e81 100%);
    border-radius: 22px;
    padding: 2.1rem 2.4rem;
    color: #fff;
    box-shadow: 0 20px 45px rgba(15, 23, 42, 0.22);
    margin-bottom: 1.6rem;
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: "";
    position: absolute;
    width: 320px; height: 320px;
    border-radius: 50%;
    background: rgba(129, 140, 248, 0.18);
    right: -90px; top: -140px;
}
.hero .badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: #e0e7ff;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.9rem;
}
.hero h1 {
    font-size: 2.35rem;
    line-height: 1.12;
    font-weight: 800;
    margin: 0 0 0.55rem 0;
    color: #ffffff;
    letter-spacing: -0.02em;
}
.hero p {
    color: #cbd5e1;
    font-size: 1.02rem;
    margin: 0;
    max-width: 720px;
    line-height: 1.55;
}

.panel {
    background: #ffffff;
    border: 1px solid #e6eaf2;
    border-radius: 18px;
    padding: 1.35rem 1.45rem 1.2rem 1.45rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
    height: 100%;
}
.panel-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0f172a;
    margin: 0 0 0.2rem 0;
}
.panel-sub {
    font-size: 0.86rem;
    color: #64748b;
    margin: 0 0 0.9rem 0;
}

/* Text area */
.stTextArea textarea {
    border-radius: 12px !important;
    border: 1px solid #d7deea !important;
    background: #fbfcfe !important;
    font-size: 0.97rem !important;
    line-height: 1.55 !important;
    color: #0f172a !important;
}
.stTextArea textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.14) !important;
}

/* Main button */
.stButton > button[kind="primary"] {
    background: linear-gradient(120deg, #4f46e5, #6366f1 55%, #818cf8);
    color: #fff;
    border: none;
    border-radius: 12px;
    font-weight: 700;
    font-size: 0.98rem;
    padding: 0.68rem 1rem;
    box-shadow: 0 10px 22px rgba(79, 70, 229, 0.28);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 14px 28px rgba(79, 70, 229, 0.34);
    color: #fff;
}
.stButton > button[kind="secondary"] {
    border-radius: 10px;
    border: 1px solid #dfe4ee;
    background: #ffffff;
    color: #334155;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 0.42rem 0.5rem;
    transition: all 0.15s ease;
}
.stButton > button[kind="secondary"]:hover {
    border-color: #a5b4fc;
    background: #eef2ff;
    color: #4338ca;
}

.result-card {
    border-radius: 18px;
    padding: 1.5rem 1.55rem;
    border: 1px solid #e6eaf2;
    background: #ffffff;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
}
.result-label {
    font-size: 0.73rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.7rem;
}
.result-main {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 0.25rem;
}
.result-emoji { font-size: 2.5rem; line-height: 1; }
.result-name { font-size: 1.85rem; font-weight: 800; letter-spacing: -0.02em; }
.result-conf { font-size: 0.9rem; color: #64748b; margin-bottom: 1.1rem; }
.result-conf strong { color: #0f172a; font-size: 1.02rem; }

.bar-row { margin-bottom: 0.68rem; }
.bar-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.83rem;
    font-weight: 600;
    color: #475569;
    margin-bottom: 0.28rem;
}
.bar-track {
    height: 8px;
    background: #eef1f7;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill { height: 100%; border-radius: 999px; transition: width 0.5s ease; }

.placeholder {
    border: 1.5px dashed #d3dae7;
    border-radius: 18px;
    padding: 2.6rem 1.4rem;
    text-align: center;
    color: #94a3b8;
    background: rgba(255, 255, 255, 0.55);
}
.placeholder .icon { font-size: 2.2rem; margin-bottom: 0.5rem; }
.placeholder .text { font-size: 0.9rem; line-height: 1.5; }

.notice {
    background: #fffbeb;
    border: 1px solid #fde68a;
    color: #92400e;
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
    font-size: 0.83rem;
    line-height: 1.45;
    margin-top: 0.8rem;
}
.footer {
    margin-top: 1.7rem;
    text-align: center;
    color: #94a3b8;
    font-size: 0.78rem;
    line-height: 1.6;
}
.footer a { color: #4f46e5; text-decoration: none; font-weight: 600; }
</style>
"""

COLORES = {
    "Positivo": ("#15803d", "#22c55e", "😊"),
    "Negativo": ("#b91c1c", "#ef4444", "😞"),
    "Neutral": ("#b45309", "#f59e0b", "😐"),
}


@st.cache_resource(show_spinner=False)
def cargar_modelo():
    """Carga el pipeline una sola vez por sesión del servidor."""
    return joblib.load(RUTA_MODELO)


@st.cache_data(show_spinner=False)
def cargar_metricas() -> dict:
    if RUTA_METRICAS.exists():
        with open(RUTA_METRICAS, encoding="utf-8") as archivo:
            return json.load(archivo)
    return {}


def predecir(texto: str) -> dict | None:
    """Devuelve la etiqueta, la confianza y las probabilidades por clase."""
    limpio = limpiar_texto(texto)
    if len(limpio.split()) < 2:
        return None

    modelo = cargar_modelo()
    probabilidades = modelo.predict_proba([limpio])[0]
    clases = list(modelo.classes_)
    indice = int(probabilidades.argmax())
    etiqueta = str(clases[indice])

    return {
        "etiqueta": etiqueta,
        "confianza": float(probabilidades[indice]),
        "probabilidades": {
            str(clase): float(probabilidad)
            for clase, probabilidad in zip(clases, probabilidades)
        },
    }


def usar_ejemplo(texto: str) -> None:
    """Callback: rellena el cuadro de texto y analiza el ejemplo al instante."""
    st.session_state["entrada"] = texto
    st.session_state["resultado"] = predecir(texto)


def mostrar_resultado(resultado: dict | None) -> None:
    if not resultado:
        st.markdown(
            """
            <div class="placeholder">
                <div class="icon">🔎</div>
                <div class="text">
                    El resultado aparecerá aquí.<br>
                    Escribe una reseña y presiona <b>Analizar Sentimiento</b>.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    etiqueta = resultado["etiqueta"]
    color_texto, color_barra, emoji = COLORES.get(etiqueta, ("#334155", "#64748b", "💬"))
    confianza = resultado["confianza"] * 100

    barras = ""
    for clase in ETIQUETAS:
        probabilidad = resultado["probabilidades"].get(clase, 0.0) * 100
        _, color, _ = COLORES[clase]
        barras += f"""
        <div class="bar-row">
            <div class="bar-head"><span>{clase}</span><span>{probabilidad:.1f}%</span></div>
            <div class="bar-track">
                <div class="bar-fill" style="width:{probabilidad:.1f}%; background:{color};"></div>
            </div>
        </div>
        """

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Sentimiento detectado</div>
            <div class="result-main">
                <div class="result-emoji">{emoji}</div>
                <div class="result-name" style="color:{color_texto};">{etiqueta}</div>
            </div>
            <div class="result-conf">
                Confianza del modelo: <strong>{confianza:.1f}%</strong>
            </div>
            {barras}
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "La confianza es la probabilidad que asigna el modelo, no una garantía "
        "de que la clasificación sea correcta."
    )


def main() -> None:
    st.set_page_config(
        page_title="Analizador de Sentimientos | NLP",
        page_icon="💬",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(ESTILOS, unsafe_allow_html=True)

    if not RUTA_MODELO.exists():
        st.error(
            "No se encontró `modelo_sentimientos.joblib`. Ejecuta el notebook de "
            "entrenamiento o coloca el archivo en la raíz del repositorio."
        )
        st.stop()

    if "entrada" not in st.session_state:
        st.session_state["entrada"] = ""
    if "resultado" not in st.session_state:
        st.session_state["resultado"] = None

    st.markdown(
        """
        <div class="hero">
            <div class="badge">NLP · Scikit-learn · Streamlit</div>
            <h1>Analizador de Sentimientos</h1>
            <p>
                Clasifica automáticamente reseñas y comentarios de clientes en
                <b>Positivo</b>, <b>Neutral</b> o <b>Negativo</b>, con el porcentaje
                de confianza del modelo.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_entrada, col_resultado = st.columns([1.55, 1], gap="large")

    with col_entrada:
        st.markdown(
            """
            <div class="panel-title">Escribe o pega una reseña</div>
            <div class="panel-sub">Puedes usar una opinión de un producto, servicio o película.</div>
            """,
            unsafe_allow_html=True,
        )
        texto = st.text_area(
            "Reseña",
            key="entrada",
            height=190,
            placeholder=(
                "Ejemplo: The product arrived on time and the quality is excellent. "
                "I would definitely recommend it."
            ),
            label_visibility="collapsed",
        )

        palabras = len(texto.split())
        st.caption(f"{len(texto)} caracteres · {palabras} palabras")

        st.markdown(
            "<div style='font-size:0.8rem;font-weight:600;color:#64748b;"
            "margin:0.35rem 0 0.45rem 0;'>Probar con un ejemplo</div>",
            unsafe_allow_html=True,
        )
        columnas_ejemplos = st.columns(3)
        for columna, (nombre, ejemplo) in zip(columnas_ejemplos, EJEMPLOS.items()):
            with columna:
                st.button(
                    nombre,
                    key=f"ejemplo_{nombre}",
                    use_container_width=True,
                    on_click=usar_ejemplo,
                    args=(ejemplo,),
                )

        if st.button(
            "Analizar Sentimiento",
            type="primary",
            use_container_width=True,
            key="btn_analizar",
        ):
            if palabras < 2:
                st.warning("Escribe al menos una frase para poder analizarla.")
            else:
                st.session_state["resultado"] = predecir(texto)

        st.markdown(
            """
            <div class="notice">
                ⚠️ El modelo fue entrenado con reseñas de Amazon en <b>inglés</b>.
                Para obtener la mejor predicción, escribe la reseña en ese idioma.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_resultado:
        mostrar_resultado(st.session_state["resultado"])

    metricas = cargar_metricas()
    with st.sidebar:
        st.markdown("### ℹ️ Sobre el modelo")
        st.write(
            "Pipeline **TF-IDF (1–2 gramas) + Regresión Logística** entrenado "
            "con 18 000 reseñas de Amazon Fine Food Reviews."
        )

        if metricas:
            st.divider()
            st.markdown("#### 📊 Métricas")
            col_a, col_b = st.columns(2)
            col_a.metric("Exactitud", f"{metricas.get('exactitud', 0) * 100:.1f}%")
            col_b.metric("Clases", "3")
            st.caption(
                f"Entrenamiento: {metricas.get('registros_entrenamiento', 0):,} · "
                f"Prueba: {metricas.get('registros_prueba', 0):,} reseñas"
            )

        st.divider()
        st.markdown("#### 🔗 Enlaces")
        st.markdown(f"- [Dataset en Kaggle]({URL_DATASET})")
        st.markdown(f"- [Repositorio en GitHub]({URL_REPO})")
        st.markdown(f"- [Aplicación en Streamlit]({URL_APP})")

        st.divider()
        st.caption(
            "Clasificador con fines académicos. Las reseñas largas y ambiguas "
            "pueden generar predicciones con menor confianza."
        )

    st.markdown(
        f"""
        <div class="footer">
            Proyecto académico de Computación en La Nube · Modelo entrenado en Google Colab
            y desplegado con Streamlit.<br>
            Dataset: <a href="{URL_DATASET}" target="_blank">Amazon Fine Food Reviews (Kaggle)</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
