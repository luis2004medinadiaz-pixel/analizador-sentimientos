# 💬 Analizador de Sentimientos — Servicio web de NLP

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/Licencia-MIT-22c55e" alt="MIT">
</p>

> **Actividad:** Servicio Web de Análisis de Sentimientos (NLP)
> **Asignatura:** Computación en La Nube
> **Docente:** Ing. Asalia Zavala
> **Estudiante:** **[TU NOMBRE COMPLETO]**
> **Modalidad:** Individual · **Fecha de entrega:** [DD/MM/AAAA]

---

## ⚠️ Antes de publicar este proyecto

Reemplaza todos los valores entre corchetes (`[ ... ]`) con tus datos y crea los
enlaces reales:

1. `[TU NOMBRE COMPLETO]` → tu nombre (también en el notebook y en `LICENSE`).
2. `[TU-USUARIO]` → tu usuario de GitHub.
3. `[TU-PROYECTO]` → el nombre que te asigne Streamlit Community Cloud.
4. `[TU-USUARIO]` en el enlace de Colab (se abre directo desde GitHub, sin
   necesidad de subir el notebook a Drive).
5. En `app.py`, actualiza las constantes `URL_REPO` y `URL_APP`.
6. Conserva las capturas de `docs/` o reemplázalas por capturas reales de tu
   Colab y de tu app desplegada.

---

## 🔗 Enlaces del proyecto

| Recurso | Enlace |
|:---|:---|
| 📦 **Repositorio en GitHub** | https://github.com/[TU-USUARIO]/analizador-sentimientos |
| 🌐 **Aplicación en Streamlit** | https://[TU-PROYECTO].streamlit.app |
| 📓 **Notebook en Google Colab** | https://colab.research.google.com/github/[TU-USUARIO]/analizador-sentimientos/blob/main/entrenamiento.ipynb |
| 📊 **Dataset en Kaggle** | https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews |

---

## 📌 Descripción del servicio

Aplicación web que recibe una reseña o comentario de un cliente y predice
automáticamente su sentimiento en tres categorías:

| Sentimiento | Ejemplo |
|:---:|:---|
| 😊 **Positivo** | *"Absolutely delicious, I will buy it again."* |
| 😐 **Neutral** | *"It is okay, nothing special but it works."* |
| 😞 **Negativo** | *"Terrible quality, it arrived broken and tasted awful."* |

Además de la categoría, la interfaz muestra la **confianza del modelo** y la
probabilidad asignada a cada una de las tres clases. Todo el flujo —datos,
entrenamiento, código y despliegue— se ejecuta con herramientas de la nube:

```mermaid
flowchart LR
    A[("Kaggle<br/>Amazon Fine Food Reviews")] --> B["Google Colab<br/>Limpieza + TF-IDF + LogisticRegression"]
    B -->|"modelo_sentimientos.joblib"| C["GitHub<br/>app.py + modelo + notebook"]
    C -->|"Deploy desde main"| D["Streamlit Community Cloud<br/>URL pública"]
    D --> E["Usuario escribe una reseña"]
    E --> F["Predicción + confianza"]
```

---

## 🗂️ Dataset

- **Fuente:** [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) (Kaggle).
- **Contenido:** 568 454 reseñas reales de productos de Amazon con calificaciones de 1 a 5 estrellas.
- **Mapeo a tres clases:**

| Estrellas | Clase |
|:---:|:---|
| 1 – 2 | Negativo |
| 3 | Neutral |
| 4 – 5 | Positivo |

- **Muestra utilizada:** 6 000 reseñas por clase (18 000 en total), balanceada
  y aleatoria con semilla `42`. Tras eliminar duplicados y textos muy cortos
  quedaron **16 888 reseñas** (13 510 para entrenamiento y 3 378 para prueba).
- **Idioma:** inglés (idioma original del dataset).

---

## 🧠 Modelo y entrenamiento

Se utilizó la **Ruta A** de la guía: un pipeline de Scikit-Learn exportado con
`joblib`, que Streamlit carga de forma nativa en Python.

| Componente | Configuración |
|:---|:---|
| Vectorizador | `TfidfVectorizer(ngram_range=(1, 2), max_features=60 000, min_df=3, sublinear_tf=True)` |
| Clasificador | `LogisticRegression(C=4.0, max_iter=1000, solver="lbfgs")` |
| División | 80 % entrenamiento / 20 % prueba, estratificada |
| Semilla | 42 |
| Archivo exportado | `modelo_sentimientos.joblib` (≈ 1.95 MB) |
| Versión de Scikit-Learn | 1.9.1 |

> Durante el entrenamiento se concatenó el título de la reseña (`Summary`) con
> el cuerpo (`Text`) para aportar contexto; la app recibe únicamente el texto
> que escribe el usuario.

**Limpieza aplicada al texto** (`preprocesamiento.py`):

1. Decodificación de entidades HTML y eliminación de etiquetas.
2. Conversión a minúsculas.
3. Eliminación de URLs y correos electrónicos.
4. Eliminación de tildes y caracteres especiales (se conservan `!` y `?`).
5. Normalización de espacios en blanco.

> La misma función `limpiar_texto` se usa en el entrenamiento y en `app.py`, por
> lo que el texto que recibe el modelo en producción es idéntico al de Colab.

---

## 📈 Resultados de la evaluación

**Exactitud (accuracy): 74.66 %** sobre 3 378 reseñas no vistas durante el
entrenamiento.

| Clase | Precisión | Recall | F1-score | Soporte |
|:---|:---:|:---:|:---:|:---:|
| Negativo | 0.743 | 0.758 | 0.750 | 1 122 |
| Neutral | 0.651 | 0.648 | 0.649 | 1 073 |
| Positivo | 0.838 | 0.826 | 0.832 | 1 183 |
| **Promedio macro** | **0.744** | **0.744** | **0.744** | **3 378** |

**Matriz de confusión**

| Real \ Predicción | Negativo | Neutral | Positivo |
|:---|:---:|:---:|:---:|
| **Negativo** | 850 | 220 | 52 |
| **Neutral** | 241 | 695 | 137 |
| **Positivo** | 53 | 153 | 977 |

La clase **Neutral** es la más difícil, como es esperable: las reseñas de 3
estrellas suelen mezclar aspectos positivos y negativos. El modelo acierta con
mayor claridad las reseñas positivas y negativas.

### Evidencia de métricas en Google Colab

![Métricas de evaluación: exactitud, reporte por clase y matriz de confusión](docs/metricas_colab.png)

*Figura generada a partir de la salida del notebook `entrenamiento.ipynb`
(exactitud, reporte por clase y matriz de confusión). Si lo deseas, puedes
reemplazarla por una captura de pantalla de la celda de evaluación en Colab.*

### Evidencia de la aplicación en Streamlit

![Aplicación web clasificando una reseña positiva](docs/app_streamlit.png)

---

## 🧪 Pruebas en vivo (positiva, negativa y neutral)

| Reseña de prueba | Predicción | Confianza |
|:---|:---:|:---:|
| *"These cookies are absolutely delicious! They arrived fresh, the packaging was perfect and my whole family loved them. I will definitely buy them again."* | 😊 **Positivo** | 99.1 % |
| *"The coffee tasted stale and burnt, and the bag arrived completely damaged. Terrible quality for the price. I want my money back."* | 😞 **Negativo** | 99.3 % |
| *"The product is okay. It does what it says, but the flavor is nothing special and the price seems a bit high for what you get."* | 😐 **Neutral** | 98.4 % |

Las tres pruebas se ejecutaron sobre el modelo cargado en la app, sin errores.

---

## 📁 Estructura del repositorio

```text
analizador-sentimientos/
├── app.py                      # Aplicación Streamlit (interfaz + inferencia)
├── preprocesamiento.py         # Limpieza de texto compartida (train + app)
├── entrenar_modelo.py          # Script reproducible de entrenamiento local
├── requirements.txt            # Dependencias de la aplicación
├── modelo_sentimientos.joblib  # Pipeline exportado desde Colab
├── entrenamiento.ipynb         # Notebook ejecutado en Google Colab
├── README.md                   # Documentación del proyecto
├── LICENSE                     # Licencia MIT
├── .streamlit/
│   └── config.toml             # Tema y configuración de Streamlit
└── docs/
    ├── metricas_colab.png      # Evidencia de métricas
    ├── app_streamlit.png       # Evidencia de la app funcionando
    └── metricas.json           # Métricas usadas por la barra lateral
```

---

## 💻 Ejecución local

Requisitos: Python 3.11 o superior.

```bash
# 1. Clonar el repositorio
git clone https://github.com/[TU-USUARIO]/analizador-sentimientos.git
cd analizador-sentimientos

# 2. Crear y activar un entorno virtual
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la aplicación
streamlit run app.py
```

La app queda disponible en `http://localhost:8501`.

### Reentrenar el modelo (opcional)

El notebook de Colab es la vía oficial. Para reproducirlo localmente:

```bash
# Descargar Reviews.csv de Kaggle y colocarlo en data/raw/Reviews.csv
python entrenar_modelo.py
```

---

## ☁️ Despliegue en Streamlit Community Cloud

1. Sube el proyecto a un repositorio **público** de GitHub (rama `main`).
2. Ingresa a <https://share.streamlit.io> e inicia sesión con GitHub.
3. Haz clic en **Create app**.
4. Selecciona:
   - **Repository:** `[TU-USUARIO]/analizador-sentimientos`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Presiona **Deploy** y espera a que instale `requirements.txt`.
6. Abre la URL pública (`https://[TU-PROYECTO].streamlit.app`) y realiza las
   tres pruebas en vivo.

> **Solución de problemas:** si el modelo no carga, verifica que
> `modelo_sentimientos.joblib` esté en la raíz del repositorio y que la versión
> de `scikit-learn` de `requirements.txt` coincida con la usada en Colab.

---

## ✅ Checklist de entrega

- [ ] Repositorio público con `app.py`, `requirements.txt`, el modelo, el
      notebook y el `README.md`.
- [ ] `README.md` con nombre del estudiante, descripción, enlace al dataset de
      Kaggle, enlace al notebook de Colab y enlace a la app.
- [ ] Aplicación desplegada y accesible sin restricciones en Streamlit.
- [ ] Tres pruebas en vivo: positiva, negativa y neutral.
- [ ] Dos capturas en el `README.md`: métricas en Colab y app funcionando.
- [ ] Enlaces actualizados en `app.py` (`URL_REPO` y `URL_APP`).

---

## ⚠️ Limitaciones y trabajo futuro

- El modelo se entrenó con reseñas en **inglés**; su desempeño en español es
  limitado. Una mejora sería entrenar con un corpus multilingüe.
- La clase **Neutral** tiene menor F1 por la ambigüedad natural de las reseñas
  de 3 estrellas.
- TF-IDF no captura bien el contexto, el sarcasmo ni las negaciones complejas.
  Como trabajo futuro se podría comparar con un modelo basado en
  transformers (por ejemplo, BETO para español).
- El modelo es un clasificador académico: no debe usarse para decisiones
  comerciales críticas sin supervisión humana.

---

## 📚 Referencias

- [Amazon Fine Food Reviews — Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)
- [Scikit-learn: Working With Text Data](https://scikit-learn.org/stable/tutorial/text_analytics/working_with_text_data.html)
- [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud)
- [Joblib: Persisting models](https://joblib.readthedocs.io/en/stable/persistence.html)

---

<p align="center">
  Proyecto académico de <b>Computación en La Nube</b> · Docente: Ing. Asalia Zavala<br>
  Desarrollado con Python, Scikit-Learn, Google Colab, GitHub y Streamlit.
</p>
