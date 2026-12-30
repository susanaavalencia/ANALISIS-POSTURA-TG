# Sistema de Visión Artificial para la Detección y Corrección de Posturas en Ejercicios Físicos

[![Versión Informe](https://img.shields.io/badge/versión-v1.0--tesis-blue.svg)](https://github.com/<usuario>/<nombre-repositorio>/releases/tag/v1.0-tesis)
[![Python](https://img.shields.io/badge/Python-3.11-green.svg)](https://www.python.org/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-yellow.svg)](LICENSE)

Repositorio oficial del trabajo de grado enfocado en la evaluación biomecánica automatizada y corrección postural de cuatro ejercicios de entrenamiento de fuerza (**sentadilla libre**, **peso muerto**, **curl de bíceps** y **press de banca**) en vistas **frontal** y **lateral** mediante estimación de pose 2D (*MediaPipe Pose*), modelos normativos de referencia, aprendizaje automático supervisado y despliegue cliente-servidor (Android + FastAPI).

* **Etiqueta (*tag*) correspondiente al informe final:** `v1.0-tesis`
* **Acceso:** Repositorio público (no requiere inicio de sesión).
* **Privacidad y protección de datos:** Los registros y vectores de características están completamente anonimizados (`V01`–`V14`) conforme a la Ley 1581 de 2012. Los videos crudos están excluidos mediante `.gitignore` para salvaguardar la identidad de los participantes.

---

## Estructura del Repositorio

```text
repositorio-tesis/
├── pruebas_campo/          # Registros y scripts de validación en campo (anonimizados)
├── saved_models/         # Artefactos serializados (.joblib): modelos, scalers y umbrales
├── .gitignore            # Exclusión de archivos pesados (data.zip) y entornos virtuales
├── LICENSE               # Licencia MIT del proyecto
├── README.md             # Documentación técnica, instalación y guía de reproducibilidad
├── requirements.txt      # Dependencias exactas de Python para entorno virtual (venv)
├── config.py             # Definición de landmarks, umbrales y diccionarios de mensajes
├── data_loader.py        # Carga y estructuración de repeticiones por sujeto y vista
├── features_extractor.py # Cálculo de ángulos 2D, distancias normalizadas y simetrías
├── biomechanics.py       # Modelo normativo (mu, sigma), puntaje S_bio y umbral Youden
├── ml_pipeline.py        # Protocolo hold-out y CV anidada GroupKFold (SVM, RF, XGB, MLP)
├── model_manager.py      # Serialización y carga de modelos entrenados y escaladores
├── recommender.py        # Motor direccional de recomendaciones por cadena cinética
├── video_processor.py    # Extracción MediaPipe Pose, filtro Savitzky-Golay y find_peaks
├── utils.py              # Funciones auxiliares de geometría y validación
├── api.py                # Servidor HTTP/REST en FastAPI (endpoint /analizar_video)
├── main.py               # Punto de entrada principal para entrenamiento y evaluación
├── test_pipeline.py      # Pruebas unitarias de validación del flujo de clasificación
└── test_video.py         # Prueba de inferencia sobre secuencias de video de ejemplo

## Acceso al Conjunto de Datos Anonimizado (`S01`–`S14`)

Los 8 archivos CSV con los *landmarks* extraídos y anonimizados (`S01`–`S14`, ~670 MB descomprimidos) se distribuyen comprimidos para facilitar su descarga directa sin iniciar sesión:

* **Respaldo en GitHub Releases (`v1.0-tesis`):** Disponible en la sección *Releases* de este repositorio.

### Instrucciones de ubicación
1. Descargue y descomprima `data.zip`.
2. Copie los 8 archivos `.csv` dentro de la carpeta `data/` en la raíz del proyecto antes de ejecutar `python main.py --mode train --seed 42`.