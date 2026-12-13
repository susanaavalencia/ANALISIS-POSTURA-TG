# api.py
import csv
import json
import logging
import os
import shutil
import time
import uuid
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from biomechanics import comparar_con_modelo, extraer_indicadores_video
from config import CONFIG_DATA
from data_loader import load_and_preprocess_data
from recommender import evaluar_video
from video_processor import detectar_repeticiones, process_video_and_extract_csv

app = FastAPI(title="Biomecánica API")

# Configurar el logger
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Carpeta para guardar los videos renderizados temporalmente
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Carpetas para evidencia de pruebas de campo (Hito 5.3)
PRUEBAS_DIR = "pruebas_campo"
JSONS_DIR = os.path.join(PRUEBAS_DIR, "jsons")
VIDEOS_RESPALDO_DIR = os.path.join(PRUEBAS_DIR, "videos_respaldo")
CSV_LOG_PATH = os.path.join(PRUEBAS_DIR, "registro_pruebas.csv")

os.makedirs(JSONS_DIR, exist_ok=True)
os.makedirs(VIDEOS_RESPALDO_DIR, exist_ok=True)


def registrar_prueba_campo(
    ejercicio: str,
    vista: str,
    nombre_archivo_orig: str,
    t_inicio_total: float,
    t_pose_render: float,
    t_seg_ml: float,
    respuesta_json: dict,
    video_origen_path: str = None,
    error_msg: str = "",
):
    """
    Registra automáticamente las métricas de desempeño, latencia y resultados
    de cada prueba en CSV y guarda el JSON de salida + respaldo del video.
    """
    t_total = round(time.time() - t_inicio_total, 3)
    ahora = datetime.now()
    timestamp = ahora.strftime("%Y-%m-%d %H:%M:%S")
    id_prueba = f"{ahora.strftime('%Y%m%d_%H%M%S')}_{ejercicio.replace(' ', '_')}_{vista}"

    # 1. Guardar copia íntegra del JSON de salida
    json_path = os.path.join(JSONS_DIR, f"{id_prueba}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(respuesta_json, f, ensure_ascii=False, indent=2)

    # 2. Guardar copia de respaldo del video original subido
    if video_origen_path and os.path.exists(video_origen_path):
        video_backup_path = os.path.join(VIDEOS_RESPALDO_DIR, f"{id_prueba}.mp4")
        shutil.copy2(video_origen_path, video_backup_path)

    # 3. Extraer métricas resumidas para el CSV
    reps = respuesta_json.get("repeticiones", [])
    num_reps = len(reps)
    scores = [r.get("score", 0) for r in reps]
    calidades = [r.get("calidad", "") for r in reps]
    tiempos_reps = [f"{r.get('inicio_seg', 0)}-{r.get('fin_seg', 0)}s" for r in reps]
    score_prom = round(sum(scores) / num_reps, 2) if num_reps > 0 else 0.0

    fila = [
        timestamp,
        id_prueba,
        nombre_archivo_orig,
        ejercicio,
        vista,
        num_reps,
        score_prom,
        "|".join(str(round(s, 1)) for s in scores),
        "|".join(calidades),
        "|".join(tiempos_reps),
        round(t_pose_render, 3),
        round(t_seg_ml, 3),
        t_total,
        error_msg,
    ]

    escribir_header = not os.path.exists(CSV_LOG_PATH)
    with open(CSV_LOG_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if escribir_header:
            writer.writerow(
                [
                    "timestamp",
                    "id_prueba",
                    "archivo_origen",
                    "ejercicio",
                    "vista",
                    "reps_detectadas",
                    "score_promedio",
                    "scores_por_rep",
                    "calidades_por_rep",
                    "intervalos_reps",
                    "tiempo_pose_y_render_seg",
                    "tiempo_segmentacion_ml_seg",
                    "tiempo_total_servidor_seg",
                    "error",
                ]
            )
        writer.writerow(fila)

    logger.info(f"[LOG PRUEBA] Guardado registro en {CSV_LOG_PATH} -> ID: {id_prueba}")


def calcular_score_y_calidad_ml(
    df_pivot_rep, modelo_referencia, modelo_ml, scaler, ejercicio, vista
):
    """
    Combina el veredicto del modelo de Machine Learning con la precisión continua
    del modelo biomecánico para entregar un porcentaje realista y 100% coherente
    con la etiqueta ('Correcta' >= 60%, 'Incorrecta' < 50%).
    """
    indicadores = extraer_indicadores_video(df_pivot_rep, ejercicio, vista)

    feature_vector = []
    cumple_total = 0

    for _, row in modelo_referencia.iterrows():
        parametro = row["Parametro"]
        ideal = row["Valor ideal"]
        inferior = row["Limite inferior"]
        superior = row["Limite superior"]
        valor = indicadores[parametro]

        desviacion = abs(valor - ideal)
        desviacion_relativa = desviacion / (abs(ideal) + 1e-6)
        cumple = int(inferior <= valor <= superior)

        feature_vector.extend([valor, desviacion, desviacion_relativa, cumple])
        cumple_total += cumple

    porcentaje_cumplimiento = cumple_total / len(modelo_referencia)
    _, score_global = comparar_con_modelo(indicadores, modelo_referencia)

    feature_vector.extend([score_global, porcentaje_cumplimiento])

    X_rep = np.array([feature_vector])
    X_rep_scaled = scaler.transform(X_rep)

    # 1. Veredicto principal de la Máquina de Aprendizaje
    if hasattr(modelo_ml, "predict_proba"):
        prob_ml = float(modelo_ml.predict_proba(X_rep_scaled)[0][1])  # 0.0 a 1.0
        es_correcta = prob_ml >= 0.5
    else:
        pred = int(modelo_ml.predict(X_rep_scaled)[0])
        prob_ml = 1.0 if pred == 1 else 0.0
        es_correcta = pred == 1

    # 2. Índice continuo de precisión biomecánica (0.0 a 1.0)
    indice_bio = np.clip(
        (0.7 * (score_global / 100.0)) + (0.3 * porcentaje_cumplimiento), 0.0, 1.0
    )

    # 3. Mapeo coherente según la decisión del modelo ML:
    if es_correcta:
        calidad_ml = "Correcta"
        confianza_extra = (prob_ml - 0.5) * 2.0  # Normaliza [0.5, 1.0] -> [0.0, 1.0]
        factor_final = (0.75 * indice_bio) + (0.25 * confianza_extra)
        score_final = 60.0 + (factor_final * 38.0)
    else:
        calidad_ml = "Incorrecta"
        confianza_fallo = prob_ml * 2.0  # Normaliza [0.0, 0.5) -> [0.0, 1.0)
        factor_final = (0.75 * indice_bio) + (0.25 * confianza_fallo)
        score_final = 15.0 + (factor_final * 34.0)

    return calidad_ml, round(float(score_final), 2)


@app.post("/analizar_video")
async def analizar_video(
    request: Request,
    file: UploadFile = File(...),
    ejercicio: str = Form(...),
    vista: str = Form(...),
):
    t_inicio_total = time.time()
    t_pose_render = 0.0
    t_seg_ml = 0.0

    logger.info("\n--- NUEVA PETICIÓN RECIBIDA ---")
    logger.info(f"Ejercicio: {ejercicio} | Vista: {vista}")

    unique_id = str(uuid.uuid4())[:8]
    temp_video_path = f"static/video_in_{unique_id}.mp4"
    temp_csv_path = f"temp_{unique_id}.csv"

    with open(temp_video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    logger.info(f"[1/5] Video guardado temporalmente como: {temp_video_path}")

    try:
        logger.info("[2/5] Extrayendo landmarks con MediaPipe (Esto tomará tiempo)...")
        t0_pose = time.time()
        df_raw, ruta_black, ruta_overlay = process_video_and_extract_csv(
            video_path=temp_video_path,
            output_csv_path=temp_csv_path,
            generate_skeleton_video=False,
            generate_overlay_video=True,
            vista=vista,
        )
        t_pose_render = time.time() - t0_pose

        if df_raw.empty:
            logger.info("ERROR: No se detectó persona.")
            err_resp = {"error": "No se detectó persona en el video."}
            registrar_prueba_campo(
                ejercicio=ejercicio,
                vista=vista,
                nombre_archivo_orig=file.filename or "sin_nombre.mp4",
                t_inicio_total=t_inicio_total,
                t_pose_render=t_pose_render,
                t_seg_ml=0.0,
                respuesta_json=err_resp,
                video_origen_path=temp_video_path,
                error_msg="No se detectó persona en el video",
            )
            return JSONResponse(content=err_resp, status_code=400)

        t0_ml = time.time()
        logger.info("[3/5] Landmarks extraídos. Detectando repeticiones...")
        repeticiones = detectar_repeticiones(df_raw, ejercicio)
        logger.info(f"      Se encontraron {len(repeticiones)} repeticiones.")
        if not repeticiones:
            repeticiones = [(df_raw["frame"].min(), df_raw["frame"].max())]

        logger.info("[4/5] Evaluando técnica con Machine Learning...")
        target_dir = os.path.join("saved_models", ejercicio.replace(" ", "_"), vista)
        modelo = joblib.load(os.path.join(target_dir, "best_model.pkl"))
        scaler = joblib.load(os.path.join(target_dir, "scaler.pkl"))
        modelo_referencia = pd.read_pickle(
            os.path.join(target_dir, "modelo_referencia.pkl")
        )

        config_temp = CONFIG_DATA[(ejercicio, vista)].copy()
        config_temp["csv"] = temp_csv_path
        df_pivot, _ = load_and_preprocess_data(ejercicio, vista, config_temp)
        video_name = os.path.basename(temp_video_path)

        resultados_reps = []
        FPS = 30.0

        for i, (inicio, fin) in enumerate(repeticiones):
            df_pivot_rep = df_pivot[
                (df_pivot["frame"] >= inicio) & (df_pivot["frame"] <= fin)
            ]
            if df_pivot_rep.empty:
                continue

            res = evaluar_video(
                video_name,
                df_pivot_rep,
                modelo_referencia,
                modelo,
                scaler,
                ejercicio,
                vista,
            )
            recs = (
                res["recomendaciones"].to_dict(orient="records")
                if not res["recomendaciones"].empty
                else []
            )

            calidad_ml, score_ml = calcular_score_y_calidad_ml(
                df_pivot_rep, modelo_referencia, modelo, scaler, ejercicio, vista
            )

            resultados_reps.append(
                {
                    "rep_num": i + 1,
                    "inicio_seg": round(inicio / FPS, 2),
                    "fin_seg": round(fin / FPS, 2),
                    "calidad": calidad_ml,
                    "score": score_ml,
                    "recomendaciones": recs,
                }
            )

        t_seg_ml = time.time() - t0_ml

        logger.info(
            "[5/5] Evaluación terminada. Empaquetando resultados y enviando al celular..."
        )
        base_url = str(request.base_url)
        respuesta = {
            "video_url": f"{base_url}{ruta_overlay}",
            "video_url_negro": f"{base_url}{ruta_black}",
            "repeticiones": resultados_reps,
        }

        registrar_prueba_campo(
            ejercicio=ejercicio,
            vista=vista,
            nombre_archivo_orig=file.filename or "sin_nombre.mp4",
            t_inicio_total=t_inicio_total,
            t_pose_render=t_pose_render,
            t_seg_ml=t_seg_ml,
            respuesta_json=respuesta,
            video_origen_path=temp_video_path,
        )

        print(respuesta)
        return JSONResponse(content=respuesta)

    except Exception as e:
        logger.exception("Error inesperado durante el análisis de video:")
        err_resp = {"error": str(e)}
        registrar_prueba_campo(
            ejercicio=ejercicio,
            vista=vista,
            nombre_archivo_orig=file.filename or "sin_nombre.mp4",
            t_inicio_total=t_inicio_total,
            t_pose_render=t_pose_render,
            t_seg_ml=t_seg_ml,
            respuesta_json=err_resp,
            video_origen_path=temp_video_path,
            error_msg=str(e),
        )
        return JSONResponse(content=err_resp, status_code=500)

    finally:
        logger.info("--- PROCESO FINALIZADO. Limpiando archivos temporales ---")
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)
        if os.path.exists(temp_csv_path):
            os.remove(temp_csv_path)


# Para ejecutar: uvicorn api:app --host 0.0.0.0 --port 8000