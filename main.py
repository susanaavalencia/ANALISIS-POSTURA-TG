# main.py
import numpy as np
from config import CONFIG_DATA, EJERCICIOS, VISTAS
from data_loader import load_and_preprocess_data
from ml_pipeline import train_and_select_best_model
from model_manager import save_pipeline
from recommender import evaluar_video


def seleccionar_configuracion():
    print("EJERCICIOS")
    for k, v in EJERCICIOS.items():
        print(f"{k}. {v}")
    op_ejercicio = int(input("\nSeleccione un ejercicio: "))
    ejercicio = EJERCICIOS[op_ejercicio]

    print("\nVISTAS")
    for k, v in VISTAS.items():
        print(f"{k}. {v}")
    op_vista = int(input("\nSeleccione una vista: "))
    vista = VISTAS[op_vista]

    return ejercicio, vista


def main():
    print("🚀 Iniciando pipeline biomecánico (Validación P1, P2 y Calibración P3)...")
    ejercicio, vista = seleccionar_configuracion()
    config_seleccionada = CONFIG_DATA[(ejercicio, vista)]

    # 1. Preprocesamiento de Datos
    print("\n[1/4] Cargando y procesando datos...")
    df_pivot, temporal_features = load_and_preprocess_data(
        ejercicio, vista, config_seleccionada
    )
    print(
        f"Datos listos. Shape: {df_pivot.shape} | "
        f"Videos: {df_pivot['video'].nunique()} | Participantes: {df_pivot['person'].nunique()}"
    )

    # 2. Validación Cruzada por Participante (sin fuga) y Calibración P3
    print("\n[2/4] Ejecutando GroupKFold por sujeto, calibrando tau* (P3) y entrenando clasificadores...")
    modelo_final, scaler_final, modelo_referencia, ranking_df, calibration_info = (
        train_and_select_best_model(df_pivot, ejercicio, vista)
    )

    print("\n📊 Resumen Ranking de Modelos (P1 y P2):")
    cols_resumen = [
        "Model",
        "MCC_Mean",
        "F1_Macro_Mean",
        "Balanced_Acc_Mean",
        "Sensibilidad_Mean",
        "Especificidad_Mean",
        "AUC_ROC_Mean",
    ]
    print(ranking_df[cols_resumen].to_string(index=False))

    # 3. Guardado del Pipeline Final para Inferencia
    print("\n[3/4] Guardando pipeline final en disco...")
    save_pipeline(
        modelo_final,
        scaler_final,
        modelo_referencia,
        ejercicio,
        vista,
        calibracion_bio=calibration_info,
    )

    # 4. Prueba Dinámica
    print("\n[4/4] --- PRUEBA CON VIDEO ALEATORIO ---")
    video_prueba = np.random.choice(df_pivot["video"].unique())
    tau_opt = calibration_info["umbral_tau"]
    usar_cump = calibration_info["usar_termino_cumplimiento"]

    resultado = evaluar_video(
        video_prueba,
        df_pivot,
        modelo_referencia,
        modelo_final,
        scaler_final,
        ejercicio,
        vista,
        usar_termino_cumplimiento=usar_cump,
    )

    estado_sbio = "Correcta" if resultado["score_biomecanico"] >= tau_opt else "Incorrecta"

    print(f"\n🎥 Video evaluado: {resultado['video']}")
    print(
        f"Puntuación Biomecánica (S_bio): {resultado['score_biomecanico']:.2f}% "
        f"(Umbral tau* = {tau_opt:.2f}% -> {estado_sbio})"
    )
    print(f"Clasificación ML: {resultado['calidad']}")
    if resultado["confianza"] is not None:
        print(f"Confianza: {100 * resultado['confianza']:.2f}%")

    print("\n📋 RECOMENDACIONES:")
    print(resultado["recomendaciones"].to_string(index=False))


if __name__ == "__main__":
    main()