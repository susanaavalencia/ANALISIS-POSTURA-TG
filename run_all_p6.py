# run_all_p6.py
from config import CONFIG_DATA, EJERCICIOS, VISTAS
from data_loader import load_and_preprocess_data
from ml_pipeline import train_and_select_best_model
from model_manager import save_pipeline

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


for _, ejercicio in EJERCICIOS.items():
    for _, vista in VISTAS.items():
        log("\n" + "#" * 70)
        log(f" ESCENARIO: {ejercicio.upper()} - {vista.upper()}")
        log("#" * 70)

        config_sel = CONFIG_DATA[(ejercicio, vista)]
        df_pivot, _ = load_and_preprocess_data(ejercicio, vista, config_sel)
        log(
            f"Datos: {df_pivot.shape} | Repeticiones: {df_pivot['video'].nunique()} | "
            f"Participantes: {df_pivot['person'].nunique()}"
        )

        modelo_final, scaler_final, modelo_ref, ranking_df, cal_info = (
            train_and_select_best_model(df_pivot, ejercicio, vista)
        )

        save_pipeline(
            modelo_final,
            scaler_final,
            modelo_ref,
            ejercicio,
            vista,
            calibracion_bio=cal_info,
        )

        log(f"\n--> Ganador CV Anidada: {cal_info['mejor_modelo']}")
        log(f"--> Hiperparámetros: {cal_info['mejores_hiperparametros']}")
        log(f"--> McNemar vs Bio: {cal_info['mcnemar_vs_bio']}")
        log(f"--> Hold-Out 3 Sujetos: {cal_info['holdout_3_sujetos']}")
        log("--> Top 5 Importancia Permutación:")
        for item in cal_info["top_5_importancia_permutacion"]:
            log(
                f"    * {item['Caracteristica']}: {item['Caida_MCC_Mean']} ± {item['Caida_MCC_Std']}"
            )

with open("resultados_p6_completos.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))

print(
    "\n✅ ¡Todos los escenarios finalizados y guardados en resultados_p6_completos.txt!"
)
