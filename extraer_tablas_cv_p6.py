# extraer_tablas_cv_p6.py
from config import CONFIG_DATA, EJERCICIOS, VISTAS
from data_loader import load_and_preprocess_data
from ml_pipeline import train_and_select_best_model

salida = []

for _, ejercicio in EJERCICIOS.items():
    for _, vista in VISTAS.items():
        header = f"\n==================== {ejercicio.upper()} - {vista.upper()} ===================="
        print(header)
        salida.append(header)

        df_pivot, _ = load_and_preprocess_data(
            ejercicio, vista, CONFIG_DATA[(ejercicio, vista)]
        )
        _, _, _, cv_df, cal_info = train_and_select_best_model(
            df_pivot, ejercicio, vista
        )

        # Calcular Accuracy a partir de TN, FP, FN, TP
        total = cv_df["TN"] + cv_df["FP"] + cv_df["FN"] + cv_df["TP"]
        cv_df["Accuracy"] = ((cv_df["TP"] + cv_df["TN"]) / total).round(4)

        cols = [
            "Model",
            "TN",
            "FP",
            "FN",
            "TP",
            "Accuracy",
            "Sensibilidad_Mean",
            "Sensibilidad_Std",
            "Especificidad_Mean",
            "Especificidad_Std",
            "F1_Macro_Mean",
            "F1_Macro_Std",
            "MCC_Mean",
            "MCC_Std",
        ]
        tabla_str = cv_df[cols].to_string(index=False)
        print(tabla_str)
        salida.append(tabla_str)

with open("tablas_cv_p6.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(salida))

print("\n✅ Tablas guardadas en tablas_cv_p6.txt")
