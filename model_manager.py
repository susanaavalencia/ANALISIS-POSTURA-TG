# model_manager.py
import json
import os
import joblib
import pandas as pd


def save_pipeline(
    modelo,
    scaler,
    modelo_referencia,
    ejercicio: str,
    vista: str,
    calibracion_bio: dict = None,
    selected_feature_indices=None,
):
    """
    Guarda el modelo ML, el scaler, el DataFrame del modelo de referencia
    y los parámetros calibrados (umbral tau, fórmula S_bio, features seleccionadas).
    """
    base_dir = "saved_models"
    target_dir = os.path.join(base_dir, ejercicio.replace(" ", "_"), vista)
    os.makedirs(target_dir, exist_ok=True)

    joblib.dump(modelo, os.path.join(target_dir, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(target_dir, "scaler.pkl"))
    modelo_referencia.to_pickle(os.path.join(target_dir, "modelo_referencia.pkl"))

    metadata = {
        "ejercicio": ejercicio,
        "vista": vista,
        "calibracion_bio": calibracion_bio
        or {
            "umbral_tau": 60.0,
            "usar_termino_cumplimiento": False,
        },
        "selected_feature_indices": (
            list(map(int, selected_feature_indices))
            if selected_feature_indices is not None
            else None
        ),
    }

    with open(
        os.path.join(target_dir, "metadata_calibracion.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"✅ Pipeline y calibración guardados exitosamente en: {target_dir}")


def load_pipeline(ejercicio: str, vista: str):
    """
    Carga el modelo ML, el scaler, el modelo de referencia y la metadata de calibración.
    """
    base_dir = "saved_models"
    target_dir = os.path.join(base_dir, ejercicio.replace(" ", "_"), vista)
    if not os.path.exists(target_dir):
        raise FileNotFoundError(f"No existe un modelo entrenado en {target_dir}")

    modelo = joblib.load(os.path.join(target_dir, "best_model.pkl"))
    scaler = joblib.load(os.path.join(target_dir, "scaler.pkl"))
    modelo_referencia = pd.read_pickle(
        os.path.join(target_dir, "modelo_referencia.pkl")
    )

    meta_path = os.path.join(target_dir, "metadata_calibracion.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {
            "calibracion_bio": {
                "umbral_tau": 60.0,
                "usar_termino_cumplimiento": False,
            },
            "selected_feature_indices": None,
        }

    return modelo, scaler, modelo_referencia, metadata
