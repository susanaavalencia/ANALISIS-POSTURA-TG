# biomechanics.py
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

# Tolerancias mínimas (epsilon_i) por tipo de parámetro para evitar división por ~0
# cuando sigma_i es muy pequeña (Procedimiento P3).
EPSILON_POR_DEFECTO = {
    "angulo": 1.5,       # grados (resolución angular práctica de pose 2D/3D)
    "velocidad": 0.5,    # grados/frame o grados/s
    "simetria": 0.015,   # distancia normalizada
    "distancia": 0.015,  # altura/desplazamiento normalizado
    "ratio": 0.02,       # cociente adimensional
}


def obtener_epsilon_parametro(nombre_parametro: str) -> float:
    """Asigna una tolerancia mínima epsilon_i acorde con la escala física del parámetro."""
    p = nombre_parametro.lower()
    if "angulo" in p or "inclinacion" in p or "rom" in p:
        return EPSILON_POR_DEFECTO["angulo"]
    if "velocidad" in p or "aceleracion" in p:
        return EPSILON_POR_DEFECTO["velocidad"]
    if "simetria" in p or "asimetria" in p:
        return EPSILON_POR_DEFECTO["simetria"]
    if "ratio" in p:
        return EPSILON_POR_DEFECTO["ratio"]
    return EPSILON_POR_DEFECTO["distancia"]


def extraer_indicadores_video(data, ejercicio, vista):
    if ejercicio == "sentadilla" and vista == "lateral":
        return {
            "angulo_min_rodilla": data["angulo_rodilla"].min(),
            "angulo_min_cadera": data["angulo_cadera"].min(),
            "longitud_torso": data["distancia_torso"].mean(),
        }
    elif ejercicio == "sentadilla" and vista == "frontal":
        return {
            "simetria_hombros": data["simetria_hombros"].mean(),
            "simetria_caderas": data["simetria_caderas"].mean(),
            "simetria_rodillas": data["simetria_rodillas"].mean(),
            "max_dif_altura_hombros": data["dif_altura_hombros"].max(),
            "max_dif_altura_caderas": data["dif_altura_caderas"].max(),
            "max_dif_altura_rodillas": data["dif_altura_rodillas"].max(),
            "max_inclinacion_hombros": np.abs(data["inclinacion_hombros"]).max(),
            "max_inclinacion_caderas": np.abs(data["inclinacion_caderas"]).max(),
            "max_diferencia_profundidad": data["diferencia_profundidad"].max(),
        }
    elif ejercicio == "peso muerto" and vista == "lateral":
        return {
            "angulo_min_rodilla": data["angulo_rodilla"].min(),
            "angulo_min_cadera": data["angulo_cadera"].min(),
            "distancia_mano_rodilla": data["distancia_mano_rodilla"].min(),
        }
    elif ejercicio == "peso muerto" and vista == "frontal":
        return {
            "simetria_hombros": data["simetria_hombros"].mean(),
            "simetria_caderas": data["simetria_caderas"].mean(),
            "simetria_rodillas": data["simetria_rodillas"].mean(),
            "max_dif_altura_hombros": data["dif_altura_hombros"].max(),
            "max_dif_altura_caderas": data["dif_altura_caderas"].max(),
            "max_dif_altura_rodillas": data["dif_altura_rodillas"].max(),
            "max_dif_altura_manos": data["dif_altura_manos"].max(),
            "max_inclinacion_hombros": np.abs(data["inclinacion_hombros"]).max(),
            "max_inclinacion_caderas": np.abs(data["inclinacion_caderas"]).max(),
            "max_inclinacion_barra": np.abs(data["inclinacion_barra"]).max(),
            "max_asimetria_brazos": data["asimetria_brazos"].max(),
            "max_asimetria_piernas": data["asimetria_piernas"].max(),
            "max_desplazamiento_lateral": data["desplazamiento_lateral"].max(),
        }
    elif ejercicio == "curl biceps" and vista == "lateral":
        angulo_codo = data["angulo_codo"]
        vel_codo = np.diff(angulo_codo)
        return {
            "angulo_min_codo": angulo_codo.min(),
            "angulo_max_codo": angulo_codo.max(),
            "rom_codo": angulo_codo.max() - angulo_codo.min(),
            "std_angulo_codo": angulo_codo.std(),
            "distancia_media_codo_hombro": data["distancia_codo_hombro"].mean(),
            "std_codo_hombro": data["distancia_codo_hombro"].std(),
            "distancia_media_codo_cadera": data["distancia_codo_cadera"].mean(),
            "std_codo_cadera": data["distancia_codo_cadera"].std(),
            "std_muneca_hombro": data["distancia_muneca_hombro"].std(),
            "velocidad_media_codo": np.mean(np.abs(vel_codo)) if len(vel_codo) > 0 else 0.0,
        }
    elif ejercicio == "curl biceps" and vista == "frontal":
        return {
            "simetria_hombros": data["simetria_hombros"].mean(),
            "simetria_codos": data["simetria_codos"].mean(),
            "simetria_munecas": data["simetria_munecas"].mean(),
            "max_dif_altura_munecas": data["dif_altura_munecas"].max(),
            "max_diferencia_angulos": data["diferencia_angulos_codo"].max(),
        }
    elif ejercicio == "press banca" and vista == "lateral":
        angulo_codo = data["angulo_codo"]
        distancia_muneca_hombro = data["distancia_muneca_hombro"]
        velocidad_codo = np.diff(angulo_codo)
        idx_bottom = data["y_16"].idxmax()
        x_hombro_bottom, y_hombro_bottom = data.loc[idx_bottom, "x_12"], data.loc[idx_bottom, "y_12"]
        x_muneca_bottom, y_muneca_bottom = data.loc[idx_bottom, "x_16"], data.loc[idx_bottom, "y_16"]

        desplazamiento_horizontal_barra = abs(x_muneca_bottom - x_hombro_bottom)
        profundidad_descenso = abs(y_muneca_bottom - y_hombro_bottom)
        ratio_pecho_abdomen = desplazamiento_horizontal_barra / (profundidad_descenso + 1e-6)
        trayectoria_horizontal_barra = data["x_16"].max() - data["x_16"].min()

        return {
            "angulo_min_codo": angulo_codo.min(),
            "angulo_max_codo": angulo_codo.max(),
            "rom_codo": angulo_codo.max() - angulo_codo.min(),
            "std_angulo_codo": angulo_codo.std(),
            "distancia_media_muneca_hombro": distancia_muneca_hombro.mean(),
            "std_distancia_muneca_hombro": distancia_muneca_hombro.std(),
            "desplazamiento_codo": np.sqrt((data["x_14"].max() - data["x_14"].min()) ** 2 + (data["y_14"].max() - data["y_14"].min()) ** 2),
            "desplazamiento_muneca": np.sqrt((data["x_16"].max() - data["x_16"].min()) ** 2 + (data["y_16"].max() - data["y_16"].min()) ** 2),
            "velocidad_media_codo": np.mean(np.abs(velocidad_codo)) if len(velocidad_codo) > 0 else 0.0,
            "velocidad_maxima_codo": np.max(np.abs(velocidad_codo)) if len(velocidad_codo) > 0 else 0.0,
            "aceleracion_media": np.mean(np.abs(np.diff(angulo_codo, n=2))) if len(angulo_codo) > 2 else 0.0,
            "desplazamiento_horizontal_barra": desplazamiento_horizontal_barra,
            "profundidad_descenso": profundidad_descenso,
            "ratio_pecho_abdomen": ratio_pecho_abdomen,
            "trayectoria_horizontal_barra": trayectoria_horizontal_barra,
        }
    elif ejercicio == "press banca" and vista == "frontal":
        return {
            "simetria_hombros": data["simetria_hombros"].mean(),
            "simetria_codos": data["simetria_codos"].mean(),
            "simetria_munecas": data["simetria_munecas"].mean(),
            "max_dif_altura_munecas": data["dif_altura_munecas"].max(),
            "max_diferencia_angulos": data["diferencia_angulos_codo"].max(),
        }


def construir_modelo_biomecanico(df_pivot, ejercicio, vista):
    """
    Construye el modelo de referencia (mu_i, sigma_i, sigma_tilde_i, limites)
    usando ÚNICAMENTE los videos etiquetados como 'bien' del subconjunto recibido
    (en validación cruzada, debe recibir exclusivamente df_pivot de entrenamiento).
    """
    videos_bien = df_pivot[df_pivot["video"].str.lower().str.contains("bien")]["video"].unique()
    referencias = []

    for video in videos_bien:
        data = df_pivot[df_pivot["video"] == video]
        indicadores = extraer_indicadores_video(data, ejercicio, vista)
        referencias.append(indicadores)

    modelo_biomecanico = pd.DataFrame(referencias)
    medias = modelo_biomecanico.mean()
    stds = modelo_biomecanico.std(ddof=1).fillna(0.0)

    epsilons = np.array([obtener_epsilon_parametro(col) for col in modelo_biomecanico.columns])
    stds_efectivas = np.maximum(stds.values, epsilons)

    modelo_referencia = pd.DataFrame({
        "Parametro": modelo_biomecanico.columns,
        "Valor ideal": medias.values,
        "STD": stds.values,
        "Epsilon": epsilons,
        "STD_efectiva": stds_efectivas,
        "Limite inferior": (medias.values - stds_efectivas),
        "Limite superior": (medias.values + stds_efectivas),
    })

    return modelo_referencia


def calcular_puntaje_gaussiano_z(z_val: float) -> float:
    """
    Puntaje individual s_i en [0, 100] basado en puntuación z estandarizada:
    s_i = 100 * exp(-z_i^2 / 2).
    """
    return float(100.0 * np.exp(-0.5 * (z_val ** 2)))


def comparar_con_modelo(valores_video, modelo_referencia, usar_termino_cumplimiento: bool = False):
    """
    Evalúa una repetición/video contra el modelo de referencia usando puntuación z:
    z_i = (x_i - mu_i) / sigma_tilde_i, con sigma_tilde_i = max(sigma_i, epsilon_i).
    Retorna (detalle_df, s_bio).
    """
    resultados = []
    scores_individuales = []
    cumple_count = 0

    for _, row in modelo_referencia.iterrows():
        parametro = row["Parametro"]
        ideal = float(row["Valor ideal"])
        sigma_eff = float(row["STD_efectiva"]) if "STD_efectiva" in row else max(float(row["STD"]), obtener_epsilon_parametro(parametro))
        inferior = float(row["Limite inferior"])
        superior = float(row["Limite superior"])
        valor = float(valores_video[parametro])

        desviacion = abs(valor - ideal)
        z_score = (valor - ideal) / sigma_eff
        cumple = bool(inferior <= valor <= superior)
        if cumple:
            cumple_count += 1

        score = calcular_puntaje_gaussiano_z(z_score)
        scores_individuales.append(score)

        resultados.append({
            "Parametro": parametro,
            "Valor observado": valor,
            "Valor ideal": ideal,
            "STD_efectiva": sigma_eff,
            "Limite inferior": inferior,
            "Limite superior": superior,
            "Desviacion": desviacion,
            "Z_score": z_score,
            "Cumple": cumple,
            "Score": score,
        })

    s_global = float(np.mean(scores_individuales))
    n_total = len(modelo_referencia)
    prop_cumple = (cumple_count / n_total) if n_total > 0 else 0.0

    if usar_termino_cumplimiento:
        s_bio = float(0.7 * s_global + 0.3 * (prop_cumple * 100.0))
    else:
        s_bio = s_global

    return pd.DataFrame(resultados), s_bio


def calibrar_umbral_youden_y_formula(df_pivot_train, modelo_referencia, ejercicio, vista):
    """
    Procedimiento P3 (ejecutado ÚNICAMENTE en datos de entrenamiento):
    1. Compara AUC-ROC de S_global solo vs. 0.7*S_global + 0.3*(N_cumple/N_total).
       Si el término de cumplimiento no mejora el AUC (> 0.005), se elimina.
    2. Calcula el umbral óptimo tau maximizando el índice de Youden (J = Sens + Esp - 1).
    """
    y_true = []
    scores_solo_global = []
    scores_combinado = []

    for video in df_pivot_train["video"].unique():
        data_video = df_pivot_train[df_pivot_train["video"] == video]
        indicadores = extraer_indicadores_video(data_video, ejercicio, vista)
        _, s_g = comparar_con_modelo(indicadores, modelo_referencia, usar_termino_cumplimiento=False)
        _, s_c = comparar_con_modelo(indicadores, modelo_referencia, usar_termino_cumplimiento=True)

        y_true.append(1 if "bien" in video.lower() else 0)
        scores_solo_global.append(s_g)
        scores_combinado.append(s_c)

    y_true = np.array(y_true)
    scores_solo_global = np.array(scores_solo_global)
    scores_combinado = np.array(scores_combinado)

    if len(np.unique(y_true)) < 2:
        return {
            "umbral_tau": 60.0,
            "usar_termino_cumplimiento": False,
            "auc_s_global": 0.5,
            "auc_s_combinado": 0.5,
            "youden_j": 0.0,
        }

    auc_global = float(roc_auc_score(y_true, scores_solo_global))
    auc_comb = float(roc_auc_score(y_true, scores_combinado))

    # Solo conservamos los pesos 0.7/0.3 si aportan mejora real en discriminación ROC
    usar_cumplimiento = bool((auc_comb - auc_global) > 0.005)
    scores_elegidos = scores_combinado if usar_cumplimiento else scores_solo_global

    fpr, tpr, thresholds = roc_curve(y_true, scores_elegidos)
    youden_scores = tpr - fpr  # J = Sensibilidad + Especificidad - 1
    best_idx = int(np.argmax(youden_scores))
    umbral_tau = float(thresholds[best_idx])

    # Evitar umbrales infinitos en el extremo de roc_curve
    if np.isinf(umbral_tau):
        umbral_tau = float(np.median(scores_elegidos))

    return {
        "umbral_tau": round(umbral_tau, 4),
        "usar_termino_cumplimiento": usar_cumplimiento,
        "auc_s_global": round(auc_global, 4),
        "auc_s_combinado": round(auc_comb, 4),
        "youden_j": round(float(youden_scores[best_idx]), 4),
    }