# ml_pipeline.py
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from biomechanics import (
    calibrar_umbral_youden_y_formula,
    comparar_con_modelo,
    construir_modelo_biomecanico,
    extraer_indicadores_video,
)

SEED = 42


def obtener_nombres_features(modelo_referencia):
    nombres = []
    for _, row in modelo_referencia.iterrows():
        p = row["Parametro"]
        nombres.extend(
            [
                f"{p}_valor",
                f"{p}_desv_abs",
                f"{p}_desv_rel",
                f"{p}_cumple",
            ]
        )
    nombres.extend(["S_bio", "prop_cumplimiento"])
    return nombres


def construir_vectores_desde_videos(
    df_subset,
    modelo_referencia,
    ejercicio,
    vista,
    usar_termino_cumplimiento=False,
):
    X, y, s_bio_list, groups, videos = [], [], [], [], []

    for video in df_subset["video"].unique():
        data_video = df_subset[df_subset["video"] == video]
        indicadores = extraer_indicadores_video(data_video, ejercicio, vista)

        feature_vector = []
        cumple_total = 0

        for _, row in modelo_referencia.iterrows():
            parametro = row["Parametro"]
            ideal = float(row["Valor ideal"])
            inferior = float(row["Limite inferior"])
            superior = float(row["Limite superior"])
            valor = float(indicadores[parametro])

            desviacion = abs(valor - ideal)
            desviacion_relativa = desviacion / (abs(ideal) + 1e-6)
            cumple = int(inferior <= valor <= superior)

            feature_vector.extend([valor, desviacion, desviacion_relativa, cumple])
            cumple_total += cumple

        porcentaje_cumplimiento = cumple_total / len(modelo_referencia)
        _, score_global = comparar_con_modelo(
            indicadores,
            modelo_referencia,
            usar_termino_cumplimiento=usar_termino_cumplimiento,
        )

        feature_vector.extend([score_global, porcentaje_cumplimiento])
        X.append(feature_vector)
        y.append(1 if "bien" in video.lower() else 0)
        s_bio_list.append(float(score_global))
        groups.append(data_video["person"].iloc[0])
        videos.append(video)

    return (
        np.array(X),
        np.array(y),
        np.array(s_bio_list),
        np.array(groups),
        np.array(videos),
    )


def calcular_metricas_clasificacion(y_true, y_pred, y_prob=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    esp = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1_m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    auc = (
        float(roc_auc_score(y_true, y_prob))
        if (y_prob is not None and len(np.unique(y_true)) > 1)
        else 0.0
    )
    return {
        "CM": cm,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Sensibilidad": sens,
        "Especificidad": esp,
        "F1_macro": f1_m,
        "MCC": mcc,
        "Balanced_Acc": bal_acc,
        "AUC_ROC": auc,
    }


def prueba_mcnemar(y_true, pred_ml, pred_bio):
    """
    Paso 8 de P6: Prueba exacta de McNemar comparando el mejor clasificador ML
    contra la regla biomecánica S_bio >= tau* en los mismos pliegues.
    """
    acierto_ml = pred_ml == y_true
    acierto_bio = pred_bio == y_true

    b = int(np.sum(acierto_ml & (~acierto_bio)))  # ML acierta, Bio falla
    c = int(np.sum((~acierto_ml) & acierto_bio))  # ML falla, Bio acierta
    n_discordantes = b + c

    if n_discordantes == 0:
        p_val = 1.0
    else:
        p_val = float(
            binomtest(
                min(b, c), n=n_discordantes, p=0.5, alternative="two-sided"
            ).pvalue
        )

    return {
        "ML_acierta_Bio_falla (b)": b,
        "ML_falla_Bio_acierta (c)": c,
        "p_value": round(p_val, 6),
        "diferencia_significativa_005": bool(p_val < 0.05),
    }


def importancia_permutacion_agrupada(
    pipeline_model, X_data, y_data, groups_data, feature_names, n_repeats=30, seed=SEED
):
    """
    Paso 7 de P6: Importancia de variables por permutación respetando la estructura
    de grupos por sujeto (permuta las observaciones dentro de cada sujeto para romper
    la asociación característica-etiqueta sin mezclar sujetos distintos).
    """
    rng = np.random.default_rng(seed)
    score_base = matthews_corrcoef(y_data, pipeline_model.predict(X_data))
    sujetos_unicos = np.unique(groups_data)
    indices_por_sujeto = [np.where(groups_data == s)[0] for s in sujetos_unicos]

    importancias = []
    for j in range(X_data.shape[1]):
        caidas = []
        for _ in range(n_repeats):
            X_perm = X_data.copy()
            for idx_sujeto in indices_por_sujeto:
                # Permuta los valores de la característica j dentro del mismo sujeto
                X_perm[idx_sujeto, j] = rng.permutation(X_data[idx_sujeto, j])

            score_perm = matthews_corrcoef(y_data, pipeline_model.predict(X_perm))
            caidas.append(score_base - score_perm)

        importancias.append(
            {
                "Caracteristica": feature_names[j],
                "Caida_MCC_Mean": round(float(np.mean(caidas)), 4),
                "Caida_MCC_Std": round(float(np.std(caidas, ddof=1)), 4),
            }
        )

    return pd.DataFrame(importancias).sort_values(by="Caida_MCC_Mean", ascending=False)


def obtener_rejillas_modelos():
    """
    Paso 4 de P6: Pipelines (StandardScaler + Modelo) y rejillas de búsqueda
    para validación cruzada anidada.
    """
    return {
        "SVM": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(probability=True, random_state=SEED)),
                ]
            ),
            {
                "clf__kernel": ["rbf"],
                "clf__C": [1, 10, 50],
                "clf__gamma": ["scale", 0.01],
            },
        ),
        "Random Forest": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", RandomForestClassifier(random_state=SEED)),
                ]
            ),
            {
                "clf__n_estimators": [200, 300],
                "clf__max_depth": [5, 8, None],
                "clf__min_samples_leaf": [1, 2],
            },
        ),
        "XGBoost": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", XGBClassifier(random_state=SEED, eval_metric="logloss")),
                ]
            ),
            {
                "clf__n_estimators": [300, 500],
                "clf__max_depth": [3, 4],
                "clf__learning_rate": [0.03, 0.05],
                "clf__subsample": [0.8],
                "clf__colsample_bytree": [0.8],
            },
        ),
        "MLP": (
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            max_iter=600, early_stopping=True, random_state=SEED
                        ),
                    ),
                ]
            ),
            {
                "clf__hidden_layer_sizes": [(64, 32), (128, 64)],
                "clf__alpha": [0.001, 0.01],
            },
        ),
    }


def train_and_select_best_model(df_pivot, ejercicio, vista):
    """
    Protocolo completo P6:
    - Separa 3 sujetos de prueba (Hold-out) antes de cualquier paso y guarda partición.
    - Ejecuta GroupKFold externo (k=5) + GridSearchCV interno (k=3) sobre los 11 sujetos restantes.
    - Compara el mejor modelo contra la regla biomecánica (P2/P3) mediante prueba de McNemar.
    - Calcula importancia de variables por permutación agrupada por sujeto.
    - Evalúa una única vez en los 3 sujetos de prueba.
    """
    np.random.seed(SEED)
    videos_unicos = (
        df_pivot[["video", "person"]].drop_duplicates().reset_index(drop=True)
    )
    videos_unicos["clase"] = (
        videos_unicos["video"].str.lower().str.contains("bien").astype(int)
    )

    n_bien = int((videos_unicos["clase"] == 1).sum())
    n_mal = int((videos_unicos["clase"] == 0).sum())
    print(
        f"\n📌 Unidad de análisis: Repetición | Total: {len(videos_unicos)} (Correctas: {n_bien}, Incorrectas: {n_mal})"
    )

    # Paso 3 y 9: Separación estricta inicial de 3 sujetos para prueba hold-out
    gss = GroupShuffleSplit(n_splits=1, test_size=3, random_state=SEED)
    dev_idx, test_holdout_idx = next(
        gss.split(videos_unicos["video"], groups=videos_unicos["person"])
    )

    sujetos_dev = sorted(videos_unicos.loc[dev_idx, "person"].unique().tolist())
    sujetos_test = sorted(
        videos_unicos.loc[test_holdout_idx, "person"].unique().tolist()
    )

    save_dir = os.path.join("saved_models", ejercicio.replace(" ", "_"), vista)
    os.makedirs(save_dir, exist_ok=True)
    particion_info = {
        "seed": SEED,
        "ejercicio": ejercicio,
        "vista": vista,
        "total_repeticiones": len(videos_unicos),
        "repeticiones_correctas": n_bien,
        "repeticiones_incorrectas": n_mal,
        "sujetos_desarrollo_11": sujetos_dev,
        "sujetos_prueba_3": sujetos_test,
    }
    with open(
        os.path.join(save_dir, "particion_sujetos.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(particion_info, f, indent=2, ensure_ascii=False)

    print(f"🔒 Partición guardada -> Desarrollo (11 sujetos): {sujetos_dev}")
    print(f"🔒 Partición guardada -> Prueba Hold-Out (3 sujetos): {sujetos_test}")

    df_dev = df_pivot[df_pivot["person"].isin(sujetos_dev)].copy()
    df_holdout = df_pivot[df_pivot["person"].isin(sujetos_test)].copy()

    videos_dev = df_dev[["video", "person"]].drop_duplicates().reset_index(drop=True)
    gkf_outer = GroupKFold(n_splits=5)

    # Preparar pliegues externos (cero fuga: modelo de referencia y tau* se calculan dentro de cada train_outer)
    outer_folds_data = []
    sbio_fold_metrics = []
    y_true_outer_all, pred_sbio_outer_all = [], []

    for train_idx, val_idx in gkf_outer.split(
        videos_dev["video"], groups=videos_dev["person"]
    ):
        vids_tr = videos_dev.loc[train_idx, "video"].values
        vids_va = videos_dev.loc[val_idx, "video"].values

        df_tr = df_dev[df_dev["video"].isin(vids_tr)]
        df_va = df_dev[df_dev["video"].isin(vids_va)]

        mod_ref_fold = construir_modelo_biomecanico(df_tr, ejercicio, vista)
        cal_fold = calibrar_umbral_youden_y_formula(
            df_tr, mod_ref_fold, ejercicio, vista
        )
        tau_fold = cal_fold["umbral_tau"]
        usar_cump_fold = cal_fold["usar_termino_cumplimiento"]

        X_tr, y_tr, _, grp_tr, _ = construir_vectores_desde_videos(
            df_tr,
            mod_ref_fold,
            ejercicio,
            vista,
            usar_termino_cumplimiento=usar_cump_fold,
        )
        X_va, y_va, sbio_va, grp_va, _ = construir_vectores_desde_videos(
            df_va,
            mod_ref_fold,
            ejercicio,
            vista,
            usar_termino_cumplimiento=usar_cump_fold,
        )

        pred_bio_va = (sbio_va >= tau_fold).astype(int)
        sbio_fold_metrics.append(
            calcular_metricas_clasificacion(y_va, pred_bio_va, sbio_va / 100.0)
        )
        y_true_outer_all.extend(y_va)
        pred_sbio_outer_all.extend(pred_bio_va)

        outer_folds_data.append((X_tr, y_tr, grp_tr, X_va, y_va, grp_va))

    y_true_outer_arr = np.array(y_true_outer_all)
    pred_sbio_outer_arr = np.array(pred_sbio_outer_all)

    # Paso 4: Validación cruzada anidada para cada clasificador
    rejillas = obtener_rejillas_modelos()
    resultados_cv = []
    predicciones_ml_por_modelo = {}
    mejores_params_por_modelo = {}

    for model_name, (pipe, param_grid) in rejillas.items():
        fold_stats = []
        preds_modelo_all = []
        best_params_folds = []

        for X_tr, y_tr, grp_tr, X_va, y_va, _ in outer_folds_data:
            gkf_inner = GroupKFold(n_splits=3)
            grid = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                cv=gkf_inner,
                scoring="matthews_corrcoef",
                n_jobs=-1,
            )
            grid.fit(X_tr, y_tr, groups=grp_tr)
            best_est = grid.best_estimator_
            best_params_folds.append(grid.best_params_)

            pred_va = best_est.predict(X_va)
            prob_va = best_est.predict_proba(X_va)[:, 1]
            fold_stats.append(calcular_metricas_clasificacion(y_va, pred_va, prob_va))
            preds_modelo_all.extend(pred_va)

        predicciones_ml_por_modelo[model_name] = np.array(preds_modelo_all)
        mejores_params_por_modelo[model_name] = best_params_folds[-1]

        cm_acum = sum(m["CM"] for m in fold_stats)
        resultados_cv.append(
            {
                "Model": model_name,
                "TN": int(cm_acum[0, 0]),
                "FP": int(cm_acum[0, 1]),
                "FN": int(cm_acum[1, 0]),
                "TP": int(cm_acum[1, 1]),
                "Sensibilidad_Mean": round(
                    float(np.mean([m["Sensibilidad"] for m in fold_stats])), 4
                ),
                "Sensibilidad_Std": round(
                    float(np.std([m["Sensibilidad"] for m in fold_stats], ddof=1)), 4
                ),
                "Especificidad_Mean": round(
                    float(np.mean([m["Especificidad"] for m in fold_stats])), 4
                ),
                "Especificidad_Std": round(
                    float(np.std([m["Especificidad"] for m in fold_stats], ddof=1)), 4
                ),
                "F1_Macro_Mean": round(
                    float(np.mean([m["F1_macro"] for m in fold_stats])), 4
                ),
                "F1_Macro_Std": round(
                    float(np.std([m["F1_macro"] for m in fold_stats], ddof=1)), 4
                ),
                "MCC_Mean": round(float(np.mean([m["MCC"] for m in fold_stats])), 4),
                "MCC_Std": round(
                    float(np.std([m["MCC"] for m in fold_stats], ddof=1)), 4
                ),
                "Balanced_Acc_Mean": round(
                    float(np.mean([m["Balanced_Acc"] for m in fold_stats])), 4
                ),
                "AUC_ROC_Mean": round(
                    float(np.mean([m["AUC_ROC"] for m in fold_stats])), 4
                ),
            }
        )

    cv_results_df = pd.DataFrame(resultados_cv).sort_values(
        by=["MCC_Mean", "F1_Macro_Mean"], ascending=False
    )
    best_model_name = cv_results_df.iloc[0]["Model"]

    # Paso 8: Prueba de McNemar entre mejor modelo ML y regla biomecánica en los mismos pliegues
    mcnemar_res = prueba_mcnemar(
        y_true_outer_arr,
        predicciones_ml_por_modelo[best_model_name],
        pred_sbio_outer_arr,
    )
    cm_bio_acum = sum(m["CM"] for m in sbio_fold_metrics)

    print("\n============================================================")
    print(" Validación Cruzada Anidada (11 Sujetos) - Resumen P6")
    print("============================================================")
    print(cv_results_df.to_string(index=False))
    print(f"\n🏆 Modelo seleccionado por CV anidada: {best_model_name}")
    print(f"   Hiperparámetros óptimos: {mejores_params_por_modelo[best_model_name]}")
    print(f"\n⚖️ Comparación vs Regla Biomecánica S_bio >= tau* (Prueba de McNemar):")
    print(
        f"   Regla Bio -> MCC: {np.mean([m['MCC'] for m in sbio_fold_metrics]):.4f} ± {np.std([m['MCC'] for m in sbio_fold_metrics], ddof=1):.4f} | CM: {cm_bio_acum.tolist()}"
    )
    print(
        f"   McNemar   -> b (ML acierta, Bio falla)={mcnemar_res['ML_acierta_Bio_falla (b)']}, c (ML falla, Bio acierta)={mcnemar_res['ML_falla_Bio_acierta (c)']}, p-value={mcnemar_res['p_value']}"
    )

    # Paso 5 y 7: Entrenamiento en los 11 sujetos de desarrollo y evaluación ÚNICA en los 3 sujetos Hold-Out
    modelo_ref_dev = construir_modelo_biomecanico(df_dev, ejercicio, vista)
    cal_dev = calibrar_umbral_youden_y_formula(df_dev, modelo_ref_dev, ejercicio, vista)
    usar_cump_dev = cal_dev["usar_termino_cumplimiento"]
    tau_dev = cal_dev["umbral_tau"]

    X_dev_full, y_dev_full, _, grp_dev_full, _ = construir_vectores_desde_videos(
        df_dev,
        modelo_ref_dev,
        ejercicio,
        vista,
        usar_termino_cumplimiento=usar_cump_dev,
    )
    X_holdout, y_holdout, sbio_holdout, grp_holdout, _ = (
        construir_vectores_desde_videos(
            df_holdout,
            modelo_ref_dev,
            ejercicio,
            vista,
            usar_termino_cumplimiento=usar_cump_dev,
        )
    )

    pipe_ganador, grid_ganador = rejillas[best_model_name]
    grid_final_dev = GridSearchCV(
        estimator=pipe_ganador,
        param_grid=grid_ganador,
        cv=GroupKFold(n_splits=5),
        scoring="matthews_corrcoef",
        n_jobs=-1,
    )
    grid_final_dev.fit(X_dev_full, y_dev_full, groups=grp_dev_full)
    pipeline_evaluado = grid_final_dev.best_estimator_

    pred_holdout = pipeline_evaluado.predict(X_holdout)
    prob_holdout = pipeline_evaluado.predict_proba(X_holdout)[:, 1]
    metricas_holdout = calcular_metricas_clasificacion(
        y_holdout, pred_holdout, prob_holdout
    )

    print("\n============================================================")
    print(" Evaluación ÚNICA en Partición de Prueba Hold-Out (3 Sujetos)")
    print("============================================================")
    print(
        f"Matriz de Confusión Hold-Out ([[TN, FP], [FN, TP]]): {metricas_holdout['CM'].tolist()}"
    )
    print(
        f"Sensibilidad: {metricas_holdout['Sensibilidad']:.4f} | "
        f"Especificidad: {metricas_holdout['Especificidad']:.4f} | "
        f"F1-macro: {metricas_holdout['F1_macro']:.4f} | "
        f"MCC: {metricas_holdout['MCC']:.4f}"
    )

    # Importancia por permutación agrupada por sujeto (Paso 7)
    nombres_features = obtener_nombres_features(modelo_ref_dev)
    df_importancia = importancia_permutacion_agrupada(
        pipeline_evaluado, X_dev_full, y_dev_full, grp_dev_full, nombres_features
    )

    print(
        "\n🔍 Top 5 Características más importantes (Permutación agrupada por sujeto):"
    )
    print(df_importancia.head(5).to_string(index=False))

    # Reentrenamiento final con los 14 sujetos para producción (app móvil)
    modelo_ref_prod = construir_modelo_biomecanico(df_pivot, ejercicio, vista)
    cal_prod = calibrar_umbral_youden_y_formula(
        df_pivot, modelo_ref_prod, ejercicio, vista
    )
    X_prod, y_prod, _, _, _ = construir_vectores_desde_videos(
        df_pivot,
        modelo_ref_prod,
        ejercicio,
        vista,
        usar_termino_cumplimiento=cal_prod["usar_termino_cumplimiento"],
    )
    scaler_prod = StandardScaler()
    X_prod_scaled = scaler_prod.fit_transform(X_prod)
    modelo_prod = pipeline_evaluado.named_steps["clf"]
    modelo_prod.fit(X_prod_scaled, y_prod)

    calibration_info = {
        **cal_prod,
        "mejor_modelo": best_model_name,
        "mejores_hiperparametros": grid_final_dev.best_params_,
        "mcnemar_vs_bio": mcnemar_res,
        "holdout_3_sujetos": {k: v for k, v in metricas_holdout.items() if k != "CM"},
        "top_5_importancia_permutacion": df_importancia.head(5).to_dict(
            orient="records"
        ),
    }

    return modelo_prod, scaler_prod, modelo_ref_prod, cv_results_df, calibration_info
