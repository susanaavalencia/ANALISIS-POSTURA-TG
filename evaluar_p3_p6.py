# evaluar_p3_p6.py
"""
Genera las cifras que piden las observaciones 21 (P3), 24/35/36 (P6) y la
evaluación de la regla biomecánica por sujeto (P2) de la revisión V1.

Uso (desde la carpeta donde están main.py, config.py, biomechanics.py, ...):

    python evaluar_p3_p6.py --ejercicio "sentadilla" --vista frontal \
        --test-sujetos S03,S07,S12 --cv loso --guardar

Convenciones:
  * Unidad de análisis: la repetición (cada "video" del CSV es una repetición recortada).
  * Clase positiva para sensibilidad: repetición INCORRECTA (como pide la revisión).
  * La partición de prueba (3 sujetos) se separa antes de cualquier otro paso.
  * La validación cruzada (LOSO o GroupKFold k=5) usa solo los sujetos restantes.
  * En cada pliegue: modelo de referencia (mu, sigma), calibración de S_bio
    (AUC con y sin término de cumplimiento, umbral de Youden), escalador e
    hiperparámetros se ajustan SOLO con los sujetos de entrenamiento del pliegue.
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    matthews_corrcoef,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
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
from config import CONFIG_DATA
from data_loader import load_and_preprocess_data
from ml_pipeline import construir_vectores_desde_videos

warnings.filterwarnings("ignore")
SEMILLA = 42

MODELOS = {
    "SVM": (
        SVC(kernel="rbf", probability=True, random_state=SEMILLA),
        {"clf__C": [0.1, 1, 10, 100], "clf__gamma": ["scale", 0.01, 0.1]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, random_state=SEMILLA),
        {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [1, 3]},
    ),
    "XGBoost": (
        XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                      random_state=SEMILLA, eval_metric="logloss"),
        {"clf__max_depth": [2, 4], "clf__learning_rate": [0.03, 0.1]},
    ),
    "MLP": (
        MLPClassifier(max_iter=1000, random_state=SEMILLA),
        {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-4, 1e-2]},
    ),
}

MCC = make_scorer(matthews_corrcoef)


# ----------------------------------------------------------------- métricas
def metricas(y_bien, pred_bien):
    """y_bien/pred_bien: 1 = correcta. Positivo para sensibilidad = incorrecta."""
    y_inc = 1 - np.asarray(y_bien)
    p_inc = 1 - np.asarray(pred_bien)
    tn, fp, fn, tp = confusion_matrix(y_inc, p_inc, labels=[0, 1]).ravel()
    return {
        "TP_inc": int(tp), "FN_inc": int(fn), "FP_inc": int(fp), "TN_inc": int(tn),
        "Exactitud": accuracy_score(y_inc, p_inc),
        "Sensibilidad": tp / (tp + fn) if (tp + fn) else np.nan,
        "Especificidad": tn / (tn + fp) if (tn + fp) else np.nan,
        "F1": f1_score(y_inc, p_inc, zero_division=0),
        "MCC": matthews_corrcoef(y_inc, p_inc),
    }


def mcnemar_exacta(y, pred_a, pred_b):
    a_ok = np.asarray(pred_a) == np.asarray(y)
    b_ok = np.asarray(pred_b) == np.asarray(y)
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    p = binomtest(min(b, c), b + c, 0.5).pvalue if (b + c) > 0 else 1.0
    return b, c, p


# ------------------------------------------------------------ regla S_bio
def puntajes_bio(df, modelo_ref, ejercicio, vista, usar_termino):
    vids, s = [], []
    for v in df["video"].unique():
        ind = extraer_indicadores_video(df[df["video"] == v], ejercicio, vista)
        _, sb = comparar_con_modelo(ind, modelo_ref, usar_termino_cumplimiento=usar_termino)
        vids.append(v)
        s.append(sb)
    return np.array(vids), np.array(s)


def nombres_caracteristicas(modelo_ref):
    nombres = []
    for p in modelo_ref["Parametro"]:
        nombres += [f"{p}|valor", f"{p}|desv", f"{p}|desv_rel", f"{p}|cumple"]
    return nombres + ["S_global", "prop_cumple"]


# --------------------------------------------------------- ajuste interno
def ajustar(nombre, X, y, grupos):
    base, rejilla = MODELOS[nombre]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(base))])
    k_int = min(3, len(np.unique(grupos)))
    gs = GridSearchCV(pipe, rejilla, scoring=MCC, cv=GroupKFold(n_splits=k_int),
                      n_jobs=-1, refit=True)
    gs.fit(X, y, groups=grupos)
    return gs.best_estimator_, gs.best_params_


def evaluar_en_particion(df_tr, df_te, ejercicio, vista, nombres_modelos):
    """Ajusta todo con df_tr y predice df_te. Devuelve dict con predicciones."""
    ref = construir_modelo_biomecanico(df_tr, ejercicio, vista)
    calib = calibrar_umbral_youden_y_formula(df_tr, ref, ejercicio, vista)
    vids_te, s_te = puntajes_bio(df_te, ref, ejercicio, vista, calib["usar_termino_cumplimiento"])
    pred_bio = (s_te >= calib["umbral_tau"]).astype(int)

    X_tr, y_tr, g_tr, _ = construir_vectores_desde_videos(df_tr, ref, ejercicio, vista)
    X_te, y_te, g_te, v_te = construir_vectores_desde_videos(df_te, ref, ejercicio, vista)
    assert list(v_te) == list(vids_te)

    out = {"y": y_te, "grupos": g_te, "videos": v_te, "bio": pred_bio, "s_bio": s_te,
           "calib": calib, "ref": ref, "X_te": X_te, "modelos": {}, "params": {}}
    for nm in nombres_modelos:
        est, params = ajustar(nm, X_tr, y_tr, g_tr)
        out["modelos"][nm] = est
        out["params"][nm] = params
        out[nm] = est.predict(X_te)
    return out


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sentadilla", required=True)
    ap.add_argument("frontal", required=True)
    ap.add_argument("--test-sujetos", default="",
                    help="Códigos separados por coma (p. ej. S03,S07,S12). Si se omite, "
                         "se eligen 3 al azar con semilla 42 y se guardan.")
    ap.add_argument("--cv", choices=["loso", "gkf5"], default="loso")
    ap.add_argument("--guardar", action="store_true",
                    help="Guarda el modelo final (14 sujetos) con su umbral calibrado.")
    a = ap.parse_args()

    ej, vi = a.ejercicio, a.vista
    df, _ = load_and_preprocess_data(ej, vi, CONFIG_DATA[(ej, vi)])
    sujetos = sorted(df["person"].unique())
    if a.test_sujetos:
        test = [s.strip() for s in a.test_sujetos.split(",")]
    else:
        test = sorted(np.random.default_rng(SEMILLA).choice(sujetos, 3, replace=False).tolist())
    faltan = [s for s in test if s not in sujetos]
    if faltan:
        raise SystemExit(f"Sujetos de prueba no encontrados: {faltan}. Disponibles: {sujetos}")
    dev = [s for s in sujetos if s not in test]

    out_dir = os.path.join("resultados_p6", f"{ej.replace(' ', '_')}_{vi}")
    os.makedirs(out_dir, exist_ok=True)
    df_dev = df[df["person"].isin(dev)]
    df_test = df[df["person"].isin(test)]

    # Conteo por clase (P6 paso 2)
    conteo = (df[["video", "person", "label"]].drop_duplicates()
              .assign(particion=lambda d: np.where(d["person"].isin(test), "prueba", "desarrollo"))
              .groupby(["particion", "label"]).size().unstack(fill_value=0)
              .rename(columns={0: "incorrectas", 1: "correctas"}))
    print("\nRepeticiones por partición y clase:\n", conteo)

    # ---------------- validación cruzada (solo sujetos de desarrollo)
    vids_dev = df_dev[["video", "person"]].drop_duplicates().reset_index(drop=True)
    splitter = LeaveOneGroupOut() if a.cv == "loso" else GroupKFold(n_splits=5)
    nombres = list(MODELOS)
    filas_pliegue, acumulado, umbrales = [], {k: [] for k in ["y", "bio"] + nombres}, []
    for k, (itr, ite) in enumerate(splitter.split(vids_dev, groups=vids_dev["person"]), 1):
        tr_v = vids_dev.loc[itr, "video"]
        te_v = vids_dev.loc[ite, "video"]
        r = evaluar_en_particion(df_dev[df_dev["video"].isin(tr_v)],
                                 df_dev[df_dev["video"].isin(te_v)], ej, vi, nombres)
        umbrales.append({"pliegue": k, "sujetos_prueba": ",".join(sorted(set(r["grupos"]))),
                         **r["calib"]})
        for metodo in ["bio"] + nombres:
            filas_pliegue.append({"pliegue": k, "metodo": metodo, **metricas(r["y"], r[metodo])})
            acumulado[metodo].extend(r[metodo])
        acumulado["y"].extend(r["y"])
        print(f"  pliegue {k}: listo")

    pf = pd.DataFrame(filas_pliegue)
    pf.to_csv(os.path.join(out_dir, "cv_por_pliegue.csv"), index=False)
    pd.DataFrame(umbrales).to_csv(os.path.join(out_dir, "umbrales_bio_por_pliegue.csv"), index=False)

    y_cv = np.array(acumulado["y"])
    resumen = []
    for metodo in ["bio"] + nombres:
        agg = metricas(y_cv, acumulado[metodo])  # matriz acumulada
        sub = pf[pf["metodo"] == metodo]
        resumen.append({"metodo": metodo, **agg,
                        "Exactitud_media": sub["Exactitud"].mean(),
                        "Exactitud_DE": sub["Exactitud"].std(ddof=1),
                        "MCC_medio": sub["MCC"].mean(), "MCC_DE": sub["MCC"].std(ddof=1)})
    res = pd.DataFrame(resumen)
    res.to_csv(os.path.join(out_dir, "resumen_cv.csv"), index=False)
    print("\nValidación cruzada (matriz acumulada + media ± DE entre pliegues):")
    print(res.round(4).to_string(index=False))

    mejor = res[res["metodo"] != "bio"].sort_values(["MCC_medio", "F1"], ascending=False).iloc[0]["metodo"]
    b, c, p = mcnemar_exacta(y_cv, acumulado[mejor], acumulado["bio"])
    print(f"\nMejor clasificador por MCC medio: {mejor}")
    print(f"McNemar {mejor} vs. regla S_bio (CV): b={b}, c={c}, p={p:.4f}")

    # ---------------- prueba independiente: se evalúa UNA vez
    r = evaluar_en_particion(df_dev, df_test, ej, vi, [mejor])
    m_test = metricas(r["y"], r[mejor])
    m_bio = metricas(r["y"], r["bio"])
    pd.DataFrame([{"metodo": mejor, **m_test}, {"metodo": "bio", **m_bio}]).to_csv(
        os.path.join(out_dir, "prueba_independiente.csv"), index=False)
    print(f"\nPrueba independiente ({','.join(test)}): {mejor} -> "
          f"exactitud {m_test['Exactitud']:.4f}, MCC {m_test['MCC']:.4f}; "
          f"regla S_bio -> exactitud {m_bio['Exactitud']:.4f}")
    print("Hiperparámetros elegidos:", r["params"][mejor])

    # Importancia por permutación sobre la partición de prueba (P6 paso 7)
    est = r["modelos"][mejor]
    imp = permutation_importance(est, r["X_te"], r["y"], scoring=MCC,
                                 n_repeats=30, random_state=SEMILLA)
    nombres_f = nombres_caracteristicas(r["ref"])
    df_imp = pd.DataFrame({"caracteristica": nombres_f, "importancia_media": imp.importances_mean,
                           "importancia_DE": imp.importances_std})
    df_imp["parametro"] = df_imp["caracteristica"].str.split("|").str[0]
    df_imp.sort_values("importancia_media", ascending=False).to_csv(
        os.path.join(out_dir, "importancia_permutacion.csv"), index=False)
    print("\nImportancia agregada por parámetro (top 5):")
    print(df_imp.groupby("parametro")["importancia_media"].sum()
          .sort_values(ascending=False).head(5).round(4).to_string())

    with open(os.path.join(out_dir, "particion.json"), "w", encoding="utf-8") as f:
        json.dump({"semilla": SEMILLA, "cv": a.cv, "sujetos_prueba": test,
                   "sujetos_desarrollo": dev, "mejor_modelo": mejor,
                   "hiperparametros": {k: str(v) for k, v in r["params"][mejor].items()},
                   "mcnemar_cv": {"b": b, "c": c, "p": p}}, f, ensure_ascii=False, indent=2)

    # ---------------- modelo de despliegue (14 sujetos) con umbral calibrado
    if a.guardar:
        from model_manager import save_pipeline
        ref_all = construir_modelo_biomecanico(df, ej, vi)
        calib_all = calibrar_umbral_youden_y_formula(df, ref_all, ej, vi)
        X, y, g, _ = construir_vectores_desde_videos(df, ref_all, ej, vi)
        est_all, _ = ajustar(mejor, X, y, g)
        save_pipeline(est_all.named_steps["clf"], est_all.named_steps["scaler"],
                      ref_all, ej, vi, calibracion_bio=calib_all)
        print("Calibración de despliegue:", calib_all)

    print(f"\nResultados en: {out_dir}")


if __name__ == "__main__":
    main()
