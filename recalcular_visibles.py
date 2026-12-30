import numpy as np
import pandas as pd

df = pd.read_csv("validacion_esqueletizacion/anotaciones_referencia_anotador1.csv")


# Filtrar únicamente los puntos realmente usados por el pipeline en cada vista:
# - Vistas laterales: solo lado derecho visible (oclusión del izquierdo)
# - Press banca frontal: tren superior (tren inferior no se usa y queda fuera/oculto)
def es_punto_util(row):
    if row["vista"] == "Lateral" and row["punto"].endswith("_izq"):
        return False
    if row["ejercicio"] == "Press banca" and row["vista"] == "Frontal":
        if any(seg in row["punto"] for seg in ["cadera", "rodilla", "tobillo"]):
            return False
    return True


df_util = df[df.apply(es_punto_util, axis=1)].copy()

# Longitud del torso por frame (usando todos los puntos de referencia del frame)
torsos = {}
for fid, g in df.groupby("frame_id"):
    p = g.set_index("punto")[["gt_x", "gt_y"]].to_dict("index")
    h = np.array(
        [
            0.5 * (p["hombro_izq"]["gt_x"] + p["hombro_der"]["gt_x"]),
            0.5 * (p["hombro_izq"]["gt_y"] + p["hombro_der"]["gt_y"]),
        ]
    )
    c = np.array(
        [
            0.5 * (p["cadera_izq"]["gt_x"] + p["cadera_der"]["gt_x"]),
            0.5 * (p["cadera_izq"]["gt_y"] + p["cadera_der"]["gt_y"]),
        ]
    )
    torsos[fid] = max(float(np.linalg.norm(h - c)), 1.0)

df_util["torso_px"] = df_util["frame_id"].map(torsos)
df_util["err_px"] = np.hypot(
    df_util["mp_x"] - df_util["gt_x"], df_util["mp_y"] - df_util["gt_y"]
)
df_util["err_norm"] = df_util["err_px"] / df_util["torso_px"]
df_util["pck01"] = (df_util["err_norm"] < 0.10).astype(int)
df_util["articulacion"] = (
    df_util["punto"].str.replace("_izq", "").str.replace("_der", "")
)

print("=== 1. PUNTOS ÚTILES POR ARTICULACIÓN ===")
print(
    df_util.groupby("articulacion")
    .agg(
        N=("err_px", "count"),
        Err_px=("err_px", "mean"),
        DE_px=("err_px", "std"),
        Err_Norm=("err_norm", "mean"),
        DE_Norm=("err_norm", "std"),
        PCK_01=("pck01", lambda s: 100 * s.mean()),
        Vis=("vis", "mean"),
    )
    .round(3)
    .to_string()
)

print("\n=== 2. PUNTOS ÚTILES POR EJERCICIO Y VISTA ===")
print(
    df_util.groupby(["ejercicio", "vista"])
    .agg(
        Err_px=("err_px", "mean"),
        Err_Norm=("err_norm", "mean"),
        PCK_01=("pck01", lambda s: 100 * s.mean()),
        Vis=("vis", "mean"),
    )
    .round(3)
    .to_string()
)

# Ángulos solo sobre articulaciones útiles/visibles por escenario
ANGULOS_UTILES = [
    ("Codo", "hombro_der", "codo_der", "muneca_der", "der"),
    ("Codo", "hombro_izq", "codo_izq", "muneca_izq", "izq"),
    ("Hombro", "cadera_der", "hombro_der", "codo_der", "der"),
    ("Hombro", "cadera_izq", "hombro_izq", "codo_izq", "izq"),
    ("Cadera", "hombro_der", "cadera_der", "rodilla_der", "der"),
    ("Cadera", "hombro_izq", "cadera_izq", "rodilla_izq", "izq"),
    ("Rodilla", "cadera_der", "rodilla_der", "tobillo_der", "der"),
    ("Rodilla", "cadera_izq", "rodilla_izq", "tobillo_izq", "izq"),
]

ang_rows = []
for fid, g in df.groupby("frame_id"):
    ej, vi = g["ejercicio"].iloc[0], g["vista"].iloc[0]
    gt = {r["punto"]: np.array([r["gt_x"], r["gt_y"]]) for _, r in g.iterrows()}
    mp_p = {r["punto"]: np.array([r["mp_x"], r["mp_y"]]) for _, r in g.iterrows()}
    for nom, p1, p2, p3, lado in ANGULOS_UTILES:
        if vi == "Lateral" and lado == "izq":
            continue
        if ej == "Press banca" and vi == "Frontal" and nom in ("Cadera", "Rodilla"):
            continue

        def ang(d):
            u, v = d[p1] - d[p2], d[p3] - d[p2]
            return np.degrees(
                np.arccos(
                    np.clip(
                        np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8),
                        -1,
                        1,
                    )
                )
            )

        diff = ang(mp_p) - ang(gt)
        ang_rows.append({"Angulo": nom, "diff": diff, "abs_err": abs(diff)})

df_a = pd.DataFrame(ang_rows)
print("\n=== 3. ÁNGULOS ÚTILES Y BLAND-ALTMAN (GRADOS) ===")
ba = []
for nom, g in df_a.groupby("Angulo"):
    bias, sd = g["diff"].mean(), g["diff"].std(ddof=1)
    ba.append(
        {
            "Angulo": nom,
            "N": len(g),
            "MAE": round(g["abs_err"].mean(), 2),
            "DE_MAE": round(g["abs_err"].std(ddof=1), 2),
            "Sesgo": round(bias, 2),
            "BA_Inf": round(bias - 1.96 * sd, 2),
            "BA_Sup": round(bias + 1.96 * sd, 2),
        }
    )
print(pd.DataFrame(ba).to_string(index=False))
