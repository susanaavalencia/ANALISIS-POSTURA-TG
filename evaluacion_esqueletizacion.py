# evaluacion_esqueletizacion.py
import os, glob, json, sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

SEED = 42
CARPETA_VIDEOS = r"F:\Univalle\Semestre 9\TG1\DATA_PROCESSED"
OUT_DIR = "validacion_esqueletizacion"
ANOTADOR = "anotador1"

PUNTOS = [
    ("hombro_izq", 11),
    ("hombro_der", 12),
    ("codo_izq", 13),
    ("codo_der", 14),
    ("muneca_izq", 15),
    ("muneca_der", 16),
    ("cadera_izq", 23),
    ("cadera_der", 24),
    ("rodilla_izq", 25),
    ("rodilla_der", 26),
    ("tobillo_izq", 27),
    ("tobillo_der", 28),
]

ESCENARIOS = [
    ("Sentadilla", "Frontal"),
    ("Sentadilla", "Lateral"),
    ("Peso muerto", "Frontal"),
    ("Peso muerto", "Lateral"),
    ("Curl biceps", "Frontal"),
    ("Curl biceps", "Lateral"),
    ("Press banca", "Frontal"),
    ("Press banca", "Lateral"),
]

ANGULOS = [
    ("Codo", "hombro_der", "codo_der", "muneca_der"),
    ("Codo", "hombro_izq", "codo_izq", "muneca_izq"),
    ("Hombro", "cadera_der", "hombro_der", "codo_der"),
    ("Hombro", "cadera_izq", "hombro_izq", "codo_izq"),
    ("Cadera", "hombro_der", "cadera_der", "rodilla_der"),
    ("Cadera", "hombro_izq", "cadera_izq", "rodilla_izq"),
    ("Rodilla", "cadera_der", "rodilla_der", "tobillo_der"),
    ("Rodilla", "cadera_izq", "rodilla_izq", "tobillo_izq"),
]


def preparar_muestra_cuadros():
    os.makedirs(os.path.join(OUT_DIR, "frames"), exist_ok=True)
    manifest_path = os.path.join(OUT_DIR, "manifest_muestra.json")
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)

    rng = np.random.default_rng(SEED)
    todos_mp4 = sorted(
        glob.glob(os.path.join(CARPETA_VIDEOS, "**", "*.mp4"), recursive=True)
    )
    pose = mp.solutions.pose.Pose(static_image_mode=True, min_detection_confidence=0.5)
    manifest = []

    for ej, vi in ESCENARIOS:
        clave_ej = ej.lower().split()[0]
        vids = [
            v
            for v in todos_mp4
            if clave_ej in os.path.basename(v).lower()
            and vi.lower() in os.path.basename(v).lower()
        ]
        if not vids:
            print(f"⚠️ Sin videos para {ej} - {vi} en '{CARPETA_VIDEOS}'")
            continue

        for i, vp in enumerate(
            rng.choice(vids, size=min(10, len(vids)), replace=False)
        ):
            cap = cv2.VideoCapture(vp)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            f_idx = max(0, min(total - 1, int(total * (0.50 if i % 2 == 0 else 0.15))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            cap.release()
            if not ok:
                continue

            h, w, _ = frame.shape
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not res.pose_landmarks:
                continue

            mp_pts = {
                nom: {
                    "x": float(res.pose_landmarks.landmark[idx].x * w),
                    "y": float(res.pose_landmarks.landmark[idx].y * h),
                    "vis": float(res.pose_landmarks.landmark[idx].visibility),
                }
                for nom, idx in PUNTOS
            }
            fid = f"{ej.replace(' ', '_')}_{vi}_{i+1:02d}.jpg"
            img_path = os.path.join(OUT_DIR, "frames", fid)
            cv2.imwrite(img_path, frame)
            manifest.append(
                {
                    "frame_id": fid,
                    "img_path": img_path,
                    "ejercicio": ej,
                    "vista": vi,
                    "mp": mp_pts,
                }
            )

    pose.close()
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"✅ Seleccionados {len(manifest)} cuadros en {OUT_DIR}/frames")
    return manifest


def anotar(manifest):
    csv_path = os.path.join(OUT_DIR, f"anotaciones_referencia_{ANOTADOR}.csv")
    filas = pd.read_csv(csv_path).to_dict("records") if os.path.exists(csv_path) else []
    hechos = {r["frame_id"] for r in filas}
    clics = []

    win = "Anotacion Anatomica (Clic Izq: Marcar | Z: Deshacer | ENTER: Guardar | ESC: Salir)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(
        win,
        lambda e, x, y, f, p: (
            clics.append((float(x), float(y)))
            if e == cv2.EVENT_LBUTTONDOWN and len(clics) < len(PUNTOS)
            else None
        ),
    )

    for idx, item in enumerate(manifest):
        if item["frame_id"] in hechos:
            continue
        base = cv2.imread(item["img_path"])
        clics = []
        while True:
            vis = base.copy()
            for k, (px, py) in enumerate(clics):
                cv2.circle(vis, (int(px), int(py)), 5, (0, 255, 0), -1)
                cv2.putText(
                    vis,
                    PUNTOS[k][0],
                    (int(px) + 5, int(py) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                )

            msg = (
                f"[{idx+1}/{len(manifest)}] {item['ejercicio']} ({item['vista']}) -> {PUNTOS[len(clics)][0].upper()}"
                if len(clics) < len(PUNTOS)
                else "LISTO! ENTER para guardar (Z para corregir)"
            )
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (0, 0, 0), -1)
            cv2.putText(
                vis, msg, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2
            )
            cv2.imshow(win, vis)

            key = cv2.waitKey(20) & 0xFF
            if key == 27:
                cv2.destroyAllWindows()
                return
            elif key in (ord("z"), ord("Z")) and clics:
                clics.pop()
            elif key in (13, 32) and len(clics) == len(PUNTOS):
                for (nom, _), (gx, gy) in zip(PUNTOS, clics):
                    mp_p = item["mp"][nom]
                    filas.append(
                        {
                            "frame_id": item["frame_id"],
                            "ejercicio": item["ejercicio"],
                            "vista": item["vista"],
                            "punto": nom,
                            "gt_x": gx,
                            "gt_y": gy,
                            "mp_x": mp_p["x"],
                            "mp_y": mp_p["y"],
                            "vis": mp_p["vis"],
                        }
                    )
                pd.DataFrame(filas).to_csv(csv_path, index=False)
                break
    cv2.destroyAllWindows()


def calcular_metricas():
    df = pd.read_csv(os.path.join(OUT_DIR, "anotaciones_referencia_anotador1.csv"))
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

    df["torso_px"] = df["frame_id"].map(torsos)
    df["err_px"] = np.hypot(df["mp_x"] - df["gt_x"], df["mp_y"] - df["gt_y"])
    df["err_norm"] = df["err_px"] / df["torso_px"]
    df["pck01"] = (df["err_norm"] < 0.10).astype(int)
    df["articulacion"] = df["punto"].str.replace("_izq", "").str.replace("_der", "")

    print("\n=== 1. ERROR DE PUNTOS ARTICULARES POR ARTICULACIÓN ===")
    t1 = (
        df.groupby("articulacion")
        .agg(
            Err_px=("err_px", "mean"),
            DE_px=("err_px", "std"),
            Err_Norm=("err_norm", "mean"),
            DE_Norm=("err_norm", "std"),
            PCK_01_Pct=("pck01", lambda s: 100 * s.mean()),
            Visibilidad=("vis", "mean"),
        )
        .round(4)
    )
    print(t1.to_string())

    print("\n=== 2. ERROR DE PUNTOS POR EJERCICIO Y VISTA ===")
    t2 = (
        df.groupby(["ejercicio", "vista"])
        .agg(
            Err_px=("err_px", "mean"),
            Err_Norm=("err_norm", "mean"),
            PCK_01_Pct=("pck01", lambda s: 100 * s.mean()),
            Visibilidad=("vis", "mean"),
        )
        .round(4)
    )
    print(t2.to_string())

    ang_rows = []
    for fid, g in df.groupby("frame_id"):
        gt = {r["punto"]: np.array([r["gt_x"], r["gt_y"]]) for _, r in g.iterrows()}
        mp_p = {r["punto"]: np.array([r["mp_x"], r["mp_y"]]) for _, r in g.iterrows()}
        for nom, p1, p2, p3 in ANGULOS:

            def ang(d):
                u, v = d[p1] - d[p2], d[p3] - d[p2]
                return np.degrees(
                    np.arccos(
                        np.clip(
                            np.dot(u, v)
                            / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-8),
                            -1,
                            1,
                        )
                    )
                )

            diff = ang(mp_p) - ang(gt)
            ang_rows.append({"Angulo": nom, "diff": diff, "abs_err": abs(diff)})

    df_a = pd.DataFrame(ang_rows)
    print("\n=== 3. ERROR ANGULAR Y BLAND-ALTMAN (GRADOS) ===")
    ba = []
    for nom, g in df_a.groupby("Angulo"):
        bias, sd = g["diff"].mean(), g["diff"].std(ddof=1)
        ba.append(
            {
                "Angulo": nom,
                "MAE": round(g["abs_err"].mean(), 2),
                "DE_MAE": round(g["abs_err"].std(ddof=1), 2),
                "Sesgo": round(bias, 2),
                "BA_Inf": round(bias - 1.96 * sd, 2),
                "BA_Sup": round(bias + 1.96 * sd, 2),
            }
        )
    print(pd.DataFrame(ba).to_string(index=False))

    csv2 = os.path.join(OUT_DIR, "anotaciones_referencia_anotador2.csv")
    if os.path.exists(csv2):
        m = pd.merge(
            df, pd.read_csv(csv2), on=["frame_id", "punto"], suffixes=("_1", "_2")
        )
        d_px = np.hypot(m["gt_x_1"] - m["gt_x_2"], m["gt_y_1"] - m["gt_y_2"])
        print(
            f"\n=== 4. VARIABILIDAD INTER-ANOTADOR ===\nError entre anotadores: {d_px.mean():.2f} ± {d_px.std():.2f} px ({(d_px / m['torso_px']).mean():.4f} norm)"
        )


if __name__ == "__main__":
    if "--solo_metricas" not in sys.argv:
        m = preparar_muestra_cuadros()
        anotar(m)
    calcular_metricas()
