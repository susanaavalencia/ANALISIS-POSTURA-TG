import os
import pandas as pd

# 1. Configura la ruta de tu carpeta raíz donde están todas las subcarpetas con CSV
CARPETA_RAIZ = r"F:\Univalle\Semestre 9\TG1\DATA_POSTURA"
CARPETA_SALIDA = "landmarks_consolidados"
CARPETAS_EXCLUIDAS = {"analisis", "análisis"}  # Se ignora sin importar mayúsculas/minúsculas

COLUMNAS_ESPERADAS = {"video", "frame", "landmark_id", "x", "y", "z", "visibility"}

EJERCICIOS = {
    "Sentadilla": ["sentadilla"],
    "Peso_Muerto": ["peso_muerto", "peso muerto", "pesomuerto"],
    "Curl_Biceps": ["curl_biceps", "curl biceps", "curlbiceps", "curl"],
    "Press_Banca": ["press_banca", "press banca", "pressbanca", "press"],
}

VISTAS = {
    "Frontal": ["frontal"],
    "Lateral": ["lateral"],
}


def clasificar_archivo(nombre_archivo):
    nombre = nombre_archivo.lower()
    ej_encontrado = None
    vista_encontrada = None

    for ej, palabras in EJERCICIOS.items():
        if any(p in nombre for p in palabras):
            ej_encontrado = ej
            break

    for vista, palabras in VISTAS.items():
        if any(p in nombre for p in palabras):
            vista_encontrada = vista
            break

    if ej_encontrado and vista_encontrada:
        return f"{ej_encontrado}_{vista_encontrada}"
    return None


def main():
    os.makedirs(CARPETA_SALIDA, exist_ok=True)
    todos_csv = []

    for root, dirs, files in os.walk(CARPETA_RAIZ):
        # Evita entrar a cualquier carpeta llamada ANALISIS / analisis
        dirs[:] = [d for d in dirs if d.lower() not in CARPETAS_EXCLUIDAS]
        for f in files:
            if f.lower().endswith(".csv"):
                todos_csv.append(os.path.join(root, f))

    todos_csv.sort()
    print(f"Archivos .csv encontrados (excluyendo carpetas ANALISIS): {len(todos_csv)}")

    grupos = {}
    ignorados = 0

    for ruta in todos_csv:
        nombre = os.path.basename(ruta)
        categoria = clasificar_archivo(nombre)
        if categoria is None:
            ignorados += 1
            continue

        try:
            # Leer solo el encabezado primero para validar que sea un CSV de landmarks
            cols = set(pd.read_csv(ruta, nrows=0).columns)
            if not COLUMNAS_ESPERADAS.issubset(cols):
                ignorados += 1
                continue

            df = pd.read_csv(
                ruta,
                usecols=["video", "frame", "landmark_id", "x", "y", "z", "visibility"],
            )
            grupos.setdefault(categoria, []).append(df)
        except Exception as e:
            print(f"⚠️ Error leyendo {nombre}: {e}")
            ignorados += 1

    print(
        f"\nArchivos ignorados (no coinciden con ejercicio/vista o columnas): {ignorados}\n"
    )

    for categoria, lista_dfs in sorted(grupos.items()):
        df_unido = pd.concat(lista_dfs, ignore_index=True)
        ruta_salida = os.path.join(CARPETA_SALIDA, f"{categoria}.csv")
        df_unido.to_csv(ruta_salida, index=False)
        n_videos = df_unido["video"].nunique()
        print(
            f"✅ {ruta_salida} -> {len(lista_dfs)} archivos ({n_videos} videos) | {len(df_unido):,} filas"
        )


if __name__ == "__main__":
    main()