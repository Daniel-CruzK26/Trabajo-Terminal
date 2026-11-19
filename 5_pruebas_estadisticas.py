import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GRAFOS = ["rc25", "rc50", "rc100"]
ALGORITMOS = ["AG", "MOPSO", "CLONALG"]

# Definición de las 3 métricas y su criterio de optimización para asignar rangos (Rank 1 = Mejor)
METRICAS_INFO = [
    ("hipervolumen", "Hipervolumen (HV)", "maximizar"),
    ("igd", "Distancia Generacional Inversa (IGD)", "minimizar"),
    ("spacing", "Espaciamiento (Spacing - S)", "minimizar")
]

PARES_ALGORITMOS = [
    ("CLONALG", "MOPSO"),
    ("CLONALG", "AG"),
    ("MOPSO", "AG")
]

DIR_METRICAS = "resultados_experimento/3_metricas_por_ejecucion"
DIR_PRUEBAS = "resultados_experimento/5_pruebas_estadisticas"
DIR_GRAFICAS = "resultados_experimento/graficas"


def normal_sf(z):
    """
    Función de supervivencia (1 - CDF) de la distribución normal estándar N(0, 1).
    """
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def chi2_df2_sf(x):
    """
    Función de supervivencia exacta (p-valor) de la distribución Chi-cuadrada
    con k - 1 = 2 grados de libertad:
        P(X >= x) = exp(-x / 2)
    """
    if x <= 0.0:
        return 1.0
    return math.exp(-0.5 * float(x))


def student_t_sf(t_val, df):
    """
    Aproximación de alta precisión para la cola superior P(T >= t) de Student con df grados de libertad
    (usada para el estadístico Iman-Davenport F con (2, 2*(N-1)) grados de libertad).
    Para F(2, df2), la CDF de F tiene forma cerrada exacta:
        P(F >= f) = (1 + (2 * f) / df2) ** (-df2 / 2)
    """
    pass


def f_df1_2_sf(f_val, df2):
    """
    Función de supervivencia exacta (p-valor) para la distribución F de Snedecor
    con d1 = 2 y d2 = df2 grados de libertad:
        P(F_{2, d2} >= f) = (1 + (2 * f) / d2) ^ (-d2 / 2)
    """
    if f_val <= 0.0:
        return 1.0
    return math.pow(1.0 + (2.0 * float(f_val)) / float(df2), -0.5 * float(df2))


def asignar_rangos_con_empates(valores, modo="minimizar", tol=1e-12):
    """
    Asigna rangos de 1 a k (donde Rango 1 = MEJOR desempeño y Rango k = PEOR desempeño)
    promediando rangos en caso de empate.
    - Si modo == 'maximizar' (ej. Hipervolumen): mayor valor recibe Rango 1.
    - Si modo == 'minimizar' (ej. IGD, Spacing): menor valor recibe Rango 1.
    """
    arr = np.asarray(valores, dtype=float)
    if modo == "maximizar":
        arr_ordenable = -arr  # Mayor valor -> menor clave -> Rango 1
    else:
        arr_ordenable = arr   # Menor valor -> menor clave -> Rango 1

    k = len(arr_ordenable)
    orden = np.argsort(arr_ordenable)
    rangos = np.zeros(k, dtype=float)

    i = 0
    while i < k:
        j = i
        while j + 1 < k and abs(arr_ordenable[orden[j + 1]] - arr_ordenable[orden[i]]) <= tol:
            j += 1
        # Promedio de los rangos 1-based desde (i + 1) hasta (j + 1)
        rango_promedio = 0.5 * ((i + 1) + (j + 1))
        for idx in range(i, j + 1):
            rangos[orden[idx]] = rango_promedio
        i = j + 1

    return rangos


def prueba_friedman(matriz_datos, modo="minimizar"):
    """
    Ejecuta la prueba no paramétrica de Friedman para bloques completos (N semillas x k=3 algoritmos),
    con corrección por empates y estadístico de Iman-Davenport.

    Parámetros:
    -----------
    matriz_datos : ndarray de forma (N, k)
        Cada fila es un bloque (ejecución con la misma semilla) y cada columna es un algoritmo.
    modo : str
        'maximizar' o 'minimizar' para que el Rango 1 siempre represente al mejor algoritmo.

    Retorna:
    --------
    dict con:
        - N: número de bloques
        - k: número de algoritmos (3)
        - rangos_promedio: array de longitud k con el rango medio de cada algoritmo
        - chi2_friedman: estadístico Q de Friedman (corregido por empates)
        - p_valor_friedman: p-valor exacto Chi-cuadrada (gl = 2)
        - f_iman_davenport: estadístico F de Iman-Davenport (gl1 = 2, gl2 = 2*(N-1))
        - p_valor_iman_davenport: p-valor exacto F(2, 2*(N-1))
        - cd_nemenyi_005: diferencia crítica de Nemenyi al 95% (q_alpha = 2.3437 para k=3)
    """
    N, k = matriz_datos.shape
    matriz_rangos = np.zeros((N, k), dtype=float)

    factor_empates = 0.0
    for i in range(N):
        r_fila = asignar_rangos_con_empates(matriz_datos[i, :], modo=modo)
        matriz_rangos[i, :] = r_fila
        # Detectar grupos de empates en la fila i
        _, conteos = np.unique(r_fila, return_counts=True)
        for t in conteos:
            if t > 1:
                factor_empates += (t ** 3 - t)

    rangos_promedio = np.mean(matriz_rangos, axis=0)
    suma_rangos = np.sum(matriz_rangos, axis=0)

    # Estadístico de Friedman estándar
    numerador = (12.0 / (N * k * (k + 1.0))) * np.sum(suma_rangos ** 2) - 3.0 * N * (k + 1.0)
    denominador_empates = 1.0 - (factor_empates / (N * k * (k ** 2 - 1.0)))
    chi2_val = numerador / denominador_empates if denominador_empates > 0 else 0.0

    p_chi2 = chi2_df2_sf(chi2_val)

    # Estadístico F de Iman-Davenport
    denom_f = N * (k - 1.0) - chi2_val
    if denom_f > 1e-12:
        f_iman = ((N - 1.0) * chi2_val) / denom_f
        p_iman = f_df1_2_sf(f_iman, (k - 1) * (N - 1))
    else:
        f_iman = float("inf")
        p_iman = 0.0

    # Diferencia crítica de Nemenyi para k=3 y alpha=0.05 (q_0.05 = 2.343701)
    q_alpha_k3 = 2.343701
    cd_nemenyi = q_alpha_k3 * math.sqrt((k * (k + 1.0)) / (6.0 * N))

    return {
        "N": N,
        "k": k,
        "rangos_promedio": rangos_promedio,
        "matriz_rangos": matriz_rangos,
        "chi2_friedman": float(chi2_val),
        "p_valor_friedman": float(p_chi2),
        "f_iman_davenport": float(f_iman),
        "p_valor_iman_davenport": float(p_iman),
        "cd_nemenyi_005": float(cd_nemenyi)
    }


def _wilcoxon_p_exacto_sin_empates(w_stat, n):
    """
    Calcula el p-valor bilateral exacto P(W <= w_stat o W >= n(n+1)/2 - w_stat)
    mediante programación dinámica sobre las 2^n asignaciones de signos cuando no hay empates
    en los rangos y n <= 30.
    """
    max_suma = n * (n + 1) // 2
    dp = np.zeros(max_suma + 1, dtype=np.int64)
    dp[0] = 1
    for r in range(1, n + 1):
        dp[r:] += dp[:-r]

    w_entero = int(round(min(w_stat, max_suma - w_stat)))
    cola_una = np.sum(dp[: w_entero + 1]) / float(1 << n)
    p_bilateral = min(1.0, 2.0 * float(cola_una))
    return p_bilateral


def prueba_wilcoxon_pareada(x, y, modo="minimizar", tol=1e-12):
    """
    Ejecuta la prueba de rangos con signo de Wilcoxon (Wilcoxon Signed-Rank Test)
    para muestras pareadas (x vs y), siguiendo el método de Pratt/Wilcoxon estándar
    (descartando diferencias nulas d_i = 0) con corrección por empates y continuidad,
    y p-valor exacto cuando no hay empates en |d_i| (n <= 30).

    Además calcula:
    - W+ (suma de rangos donde x supera a y según el modo de optimización)
    - W- (suma de rangos donde y supera a x según el modo de optimización)
    - W = min(W+, W-)
    - Estadístico Z estandarizado y tamaño del efecto r = |Z| / sqrt(N_efectivo)
    - correlación rango-biserial r_rb = (W+ - W-) / (n * (n + 1) / 2)
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    # Definimos diferencia orientada al desempeño:
    # diff > 0 significa que el Algoritmo X tuvo MEJOR desempeño que el Algoritmo Y en esa semilla
    if modo == "maximizar":
        diff = x_arr - y_arr
    else:
        diff = y_arr - x_arr

    # Filtrar diferencias exactamente cero (método estándar de Wilcoxon)
    mask_no_cero = np.abs(diff) > tol
    d_activos = diff[mask_no_cero]
    n_efectivo = len(d_activos)
    n_empates_cero = len(diff) - n_efectivo

    if n_efectivo == 0:
        return {
            "n_total": len(diff),
            "n_efectivo": 0,
            "n_empates_cero": n_empates_cero,
            "victorias_x": 0,
            "victorias_y": 0,
            "w_mas_x": 0.0,
            "w_menos_y": 0.0,
            "w_stat": 0.0,
            "z_stat": 0.0,
            "p_valor": 1.0,
            "efecto_r": 0.0,
            "r_biserial": 0.0
        }

    abs_d = np.abs(d_activos)
    # Asignar rangos ascendentes 1..n_efectivo a |d_i| (menor diferencia absoluta = rango 1)
    rangos = asignar_rangos_con_empates(abs_d, modo="minimizar", tol=tol)

    w_mas = float(np.sum(rangos[d_activos > 0]))   # Rangos a favor de X (X mejor que Y)
    w_menos = float(np.sum(rangos[d_activos < 0])) # Rangos a favor de Y (Y mejor que X)
    w_stat = min(w_mas, w_menos)

    victorias_x = int(np.sum(d_activos > 0))
    victorias_y = int(np.sum(d_activos < 0))

    # Media y varianza bajo H0 con corrección por empates en |d_i|
    media_w = n_efectivo * (n_efectivo + 1.0) / 4.0
    _, conteos_empates = np.unique(rangos, return_counts=True)
    ajuste_empates = np.sum(conteos_empates ** 3 - conteos_empates)
    var_w = (n_efectivo * (n_efectivo + 1.0) * (2.0 * n_efectivo + 1.0) - 0.5 * ajuste_empates) / 24.0
    std_w = math.sqrt(var_w) if var_w > 0 else 1.0

    # Estadístico Z con corrección por continuidad de 0.5
    diff_media = abs(w_stat - media_w)
    z_stat = max(0.0, diff_media - 0.5) / std_w
    p_asintotico = 2.0 * normal_sf(z_stat)

    # Si no hay empates entre |d_i| y n_efectivo <= 30, calculamos el p-valor exacto combinatorio
    hay_empates_rangos = any(c > 1 for c in conteos_empates)
    if not hay_empates_rangos and n_efectivo <= 30:
        p_valor = _wilcoxon_p_exacto_sin_empates(w_stat, n_efectivo)
    else:
        p_valor = p_asintotico

    efecto_r = z_stat / math.sqrt(n_efectivo)
    suma_total_rangos = n_efectivo * (n_efectivo + 1.0) / 2.0
    r_biserial = (w_mas - w_menos) / suma_total_rangos

    return {
        "n_total": len(diff),
        "n_efectivo": n_efectivo,
        "n_empates_cero": n_empates_cero,
        "victorias_x": victorias_x,
        "victorias_y": victorias_y,
        "w_mas_x": round(w_mas, 2),
        "w_menos_y": round(w_menos, 2),
        "w_stat": round(w_stat, 2),
        "z_stat": round(z_stat, 6),
        "p_valor": float(p_valor),
        "p_asintotico": float(p_asintotico),
        "efecto_r": round(efecto_r, 4),
        "r_biserial": round(r_biserial, 4)
    }


def correccion_holm_bonferroni(p_valores):
    """
    Aplica el procedimiento secuencial de Holm-Bonferroni a una familia de p-valores
    para controlar la tasa de error familiar (FWER) al nivel alpha = 0.05.
    """
    m = len(p_valores)
    orden = np.argsort(p_valores)
    p_ajustados = np.zeros(m, dtype=float)

    acum_max = 0.0
    for idx_paso, idx_orig in enumerate(orden):
        factor = m - idx_paso
        p_adj = min(1.0, p_valores[idx_orig] * factor)
        acum_max = max(acum_max, p_adj)
        p_ajustados[idx_orig] = acum_max

    return p_ajustados


def graficar_rangos_friedman(df_friedman, ruta_salida):
    """
    Genera una visualización tipo Critical Difference / Comparación de Rangos Medios de Friedman
    con intervalos de Diferencia Crítica de Nemenyi para cada métrica y grafo.
    """
    subconjuntos = ["rc25", "rc50", "rc100", "GLOBAL_90"]
    titulos_sub = {
        "rc25": "Grafo RC25 (N=30)",
        "rc50": "Grafo RC50 (N=30)",
        "rc100": "Grafo RC100 (N=30)",
        "GLOBAL_90": "Global 3 Grafos (N=90)"
    }
    colores = {"AG": "#2b83ba", "MOPSO": "#d7191c", "CLONALG": "#1a9641"}

    fig, axes = plt.subplots(3, 4, figsize=(17, 10), sharex=False)

    for fila_idx, (cod_met, nom_met, _) in enumerate(METRICAS_INFO):
        for col_idx, sub in enumerate(subconjuntos):
            ax = axes[fila_idx, col_idx]
            fila_df = df_friedman[
                (df_friedman["alcance"] == sub) & (df_friedman["metrica_codigo"] == cod_met)
            ].iloc[0]

            rangos = [
                fila_df["rango_medio_AG"],
                fila_df["rango_medio_MOPSO"],
                fila_df["rango_medio_CLONALG"]
            ]
            cd_mitad = 0.5 * fila_df["cd_nemenyi_005"]

            y_pos = np.arange(len(ALGORITMOS))
            for y, alg, r_val in zip(y_pos, ALGORITMOS, rangos):
                ax.errorbar(
                    r_val, y, xerr=cd_mitad, fmt="o", color=colores[alg],
                    ecolor=colores[alg], elinewidth=2.5, capsize=5, markersize=8,
                    markeredgecolor="black", label=alg
                )
                ax.text(
                    r_val, y + 0.25, f"{r_val:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold"
                )

            ax.set_yticks(y_pos)
            ax.set_yticklabels(ALGORITMOS, fontweight="bold")
            ax.set_xlim(0.7, 3.3)
            ax.set_ylim(-0.5, 2.7)
            ax.invert_yaxis()  # Mostrar de arriba a abajo
            ax.grid(True, linestyle=":", alpha=0.6)

            p_f = fila_df["p_valor_friedman"]
            p_txt = f"p={p_f:.2e}" if p_f < 0.001 else f"p={p_f:.4f}"
            ax.set_title(
                f"{titulos_sub[sub]}\n$\\chi^2_F={fila_df['chi2_friedman']:.2f}$ ({p_txt})",
                fontsize=9.5, fontweight="bold"
            )
            if col_idx == 0:
                ax.set_ylabel(f"{nom_met}\n(Rango 1 = Mejor)", fontsize=9.5, fontweight="bold")
            if fila_idx == 2:
                ax.set_xlabel("Rango Medio de Friedman ($\\pm CD/2$)", fontsize=9)

    fig.suptitle(
        "Prueba Global de Friedman: Rangos Medios (1 = Mejor, 3 = Peor) e Intervalos de Nemenyi ($\\alpha = 0.05$)",
        fontsize=13.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    plt.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 94)
    print(" TAREA 5: PRUEBA GLOBAL DE FRIEDMAN Y COMPARACIONES PAREADAS DE WILCOXON")
    print("          (ANÁLISIS POR GRAFO N=30 Y ANÁLISIS GLOBAL COMBINADO N=90 BLOQUES)")
    print("=" * 94)

    os.makedirs(DIR_PRUEBAS, exist_ok=True)
    os.makedirs(DIR_GRAFICAS, exist_ok=True)

    ruta_maestra = os.path.join(DIR_METRICAS, "metricas_todas_270_ejecuciones.csv")
    if not os.path.exists(ruta_maestra):
        raise FileNotFoundError(f"No se encontró el archivo maestro de métricas: {ruta_maestra}")

    df_todo = pd.read_csv(ruta_maestra)

    # Evaluaremos tanto por cada grafo (N=30 bloques/semillas) como globalmente (N=90 bloques grafo+semilla)
    alcances = [
        ("rc25", df_todo[df_todo["grafo"] == "rc25"]),
        ("rc50", df_todo[df_todo["grafo"] == "rc50"]),
        ("rc100", df_todo[df_todo["grafo"] == "rc100"]),
        ("GLOBAL_90", df_todo)
    ]

    registros_friedman = []
    registros_wilcoxon = []

    for nombre_alcance, df_sub in alcances:
        print("\n" + "=" * 94)
        titulo_alc = (
            f"GRAFO {nombre_alcance.upper()} (N = 30 bloques pareados por semilla)"
            if nombre_alcance != "GLOBAL_90"
            else "GLOBAL COMBINADO DE LOS 3 GRAFOS (N = 90 bloques pareados por [grafo, semilla])"
        )
        print(f" >>> ALCANCE: {titulo_alc} <<<")
        print("=" * 94)

        for cod_metrica, nombre_metrica, modo_opt in METRICAS_INFO:
            # Construir tabla pivote donde cada fila es un bloque (grafo, ejecucion) y cada columna es un algoritmo
            pivote = df_sub.pivot(
                index=["grafo", "ejecucion"], columns="algoritmo", values=cod_metrica
            )[ALGORITMOS]

            matriz_valores = pivote.values  # Forma (N, 3)

            # 1. Prueba Global de Friedman
            res_f = prueba_friedman(matriz_valores, modo=modo_opt)
            r_ag, r_pso, r_csa = res_f["rangos_promedio"]
            mejor_alg_idx = int(np.argmin(res_f["rangos_promedio"]))
            mejor_alg = ALGORITMOS[mejor_alg_idx]
            significativo_f = res_f["p_valor_friedman"] < 0.05

            registros_friedman.append({
                "alcance": nombre_alcance,
                "metrica_codigo": cod_metrica,
                "metrica": nombre_metrica,
                "criterio": modo_opt,
                "N_bloques": res_f["N"],
                "rango_medio_AG": round(float(r_ag), 4),
                "rango_medio_MOPSO": round(float(r_pso), 4),
                "rango_medio_CLONALG": round(float(r_csa), 4),
                "mejor_rango_algoritmo": mejor_alg,
                "chi2_friedman": round(res_f["chi2_friedman"], 4),
                "p_valor_friedman": res_f["p_valor_friedman"],
                "f_iman_davenport": round(res_f["f_iman_davenport"], 4),
                "p_valor_iman_davenport": res_f["p_valor_iman_davenport"],
                "cd_nemenyi_005": round(res_f["cd_nemenyi_005"], 4),
                "diferencia_significativa_alpha_005": "SI" if significativo_f else "NO"
            })

            print(f"\n--- Métrica: {nombre_metrica} ({modo_opt.upper()}) ---")
            print(
                f"  [Friedman Global] N={res_f['N']} | Chi2_F = {res_f['chi2_friedman']:.4f} "
                f"(p = {res_f['p_valor_friedman']:.4e}) | "
                f"F_Iman-Davenport = {res_f['f_iman_davenport']:.4f} (p = {res_f['p_valor_iman_davenport']:.4e})"
            )
            print(
                f"  [Rangos Medios (1=Mejor)] CLONALG: {r_csa:.3f} | MOPSO: {r_pso:.3f} | AG: {r_ag:.3f} "
                f"--> Mejor Rango: {mejor_alg} | Dif. Significativa (alpha=0.05): {'SÍ' if significativo_f else 'NO'}"
            )

            # 2. Comparaciones Pareadas post-hoc con Prueba de Rangos con Signo de Wilcoxon
            resultados_pares_temp = []
            for alg_x, alg_y in PARES_ALGORITMOS:
                vec_x = pivote[alg_x].values
                vec_y = pivote[alg_y].values
                res_w = prueba_wilcoxon_pareada(vec_x, vec_y, modo=modo_opt)
                resultados_pares_temp.append((alg_x, alg_y, res_w))

            # Ajustar p-valores mediante Holm-Bonferroni para los 3 pares de esta métrica
            p_crudos = [r[2]["p_valor"] for r in resultados_pares_temp]
            p_holm = correccion_holm_bonferroni(p_crudos)

            print(
                f"  {'Comparación Pareada (Wilcoxon)':<28} | {'Victorias':<12} | "
                f"{'W+ vs W-':<17} | {'Estad. W':<8} | {'Z':<7} | {'p-valor':<11} | {'p-Holm':<11} | {'Ganador (alpha=0.05)'}"
            )
            print("  " + "-" * 120)

            for (alg_x, alg_y, res_w), p_adj in zip(resultados_pares_temp, p_holm):
                es_sig_holm = p_adj < 0.05
                if es_sig_holm:
                    ganador = alg_x if res_w["w_mas_x"] > res_w["w_menos_y"] else alg_y
                else:
                    ganador = "Empate estadístico (No sig.)"

                par_str = f"{alg_x} vs {alg_y}"
                vic_str = f"{res_w['victorias_x']:2d} - {res_w['victorias_y']:2d} ({res_w['n_empates_cero']} emp)"
                w_mas_menos_str = f"{res_w['w_mas_x']:6.1f} / {res_w['w_menos_y']:6.1f}"

                print(
                    f"  {par_str:<28} | {vic_str:<12} | {w_mas_menos_str:<17} | "
                    f"{res_w['w_stat']:<8.1f} | {res_w['z_stat']:<7.3f} | "
                    f"{res_w['p_valor']:<11.4e} | {p_adj:<11.4e} | {ganador}"
                )

                registros_wilcoxon.append({
                    "alcance": nombre_alcance,
                    "metrica_codigo": cod_metrica,
                    "metrica": nombre_metrica,
                    "criterio": modo_opt,
                    "algoritmo_A": alg_x,
                    "algoritmo_B": alg_y,
                    "n_bloques": res_w["n_total"],
                    "n_efectivo_sin_empates": res_w["n_efectivo"],
                    "victorias_A": res_w["victorias_x"],
                    "victorias_B": res_w["victorias_y"],
                    "empates": res_w["n_empates_cero"],
                    "W_mas_A": res_w["w_mas_x"],
                    "W_menos_B": res_w["w_menos_y"],
                    "estadistico_W": res_w["w_stat"],
                    "estadistico_Z": res_w["z_stat"],
                    "p_valor_wilcoxon": res_w["p_valor"],
                    "p_valor_holm_bonferroni": float(p_adj),
                    "tamano_efecto_r": res_w["efecto_r"],
                    "correlacion_rango_biserial": res_w["r_biserial"],
                    "significativo_alpha_005": "SI" if es_sig_holm else "NO",
                    "ganador_estadistico": ganador
                })

    # Guardar tablas CSV completas
    df_friedman = pd.DataFrame(registros_friedman)
    ruta_friedman = os.path.join(DIR_PRUEBAS, "prueba_global_friedman.csv")
    df_friedman.to_csv(ruta_friedman, index=False)

    df_wilcoxon = pd.DataFrame(registros_wilcoxon)
    ruta_wilcoxon = os.path.join(DIR_PRUEBAS, "comparaciones_pareadas_wilcoxon.csv")
    df_wilcoxon.to_csv(ruta_wilcoxon, index=False)

    # Guardar también archivos desglosados por grafo para facilidad de consulta
    for alc in ["rc25", "rc50", "rc100", "GLOBAL_90"]:
        df_friedman[df_friedman["alcance"] == alc].to_csv(
            os.path.join(DIR_PRUEBAS, f"friedman_{alc}.csv"), index=False
        )
        df_wilcoxon[df_wilcoxon["alcance"] == alc].to_csv(
            os.path.join(DIR_PRUEBAS, f"wilcoxon_{alc}.csv"), index=False
        )

    # Generar gráfica de Rangos Medios de Friedman y Diferencia Crítica
    ruta_grafica_rangos = os.path.join(DIR_GRAFICAS, "rangos_friedman_comparativa.png")
    graficar_rangos_friedman(df_friedman, ruta_grafica_rangos)

    print("\n" + "=" * 94)
    print(" PRUEBAS ESTADÍSTICAS DE FRIEDMAN Y WILCOXON FINALIZADAS EXITOSAMENTE")
    print(f" Tabla Friedman guardada en: '{ruta_friedman}'")
    print(f" Tabla Wilcoxon guardada en: '{ruta_wilcoxon}'")
    print(f" Gráfica de Rangos Medios guardada en: '{ruta_grafica_rangos}'")
    print("=" * 94)


if __name__ == "__main__":
    main()
