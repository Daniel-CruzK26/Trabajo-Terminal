import os
import glob
import numpy as np
import pandas as pd

GRAFOS = ["rc25", "rc50", "rc100"]
ALGORITMOS = ["AG", "MOPSO", "CLONALG"]

DIR_EJECUCIONES = "resultados_experimento/1_ejecuciones_independientes"
DIR_FRENTES = "resultados_experimento/2_frentes_pareto"
DIR_METRICAS = "resultados_experimento/3_metricas_por_ejecucion"


def normalizar_puntos(puntos, p_min, p_max, c_min, c_max):
    """
    Normaliza un arreglo de puntos [(profit, costo), ...] al hipercubo unitario [0, 1]^2
    utilizando los extremos globales del Frente de Pareto de Referencia:
    - profit_norm = (profit - p_min) / (p_max - p_min)
    - costo_norm  = (costo  - c_min) / (c_max - c_min)
    """
    r_p = (p_max - p_min) if (p_max > p_min) else 1.0
    r_c = (c_max - c_min) if (c_max > c_min) else 1.0

    pts = np.asarray(puntos, dtype=float)
    norm_p = (pts[:, 0] - p_min) / r_p
    norm_c = (pts[:, 1] - c_min) / r_c
    return np.column_stack([norm_p, norm_c])


def calcular_igd(frente_aprox, frente_ref, p_min, p_max, c_min, c_max):
    """
    Calcula la Distancia Generacional Inversa (IGD - Inverted Generational Distance):
        IGD(A, P*) = (1 / |P*|) * sum_{v in P*} min_{u in A} d(v, u)
    Se calcula tanto sobre coordenadas normalizadas (escala [0, 1] del frente de referencia,
    estándar para evitar sesgo de escala entre Profit y Costo) como en escala bruta.
    Un valor menor (más cercano a 0) indica mejor convergencia y cobertura del frente verdadero.
    """
    if len(frente_aprox) == 0 or len(frente_ref) == 0:
        return float("inf"), float("inf")

    ref_norm = normalizar_puntos(frente_ref, p_min, p_max, c_min, c_max)
    aprox_norm = normalizar_puntos(frente_aprox, p_min, p_max, c_min, c_max)

    # Distancias euclidianas mínimas desde cada punto de P* hacia el frente aproximado A (normalizado)
    dist_min_norm = []
    for v in ref_norm:
        dists = np.linalg.norm(aprox_norm - v, axis=1)
        dist_min_norm.append(np.min(dists))
    igd_norm = float(np.mean(dist_min_norm))

    # También calculamos IGD sin normalizar por completitud documental
    ref_raw = np.asarray(frente_ref, dtype=float)
    aprox_raw = np.asarray(frente_aprox, dtype=float)
    dist_min_raw = []
    for v in ref_raw:
        dists = np.linalg.norm(aprox_raw - v, axis=1)
        dist_min_raw.append(np.min(dists))
    igd_bruto = float(np.mean(dist_min_raw))

    return igd_norm, igd_bruto


def calcular_hipervolumen(frente_aprox, ref_profit=0.0, ref_costo=2500.0):
    """
    Calcula el Hipervolumen (HV) 2D para Maximizar Profit y Minimizar Costo
    respecto al punto de referencia (ref_profit, ref_costo).
    Un valor mayor indica mejor convergencia y extensión del frente de Pareto.
    """
    puntos_validos = [f for f in frente_aprox if f[0] >= ref_profit and f[1] <= ref_costo]
    if not puntos_validos:
        return 0.0

    # Ordenar de menor a mayor costo
    puntos = sorted(puntos_validos, key=lambda x: (x[1], -x[0]))

    # Filtrar para asegurar monotonicidad estricta en el frente 2D
    no_dom = []
    max_prof_hasta_ahora = -1.0
    for prof, cost in puntos:
        if prof > max_prof_hasta_ahora:
            no_dom.append((prof, cost))
            max_prof_hasta_ahora = prof

    hv = 0.0
    prev_profit = ref_profit
    for prof_actual, cost_actual in no_dom:
        ancho_prof = prof_actual - prev_profit
        alto_costo = ref_costo - cost_actual
        if ancho_prof > 0 and alto_costo > 0:
            hv += ancho_prof * alto_costo
        prev_profit = prof_actual

    return float(hv)


def calcular_hipervolumen_normalizado(frente_aprox, p_min, p_max, c_min, c_max):
    """
    Calcula el Hipervolumen (HV) normalizado en [0, 1]^2 usando el rango del Frente de Referencia,
    con punto Nadir de referencia extendido un 10% más allá del peor valor (ref_p = -0.1, ref_c = 1.1)
    o sobre (0.0, c_max * 1.1). Aquí reportamos la razón HV / HV(Frente_Referencia) en [0, 1].
    """
    return 0.0  # Se calcula directamente como razón HV_ejecucion / HV_referencia


def calcular_spacing(frente_aprox, p_min, p_max, c_min, c_max):
    """
    Calcula la métrica de Espaciamiento (Spacing - S) de Schott (1995).
    Mide la uniformidad de distribución entre soluciones consecutivas/vecinas del frente obtenido:
        S = sqrt( (1 / (|A| - 1)) * sum_{i=1}^{|A|} (d_i - d_mean)^2 )
    donde d_i = min_{j != i} || f(x_i) - f(x_j) ||.
    Se calcula con normalización común respecto al Frente de Referencia (estándar comparativo)
    para que los 3 algoritmos se midan en la misma escala geométrica.
    Un valor menor indica una distribución más uniforme de las soluciones.
    """
    n = len(frente_aprox)
    if n <= 2:
        return 0.0

    norm_pts = normalizar_puntos(frente_aprox, p_min, p_max, c_min, c_max)

    d_min = []
    for i in range(n):
        dists = [np.linalg.norm(norm_pts[i] - norm_pts[j]) for j in range(n) if i != j]
        d_min.append(min(dists))

    d_mean = np.mean(d_min)
    spacing = float(np.sqrt(np.sum((np.array(d_min) - d_mean) ** 2) / (n - 1)))
    return spacing


def main():
    print("=" * 80)
    print(" TAREA 3: CÁLCULO DE MÉTRICAS (IGD, HIPERVOLUMEN, SPACING)")
    print("          PARA CADA UNA DE LAS 90 EJECUCIONES INDEPENDIENTES POR GRAFO")
    print("=" * 80)

    os.makedirs(DIR_METRICAS, exist_ok=True)
    registros_globales = []

    for grafo in GRAFOS:
        print(f"\n>>> Evaluando métricas para Grafo: {grafo.upper()} <<<")
        dir_grafo_out = os.path.join(DIR_METRICAS, grafo)
        os.makedirs(dir_grafo_out, exist_ok=True)

        # 1. Cargar Frente de Pareto de Referencia (90 ejecuciones)
        ruta_ref = os.path.join(DIR_FRENTES, grafo, "frente_pareto_referencia_90_ejecuciones.csv")
        if not os.path.exists(ruta_ref):
            raise FileNotFoundError(f"No se encontró el Frente de Referencia en {ruta_ref}")

        df_ref = pd.read_csv(ruta_ref)
        frente_ref = list(zip(df_ref["profit"].values, df_ref["costo"].values))

        # Extremos del Frente de Referencia para normalización homogénea y punto de referencia de HV
        p_min_ref, p_max_ref = float(df_ref["profit"].min()), float(df_ref["profit"].max())
        c_min_ref, c_max_ref = float(df_ref["costo"].min()), float(df_ref["costo"].max())

        # Punto de referencia para Hipervolumen:
        # Profit mínimo = 0.0, Costo máximo = 2500.0 (consistente con comparativa.py y garantiza cubrir el nadir de las 90 corridas)
        ref_profit_hv = 0.0
        ref_costo_hv = max(2500.0, round(c_max_ref * 1.15, 2))
        hv_frente_referencia = calcular_hipervolumen(frente_ref, ref_profit=ref_profit_hv, ref_costo=ref_costo_hv)

        print(
            f"  Frente de Referencia cargado: {len(frente_ref)} soluciones ND | "
            f"Profit: [{p_min_ref:.1f}, {p_max_ref:.1f}] | Costo: [{c_min_ref:.2f}, {c_max_ref:.2f}] | "
            f"HV Referencia: {hv_frente_referencia:,.2f}"
        )

        registros_grafo = []

        # 2. Evaluar las 30 ejecuciones independientes de cada algoritmo
        for alg in ALGORITMOS:
            patron = os.path.join(DIR_EJECUCIONES, grafo, alg, "ejecucion_*.csv")
            archivos = sorted(glob.glob(patron))

            filas_alg = []
            for archivo in archivos:
                df_exec = pd.read_csv(archivo)
                ejecucion_id = int(df_exec["ejecucion"].iloc[0])
                semilla_id = int(df_exec["semilla"].iloc[0])
                tiempo_s = float(df_exec["tiempo_s"].iloc[0])

                frente_exec = list(zip(df_exec["profit"].values, df_exec["costo"].values))

                # Calcular las 3 métricas solicitadas
                igd_norm, igd_bruto = calcular_igd(
                    frente_exec, frente_ref, p_min_ref, p_max_ref, c_min_ref, c_max_ref
                )
                hv_val = calcular_hipervolumen(
                    frente_exec, ref_profit=ref_profit_hv, ref_costo=ref_costo_hv
                )
                hv_ratio = (hv_val / hv_frente_referencia) if hv_frente_referencia > 0 else 0.0
                spacing_val = calcular_spacing(
                    frente_exec, p_min_ref, p_max_ref, c_min_ref, c_max_ref
                )

                registro = {
                    "grafo": grafo,
                    "algoritmo": alg,
                    "ejecucion": ejecucion_id,
                    "semilla": semilla_id,
                    "num_soluciones_nd": len(frente_exec),
                    "hipervolumen": round(hv_val, 4),
                    "hipervolumen_ratio_ref": round(hv_ratio, 6),
                    "igd": round(igd_norm, 6),
                    "igd_bruto": round(igd_bruto, 4),
                    "spacing": round(spacing_val, 6),
                    "tiempo_s": round(tiempo_s, 4)
                }
                filas_alg.append(registro)
                registros_grafo.append(registro)
                registros_globales.append(registro)

            df_alg_metricas = pd.DataFrame(filas_alg).sort_values(by="ejecucion")

            # Guardar archivo con todas las métricas de las 30 ejecuciones del algoritmo
            ruta_alg_todas = os.path.join(dir_grafo_out, f"metricas_30_ejecuciones_{alg}.csv")
            df_alg_metricas.to_csv(ruta_alg_todas, index=False)

            # Guardar también por algoritmo y métrica individualmente
            for metrica_col, nombre_arch in [
                ("hipervolumen", "hipervolumen"),
                ("igd", "distancia_generacional_inversa_igd"),
                ("spacing", "espaciamiento_spacing")
            ]:
                df_sub = df_alg_metricas[["grafo", "algoritmo", "ejecucion", "semilla", metrica_col]]
                ruta_sub = os.path.join(dir_grafo_out, f"{alg}_{nombre_arch}.csv")
                df_sub.to_csv(ruta_sub, index=False)

            print(
                f"  [{alg:<7}] 30 ejecuciones evaluadas -> "
                f"Media HV: {df_alg_metricas['hipervolumen'].mean():,.2f} | "
                f"Media IGD: {df_alg_metricas['igd'].mean():.4f} | "
                f"Media Spacing: {df_alg_metricas['spacing'].mean():.4f}"
            )

        # Guardar consolidado de las 90 ejecuciones del grafo
        df_grafo_total = pd.DataFrame(registros_grafo).sort_values(by=["algoritmo", "ejecucion"])
        ruta_grafo_90 = os.path.join(dir_grafo_out, f"metricas_90_ejecuciones_{grafo}.csv")
        df_grafo_total.to_csv(ruta_grafo_90, index=False)

    # Guardar consolidado maestro de las 270 ejecuciones (3 grafos x 90 ejecuciones)
    df_global = pd.DataFrame(registros_globales)
    ruta_global = os.path.join(DIR_METRICAS, "metricas_todas_270_ejecuciones.csv")
    df_global.to_csv(ruta_global, index=False)

    print("\n" + "=" * 80)
    print(" CÁLCULO DE MÉTRICAS FINALIZADO EXITOSAMENTE")
    print(f" Archivos por algoritmo y métrica guardados en: '{DIR_METRICAS}/'")
    print("=" * 80)


if __name__ == "__main__":
    main()

