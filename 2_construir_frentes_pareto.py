import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from evaluacion import clasificar_frentes_pareto

GRAFOS = ["rc25", "rc50", "rc100"]
ALGORITMOS = ["AG", "MOPSO", "CLONALG"]

DIR_EJECUCIONES = "resultados_experimento/1_ejecuciones_independientes"
DIR_FRENTES = "resultados_experimento/2_frentes_pareto"
DIR_GRAFICAS = "resultados_experimento/graficas"


def filtrar_frente_no_dominado(df_conjunto, atol=1e-3):
    """
    Recibe un DataFrame con múltiples soluciones ('profit', 'costo', etc.),
    elimina primero las soluciones repetidas en el espacio objetivo (profit, costo)
    y posteriormente filtra las soluciones dominadas, devolviendo únicamente
    las soluciones No Dominadas (Frente de Pareto de nivel 1) ordenadas por costo.
    """
    if df_conjunto.empty:
        return df_conjunto.copy()

    # 1. Eliminar soluciones repetidas en (profit, costo) con tolerancia numérica
    filas_unicas = []
    objetivos_vistos = []

    # Ordenamos por profit descendente y costo ascendente para priorizar representantes óptimos
    df_ordenado = df_conjunto.sort_values(by=["profit", "costo"], ascending=[False, True]).reset_index(drop=True)

    for idx, row in df_ordenado.iterrows():
        p, c = float(row["profit"]), float(row["costo"])
        repetida = any(
            np.isclose(p, u_p, atol=atol) and np.isclose(c, u_c, atol=atol)
            for u_p, u_c in objetivos_vistos
        )
        if not repetida:
            objetivos_vistos.append((p, c))
            filas_unicas.append(row)

    df_unicas = pd.DataFrame(filas_unicas).reset_index(drop=True)

    # 2. Clasificar frentes de Pareto y extraer únicamente el Frente 1 (No Dominadas)
    lista_fitness = list(zip(df_unicas["profit"].values, df_unicas["costo"].values))
    frentes = clasificar_frentes_pareto(lista_fitness)
    indices_frente_1 = frentes[0]

    df_no_dominadas = df_unicas.iloc[indices_frente_1].copy()
    # Ordenar de menor a mayor costo (y profit ascendente)
    df_no_dominadas = df_no_dominadas.sort_values(by=["costo", "profit"], ascending=[True, True]).reset_index(drop=True)

    return df_no_dominadas


def graficar_frentes_grafo(nombre_grafo, frentes_por_algoritmo, df_referencia, ruta_imagen):
    """
    Genera la gráfica Costo Total vs Profit Total comparando:
    - El frente acumulado No Dominado de las 30 ejecuciones de cada algoritmo (AG, MOPSO, CLONALG)
    - El Frente de Pareto de Referencia (de las 90 ejecuciones combinadas)
    """
    plt.figure(figsize=(11, 7))

    estilos = {
        "AG": {"color": "dodgerblue", "marker": "o", "linestyle": "--", "label": "AG (NSGA-II)"},
        "MOPSO": {"color": "crimson", "marker": "s", "linestyle": "-", "label": "MOPSO"},
        "CLONALG": {"color": "forestgreen", "marker": "^", "linestyle": "-.", "label": "MO-CLONALG"}
    }

    # Trazar el frente de referencia global (90 ejecuciones) como silueta destacada de fondo
    if not df_referencia.empty:
        plt.plot(
            df_referencia["costo"],
            df_referencia["profit"],
            color="gold",
            linestyle="-",
            linewidth=4.5,
            alpha=0.55,
            label=f"Frente de Referencia Global (90 ejec.) [{len(df_referencia)} sols ND]",
            zorder=2
        )
        plt.scatter(
            df_referencia["costo"],
            df_referencia["profit"],
            color="gold",
            edgecolor="black",
            marker="*",
            s=150,
            zorder=5
        )

    # Trazar los frentes acumulados (30 ejecuciones) de cada algoritmo
    for alg in ALGORITMOS:
        df_alg = frentes_por_algoritmo.get(alg, pd.DataFrame())
        if df_alg.empty:
            continue
        est = estilos[alg]
        n_sols = len(df_alg)
        plt.plot(
            df_alg["costo"],
            df_alg["profit"],
            color=est["color"],
            linestyle=est["linestyle"],
            linewidth=2.0,
            alpha=0.65,
            zorder=3
        )
        plt.scatter(
            df_alg["costo"],
            df_alg["profit"],
            color=est["color"],
            edgecolor="black",
            marker=est["marker"],
            s=75,
            label=f"{est['label']} (30 ejec.) [{n_sols} sols ND]",
            zorder=4
        )

    plt.title(
        f"Frentes de Pareto Acumulados (30 Ejecuciones por Algoritmo) - Grafo {nombre_grafo.upper()}",
        fontsize=13,
        fontweight="bold"
    )
    plt.xlabel("Costo Total (Distancia Ponderada por Tráfico) [Minimizar]", fontsize=11)
    plt.ylabel("Profit Total Acumulado [Maximizar]", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", fontsize=10.5, framealpha=0.92)
    plt.tight_layout()

    os.makedirs(os.path.dirname(ruta_imagen), exist_ok=True)
    plt.savefig(ruta_imagen, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 80)
    print(" TAREA 2 Y EXTRA: CONSTRUCCIÓN DE FRENTES POR ALGORITMO (30 EJEC.)")
    print("                  Y FRENTE DE PARETO DE REFERENCIA (90 EJEC.)")
    print("=" * 80)

    os.makedirs(DIR_FRENTES, exist_ok=True)
    os.makedirs(DIR_GRAFICAS, exist_ok=True)

    resumen_conteo = []

    for grafo in GRAFOS:
        print(f"\n>>> Procesando Grafo: {grafo.upper()} <<<")
        dir_grafo_out = os.path.join(DIR_FRENTES, grafo)
        os.makedirs(dir_grafo_out, exist_ok=True)

        dfs_90_ejecuciones = []
        frentes_algoritmos = {}

        for alg in ALGORITMOS:
            patron = os.path.join(DIR_EJECUCIONES, grafo, alg, "ejecucion_*.csv")
            archivos = sorted(glob.glob(patron))

            if len(archivos) == 0:
                raise FileNotFoundError(f"No se encontraron archivos para {grafo} - {alg} en {patron}")

            dfs_alg = [pd.read_csv(f) for f in archivos]
            df_bruto_30 = pd.concat(dfs_alg, ignore_index=True)
            dfs_90_ejecuciones.append(df_bruto_30)

            # Guardar archivo con todas las soluciones brutas de las 30 ejecuciones del algoritmo
            ruta_bruto_alg = os.path.join(dir_grafo_out, f"{alg}_30_ejecuciones_bruto.csv")
            df_bruto_30.to_csv(ruta_bruto_alg, index=False)

            # Filtrar repetidas y dominadas para obtener el frente No Dominado de las 30 ejecuciones del algoritmo (EXTRA)
            df_nd_alg = filtrar_frente_no_dominado(df_bruto_30)
            ruta_nd_alg = os.path.join(dir_grafo_out, f"{alg}_frente_no_dominado_30_ejecuciones.csv")
            df_nd_alg.to_csv(ruta_nd_alg, index=False)

            frentes_algoritmos[alg] = df_nd_alg

            print(
                f"  [{alg:<7}] Archivos leídos: {len(archivos):2d} | "
                f"Soluciones totales reunidas: {len(df_bruto_30):4d} -> "
                f"Soluciones No Dominadas únicas: {len(df_nd_alg):3d}"
            )

            resumen_conteo.append({
                "grafo": grafo,
                "conjunto": alg,
                "ejecuciones_reunidas": len(archivos),
                "total_soluciones_brutas": len(df_bruto_30),
                "soluciones_no_dominadas_unicas": len(df_nd_alg),
                "profit_min": round(float(df_nd_alg["profit"].min()), 2),
                "profit_max": round(float(df_nd_alg["profit"].max()), 2),
                "costo_min": round(float(df_nd_alg["costo"].min()), 2),
                "costo_max": round(float(df_nd_alg["costo"].max()), 2)
            })

        # Juntar las 90 ejecuciones en un solo archivo y filtrar dominadas y repetidas
        df_bruto_90 = pd.concat(dfs_90_ejecuciones, ignore_index=True)
        ruta_bruto_90 = os.path.join(dir_grafo_out, "todas_90_ejecuciones_bruto.csv")
        df_bruto_90.to_csv(ruta_bruto_90, index=False)

        df_frente_referencia = filtrar_frente_no_dominado(df_bruto_90)
        ruta_referencia = os.path.join(dir_grafo_out, "frente_pareto_referencia_90_ejecuciones.csv")
        df_frente_referencia.to_csv(ruta_referencia, index=False)

        # Contabilizar cuántos puntos del frente de referencia aportó cada algoritmo
        conteo_aporte = df_frente_referencia["algoritmo"].value_counts().to_dict()
        str_aporte = ", ".join(f"{a}: {conteo_aporte.get(a, 0)}" for a in ALGORITMOS)

        print(
            f"  [REFERENCIA 90 EJEC.] Total bruto: {len(df_bruto_90):4d} -> "
            f"Frente de Pareto de Referencia: {len(df_frente_referencia):3d} soluciones ND ({str_aporte})"
        )

        resumen_conteo.append({
            "grafo": grafo,
            "conjunto": "FRENTE_REFERENCIA_90",
            "ejecuciones_reunidas": 90,
            "total_soluciones_brutas": len(df_bruto_90),
            "soluciones_no_dominadas_unicas": len(df_frente_referencia),
            "profit_min": round(float(df_frente_referencia["profit"].min()), 2),
            "profit_max": round(float(df_frente_referencia["profit"].max()), 2),
            "costo_min": round(float(df_frente_referencia["costo"].min()), 2),
            "costo_max": round(float(df_frente_referencia["costo"].max()), 2)
        })

        # Generar gráfica Costo Total vs Profit Total (Extra)
        ruta_grafica = os.path.join(DIR_GRAFICAS, f"frente_pareto_comparativo_{grafo}.png")
        graficar_frentes_grafo(grafo, frentes_algoritmos, df_frente_referencia, ruta_grafica)
        print(f"  -> Gráfica guardada en: '{ruta_grafica}'")

    df_resumen_conteo = pd.DataFrame(resumen_conteo)
    ruta_resumen = os.path.join(DIR_FRENTES, "resumen_frentes_pareto.csv")
    df_resumen_conteo.to_csv(ruta_resumen, index=False)

    print("\n" + "=" * 80)
    print(f" FRENTES DE PARETO Y GRÁFICAS GENERADOS EXITOSAMENTE")
    print(f" Resumen guardado en: '{ruta_resumen}'")
    print("=" * 80)


if __name__ == "__main__":
    main()

