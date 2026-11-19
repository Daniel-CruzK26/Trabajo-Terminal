import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

GRAFOS = ["rc25", "rc50", "rc100"]
ALGORITMOS = ["AG", "MOPSO", "CLONALG"]
METRICAS = [
    ("hipervolumen", "Hipervolumen (HV) [Maximizar]"),
    ("igd", "Distancia Generacional Inversa (IGD) [Minimizar]"),
    ("spacing", "Espaciamiento (Spacing - S) [Minimizar]")
]

DIR_METRICAS = "resultados_experimento/3_metricas_por_ejecucion"
DIR_ESTADISTICOS = "resultados_experimento/4_estadisticos_descriptivos"
DIR_GRAFICAS = "resultados_experimento/graficas"


def graficar_boxplots_metricas(df_grafo, grafo, ruta_salida):
    """
    Genera un panel 1x3 de diagramas de caja (boxplots) comparando la distribución
    de las 30 ejecuciones de AG, MOPSO y CLONALG en las 3 métricas.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colores = {"AG": "#6baed6", "MOPSO": "#fb6a4a", "CLONALG": "#74c476"}

    for idx, (col_metrica, titulo_metrica) in enumerate(METRICAS):
        ax = axes[idx]
        datos = [df_grafo[df_grafo["algoritmo"] == alg][col_metrica].values for alg in ALGORITMOS]

        bp = ax.boxplot(
            datos,
            tick_labels=ALGORITMOS,
            patch_artist=True,
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "gold", "markeredgecolor": "black", "markersize": 7},
            medianprops={"color": "black", "linewidth": 2}
        )

        for patch, alg in zip(bp["boxes"], ALGORITMOS):
            patch.set_facecolor(colores[alg])
            patch.set_alpha(0.8)

        ax.set_title(titulo_metrica, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle(
        f"Distribución de Métricas en 30 Ejecuciones Independientes - Grafo {grafo.upper()}",
        fontsize=13,
        fontweight="bold",
        y=1.02
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    plt.savefig(ruta_salida, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 88)
    print(" TAREA 4: CÁLCULO DE ESTADÍSTICOS DESCRIPTIVOS (MEDIA, MEDIANA, DESVIACIÓN ESTÁNDAR)")
    print("          POR ALGORITMO, MÉTRICA Y GRAFO (SOBRE 30 EJECUCIONES)")
    print("=" * 88)

    os.makedirs(DIR_ESTADISTICOS, exist_ok=True)
    os.makedirs(DIR_GRAFICAS, exist_ok=True)

    filas_globales = []

    for grafo in GRAFOS:
        ruta_metricas_grafo = os.path.join(DIR_METRICAS, grafo, f"metricas_90_ejecuciones_{grafo}.csv")
        if not os.path.exists(ruta_metricas_grafo):
            raise FileNotFoundError(f"No se encontró el archivo de métricas: {ruta_metricas_grafo}")

        df_grafo = pd.read_csv(ruta_metricas_grafo)
        dir_grafo_est = os.path.join(DIR_ESTADISTICOS, grafo)
        os.makedirs(dir_grafo_est, exist_ok=True)

        filas_grafo = []

        print(f"\n" + "=" * 88)
        print(f" RESULTADOS ESTADÍSTICOS - GRAFO: {grafo.upper()} (30 ejecuciones por algoritmo)")
        print("=" * 88)
        print(f"{'Algoritmo':<10} | {'Métrica':<28} | {'Media':>14} | {'Mediana':>14} | {'Desv. Estándar':>14}")
        print("-" * 88)

        for alg in ALGORITMOS:
            df_alg = df_grafo[df_grafo["algoritmo"] == alg]
            filas_alg = []

            for col_metrica, nombre_legible in [
                ("hipervolumen", "Hipervolumen (HV)"),
                ("igd", "Distancia Gen. Inversa (IGD)"),
                ("spacing", "Espaciamiento (Spacing)"),
                ("igd_bruto", "IGD (Escala Bruta)"),
                ("hipervolumen_ratio_ref", "HV Ratio vs Referencia"),
                ("num_soluciones_nd", "Num. Soluciones No Dominadas"),
                ("tiempo_s", "Tiempo de Ejecución (s)")
            ]:
                valores = df_alg[col_metrica].values
                media = float(np.mean(valores))
                mediana = float(np.median(valores))
                # Desviación estándar muestral (ddof=1) sobre las 30 ejecuciones
                desv_est = float(np.std(valores, ddof=1))
                minimo = float(np.min(valores))
                maximo = float(np.max(valores))

                reg = {
                    "grafo": grafo,
                    "algoritmo": alg,
                    "metrica_codigo": col_metrica,
                    "metrica": nombre_legible,
                    "n_ejecuciones": len(valores),
                    "media": round(media, 6),
                    "mediana": round(mediana, 6),
                    "desviacion_estandar": round(desv_est, 6),
                    "minimo": round(minimo, 6),
                    "maximo": round(maximo, 6)
                }
                filas_alg.append(reg)
                filas_grafo.append(reg)
                filas_globales.append(reg)

                # Mostrar en consola las 3 métricas principales solicitadas
                if col_metrica in ("hipervolumen", "igd", "spacing"):
                    if col_metrica == "hipervolumen":
                        print(f"{alg:<10} | {nombre_legible:<28} | {media:>14,.2f} | {mediana:>14,.2f} | {desv_est:>14,.2f}")
                    else:
                        print(f"{alg:<10} | {nombre_legible:<28} | {media:>14.6f} | {mediana:>14.6f} | {desv_est:>14.6f}")

            print("-" * 88)

            # Guardar estadísticos individuales por algoritmo en su carpeta del grafo
            df_alg_est = pd.DataFrame(filas_alg)
            ruta_alg_est = os.path.join(dir_grafo_est, f"estadisticos_{alg}_{grafo}.csv")
            df_alg_est.to_csv(ruta_alg_est, index=False)

        # Guardar tabla resumen del grafo (los 3 algoritmos juntos)
        df_grafo_est = pd.DataFrame(filas_grafo)
        ruta_grafo_est = os.path.join(dir_grafo_est, f"estadisticos_comparativos_{grafo}.csv")
        df_grafo_est.to_csv(ruta_grafo_est, index=False)

        # Generar gráfica de boxplots para este grafo
        ruta_boxplot = os.path.join(DIR_GRAFICAS, f"boxplots_metricas_{grafo}.png")
        graficar_boxplots_metricas(df_grafo, grafo, ruta_boxplot)

    # Guardar tabla maestra con todos los grafos, algoritmos y métricas
    df_global_est = pd.DataFrame(filas_globales)
    ruta_global_est = os.path.join(DIR_ESTADISTICOS, "estadisticos_descriptivos_globales.csv")
    df_global_est.to_csv(ruta_global_est, index=False)

    # Crear también una tabla pivote limpia exclusivamente con las 3 métricas clave (HV, IGD, Spacing)
    df_principales = df_global_est[df_global_est["metrica_codigo"].isin(["hipervolumen", "igd", "spacing"])].copy()
    ruta_principales = os.path.join(DIR_ESTADISTICOS, "resumen_ejecutivo_3_metricas.csv")
    df_principales.to_csv(ruta_principales, index=False)

    print("\n" + "=" * 88)
    print(" CÁLCULO DE ESTADÍSTICOS DESCRIPTIVOS FINALIZADO EXITOSAMENTE")
    print(f" Tablas por algoritmo y grafo guardadas en: '{DIR_ESTADISTICOS}/'")
    print(f" Resumen ejecutivo guardado en: '{ruta_principales}'")
    print("=" * 88)


if __name__ == "__main__":
    main()

