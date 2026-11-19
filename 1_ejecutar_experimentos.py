import os
import time
import json
import random
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed

from matriz_distancias import calcular_matriz_distancias
from evaluacion import evaluar_poblacion, clasificar_frentes_pareto, calcular_crowding_distance
from operadores import seleccion_torneo, cruza_rutas, re_insercion_heuristica, aplicar_mutacion_swap
from algoritmo_genetico import generar_poblacion_inicial
from pso import ejecutar_mopso
from seleccion_clonal import ejecutar_clonalg

# Configuración experimental homogénea
GRAFOS = {
    "rc25": "data/rc25.csv",
    "rc50": "data/rc50.csv",
    "rc100": "data/rc100.csv"
}

SEMILLAS = list(range(1, 31))  # 30 semillas distintas (1 a 30)
POBLACION_SIZE = 80
ITERACIONES = 60
NUM_RUTAS = 3
BUDGET_TIEMPO = 850
MAX_N_CATEGORIA = 3
PROB_MUTACION_AG = 0.20

DIR_BASE = "resultados_experimento/1_ejecuciones_independientes"


def filtrar_unicas_no_dominadas(fitness_list, itinerarios_list=None, atol=1e-3):
    """
    Filtra una lista de soluciones conservando únicamente las No Dominadas (Frente 1)
    y eliminando duplicados en el espacio objetivo (profit, costo).
    """
    if not fitness_list:
        return [], []

    frentes = clasificar_frentes_pareto(fitness_list)
    frente_1_idx = frentes[0]

    soluciones_unicas = []
    itinerarios_unicos = []

    # Ordenar por profit ascendente, luego costo ascendente para consistencia
    frente_1_ordenado = sorted(frente_1_idx, key=lambda idx: (fitness_list[idx][0], fitness_list[idx][1]))

    for idx in frente_1_ordenado:
        fit = fitness_list[idx]
        es_duplicado = any(
            np.isclose(fit[0], u[0], atol=atol) and np.isclose(fit[1], u[1], atol=atol)
            for u in soluciones_unicas
        )
        if not es_duplicado:
            soluciones_unicas.append(fit)
            if itinerarios_list is not None:
                itinerarios_unicos.append(itinerarios_list[idx])

    return soluciones_unicas, itinerarios_unicos


def correr_ag(archivo_csv, semilla):
    """
    Ejecuta el Algoritmo Genético (NSGA-II) para una semilla e instancia dadas.
    """
    random.seed(semilla)
    np.random.seed(semilla)

    inicio = time.time()
    matriz_costos = calcular_matriz_distancias(archivo_csv)
    df_nodos = pd.read_csv(archivo_csv)

    poblacion = generar_poblacion_inicial(
        POBLACION_SIZE, NUM_RUTAS, BUDGET_TIEMPO, MAX_N_CATEGORIA, df_nodos, matriz_costos
    )

    for _ in range(1, ITERACIONES + 1):
        fitness_actual = evaluar_poblacion(poblacion, df_nodos, matriz_costos)
        frentes_actual = clasificar_frentes_pareto(fitness_actual)

        frente_de_individuo = {}
        crowding_distances = {}
        for num_frente, frente in enumerate(frentes_actual):
            for idx in frente:
                frente_de_individuo[idx] = num_frente
            distancias_frente = calcular_crowding_distance(frente, fitness_actual)
            crowding_distances.update(distancias_frente)

        nueva_poblacion = []
        while len(nueva_poblacion) < POBLACION_SIZE:
            padre1 = seleccion_torneo(poblacion, frente_de_individuo, crowding_distances)
            padre2 = seleccion_torneo(poblacion, frente_de_individuo, crowding_distances)

            hijo1, hijo2 = cruza_rutas(padre1, padre2)

            hijo1 = re_insercion_heuristica(hijo1, df_nodos, matriz_costos, MAX_N_CATEGORIA, BUDGET_TIEMPO)
            hijo2 = re_insercion_heuristica(hijo2, df_nodos, matriz_costos, MAX_N_CATEGORIA, BUDGET_TIEMPO)

            hijo1 = aplicar_mutacion_swap(hijo1, PROB_MUTACION_AG, df_nodos, matriz_costos, BUDGET_TIEMPO)
            hijo2 = aplicar_mutacion_swap(hijo2, PROB_MUTACION_AG, df_nodos, matriz_costos, BUDGET_TIEMPO)

            nueva_poblacion.append(hijo1)
            if len(nueva_poblacion) < POBLACION_SIZE:
                nueva_poblacion.append(hijo2)

        poblacion_combinada = poblacion + nueva_poblacion
        fitness_combinado = evaluar_poblacion(poblacion_combinada, df_nodos, matriz_costos)
        frentes_combinados = clasificar_frentes_pareto(fitness_combinado)

        sobrevivientes = []
        for frente in frentes_combinados:
            if len(sobrevivientes) + len(frente) <= POBLACION_SIZE:
                for idx in frente:
                    sobrevivientes.append(poblacion_combinada[idx])
            else:
                faltantes = POBLACION_SIZE - len(sobrevivientes)
                distancias_truncadas = calcular_crowding_distance(frente, fitness_combinado)
                frente_ordenado = sorted(frente, key=lambda idx: distancias_truncadas[idx], reverse=True)
                for idx in frente_ordenado[:faltantes]:
                    sobrevivientes.append(poblacion_combinada[idx])
                break

        poblacion = sobrevivientes

    tiempo_ejecucion = time.time() - inicio
    fitness_final = evaluar_poblacion(poblacion, df_nodos, matriz_costos)
    fits_nd, itins_nd = filtrar_unicas_no_dominadas(fitness_final, poblacion)

    return fits_nd, itins_nd, tiempo_ejecucion


def correr_mopso(archivo_csv, semilla):
    """
    Ejecuta MOPSO para una semilla e instancia dadas.
    """
    inicio = time.time()
    rep, _ = ejecutar_mopso(
        archivo_csv=archivo_csv,
        num_particulas=POBLACION_SIZE,
        num_iteraciones=ITERACIONES,
        num_rutas=NUM_RUTAS,
        budget_tiempo=BUDGET_TIEMPO,
        max_n_categoria=MAX_N_CATEGORIA,
        capacidad_repositorio=POBLACION_SIZE,
        semilla=semilla,
        verbose=False
    )
    tiempo_ejecucion = time.time() - inicio
    fits_nd, itins_nd = filtrar_unicas_no_dominadas(rep.fitness, rep.itinerarios)
    return fits_nd, itins_nd, tiempo_ejecucion


def correr_clonalg(archivo_csv, semilla):
    """
    Ejecuta MO-CLONALG para una semilla e instancia dadas.
    """
    inicio = time.time()
    mem, _ = ejecutar_clonalg(
        archivo_csv=archivo_csv,
        num_anticuerpos=POBLACION_SIZE,
        num_generaciones=ITERACIONES,
        num_rutas=NUM_RUTAS,
        budget_tiempo=BUDGET_TIEMPO,
        max_n_categoria=MAX_N_CATEGORIA,
        capacidad_memoria=POBLACION_SIZE,
        semilla=semilla,
        verbose=False
    )
    tiempo_ejecucion = time.time() - inicio
    fits_nd, itins_nd = filtrar_unicas_no_dominadas(mem.fitness, mem.itinerarios)
    return fits_nd, itins_nd, tiempo_ejecucion


def ejecutar_tarea_individual(nombre_grafo, archivo_csv, algoritmo, num_ejecucion, semilla):
    """
    Función worker para ejecutar una corrida independiente y guardar su archivo CSV.
    """
    dir_salida = os.path.join(DIR_BASE, nombre_grafo, algoritmo)
    os.makedirs(dir_salida, exist_ok=True)
    archivo_salida = os.path.join(dir_salida, f"ejecucion_{num_ejecucion:02d}_semilla_{semilla}.csv")

    if algoritmo == "AG":
        fits, itins, t_exec = correr_ag(archivo_csv, semilla)
    elif algoritmo == "MOPSO":
        fits, itins, t_exec = correr_mopso(archivo_csv, semilla)
    elif algoritmo == "CLONALG":
        fits, itins, t_exec = correr_clonalg(archivo_csv, semilla)
    else:
        raise ValueError(f"Algoritmo desconocido: {algoritmo}")

    filas = []
    for (profit, costo), itin in zip(fits, itins):
        filas.append({
            "grafo": nombre_grafo,
            "algoritmo": algoritmo,
            "ejecucion": num_ejecucion,
            "semilla": semilla,
            "profit": round(float(profit), 4),
            "costo": round(float(costo), 4),
            "tiempo_s": round(float(t_exec), 4),
            "itinerario": json.dumps(itin)
        })

    df_out = pd.DataFrame(filas)
    df_out.to_csv(archivo_salida, index=False)

    return (nombre_grafo, algoritmo, num_ejecucion, semilla, len(fits), t_exec, archivo_salida)


def main():
    print("=" * 80)
    print(" TAREA 1: EJECUCIÓN DE 30 CORRIDAS INDEPENDIENTES POR ALGORITMO Y GRAFO")
    print("=" * 80)

    algoritmos = ["AG", "MOPSO", "CLONALG"]
    tareas = []

    for nombre_grafo, ruta_csv in GRAFOS.items():
        for alg in algoritmos:
            for idx_exec, semilla in enumerate(SEMILLAS, start=1):
                tareas.append((nombre_grafo, ruta_csv, alg, idx_exec, semilla))

    total_tareas = len(tareas)
    print(f"Total de ejecuciones programadas: {total_tareas} (3 grafos x 3 algoritmos x 30 semillas)")
    max_workers = min(8, os.cpu_count() or 4)
    print(f"Ejecutando en paralelo con {max_workers} procesos...\n")

    inicio_global = time.time()
    completadas = 0
    resumen_tiempos = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futuros = {
            executor.submit(ejecutar_tarea_individual, *t): t
            for t in tareas
        }

        for futuro in as_completed(futuros):
            grafo, alg, num_exec, sem, n_sols, t_exec, path_csv = futuro.result()
            completadas += 1
            resumen_tiempos.append({
                "grafo": grafo,
                "algoritmo": alg,
                "ejecucion": num_exec,
                "semilla": sem,
                "num_soluciones_no_dominadas": n_sols,
                "tiempo_s": round(t_exec, 4)
            })
            if completadas % 10 == 0 or completadas == total_tareas:
                transcurrido = time.time() - inicio_global
                print(
                    f"[{completadas:3d}/{total_tareas}] Completado: {grafo.upper()} | {alg:<7} | "
                    f"Ejec #{num_exec:02d} (Semilla {sem:02d}) -> {n_sols:2d} sols ND ({t_exec:.2f}s) "
                    f"| Tiempo acum: {transcurrido:.1f}s"
                )

    # Guardar bitácora general de tiempos y conteo de soluciones por corrida
    df_resumen = pd.DataFrame(resumen_tiempos).sort_values(by=["grafo", "algoritmo", "ejecucion"])
    ruta_resumen = os.path.join(DIR_BASE, "resumen_ejecuciones.csv")
    df_resumen.to_csv(ruta_resumen, index=False)

    tiempo_total_global = time.time() - inicio_global
    print("\n" + "=" * 80)
    print(f" TODAS LAS {total_tareas} EJECUCIONES FINALIZADAS EN {tiempo_total_global:.2f} SEGUNDOS")
    print(f" Resultados independientes guardados en: '{DIR_BASE}/'")
    print(f" Bitácora resumen guardada en: '{ruta_resumen}'")
    print("=" * 80)


if __name__ == "__main__":
    main()

