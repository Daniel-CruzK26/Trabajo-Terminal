import random
import numpy as np
import pandas as pd
from pyproj import Transformer

from matriz_distancias import calcular_matriz_costos_pois
from evaluacion import (
    calcular_fitness_individuo,
    evaluar_poblacion,
    clasificar_frentes_pareto,
    calcular_crowding_distance,
    obtener_franja_horaria
)
from operadores import (
    seleccion_torneo,
    cruza_rutas,
    aplicar_mutacion_swap,
    re_insercion_heuristica,
    es_ruta_valida
)
from algoritmo_genetico import generar_poblacion_inicial
from decodificador_pso import decodificar_posicion
from pso import RepositorioPareto, Particula, domina
from seleccion_clonal import MemoriaPareto, Anticuerpo, calcular_afinidades_poblacion, hipermutar_clon


def _preparar_datos_pois(pois, dynamic_traffic=True):
    """
    Convierte la lista de POIs reales de la CDMX (lat, lon) en el DataFrame interno
    con coordenadas UTM Zona 14N y construye la matriz 3D de costos de traslado
    (con tráfico dinámico o costo estático base según dynamic_traffic).
    """
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32614", always_xy=True)
    df_data = []
    poi_map = {}

    for idx, poi in enumerate(pois):
        poi_no = int(poi["poi_no"])
        name = poi["poi_name"]
        cat = int(poi["category"])
        lat = float(poi["latitude"])
        lon = float(poi["longitude"])
        opened_time = int(poi["opened"])
        closed_time = int(poi["closed"])
        service = int(poi["service_time"])
        profit_val = float(poi["profit"])

        x, y = transformer.transform(lon, lat)
        df_data.append({
            "CUST NO.": poi_no,
            "NAME": name,
            "Category": cat,
            "LAT": lat,
            "LON": lon,
            "XCOORD.": x,
            "YCOORD.": y,
            "OPENED": opened_time,
            "CLOSED": closed_time,
            "SERVICE": service,
            "PROFIT": profit_val
        })
        poi_map[idx] = {
            "poi_no": poi_no,
            "name": name,
            "category": cat,
            "lat": lat,
            "lon": lon,
            "profit": profit_val,
            "service_time": service,
            "opened": opened_time,
            "closed": closed_time
        }

    df = pd.DataFrame(df_data)
    matriz_costos = calcular_matriz_costos_pois(pois, dynamic_traffic=dynamic_traffic)
    return df, matriz_costos, poi_map


def _serializar_itinerario(individuo, fit, df, matriz_costos, poi_map, start_time):
    """
    Genera un resumen ligero de una solución (rutas con nombres de POIs, coordenadas y horarios)
    para ser renderizado en el mapa CDMX y en el inspector de operadores de la animación.
    """
    def min_a_hhmm(m):
        m_int = int(m) % 1440
        return f"{m_int // 60:02d}:{m_int % 60:02d}"

    dias_detalle = []
    for d_idx, ruta in enumerate(individuo):
        paradas = []
        tiempo_actual = float(start_time)
        nodo_actual = 0
        for nodo in ruta:
            franja = obtener_franja_horaria(tiempo_actual)
            dist = matriz_costos[nodo_actual][nodo][franja]
            llegada = tiempo_actual + dist
            info = poi_map[int(nodo)]
            inicio_srv = max(llegada, info["opened"])
            espera = max(0.0, inicio_srv - llegada)
            salida = inicio_srv + info["service_time"]
            paradas.append({
                "node_idx": int(nodo),
                "poi_no": info["poi_no"],
                "name": info["name"],
                "category": info["category"],
                "lat": info["lat"],
                "lon": info["lon"],
                "profit": info["profit"],
                "service_time": info["service_time"],
                "wait_min": round(float(espera), 1),
                "arrival": min_a_hhmm(llegada),
                "start_service": min_a_hhmm(inicio_srv),
                "departure": min_a_hhmm(salida)
            })
            tiempo_actual = salida
            nodo_actual = nodo

        if ruta:
            franja_ret = obtener_franja_horaria(tiempo_actual)
            dist_ret = matriz_costos[nodo_actual][0][franja_ret]
            hotel_return = min_a_hhmm(tiempo_actual + dist_ret)
        else:
            hotel_return = min_a_hhmm(start_time)

        dias_detalle.append({
            "day": d_idx + 1,
            "nodes": [int(n) for n in ruta],
            "stops": paradas,
            "start_time": min_a_hhmm(start_time),
            "hotel_return": hotel_return
        })

    return {
        "profit": round(float(fit[0]), 2),
        "cost": round(float(fit[1]), 2),
        "routes": [[int(n) for n in r] for r in individuo],
        "days": dias_detalle
    }


def _cruza_rutas_con_traza(padre1, padre2):
    """
    Ejecuta el operador Route-Based Crossover (RBX) devolviendo además la traza exacta
    de qué día fue donado por el Padre 2 al Hijo 1 y qué nodos duplicados fueron purgados.
    """
    num_rutas = len(padre1)
    hijo1 = [list(ruta) for ruta in padre1]
    r_destino = random.randint(0, num_rutas - 1)
    r_donada = random.randint(0, num_rutas - 1)

    ruta_inyectada = list(padre2[r_donada])
    hijo1[r_destino] = list(ruta_inyectada)
    nodos_inyectados = set(ruta_inyectada)

    nodos_purgados = []
    for i in range(num_rutas):
        if i == r_destino:
            continue
        nuevos = []
        for n in hijo1[i]:
            if n in nodos_inyectados:
                nodos_purgados.append(int(n))
            else:
                nuevos.append(n)
        hijo1[i] = nuevos

    # Segundo hijo estándar
    hijo2 = [list(ruta) for ruta in padre2]
    r1_h2 = random.randint(0, num_rutas - 1)
    r2_p1 = random.randint(0, num_rutas - 1)
    hijo2[r1_h2] = list(padre1[r2_p1])
    nodos_inyectados_h2 = set(padre1[r2_p1])
    for i in range(num_rutas):
        if i == r1_h2:
            continue
        hijo2[i] = [n for n in hijo2[i] if n not in nodos_inyectados_h2]

    traza = {
        "donated_day_from_p2": int(r_donada + 1),
        "target_day_in_child": int(r_destino + 1),
        "injected_nodes": [int(x) for x in ruta_inyectada],
        "purged_duplicates": nodos_purgados
    }
    return hijo1, hijo2, traza


def simular_convergencia_nsga2(pois, constraints, poblacion_size=28, num_generaciones=30, prob_mutacion=0.30, semilla=33):
    """
    Ejecuta NSGA-II capturando fotograma por fotograma:
    - Todos los individuos de la población clasificados por Frente de Pareto (Frente 1, 2, 3+...).
    - Los descendientes generados en esa generación.
    - Un ejemplo real paso a paso de la operación genética de esa generación:
      Padre 1 + Padre 2 -> Cruza de Rutas (RBX) -> Re-inserción Heurística -> Mutación Swap -> Hijo Final.
    - La mejor solución actual del Frente 1 para trazar sus rutas en el mapa de la CDMX.
    """
    random.seed(semilla)
    np.random.seed(semilla)

    dynamic_traffic = bool(constraints.get("dynamic_traffic", True))
    df, matriz_costos, poi_map = _preparar_datos_pois(pois, dynamic_traffic=dynamic_traffic)
    num_rutas = int(constraints.get("days", 3))
    start_time = int(constraints.get("start_time", 480))
    budget_tiempo = float(constraints.get("t_max", 660))
    max_n_categoria = int(constraints.get("max_per_category", 3))

    poblacion = generar_poblacion_inicial(
        poblacion_size, num_rutas, budget_tiempo, max_n_categoria, df, matriz_costos, start_time=start_time
    )

    frames = []

    for gen in range(1, num_generaciones + 1):
        fitness_actual = evaluar_poblacion(poblacion, df, matriz_costos, start_time)
        frentes_actual = clasificar_frentes_pareto(fitness_actual)

        frente_de_individuo = {}
        crowding_distances = {}
        for num_frente, frente in enumerate(frentes_actual):
            for idx in frente:
                frente_de_individuo[idx] = num_frente
            cd = calcular_crowding_distance(frente, fitness_actual)
            crowding_distances.update(cd)

        nueva_poblacion = []
        ejemplo_operador = None

        while len(nueva_poblacion) < poblacion_size:
            padre1 = seleccion_torneo(poblacion, frente_de_individuo, crowding_distances)
            padre2 = seleccion_torneo(poblacion, frente_de_individuo, crowding_distances)

            p1_copy = [list(r) for r in padre1]
            p2_copy = [list(r) for r in padre2]
            fit_p1 = calcular_fitness_individuo(p1_copy, df, matriz_costos, start_time)
            fit_p2 = calcular_fitness_individuo(p2_copy, df, matriz_costos, start_time)

            hijo1_cruza, hijo2_cruza, traza_cruza = _cruza_rutas_con_traza(p1_copy, p2_copy)
            hijo1_despues_cruza = [list(r) for r in hijo1_cruza]
            fit_h1_cruza = calcular_fitness_individuo(hijo1_despues_cruza, df, matriz_costos, start_time)

            # Re-inserción heurística
            nodos_antes_reins = set(n for r in hijo1_cruza for n in r)
            hijo1_reins = re_insercion_heuristica(
                [list(r) for r in hijo1_cruza], df, matriz_costos, max_n_categoria, budget_tiempo, start_time
            )
            nodos_despues_reins = set(n for r in hijo1_reins for n in r)
            nodos_reinsertados = [int(n) for n in (nodos_despues_reins - nodos_antes_reins)]
            fit_h1_reins = calcular_fitness_individuo(hijo1_reins, df, matriz_costos, start_time)

            # Mutación Swap con captura de intercambio
            hijo1_final = [list(r) for r in hijo1_reins]
            hubo_swap = False
            detalle_swap = None
            opened = df['OPENED'].values
            closed = df['CLOSED'].values
            servicio = df['SERVICE'].values

            if random.random() <= prob_mutacion:
                for d_i, ruta in enumerate(hijo1_final):
                    if len(ruta) >= 2:
                        idx1, idx2 = random.sample(range(len(ruta)), 2)
                        n1, n2 = int(ruta[idx1]), int(ruta[idx2])
                        ruta[idx1], ruta[idx2] = ruta[idx2], ruta[idx1]
                        if es_ruta_valida(ruta, opened, closed, servicio, matriz_costos, budget_tiempo, start_time):
                            hubo_swap = True
                            detalle_swap = {"day": d_i + 1, "pos_a": idx1, "pos_b": idx2, "node_a": n1, "node_b": n2}
                            break
                        else:
                            ruta[idx1], ruta[idx2] = ruta[idx2], ruta[idx1]

            fit_h1_final = calcular_fitness_individuo(hijo1_final, df, matriz_costos, start_time)

            # Segundo hijo estándar
            hijo2_reins = re_insercion_heuristica(hijo2_cruza, df, matriz_costos, max_n_categoria, budget_tiempo, start_time)
            hijo2_final = aplicar_mutacion_swap(hijo2_reins, prob_mutacion, df, matriz_costos, budget_tiempo, start_time)

            if ejemplo_operador is None or hubo_swap or len(nodos_reinsertados) > 0:
                ejemplo_operador = {
                    "parent1": {"routes": p1_copy, "profit": round(float(fit_p1[0]), 1), "cost": round(float(fit_p1[1]), 1)},
                    "parent2": {"routes": p2_copy, "profit": round(float(fit_p2[0]), 1), "cost": round(float(fit_p2[1]), 1)},
                    "crossover": {
                        "routes": hijo1_despues_cruza,
                        "profit": round(float(fit_h1_cruza[0]), 1),
                        "cost": round(float(fit_h1_cruza[1]), 1),
                        **traza_cruza
                    },
                    "reinsertion": {
                        "routes": [list(r) for r in hijo1_reins],
                        "inserted_nodes": nodos_reinsertados,
                        "profit": round(float(fit_h1_reins[0]), 1),
                        "cost": round(float(fit_h1_reins[1]), 1)
                    },
                    "mutation": {
                        "routes": [list(r) for r in hijo1_final],
                        "mutated": hubo_swap,
                        "swap_detail": detalle_swap,
                        "profit": round(float(fit_h1_final[0]), 1),
                        "cost": round(float(fit_h1_final[1]), 1)
                    }
                }

            nueva_poblacion.append(hijo1_final)
            if len(nueva_poblacion) < poblacion_size:
                nueva_poblacion.append(hijo2_final)

        fitness_hijos = evaluar_poblacion(nueva_poblacion, df, matriz_costos, start_time)

        # Selección ambiental elitista (Padres + Hijos = 2N -> N)
        poblacion_combinada = poblacion + nueva_poblacion
        fitness_combinado = fitness_actual + fitness_hijos
        frentes_combinados = clasificar_frentes_pareto(fitness_combinado)

        sobrevivientes = []
        for frente in frentes_combinados:
            if len(sobrevivientes) + len(frente) <= poblacion_size:
                for idx in frente:
                    sobrevivientes.append(poblacion_combinada[idx])
            else:
                faltantes = poblacion_size - len(sobrevivientes)
                cd_trunc = calcular_crowding_distance(frente, fitness_combinado)
                frente_ord = sorted(frente, key=lambda idx: cd_trunc[idx], reverse=True)
                for idx in frente_ord[:faltantes]:
                    sobrevivientes.append(poblacion_combinada[idx])
                break

        poblacion = sobrevivientes
        fitness_sobrev = evaluar_poblacion(poblacion, df, matriz_costos, start_time)
        frentes_sobrev = clasificar_frentes_pareto(fitness_sobrev)

        # Construir puntos del Frente 1 ordenados por costo
        frente_1_pts = []
        vistos = set()
        for idx in sorted(frentes_sobrev[0], key=lambda i: fitness_sobrev[i][1]):
            p_val, c_val = round(float(fitness_sobrev[idx][0]), 2), round(float(fitness_sobrev[idx][1]), 2)
            if (p_val, c_val) not in vistos:
                vistos.add((p_val, c_val))
                frente_1_pts.append(_serializar_itinerario(
                    poblacion[idx], fitness_sobrev[idx], df, matriz_costos, poi_map, start_time
                ))

        individuos_frame = []
        for num_f, f_idxs in enumerate(frentes_sobrev):
            for idx in f_idxs:
                individuos_frame.append({
                    "id": int(idx),
                    "front": int(num_f + 1),
                    "profit": round(float(fitness_sobrev[idx][0]), 2),
                    "cost": round(float(fitness_sobrev[idx][1]), 2),
                    "routes": [[int(n) for n in r] for r in poblacion[idx]]
                })

        hijos_frame = [
            {"profit": round(float(f[0]), 2), "cost": round(float(f[1]), 2)}
            for f in fitness_hijos
        ]

        mejor_sol = max(frente_1_pts, key=lambda s: s["profit"]) if frente_1_pts else None

        frames.append({
            "iteration": gen,
            "population": individuos_frame,
            "offspring": hijos_frame,
            "pareto_front": frente_1_pts,
            "best_solution": mejor_sol,
            "mechanism": ejemplo_operador,
            "stats": {
                "pareto_size": len(frente_1_pts),
                "max_profit": round(float(max(f[0] for f in fitness_sobrev)), 1),
                "min_cost": round(float(min(f[1] for f in fitness_sobrev)), 1),
                "num_fronts": len(frentes_sobrev)
            }
        })

    return {
        "algorithm": "genetic_algorithm",
        "algorithm_name": "Algoritmo Genético Multiobjetivo (NSGA-II)",
        "total_iterations": num_generaciones,
        "population_size": poblacion_size,
        "pois_catalog": poi_map,
        "frames": frames
    }


def simular_convergencia_mopso(pois, constraints, num_particulas=28, num_iteraciones=30, semilla=33):
    """
    Ejecuta MOPSO capturando fotograma por fotograma:
    - La posición anterior y actual de cada partícula en el espacio objetivo (Cost, Profit).
    - Su mejor posición personal histórica (pBest) y el líder del nicho seleccionado del archivo (gBest).
    - El estado del Repositorio Externo de Pareto en cada iteración.
    - La anatomía del vector continuo de una partícula destacada (prioridades + factor de presupuesto)
      y cómo las fuerzas de inercia, cognitiva (pBest) y social (gBest) actualizan su velocidad.
    """
    random.seed(semilla)
    np.random.seed(semilla)

    dynamic_traffic = bool(constraints.get("dynamic_traffic", True))
    df, matriz_costos, poi_map = _preparar_datos_pois(pois, dynamic_traffic=dynamic_traffic)
    num_rutas = int(constraints.get("days", 3))
    start_time = int(constraints.get("start_time", 480))
    budget_tiempo = float(constraints.get("t_max", 660))
    max_n_categoria = int(constraints.get("max_per_category", 3))

    n_pois = len(df) - 1
    dimension = n_pois + 1
    w_max, w_min = 0.9, 0.4
    c1, c2 = 1.5, 1.5
    v_max = 0.2

    enjambre = []
    factores_iniciales = np.linspace(0.0, 1.0, num_particulas)
    for i in range(num_particulas):
        pos_i = np.random.uniform(0.0, 1.0, size=dimension)
        pos_i[-1] = factores_iniciales[i]
        particula = Particula(dimension=dimension, v_max=v_max, pos_inicial=pos_i)
        enjambre.append(particula)

    repositorio = RepositorioPareto(capacidad_maxima=40)

    for p in enjambre:
        p.evaluar(
            df, matriz_costos, num_rutas=num_rutas, budget_tiempo=budget_tiempo,
            max_n_categoria=max_n_categoria, start_time=start_time, aplicar_reinsercion=True
        )
        repositorio.actualizar(p.posicion, p.itinerario, p.fitness)

    def _obtener_frente_serializado(rep):
        pares = sorted(
            zip(rep.itinerarios, rep.fitness),
            key=lambda x: (x[1][1], -x[1][0])
        )
        frente = [
            _serializar_itinerario(itin, fit, df, matriz_costos, poi_map, start_time)
            for itin, fit in pares if fit[0] > 0
        ]
        if not frente and pares:
            frente = [
                _serializar_itinerario(pares[0][0], pares[0][1], df, matriz_costos, poi_map, start_time)
            ]
        return frente

    frames = []

    for it in range(1, num_iteraciones + 1):
        w = w_max - (it / num_iteraciones) * (w_max - w_min)
        particulas_frame = []
        ejemplo_particula = None

        # Capturar el estado del Archivo de Líderes ANTES de mover las partículas en esta iteración
        # (En la Iteración 1 corresponde al enjambre inicial t=0; en la Iteración t+1 corresponde al archivo acumulado hasta la Iteración t)
        frente_previo = _obtener_frente_serializado(repositorio)

        for idx_p, p in enumerate(enjambre):
            prev_profit, prev_cost = float(p.fitness[0]), float(p.fitness[1])
            pbest_profit, pbest_cost = float(p.pbest_fitness[0]), float(p.pbest_fitness[1])
            pos_antes = np.copy(p.posicion)

            # Encontrar líder de nicho en el repositorio (de la iteración previa t) y su fitness asociado
            gbest_pos, gbest_fit = _seleccionar_lider_con_fitness(repositorio, p.pbest_posicion, p.pbest_fitness)

            # Mover partícula y evaluar nueva posición
            p.mover(gbest_pos, w=w, c1=c1, c2=c2)
            p.evaluar(
                df, matriz_costos, num_rutas=num_rutas, budget_tiempo=budget_tiempo,
                max_n_categoria=max_n_categoria, start_time=start_time, aplicar_reinsercion=True
            )
            entro_archivo = repositorio.actualizar(p.posicion, p.itinerario, p.fitness)

            new_profit, new_cost = float(p.fitness[0]), float(p.fitness[1])

            particulas_frame.append({
                "id": int(idx_p + 1),
                "prev_profit": round(prev_profit, 2),
                "prev_cost": round(prev_cost, 2),
                "profit": round(new_profit, 2),
                "cost": round(new_cost, 2),
                "pbest_profit": round(pbest_profit, 2),
                "pbest_cost": round(pbest_cost, 2),
                "gbest_profit": round(float(gbest_fit[0]), 2),
                "gbest_cost": round(float(gbest_fit[1]), 2),
                "budget_factor": round(0.15 + 0.85 * float(p.posicion[-1]), 2),
                "entered_archive": bool(entro_archivo),
                "routes": [[int(n) for n in r] for r in p.itinerario]
            })

            # Capturar una partícula representativa que haya mejorado o cambiado de posición
            if ejemplo_particula is None or (entro_archivo and new_profit > prev_profit):
                top_pois_idx = np.argsort(-p.posicion[:-1])[:6]
                ejemplo_particula = {
                    "particle_id": int(idx_p + 1),
                    "inertia_w": round(float(w), 3),
                    "prev_state": {"profit": round(prev_profit, 1), "cost": round(prev_cost, 1)},
                    "pbest_target": {"profit": round(pbest_profit, 1), "cost": round(pbest_cost, 1)},
                    "gbest_target": {"profit": round(float(gbest_fit[0]), 1), "cost": round(float(gbest_fit[1]), 1)},
                    "new_state": {"profit": round(new_profit, 1), "cost": round(new_cost, 1)},
                    "budget_factor_prev": round(0.15 + 0.85 * float(pos_antes[-1]), 2),
                    "budget_factor_new": round(0.15 + 0.85 * float(p.posicion[-1]), 2),
                    "top_keys": [
                        {
                            "node_idx": int(k + 1),
                            "name": poi_map[int(k + 1)]["name"],
                            "prev_key": round(float(pos_antes[k]), 2),
                            "vel": round(float(p.velocidad[k]), 3),
                            "new_key": round(float(p.posicion[k]), 2)
                        }
                        for k in top_pois_idx
                    ],
                    "decoded_routes": [[int(n) for n in r] for r in p.itinerario],
                    "entered_archive": bool(entro_archivo)
                }

        # Archivo externo actualizado tras concluir el movimiento de la iteración actual
        frente_archivo = _obtener_frente_serializado(repositorio)
        mejor_sol_previa = max(frente_previo, key=lambda s: s["profit"]) if frente_previo else None
        mejor_sol = max(frente_archivo, key=lambda s: s["profit"]) if frente_archivo else None

        frames.append({
            "iteration": it,
            "inertia_w": round(float(w), 3),
            "particles": particulas_frame,
            "prev_pareto_front": frente_previo,
            "pareto_front": frente_archivo,
            "prev_best_solution": mejor_sol_previa,
            "best_solution": mejor_sol,
            "mechanism": ejemplo_particula,
            "stats": {
                "prev_pareto_size": len(frente_previo),
                "pareto_size": len(frente_archivo),
                "max_profit": round(max(f["profit"] for f in frente_previo), 1) if frente_previo else 0.0,
                "min_cost": round(min(f["cost"] for f in frente_previo), 1) if frente_previo else 0.0,
                "inertia_w": round(float(w), 3)
            }
        })

    return {
        "algorithm": "pso",
        "algorithm_name": "Optimización por Enjambre de Partículas (MOPSO)",
        "total_iterations": num_iteraciones,
        "population_size": num_particulas,
        "pois_catalog": poi_map,
        "frames": frames
    }


def _seleccionar_lider_con_fitness(repositorio, pbest_posicion, pbest_fitness):
    """
    Auxiliar para obtener tanto el vector de posición como la aptitud (profit, costo)
    del líder seleccionado por nicho en el repositorio MOPSO.
    """
    n = len(repositorio.fitness)
    if n == 0:
        return pbest_posicion, pbest_fitness
    if n <= 3:
        idx = random.randint(0, n - 1)
        return repositorio.posiciones[idx], repositorio.fitness[idx]

    profits = np.array([f[0] for f in repositorio.fitness])
    p_min, p_max = profits.min(), profits.max()
    p_rango = (p_max - p_min) if p_max > p_min else 1.0

    pb_ratio = (pbest_fitness[0] - p_min) / p_rango
    ratios_arc = (profits - p_min) / p_rango

    diffs = np.abs(ratios_arc - pb_ratio)
    tam_nicho = max(3, n // 4)
    vecinos_idx = np.argsort(diffs)[:tam_nicho]

    crowding = calcular_crowding_distance(list(range(n)), repositorio.fitness)
    mejor_idx = max(vecinos_idx, key=lambda idx: crowding.get(idx, 0.0))
    return repositorio.posiciones[mejor_idx], repositorio.fitness[mejor_idx]


def simular_convergencia_clonalg(pois, constraints, num_anticuerpos=28, num_generaciones=30, semilla=33):
    """
    Ejecuta MO-CLONALG capturando fotograma por fotograma:
    - Los anticuerpos progenitores seleccionados y su nivel de afinidad.
    - Los clones generados alrededor de cada progenitor y su desplazamiento por
      Hipermutación Somática Inversa (radio de mutación pequeño en alta afinidad, amplio en baja afinidad).
    - Los nuevos anticuerpos introducidos por Edición de Receptores (diversidad fresca).
    - La Memoria Inmunológica de Pareto actualizada en cada ciclo.
    """
    random.seed(semilla)
    np.random.seed(semilla)

    dynamic_traffic = bool(constraints.get("dynamic_traffic", True))
    df, matriz_costos, poi_map = _preparar_datos_pois(pois, dynamic_traffic=dynamic_traffic)
    num_rutas = int(constraints.get("days", 3))
    start_time = int(constraints.get("start_time", 480))
    budget_tiempo = float(constraints.get("t_max", 660))
    max_n_categoria = int(constraints.get("max_per_category", 3))

    n_pois = len(df) - 1
    dimension = n_pois + 1
    porcentaje_seleccion = 0.50
    clones_por_ciclo = num_anticuerpos
    tasa_reemplazo_d = 0.12

    poblacion = []
    factores_iniciales = np.linspace(0.0, 1.0, num_anticuerpos)
    for i in range(num_anticuerpos):
        pos_i = np.random.uniform(0.0, 1.0, size=dimension)
        pos_i[-1] = factores_iniciales[i]
        ab = Anticuerpo(dimension=dimension, pos_inicial=pos_i)
        poblacion.append(ab)

    memoria = MemoriaPareto(capacidad_maxima=40)

    for ab in poblacion:
        ab.evaluar(
            df, matriz_costos, num_rutas=num_rutas, budget_tiempo=budget_tiempo,
            max_n_categoria=max_n_categoria, start_time=start_time, aplicar_reinsercion=True
        )
        memoria.actualizar(ab.posicion, ab.itinerario, ab.fitness)

    def _obtener_memoria_serializada(mem):
        pares = sorted(
            zip(mem.itinerarios, mem.fitness),
            key=lambda x: (x[1][1], -x[1][0])
        )
        frente = [
            _serializar_itinerario(itin, fit, df, matriz_costos, poi_map, start_time)
            for itin, fit in pares if fit[0] > 0
        ]
        if not frente and pares:
            frente = [
                _serializar_itinerario(pares[0][0], pares[0][1], df, matriz_costos, poi_map, start_time)
            ]
        return frente

    calcular_afinidades_poblacion(poblacion)
    frames = []

    for gen in range(1, num_generaciones + 1):
        calcular_afinidades_poblacion(poblacion)

        # Capturar las soluciones de la Memoria Inmunológica ANTES de clonar e hipermutar en esta generación
        # (En la Iteración t+1 se grafican en pantalla las soluciones acumuladas en la memoria hasta la Iteración t)
        frente_memoria_previo = _obtener_memoria_serializada(memoria)

        poblacion_ordenada = sorted(poblacion, key=lambda ab: ab.afinidad, reverse=True)
        n_seleccionados = max(2, int(num_anticuerpos * porcentaje_seleccion))
        progenitores = poblacion_ordenada[:n_seleccionados]

        suma_afinidades = sum(ab.afinidad for ab in progenitores)
        clones = []
        clones_traza = []
        progenitores_traza = []

        for idx_prog, ab in enumerate(progenitores):
            n_clones_ab = max(1, round(clones_por_ciclo * (ab.afinidad / suma_afinidades)))
            sigma_ab = 0.015 + (0.25 - 0.015) * float(np.exp(-3.0 * ab.afinidad))
            clones_de_este_ab = []

            for _ in range(n_clones_ab):
                if len(clones) >= clones_por_ciclo:
                    break
                pos_mutada = hipermutar_clon(ab.posicion, ab.afinidad)
                clon = Anticuerpo(dimension=dimension, pos_inicial=pos_mutada)
                clon.evaluar(
                    df, matriz_costos, num_rutas=num_rutas, budget_tiempo=budget_tiempo,
                    max_n_categoria=max_n_categoria, start_time=start_time, aplicar_reinsercion=True
                )
                entro_mem = memoria.actualizar(clon.posicion, clon.itinerario, clon.fitness)
                clones.append(clon)

                info_clon = {
                    "parent_rank": int(idx_prog + 1),
                    "parent_profit": round(float(ab.fitness[0]), 2),
                    "parent_cost": round(float(ab.fitness[1]), 2),
                    "parent_affinity": round(float(ab.afinidad), 3),
                    "sigma_mutation": round(float(sigma_ab), 4),
                    "profit": round(float(clon.fitness[0]), 2),
                    "cost": round(float(clon.fitness[1]), 2),
                    "improved_parent": bool(domina(clon.fitness, ab.fitness)),
                    "entered_memory": bool(entro_mem),
                    "routes": [[int(n) for n in r] for r in clon.itinerario]
                }
                clones_traza.append(info_clon)
                clones_de_este_ab.append(info_clon)

            progenitores_traza.append({
                "rank": int(idx_prog + 1),
                "affinity": round(float(ab.afinidad), 3),
                "front": int(ab.frente + 1),
                "sigma": round(float(sigma_ab), 4),
                "num_clones": len(clones_de_este_ab),
                "profit": round(float(ab.fitness[0]), 2),
                "cost": round(float(ab.fitness[1]), 2),
                "routes": [[int(n) for n in r] for r in ab.itinerario],
                "clones": clones_de_este_ab
            })

        # Selección clonal ambiental (2N -> N)
        pool_combinado = poblacion + clones
        fitness_pool = [c.fitness for c in pool_combinado]
        frentes_pool = clasificar_frentes_pareto(fitness_pool)

        sobrevivientes = []
        for frente in frentes_pool:
            if len(sobrevivientes) + len(frente) <= num_anticuerpos:
                for idx in frente:
                    sobrevivientes.append(pool_combinado[idx])
            else:
                faltantes = num_anticuerpos - len(sobrevivientes)
                cd_frente = calcular_crowding_distance(frente, fitness_pool)
                frente_ordenado = sorted(frente, key=lambda idx: cd_frente.get(idx, 0.0), reverse=True)
                for idx in frente_ordenado[:faltantes]:
                    sobrevivientes.append(pool_combinado[idx])
                break

        # Edición de Receptores (Receptor Editing)
        n_reemplazo = max(1, int(num_anticuerpos * tasa_reemplazo_d))
        editados_traza = []
        if len(sobrevivientes) == num_anticuerpos:
            calcular_afinidades_poblacion(sobrevivientes)
            sobrevivientes.sort(key=lambda ab: ab.afinidad, reverse=True)
            elite = sobrevivientes[:-n_reemplazo]
            nuevos = []
            for _ in range(n_reemplazo):
                nuevo_pos = np.random.uniform(0.0, 1.0, size=dimension)
                nuevo_ab = Anticuerpo(dimension=dimension, pos_inicial=nuevo_pos)
                nuevo_ab.evaluar(
                    df, matriz_costos, num_rutas=num_rutas, budget_tiempo=budget_tiempo,
                    max_n_categoria=max_n_categoria, start_time=start_time, aplicar_reinsercion=True
                )
                memoria.actualizar(nuevo_ab.posicion, nuevo_ab.itinerario, nuevo_ab.fitness)
                nuevos.append(nuevo_ab)
                editados_traza.append({
                    "profit": round(float(nuevo_ab.fitness[0]), 2),
                    "cost": round(float(nuevo_ab.fitness[1]), 2),
                    "routes": [[int(n) for n in r] for r in nuevo_ab.itinerario]
                })
            poblacion = elite + nuevos
        else:
            poblacion = sobrevivientes

        calcular_afinidades_poblacion(poblacion)

        # Contraste didáctico entre el anticuerpo de mayor afinidad (explotación fina)
        # y uno de menor afinidad (exploración intensa)
        alta_afinidad_ex = progenitores_traza[0] if progenitores_traza else None
        baja_afinidad_ex = progenitores_traza[-1] if len(progenitores_traza) > 1 else alta_afinidad_ex

        frente_memoria = _obtener_memoria_serializada(memoria)

        anticuerpos_frame = [
            {
                "id": int(i + 1),
                "profit": round(float(ab.fitness[0]), 2),
                "cost": round(float(ab.fitness[1]), 2),
                "affinity": round(float(ab.afinidad), 3),
                "front": int(ab.frente + 1),
                "routes": [[int(n) for n in r] for r in ab.itinerario]
            }
            for i, ab in enumerate(poblacion)
        ]

        mejor_sol_previa = max(frente_memoria_previo, key=lambda s: s["profit"]) if frente_memoria_previo else None
        mejor_sol = max(frente_memoria, key=lambda s: s["profit"]) if frente_memoria else None

        frames.append({
            "iteration": gen,
            "antibodies": anticuerpos_frame,
            "progenitors": progenitores_traza,
            "clones": clones_traza,
            "receptor_edited": editados_traza,
            "prev_pareto_front": frente_memoria_previo,
            "pareto_front": frente_memoria,
            "prev_best_solution": mejor_sol_previa,
            "best_solution": mejor_sol,
            "mechanism": {
                "high_affinity_parent": alta_afinidad_ex,
                "low_affinity_parent": baja_afinidad_ex,
                "receptor_editing_count": len(editados_traza),
                "total_clones_generated": len(clones_traza)
            },
            "stats": {
                "prev_pareto_size": len(frente_memoria_previo),
                "pareto_size": len(frente_memoria),
                "max_profit": round(max(f["profit"] for f in frente_memoria_previo), 1) if frente_memoria_previo else 0.0,
                "min_cost": round(min(f["cost"] for f in frente_memoria_previo), 1) if frente_memoria_previo else 0.0,
                "clones_improved": sum(1 for c in clones_traza if c["improved_parent"])
            }
        })

    return {
        "algorithm": "clonal",
        "algorithm_name": "Selección Clonal Multiobjetivo (MO-CLONALG)",
        "total_iterations": num_generaciones,
        "population_size": num_anticuerpos,
        "pois_catalog": poi_map,
        "frames": frames
    }
