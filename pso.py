import random
import numpy as np
import pandas as pd

from evaluacion import calcular_fitness_individuo, clasificar_frentes_pareto, calcular_crowding_distance, obtener_franja_horaria
from decodificador_pso import decodificar_posicion
from matriz_distancias import calcular_matriz_costos_pois


def domina(fit_a, fit_b):
    """
    Determina si la solución A domina a la solución B en el espacio bi-objetivo:
    - Maximizar Profit (índice 0)
    - Minimizar Costo / Tiempo de Viaje (índice 1)
    """
    profit_a, costo_a = fit_a
    profit_b, costo_b = fit_b
    return (profit_a >= profit_b and costo_a <= costo_b) and (profit_a > profit_b or costo_a < costo_b)


class RepositorioPareto:
    """
    Archivo Externo de Soluciones No Dominadas para MOPSO con Control de Amplitud de Frente.
    Mantiene la frontera de Pareto histórica y ofrece selección de líderes basada en nichos
    y distancia de aglomeramiento (Crowding Distance).
    """
    def __init__(self, capacidad_maxima=80):
        self.capacidad_maxima = capacidad_maxima
        self.posiciones = []    # Vectores continuos en [0, 1]^D
        self.itinerarios = []   # Soluciones discretas multi-ruta
        self.fitness = []       # Tuplas (profit, costo)

    def __len__(self):
        return len(self.itinerarios)

    def actualizar(self, posicion, itinerario, fit):
        """
        Inserta la solución si no es dominada por ningún miembro del archivo.
        Elimina las soluciones del archivo que resulten dominadas por la nueva solución.
        """
        # 1. Comprobar si algún miembro existente domina a la nueva solución
        for f_existente in self.fitness:
            if domina(f_existente, fit):
                return False

        # Evitar duplicados exactos en el espacio objetivo para maximizar dispersión
        for f_existente in self.fitness:
            if np.isclose(f_existente[0], fit[0], atol=1e-2) and np.isclose(f_existente[1], fit[1], atol=1e-2):
                return False

        # 2. Filtrar miembros dominados
        indices_sobrevivientes = [i for i, f_ex in enumerate(self.fitness) if not domina(fit, f_ex)]

        self.posiciones = [self.posiciones[i] for i in indices_sobrevivientes]
        self.itinerarios = [self.itinerarios[i] for i in indices_sobrevivientes]
        self.fitness = [self.fitness[i] for i in indices_sobrevivientes]

        # 3. Insertar la nueva solución no dominada
        self.posiciones.append(np.copy(posicion))
        self.itinerarios.append(itinerario)
        self.fitness.append(fit)

        # 4. Poda de diversidad si excede la capacidad
        if len(self.fitness) > self.capacidad_maxima:
            self.podar()

        return True

    def podar(self):
        """
        Poda el repositorio a 'capacidad_maxima' conservando las soluciones
        con mayor Crowding Distance (soluciones frontera y regiones aisladas).
        """
        indices = list(range(len(self.fitness)))
        crowding = calcular_crowding_distance(indices, self.fitness)

        indices_ordenados = sorted(indices, key=lambda idx: crowding.get(idx, 0.0), reverse=True)
        seleccionados = indices_ordenados[:self.capacidad_maxima]

        self.posiciones = [self.posiciones[i] for i in seleccionados]
        self.itinerarios = [self.itinerarios[i] for i in seleccionados]
        self.fitness = [self.fitness[i] for i in seleccionados]

    def seleccionar_lider_nicho(self, pbest_posicion, pbest_fitness):
        """
        Selección de líder por Nicho Geométrico y Crowding Distance.
        """
        n = len(self.fitness)
        if n == 0:
            return pbest_posicion
        if n <= 3:
            return self.posiciones[random.randint(0, n - 1)]

        profits = np.array([f[0] for f in self.fitness])
        p_min, p_max = profits.min(), profits.max()
        p_rango = (p_max - p_min) if p_max > p_min else 1.0

        pb_profit = pbest_fitness[0]
        pb_ratio = (pb_profit - p_min) / p_rango
        ratios_arc = (profits - p_min) / p_rango

        diffs = np.abs(ratios_arc - pb_ratio)
        tam_nicho = max(3, n // 4)
        vecinos_idx = np.argsort(diffs)[:tam_nicho]

        crowding = calcular_crowding_distance(list(range(n)), self.fitness)
        mejor_idx = max(vecinos_idx, key=lambda idx: crowding.get(idx, 0.0))
        return self.posiciones[mejor_idx]

    def seleccionar_lider(self):
        """
        Selección global de líder mediante torneo de Crowding Distance (k=2).
        """
        n = len(self.fitness)
        if n == 0:
            return None
        if n == 1:
            return self.posiciones[0]

        indices = list(range(n))
        crowding = calcular_crowding_distance(indices, self.fitness)

        c1, c2 = random.sample(range(n), 2)
        d1 = crowding.get(c1, 0.0)
        d2 = crowding.get(c2, 0.0)

        if d1 > d2:
            return self.posiciones[c1]
        elif d2 > d1:
            return self.posiciones[c2]
        else:
            return self.posiciones[random.choice([c1, c2])]


class Particula:
    """
    Representa una partícula individual en el espacio continuo del MOPSO.
    Dimensión D = N (N-1 prioridades de POIs + 1 factor adaptativo de presupuesto).
    """
    def __init__(self, dimension, v_max=0.2, pos_inicial=None):
        self.dimension = dimension
        self.v_max = v_max

        if pos_inicial is not None:
            self.posicion = np.copy(pos_inicial)
        else:
            self.posicion = np.random.uniform(0.0, 1.0, size=dimension)

        self.velocidad = np.random.uniform(-v_max * 0.5, v_max * 0.5, size=dimension)

        self.itinerario = None
        self.fitness = (0.0, float('inf'))

        self.pbest_posicion = np.copy(self.posicion)
        self.pbest_itinerario = None
        self.pbest_fitness = (0.0, float('inf'))

    def evaluar(
        self,
        df,
        matriz_costos,
        num_rutas,
        budget_tiempo,
        max_n_categoria,
        start_time=480,
        aplicar_reinsercion=True
    ):
        """
        Decodifica la posición continua actual a un itinerario factible y evalúa su aptitud.
        """
        self.itinerario = decodificar_posicion(
            self.posicion,
            df,
            matriz_costos,
            num_rutas,
            budget_tiempo,
            max_n_categoria,
            start_time=start_time,
            aplicar_reinsercion=aplicar_reinsercion
        )
        self.fitness = calcular_fitness_individuo(self.itinerario, df, matriz_costos, start_time)

        # Actualización de pbest según Dominancia de Pareto
        if self.pbest_itinerario is None:
            self.pbest_posicion = np.copy(self.posicion)
            self.pbest_itinerario = self.itinerario
            self.pbest_fitness = self.fitness
        elif domina(self.fitness, self.pbest_fitness):
            self.pbest_posicion = np.copy(self.posicion)
            self.pbest_itinerario = self.itinerario
            self.pbest_fitness = self.fitness
        elif not domina(self.pbest_fitness, self.fitness):
            if random.random() < 0.5:
                self.pbest_posicion = np.copy(self.posicion)
                self.pbest_itinerario = self.itinerario
                self.pbest_fitness = self.fitness

    def mover(self, gbest_posicion, w, c1, c2):
        """
        Actualiza velocidad y posición con acotamiento estricto en [0, 1]^D.
        """
        r1 = np.random.uniform(0.0, 1.0, size=self.dimension)
        r2 = np.random.uniform(0.0, 1.0, size=self.dimension)

        self.velocidad = (
            w * self.velocidad
            + c1 * r1 * (self.pbest_posicion - self.posicion)
            + c2 * r2 * (gbest_posicion - self.posicion)
        )
        self.velocidad = np.clip(self.velocidad, -self.v_max, self.v_max)
        self.posicion = np.clip(self.posicion + self.velocidad, 0.0, 1.0)


def formatear_soluciones_api(itinerarios, fitness_list, df, matriz_costos, poi_mapping, start_time):
    """
    Transforma las soluciones No Dominadas al esquema JSON estándar de la API
    (idéntico al retornado por ejecutar_algoritmo_genetico).
    Filtra duplicados en el espacio objetivo y ordena de mayor a menor Profit (o por orden de frente).
    """
    def minutos_a_hhmm(minutos):
        m = int(minutos) % 1440
        return f"{m // 60:02d}:{m % 60:02d}"

    # Asegurar que sólo queden soluciones No Dominadas y sin duplicados en (profit, costo)
    if not fitness_list:
        return []

    frentes = clasificar_frentes_pareto(fitness_list)
    frente_1_indices = frentes[0]

    # Ordenar por costo ascendente para presentar el frente de Pareto limpio
    frente_1_ordenado = sorted(frente_1_indices, key=lambda idx: (fitness_list[idx][1], -fitness_list[idx][0]))

    soluciones_unicas = []
    vistos = set()
    for idx in frente_1_ordenado:
        fit = fitness_list[idx]
        # Omitir ruta completamente vacía (profit 0) si hay soluciones con visitas reales
        if fit[0] <= 0.0 and len(frente_1_ordenado) > 1:
            continue
        fit_key = (round(fit[0], 2), round(fit[1], 2))
        if fit_key not in vistos:
            vistos.add(fit_key)
            soluciones_unicas.append(idx)

    pareto_solutions = []
    for i, idx in enumerate(soluciones_unicas):
        fit = fitness_list[idx]
        individuo = itinerarios[idx]

        itinerary_schedule = []
        for d, ruta in enumerate(individuo):
            route_sequence = []
            if ruta:
                tiempo_actual = float(start_time)
                nodo_actual = 0

                for nodo in ruta:
                    franja = obtener_franja_horaria(tiempo_actual)
                    dist = matriz_costos[nodo_actual][nodo][franja]
                    arrival_time_min = tiempo_actual + dist

                    poi_row = df.iloc[nodo]
                    real_poi_no = int(poi_row["CUST NO."])
                    opened_node = poi_row["OPENED"]
                    service_duration = poi_row["SERVICE"]

                    start_service_min = max(arrival_time_min, opened_node)
                    departure_time_min = start_service_min + service_duration

                    route_sequence.append({
                        "poi_id": real_poi_no,
                        "poi_name": poi_mapping[real_poi_no]["name"],
                        "arrival_time": minutos_a_hhmm(arrival_time_min),
                        "start_service_time": minutos_a_hhmm(start_service_min),
                        "service_duration_minutes": int(service_duration),
                        "departure_time": minutos_a_hhmm(departure_time_min)
                    })

                    tiempo_actual = departure_time_min
                    nodo_actual = nodo

                franja_retorno = obtener_franja_horaria(tiempo_actual)
                dist_retorno = matriz_costos[nodo_actual][0][franja_retorno]
                hotel_arrival_min = tiempo_actual + dist_retorno
                hotel_arrival_time_str = minutos_a_hhmm(hotel_arrival_min)
            else:
                hotel_arrival_time_str = minutos_a_hhmm(start_time)

            itinerary_schedule.append({
                "day": d + 1,
                "route_sequence": route_sequence,
                "hotel_arrival_time": hotel_arrival_time_str
            })

        pareto_solutions.append({
            "solution_id": i + 1,
            "objectives_vector": {
                "total_profit": float(fit[0]),
                "total_travel_time_minutes": float(np.round(fit[1], 2))
            },
            "itinerary_schedule": itinerary_schedule
        })

    return pareto_solutions


def ejecutar_algoritmo_mopso(
    pois,
    constraints,
    num_particulas=60,
    num_iteraciones=80,
    capacidad_repositorio=60,
    w_max=0.9,
    w_min=0.4,
    c1=1.5,
    c2=1.5,
    v_max=0.2,
    aplicar_reinsercion=True,
    semilla=None
):
    """
    Ejecuta el algoritmo MOPSO con la lista de POIs reales de la CDMX (coordenadas GPS proyectadas a UTM)
    y restricciones dinámicas de la API.
    Devuelve las soluciones del Frente de Pareto en el formato JSON estándar de la API.
    """
    if semilla is not None:
        random.seed(semilla)
        np.random.seed(semilla)

    from pyproj import Transformer
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32614", always_xy=True)

    df_data = []
    poi_mapping = {}
    for poi in pois:
        poi_no = poi["poi_no"]
        name = poi["poi_name"]
        cat = poi["category"]
        lat = poi["latitude"]
        lon = poi["longitude"]
        opened_time = poi["opened"]
        closed_time = poi["closed"]
        service = poi["service_time"]
        profit_val = poi["profit"]

        x, y = transformer.transform(lon, lat)

        df_data.append({
            "CUST NO.": poi_no,
            "Category": cat,
            "XCOORD.": x,
            "YCOORD.": y,
            "OPENED": opened_time,
            "CLOSED": closed_time,
            "SERVICE": service,
            "PROFIT": profit_val
        })
        poi_mapping[poi_no] = {
            "name": name,
            "service_time": service
        }

    df_nodos = pd.DataFrame(df_data)
    dynamic_traffic = bool(constraints.get("dynamic_traffic", True))
    matriz_costos = calcular_matriz_costos_pois(pois, dynamic_traffic=dynamic_traffic)

    num_rutas = constraints.get("days", 3)
    start_time = constraints.get("start_time", 480)
    budget_tiempo = constraints.get("t_max", 850)
    max_n_categoria = constraints.get("max_per_category", 3)

    n_pois = len(df_nodos) - 1
    dimension = n_pois + 1  # N-1 prioridades de POIs + 1 factor adaptativo de presupuesto

    # 1. Inicialización estratificada del enjambre
    enjambre = []
    factores_iniciales = np.linspace(0.0, 1.0, num_particulas)

    for i in range(num_particulas):
        pos_i = np.random.uniform(0.0, 1.0, size=dimension)
        pos_i[-1] = factores_iniciales[i]
        particula = Particula(dimension=dimension, v_max=v_max, pos_inicial=pos_i)
        enjambre.append(particula)

    repositorio = RepositorioPareto(capacidad_maxima=capacidad_repositorio)

    for p in enjambre:
        p.evaluar(
            df_nodos,
            matriz_costos,
            num_rutas=num_rutas,
            budget_tiempo=budget_tiempo,
            max_n_categoria=max_n_categoria,
            start_time=start_time,
            aplicar_reinsercion=aplicar_reinsercion
        )
        repositorio.actualizar(p.posicion, p.itinerario, p.fitness)

    # 2. Ciclo Iterativo MOPSO
    for it in range(1, num_iteraciones + 1):
        w = w_max - (it / num_iteraciones) * (w_max - w_min)

        for p in enjambre:
            gbest = repositorio.seleccionar_lider_nicho(p.pbest_posicion, p.pbest_fitness)
            p.mover(gbest, w=w, c1=c1, c2=c2)
            p.evaluar(
                df_nodos,
                matriz_costos,
                num_rutas=num_rutas,
                budget_tiempo=budget_tiempo,
                max_n_categoria=max_n_categoria,
                start_time=start_time,
                aplicar_reinsercion=aplicar_reinsercion
            )
            repositorio.actualizar(p.posicion, p.itinerario, p.fitness)

    # 3. Formatear las soluciones del repositorio al esquema de salida de la API
    return formatear_soluciones_api(
        repositorio.itinerarios,
        repositorio.fitness,
        df_nodos,
        matriz_costos,
        poi_mapping,
        start_time
    )

