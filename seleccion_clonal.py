import random
import numpy as np
import pandas as pd

from evaluacion import calcular_fitness_individuo, clasificar_frentes_pareto, calcular_crowding_distance
from decodificador_pso import decodificar_posicion
from matriz_distancias import calcular_matriz_costos_pois
from pso import domina, formatear_soluciones_api


class MemoriaPareto:
    """
    Archivo de Células de Memoria Inmunológica (Frente de Pareto Externo).
    Almacena las mejores soluciones no dominadas encontradas por el sistema inmune artificial.
    Implementa control de diversidad basado en Crowding Distance.
    """
    def __init__(self, capacidad_maxima=80):
        self.capacidad_maxima = capacidad_maxima
        self.posiciones = []
        self.itinerarios = []
        self.fitness = []

    def __len__(self):
        return len(self.itinerarios)

    def actualizar(self, posicion, itinerario, fit):
        """
        Inserta la solución si no es dominada por ningún miembro de la memoria.
        Elimina las células de memoria que resulten dominadas por la nueva solución.
        """
        for f_existente in self.fitness:
            if domina(f_existente, fit):
                return False

        # Evitar duplicados exactos en el espacio objetivo
        for f_existente in self.fitness:
            if np.isclose(f_existente[0], fit[0], atol=1e-2) and np.isclose(f_existente[1], fit[1], atol=1e-2):
                return False

        indices_sobrevivientes = [i for i, f_ex in enumerate(self.fitness) if not domina(fit, f_ex)]

        self.posiciones = [self.posiciones[i] for i in indices_sobrevivientes]
        self.itinerarios = [self.itinerarios[i] for i in indices_sobrevivientes]
        self.fitness = [self.fitness[i] for i in indices_sobrevivientes]

        self.posiciones.append(np.copy(posicion))
        self.itinerarios.append(itinerario)
        self.fitness.append(fit)

        if len(self.fitness) > self.capacidad_maxima:
            self.podar()

        return True

    def podar(self):
        """
        Poda la memoria reduciéndola a 'capacidad_maxima' conservando las soluciones
        con mayor Crowding Distance (fronteras y regiones aisladas).
        """
        indices = list(range(len(self.fitness)))
        crowding = calcular_crowding_distance(indices, self.fitness)

        indices_ordenados = sorted(indices, key=lambda idx: crowding.get(idx, 0.0), reverse=True)
        seleccionados = indices_ordenados[:self.capacidad_maxima]

        self.posiciones = [self.posiciones[i] for i in seleccionados]
        self.itinerarios = [self.itinerarios[i] for i in seleccionados]
        self.fitness = [self.fitness[i] for i in seleccionados]


class Anticuerpo:
    """
    Vector continuo en [0, 1]^D donde:
    - Las primeras N-1 coordenadas son prioridades relativas de visita de POIs.
    - La última coordenada es el factor adaptativo de presupuesto de tiempo (amplitud de frente).
    """
    def __init__(self, dimension, pos_inicial=None):
        self.dimension = dimension
        if pos_inicial is not None:
            self.posicion = np.copy(pos_inicial)
        else:
            self.posicion = np.random.uniform(0.0, 1.0, size=dimension)

        self.itinerario = None
        self.fitness = (0.0, float('inf'))
        self.afinidad = 0.0
        self.frente = 999
        self.crowding = 0.0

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
        Decodifica la posición continua a un itinerario factible y evalúa su aptitud bi-objetivo.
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


def calcular_afinidades_poblacion(poblacion):
    """
    Calcula la afinidad multiobjetivo para cada anticuerpo de la población:
    1. Clasificación en Frentes de Pareto (Non-dominated sorting).
    2. Asignación de Crowding Distance por frente.
    3. Métrica de afinidad inversamente proporcional al rango de frente y proporcional a Crowding Distance.
    """
    fitness_poblacion = [ab.fitness for ab in poblacion]
    frentes = clasificar_frentes_pareto(fitness_poblacion)

    for num_frente, frente in enumerate(frentes):
        cd_frente = calcular_crowding_distance(frente, fitness_poblacion)
        for idx in frente:
            ab = poblacion[idx]
            ab.frente = num_frente
            ab.crowding = cd_frente.get(idx, 0.0)

            cd_val = 10.0 if np.isinf(ab.crowding) else ab.crowding
            ab.afinidad = 1.0 / ((num_frente + 1.0) + (1.0 / (1.0 + cd_val)))

    return frentes


def hipermutar_clon(posicion_madre, afinidad, sigma_min=0.015, sigma_max=0.25, gamma=3.0):
    """
    Operador de Hipermutación Somática Inversa:
    La tasa y magnitud de mutación es inversamente proporcional a la afinidad del anticuerpo progenitor.
    """
    dim = len(posicion_madre)
    sigma = sigma_min + (sigma_max - sigma_min) * np.exp(-gamma * afinidad)

    ruido_gaussiano = np.random.normal(0.0, sigma, size=dim)
    nueva_pos = np.clip(posicion_madre + ruido_gaussiano, 0.0, 1.0)

    prob_swap = 0.05 + 0.35 * np.exp(-gamma * afinidad)
    if random.random() < prob_swap and dim > 2:
        idx1, idx2 = random.sample(range(dim - 1), 2)
        nueva_pos[idx1], nueva_pos[idx2] = nueva_pos[idx2], nueva_pos[idx1]

    return nueva_pos


def ejecutar_algoritmo_clonalg(
    pois,
    constraints,
    num_anticuerpos=60,
    num_generaciones=80,
    capacidad_memoria=60,
    porcentaje_seleccion=0.50,
    clones_por_ciclo=60,
    tasa_reemplazo_d=0.10,
    aplicar_reinsercion=True,
    semilla=None
):
    """
    Ejecuta el Algoritmo de Selección Clonal Multiobjetivo (MO-CLONALG) con la lista de POIs reales
    de la CDMX (coordenadas GPS proyectadas a UTM) y restricciones dinámicas de la API.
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
    dimension = n_pois + 1  # POIs + factor adaptativo de presupuesto

    # 1. Repertorio Inicial de Anticuerpos (estratificado para amplitud de frente)
    poblacion = []
    factores_iniciales = np.linspace(0.0, 1.0, num_anticuerpos)

    for i in range(num_anticuerpos):
        pos_i = np.random.uniform(0.0, 1.0, size=dimension)
        pos_i[-1] = factores_iniciales[i]
        ab = Anticuerpo(dimension=dimension, pos_inicial=pos_i)
        poblacion.append(ab)

    memoria = MemoriaPareto(capacidad_maxima=capacidad_memoria)

    for ab in poblacion:
        ab.evaluar(
            df_nodos,
            matriz_costos,
            num_rutas=num_rutas,
            budget_tiempo=budget_tiempo,
            max_n_categoria=max_n_categoria,
            start_time=start_time,
            aplicar_reinsercion=aplicar_reinsercion
        )
        memoria.actualizar(ab.posicion, ab.itinerario, ab.fitness)

    calcular_afinidades_poblacion(poblacion)

    # 2. Ciclo Inmunológico
    for _ in range(1, num_generaciones + 1):
        calcular_afinidades_poblacion(poblacion)

        poblacion_ordenada = sorted(poblacion, key=lambda ab: ab.afinidad, reverse=True)
        n_seleccionados = max(2, int(num_anticuerpos * porcentaje_seleccion))
        progenitores = poblacion_ordenada[:n_seleccionados]

        suma_afinidades = sum(ab.afinidad for ab in progenitores)
        clones = []

        for ab in progenitores:
            n_clones_ab = max(1, round(clones_por_ciclo * (ab.afinidad / suma_afinidades)))
            for _ in range(n_clones_ab):
                pos_mutada = hipermutar_clon(ab.posicion, ab.afinidad)
                clon = Anticuerpo(dimension=dimension, pos_inicial=pos_mutada)
                clones.append(clon)

        if len(clones) > clones_por_ciclo:
            clones = clones[:clones_por_ciclo]

        for clon in clones:
            clon.evaluar(
                df_nodos,
                matriz_costos,
                num_rutas=num_rutas,
                budget_tiempo=budget_tiempo,
                max_n_categoria=max_n_categoria,
                start_time=start_time,
                aplicar_reinsercion=aplicar_reinsercion
            )
            memoria.actualizar(clon.posicion, clon.itinerario, clon.fitness)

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
        n_reemplazo = int(num_anticuerpos * tasa_reemplazo_d)
        if n_reemplazo > 0 and len(sobrevivientes) == num_anticuerpos:
            calcular_afinidades_poblacion(sobrevivientes)
            sobrevivientes.sort(key=lambda ab: ab.afinidad, reverse=True)

            elite = sobrevivientes[:-n_reemplazo]
            nuevos = []
            for _ in range(n_reemplazo):
                nuevo_pos = np.random.uniform(0.0, 1.0, size=dimension)
                nuevo_ab = Anticuerpo(dimension=dimension, pos_inicial=nuevo_pos)
                nuevo_ab.evaluar(
                    df_nodos,
                    matriz_costos,
                    num_rutas=num_rutas,
                    budget_tiempo=budget_tiempo,
                    max_n_categoria=max_n_categoria,
                    start_time=start_time,
                    aplicar_reinsercion=aplicar_reinsercion
                )
                memoria.actualizar(nuevo_ab.posicion, nuevo_ab.itinerario, nuevo_ab.fitness)
                nuevos.append(nuevo_ab)

            poblacion = elite + nuevos
        else:
            poblacion = sobrevivientes

    # 3. Formatear las soluciones de la Memoria de Pareto al esquema JSON de la API
    return formatear_soluciones_api(
        memoria.itinerarios,
        memoria.fitness,
        df_nodos,
        matriz_costos,
        poi_mapping,
        start_time
    )

