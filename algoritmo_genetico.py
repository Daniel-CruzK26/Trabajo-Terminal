import pandas as pd
import numpy as np
import random
import json

from evaluacion import evaluar_poblacion, clasificar_frentes_pareto, calcular_crowding_distance, obtener_franja_horaria
from operadores import seleccion_torneo, cruza_rutas, aplicar_mutacion_swap, re_insercion_heuristica


def generar_poblacion_inicial(num_individuos, num_rutas, budget_tiempo, max_n_categoria, df, matriz_distancias, start_time=480):
    """
    Genera la población inicial del algoritmo genético respetando las siguientes restricciones:
    - Budget de tiempo por ruta.
    - Ventanas de tiempo (OPENED, CLOSED).
    - Máximo 'n' nodos de la misma categoría por ruta.
    - Nodos únicos a través y entre todas las rutas del itinerario (sin repetir).
    """
    poblacion = []
    
    # Extracción de columnas a arreglos para consultas rápidas
    categorias = df['Category'].values
    opened = df['OPENED'].values
    closed = df['CLOSED'].values
    servicio = df['SERVICE'].values
    
    # El nodo 0 suele ser el depósito, los nodos a visitar van del 1 en adelante
    n_nodos_total = len(df)
    nodos_disponibles_global = list(range(1, n_nodos_total))

    for _ in range(num_individuos):
        individuo = []
        nodos_visitados_individuo = set()
        
        for r in range(num_rutas):
            ruta = []
            tiempo_actual = float(start_time)
            nodo_actual = 0  # Suponiendo que cada día/ruta inicia desde el depósito (nodo 0)
            categorias_en_ruta = {}
            
            while True:
                # Identificar candidatos válidos que no se hayan visitado en todo el individuo
                candidatos = [n for n in nodos_disponibles_global if n not in nodos_visitados_individuo]
                
                # Si no hay candidatos, no podemos agregar más a esta ruta
                if not candidatos:
                    break
                
                # Probar nodos en orden aleatorio
                random.shuffle(candidatos)
                nodo_agregado = False
                
                for candidato in candidatos:
                    # 1. Verificar límite de categoría
                    cat_candidato = categorias[candidato]
                    if categorias_en_ruta.get(cat_candidato, 0) >= max_n_categoria:
                        continue
                    
                    # Extraer distancia consultando la franja horaria correspondiente
                    franja = obtener_franja_horaria(tiempo_actual)
                    dist = matriz_distancias[nodo_actual][candidato][franja]
                    
                    # 2. Verificar presupuesto de tiempo al llegar
                    tiempo_llegada = tiempo_actual + dist
                    
                    # 3. Verificar ventana temporal de cierre
                    if tiempo_llegada > closed[candidato]:
                        continue
                    
                    # Si llegamos temprano, tenemos que esperar a que abra
                    tiempo_inicio_servicio = max(tiempo_llegada, opened[candidato])
                    
                    # Tiempo de fin de servicio del nodo
                    nuevo_tiempo = tiempo_inicio_servicio + servicio[candidato]
                    
                    # Consideración del retorno al depósito (nodo 0) en el budget de tiempo total
                    franja_retorno = obtener_franja_horaria(nuevo_tiempo)
                    dist_retorno = matriz_distancias[candidato][0][franja_retorno]
                    if (nuevo_tiempo + dist_retorno) > (start_time + budget_tiempo):
                        continue
                    
                    # Si pasa todas las verificaciones: se ACEPTA el nodo
                    ruta.append(candidato)
                    nodos_visitados_individuo.add(candidato)
                    categorias_en_ruta[cat_candidato] = categorias_en_ruta.get(cat_candidato, 0) + 1
                    
                    # Actualizar las variables de estado
                    tiempo_actual = nuevo_tiempo
                    nodo_actual = candidato
                    nodo_agregado = True
                    break # Salimos para probar un nuevo nodo aleatorio como el siguiente en la ruta
                
                # Si probamos todos y ninguno pudo ser agregado sin violar restricciones, cerramos la ruta actual
                if not nodo_agregado:
                    break
                    
            # Agregar la ruta completada al itinerario (individuo)
            individuo.append(ruta)
            
        poblacion.append(individuo)
        
    return poblacion

def ejecutar_algoritmo_genetico(pois, constraints, poblacion_size=60, num_generaciones=80, prob_mutacion=0.20, semilla=None):
    """
    Ejecuta el algoritmo genético NSGA-II con la lista de POIs y restricciones dinámicas.
    Devuelve las soluciones del Frente de Pareto en el formato JSON de salida solicitado.
    """
    if semilla is not None:
        random.seed(semilla)
        np.random.seed(semilla)

    # 1. Crear el DataFrame df a partir de pois
    # Columnas esperadas por el algoritmo genético: CUST NO., Category, XCOORD., YCOORD., OPENED, CLOSED, SERVICE, PROFIT
    from pyproj import Transformer
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32614", always_xy=True)
    
    df_data = []
    poi_mapping = {} # mapea poi_no a su nombre y servicio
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
        
    df = pd.DataFrame(df_data)
    
    # 2. Generar la matriz de costos 3D usando la nueva función
    from matriz_distancias import calcular_matriz_costos_pois
    dynamic_traffic = bool(constraints.get("dynamic_traffic", True))
    matriz_costos = calcular_matriz_costos_pois(pois, dynamic_traffic=dynamic_traffic)
    
    # 3. Extraer restricciones
    num_rutas = constraints.get("days", 3)
    start_time = constraints.get("start_time", 480)
    budget_tiempo = constraints.get("t_max", 850)
    max_n_categoria = constraints.get("max_per_category", 3)
    
    # 4. Generar población inicial
    poblacion = generar_poblacion_inicial(
        num_individuos=poblacion_size,
        num_rutas=num_rutas,
        budget_tiempo=budget_tiempo,
        max_n_categoria=max_n_categoria,
        df=df,
        matriz_distancias=matriz_costos,
        start_time=start_time
    )
    
    # 5. Ciclo evolutivo (NSGA-II)
    for gen in range(1, num_generaciones + 1):
        fitness_actual = evaluar_poblacion(poblacion, df, matriz_costos, start_time)
        frentes_actual = clasificar_frentes_pareto(fitness_actual)
        
        frente_de_individuo = {}
        crowding_distances = {}
        for num_frente, frente in enumerate(frentes_actual):
            for idx in frente:
                frente_de_individuo[idx] = num_frente
            distancias_frente = calcular_crowding_distance(frente, fitness_actual)
            crowding_distances.update(distancias_frente)
            
        nueva_poblacion = []
        while len(nueva_poblacion) < poblacion_size:
            padre1 = seleccion_torneo(poblacion, frente_de_individuo, crowding_distances)
            padre2 = seleccion_torneo(poblacion, frente_de_individuo, crowding_distances)
            
            hijo1, hijo2 = cruza_rutas(padre1, padre2)
            
            hijo1 = re_insercion_heuristica(hijo1, df, matriz_costos, max_n_categoria, budget_tiempo, start_time)
            hijo2 = re_insercion_heuristica(hijo2, df, matriz_costos, max_n_categoria, budget_tiempo, start_time)
            
            hijo1 = aplicar_mutacion_swap(hijo1, prob_mutacion, df, matriz_costos, budget_tiempo, start_time)
            hijo2 = aplicar_mutacion_swap(hijo2, prob_mutacion, df, matriz_costos, budget_tiempo, start_time)
            
            nueva_poblacion.append(hijo1)
            if len(nueva_poblacion) < poblacion_size:
                nueva_poblacion.append(hijo2)
                
        poblacion_combinada = poblacion + nueva_poblacion
        fitness_combinado = evaluar_poblacion(poblacion_combinada, df, matriz_costos, start_time)
        frentes_combinados = clasificar_frentes_pareto(fitness_combinado)
        
        sobrevivientes = []
        for frente in frentes_combinados:
            if len(sobrevivientes) + len(frente) <= poblacion_size:
                for idx in frente:
                    sobrevivientes.append(poblacion_combinada[idx])
            else:
                faltantes = poblacion_size - len(sobrevivientes)
                distancias_frente_truncado = calcular_crowding_distance(frente, fitness_combinado)
                frente_ordenado = sorted(frente, key=lambda idx: distancias_frente_truncado[idx], reverse=True)
                seleccionados = frente_ordenado[:faltantes]
                for idx in seleccionados:
                    sobrevivientes.append(poblacion_combinada[idx])
                break
        poblacion = sobrevivientes
        
    # 6. Extraer mejores soluciones (Frente 1)
    fitness_final = evaluar_poblacion(poblacion, df, matriz_costos, start_time)
    frentes_finales = clasificar_frentes_pareto(fitness_final)
    frente_1_indices = frentes_finales[0]
    
    # Eliminar duplicados en el Frente 1 (mismo profit y mismo costo)
    soluciones_unicas = []
    vistos = set()
    for idx in frente_1_indices:
        fit = fitness_final[idx]
        fit_key = (round(fit[0], 2), round(fit[1], 2))
        if fit_key not in vistos:
            vistos.add(fit_key)
            soluciones_unicas.append(idx)
            
    # Formatear el JSON de salida
    pareto_solutions = []
    
    def minutos_a_hhmm(minutos):
        m = int(minutos) % 1440
        return f"{m//60:02d}:{m%60:02d}"
        
    for i, idx in enumerate(soluciones_unicas):
        fit = fitness_final[idx]
        individuo = poblacion[idx]
        
        itinerary_schedule = []
        for d, ruta in enumerate(individuo):
            route_sequence = []
            if ruta:
                tiempo_actual = float(start_time)
                nodo_actual = 0
                
                for pos, nodo in enumerate(ruta):
                    franja = obtener_franja_horaria(tiempo_actual)
                    dist = matriz_costos[nodo_actual][nodo][franja]
                    
                    arrival_time_min = tiempo_actual + dist
                    
                    # El gen 'nodo' representa el índice de la fila en el DataFrame (0 a N-1)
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
                    
                # Calcular el tiempo de retorno al hotel (nodo 0) desde el último POI visitado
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




