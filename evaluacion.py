def obtener_franja_horaria(tiempo_minutos):
    """
    Dada la hora actual de simulación (en minutos desde la medianoche), retorna el ID de la franja horaria:
    
    Franjas (basadas en minutos del día):
    0: Madrugada (0-419 y 1260-1439) [21:00 - 6:59]
    1: Pico Matutino (420-599)       [7:00 - 9:59]
    2: Mediodía (600-1019)           [10:00 - 16:59]
    3: Pico Nocturno (1020-1259)     [17:00 - 20:59]
    """
    minuto_del_dia = int(tiempo_minutos) % 1440
    
    if 420 <= minuto_del_dia <= 599:
        return 1
    elif 600 <= minuto_del_dia <= 1019:
        return 2
    elif 1020 <= minuto_del_dia <= 1259:
        return 3
    else:
        return 0

def calcular_fitness_individuo(individuo, df, matriz_distancias, start_time=480):
    """
    Calcula el fitness de un individuo evaluando sus dos objetivos.
    Retorna una tupla o vector (profit_total, costo_total).
    
    - Profit (Maximizar): Suma del profit de todos los nodos visitados en el itinerario.
    - Costo (Minimizar): Suma de la distancia total recorrida (o tiempo total) sometida a los pesos de TDVRP.
    """
    profits = df['PROFIT'].values
    opened = df['OPENED'].values
    servicio = df['SERVICE'].values
    
    profit_total = 0.0
    costo_total = 0.0
    
    for ruta in individuo:
        # Si la ruta está vacía para este día, se omite
        if not ruta:
            continue
            
        tiempo_actual = float(start_time)
        nodo_actual = 0  # Punto de partida (depósito)
        
        for nodo in ruta:
            # 1. Acumular el profit del nodo visitado
            profit_total += profits[nodo]
            
            # 2. Obtener franja horaria de SALIDA del nodo_actual
            franja = obtener_franja_horaria(tiempo_actual)
            
            # 3. Extraer distancia/tiempo 3D y sumar el costo a la métrica
            distancia = matriz_distancias[nodo_actual][nodo][franja]
            costo_total += distancia
            
            # 4. Actualizar tiempo real para el viajero (simulador)
            tiempo_llegada = tiempo_actual + distancia
            tiempo_inicio_servicio = max(tiempo_llegada, opened[nodo])
            tiempo_actual = tiempo_inicio_servicio + servicio[nodo]
            
            nodo_actual = nodo
            
        # Sumar el costo de retorno al depósito finalizando la ruta
        franja_retorno = obtener_franja_horaria(tiempo_actual)
        distancia_retorno = matriz_distancias[nodo_actual][0][franja_retorno]
        costo_total += distancia_retorno
        
    return (profit_total, costo_total)

def evaluar_poblacion(poblacion, df, matriz_distancias, start_time=480):
    """
    Evalúa a todos los individuos de la población.
    Retorna una lista de tuplas/vectores, donde el índice corresponde al individuo.
    """
    fitness_poblacion = []
    for individuo in poblacion:
        fitness = calcular_fitness_individuo(individuo, df, matriz_distancias, start_time)
        fitness_poblacion.append(fitness)
        
    return fitness_poblacion

def clasificar_frentes_pareto(fitness_poblacion):
    """
    Algoritmo de clasificación de Frentes de Pareto basado en NSGA-II (Non-dominated Sorting).
    Se comparan los individuos según su dominancia. 
    
    Un individuo A domina a B si:
    - A no es peor que B en todos los objetivos.
    - A es estrictamente mejor que B en al menos un objetivo.
    (En este caso: Maximizar Profit, Minimizar Costo)
    
    Retorna una lista de frentes. Cada frente es una lista de los índices de los individuos de la población.
    """
    n_individuos = len(fitness_poblacion)
    
    contador_dominacion = [0] * n_individuos  # Cuántos individuos dominan al individuo i
    soluciones_dominadas = [[] for _ in range(n_individuos)]  # Lista de individuos a los que i domina
    
    frentes = [[]]  # El índice 0 albergará inicialmente el Frente 1
    
    for p in range(n_individuos):
        profit_p, costo_p = fitness_poblacion[p]
        
        for q in range(n_individuos):
            if p == q:
                continue
                
            profit_q, costo_q = fitness_poblacion[q]
            
            # Condición para que p domine a q (Maximizar Profit, Minimizar Costo)
            p_domina_q = (profit_p >= profit_q and costo_p <= costo_q) and (profit_p > profit_q or costo_p < costo_q)
            
            # Condición para que q domine a p
            q_domina_p = (profit_q >= profit_p and costo_q <= costo_p) and (profit_q > profit_p or costo_q < costo_p)
            
            if p_domina_q:
                soluciones_dominadas[p].append(q)
            elif q_domina_p:
                contador_dominacion[p] += 1
                
        # Si nadie domina a p, pertenece al Frente 1 (índice 0)
        if contador_dominacion[p] == 0:
            frentes[0].append(p)
            
    # Calcular los frentes subsecuentes
    i = 0
    while len(frentes[i]) > 0:
        siguiente_frente = []
        for p in frentes[i]:
            for q in soluciones_dominadas[p]:
                contador_dominacion[q] -= 1
                # Si una vez removida la influencia del frente actual, el individuo ya no es dominado, sube al siguiente frente
                if contador_dominacion[q] == 0:
                    siguiente_frente.append(q)
                    
        frentes.append(siguiente_frente)
        i += 1
        
    return frentes[:-1]  # Omitimos el último agregado que siempre será una lista vacía

def calcular_crowding_distance(frente, fitness):
    """
    Calcula la distancia de aglomeramiento (Crowding Distance) para un subconjunto de individuos
    pertenecientes a un mismo frente de Pareto.
    Un valor mayor indica que el individuo está en una zona menos poblada (más aislado).
    """
    distancias = {idx: 0.0 for idx in frente}
    num_individuos = len(frente)
    
    # Casos triviales: si hay 2 o menos individuos, se les da distancia infinita por ser los extremos
    if num_individuos <= 2:
        for idx in frente:
            distancias[idx] = float('inf')
        return distancias
        
    num_objetivos = len(fitness[0]) # En nuestro caso: 2 (profit, costo)
    
    for obj_idx in range(num_objetivos):
        # 1. Ordenar el frente según el objetivo actual
        frente_ordenado = sorted(frente, key=lambda idx: fitness[idx][obj_idx])
        
        # 2. Asignar infinito a los individuos de los bordes para siempre conservarlos
        distancias[frente_ordenado[0]] = float('inf')
        distancias[frente_ordenado[-1]] = float('inf')
        
        # 3. Extraer el delta o rango total de este objetivo
        min_obj = fitness[frente_ordenado[0]][obj_idx]
        max_obj = fitness[frente_ordenado[-1]][obj_idx]
        rango = max_obj - min_obj
        
        # Prevenir división por cero si todos tienen el mismo score en este objetivo
        if rango == 0:
            continue
            
        # 4. Calcular la distancia promedio para los individuos interiores
        for i in range(1, num_individuos - 1):
            dist_prev = fitness[frente_ordenado[i-1]][obj_idx]
            dist_next = fitness[frente_ordenado[i+1]][obj_idx]
            
            distancias[frente_ordenado[i]] += (dist_next - dist_prev) / rango
            
    return distancias
