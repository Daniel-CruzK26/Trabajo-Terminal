def calcular_fitness_individuo(individuo, df, matriz_distancias):
    """
    Calcula el fitness de un individuo evaluando sus dos objetivos.
    Retorna una tupla o vector (profit_total, costo_total).
    
    - Profit (Maximizar): Suma del profit de todos los nodos visitados en el itinerario.
    - Costo (Minimizar): Suma de la distancia total recorrida en todas las rutas del itinerario
      (incluyendo salidas y retornos al depósito).
    """
    profits = df['PROFIT'].values
    
    profit_total = 0.0
    costo_total = 0.0
    
    for ruta in individuo:
        # Si la ruta está vacía para este día, se omite
        if not ruta:
            continue
            
        nodo_actual = 0  # Punto de partida (depósito)
        
        for nodo in ruta:
            # 1. Acumular el profit del nodo visitado
            profit_total += profits[nodo]
            
            # 2. Acumular costo (obtener distancia desde la matriz superior)
            distancia = matriz_distancias[min(nodo_actual, nodo)][max(nodo_actual, nodo)]
            costo_total += distancia
            
            nodo_actual = nodo
            
        # Sumar el costo de retorno al depósito al finalizar la ruta
        distancia_retorno = matriz_distancias[min(nodo_actual, 0)][max(nodo_actual, 0)]
        costo_total += distancia_retorno
        
    return (profit_total, costo_total)

def evaluar_poblacion(poblacion, df, matriz_distancias):
    """
    Evalúa a todos los individuos de la población.
    Retorna una lista de tuplas/vectores, donde el índice corresponde al individuo.
    """
    fitness_poblacion = []
    for individuo in poblacion:
        fitness = calcular_fitness_individuo(individuo, df, matriz_distancias)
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
