import random
from evaluacion import obtener_franja_horaria

def seleccion_torneo(poblacion, frente_de_individuo, crowding_distances):
    """
    Selecciona un individuo mediante torneo de tamaño k=2.
    El ganador es el individuo en el frente de Pareto más bajo (mejor nivel).
    En caso de empate en el frente, gana el que tenga la MAYOR Crowding Distance (más aislado).
    """
    c1, c2 = random.sample(range(len(poblacion)), 2)
    f1 = frente_de_individuo[c1]
    f2 = frente_de_individuo[c2]
    
    if f1 < f2:
        return poblacion[c1]
    elif f2 < f1:
        return poblacion[c2]
    else:
        # Empate de Frente: Desempate por Crowding Distance
        d1 = crowding_distances.get(c1, 0.0)
        d2 = crowding_distances.get(c2, 0.0)
        
        if d1 > d2:
            return poblacion[c1]
        elif d2 > d1:
            return poblacion[c2]
        else:
            return poblacion[random.choice([c1, c2])]

def cruza_rutas(padre1, padre2):
    """
    Operador de cruce Route-Based Crossover (RBX).
    Intercambia una ruta completa aleatoria entre los padres y elimina los nodos duplicados resultantes
    en las demás rutas de forma lineal O(N).
    Preserva los bloques de construcción y la validez nativa de la ruta donada.
    """
    num_rutas = len(padre1)
    
    # --- Generación de Hijo 1 ---
    hijo1 = [list(ruta) for ruta in padre1]  # deepcopy
    r1_h1 = random.randint(0, num_rutas - 1) # ruta objetivo a cambiar en hijo 1
    r2_p2 = random.randint(0, num_rutas - 1) # ruta a heredar íntegra del padre 2
    
    # 1. Inyectar ruta cerrada
    hijo1[r1_h1] = list(padre2[r2_p2])
    nodos_inyectados_h1 = set(padre2[r2_p2])
    
    # 2. Purgador logarítmico para exclusividad global de locaciones
    for i in range(num_rutas):
        if i == r1_h1:
            continue
        # Reescribimos ruta omitiendo los repetidos
        hijo1[i] = [nodo for nodo in hijo1[i] if nodo not in nodos_inyectados_h1]
        
    # --- Generación de Hijo 2 ---
    hijo2 = [list(ruta) for ruta in padre2]
    r1_h2 = random.randint(0, num_rutas - 1)
    r2_p1 = random.randint(0, num_rutas - 1)
    
    hijo2[r1_h2] = list(padre1[r2_p1])
    nodos_inyectados_h2 = set(padre1[r2_p1])
    
    for i in range(num_rutas):
        if i == r1_h2:
            continue
        hijo2[i] = [nodo for nodo in hijo2[i] if nodo not in nodos_inyectados_h2]
        
    return hijo1, hijo2

def es_ruta_valida(ruta, opened, closed, servicio, matriz_distancias, budget_tiempo, start_time=480):
    """
    Simula el recorrido de una ruta desde start_time para probar que
    cumpla en su totalidad las ventanas de tiempo y regrese al depósito (0)
    sin violar el budget de tiempo disponible.
    """
    tiempo_actual = float(start_time)
    nodo_actual = 0
    
    for nodo in ruta:
        franja = obtener_franja_horaria(tiempo_actual)
        dist = matriz_distancias[nodo_actual][nodo][franja]
        tiempo_llegada = tiempo_actual + dist
        
        if tiempo_llegada > closed[nodo]:
            return False  # Violación Temporal
            
        tiempo_inicio_servicio = max(tiempo_llegada, opened[nodo])
        tiempo_actual = tiempo_inicio_servicio + servicio[nodo]
        nodo_actual = nodo
        
    # Verificar tiempo de regreso al depósito asumiendo nodo 0
    franja_retorno = obtener_franja_horaria(tiempo_actual)
    dist_retorno = matriz_distancias[nodo_actual][0][franja_retorno]
    if (tiempo_actual + dist_retorno) > (start_time + budget_tiempo):
        return False
        
    return True

def aplicar_mutacion_swap(individuo, prob_mutacion, df, matriz_distancias, budget_tiempo, start_time=480):
    """
    Realiza una mutación Intra-Ruta de tipo Swap sobre un individuo.
    Se somete al individuo a una probabilidad de mutación; si ocurre, 
    se intercambian las posiciones de 2 nodos aleatorios en cada ruta.
    Posteriormente valida que siga cumpliendo restricciones globales.
    Si incumple, revierte el swap.
    """
    if random.random() <= prob_mutacion:
        opened = df['OPENED'].values
        closed = df['CLOSED'].values
        servicio = df['SERVICE'].values
        
        # Iteramos por cada ruta "in situ"
        for ruta in individuo:
            # Requerimos al menos 2 ubicaciones para efectuar un trueque
            if len(ruta) < 2:
                continue
                
            idx1, idx2 = random.sample(range(len(ruta)), 2)
            
            # Efectuar el Swap de nodos (Swap array pointers)
            ruta[idx1], ruta[idx2] = ruta[idx2], ruta[idx1]
            
            # Validamos restricciones universales
            if not es_ruta_valida(ruta, opened, closed, servicio, matriz_distancias, budget_tiempo, start_time):
                # Deshacer / Revertir swap si los tiempos se corrompieron
                ruta[idx1], ruta[idx2] = ruta[idx2], ruta[idx1]
                
    return individuo

def re_insercion_heuristica(individuo, df, matriz_distancias, max_n_categoria, budget_tiempo, start_time=480):
    """
    Toma un individuo descuidado o encogido y le reinyecta los nodos de mayor ganancia 
    disponibles en la ciudad en los huecos sobrantes, cuidando no corromper la genética estructural.
    """
    categorias = df['Category'].values
    opened = df['OPENED'].values
    closed = df['CLOSED'].values
    servicio = df['SERVICE'].values
    profits = df['PROFIT'].values
    
    # 1. Armar el inventario de recursos humanos disponibles
    nodos_visitados = set(nodo for ruta in individuo for nodo in ruta)
    nodos_disponibles = [n for n in range(1, len(df)) if n not in nodos_visitados]
    
    # 2. Greedy Tactic: Ordenar descendentemente por Profit puro para llenar con la flor y nata
    nodos_disponibles.sort(key=lambda x: profits[x], reverse=True)
    
    for nodo_candidato in nodos_disponibles:
        cat_nodo = categorias[nodo_candidato]
        
        # Barajamos rutas para repartir inserciones homogeneamente y no atiborrar Día 1 siempre
        indices_rutas = list(range(len(individuo)))
        random.shuffle(indices_rutas)
        
        fue_insertado = False
        
        for r_idx in indices_rutas:
            ruta_act = individuo[r_idx]
            
            # Chequeo Express de Categoría
            contador_categoria = sum(1 for n in ruta_act if categorias[n] == cat_nodo)
            if contador_categoria >= max_n_categoria:
                continue # Rechazado lógicamente por saturación del theme park
                
            # Probar huecos de colocación sin favorecer solo empujar a lo último
            # Así los nodos con ventanas pequeñas caben si se inyectan a la mitad
            posiciones = list(range(len(ruta_act) + 1))
            random.shuffle(posiciones)
            
            for pos in posiciones:
                ruta_act.insert(pos, nodo_candidato)
                
                if es_ruta_valida(ruta_act, opened, closed, servicio, matriz_distancias, budget_tiempo, start_time):
                    fue_insertado = True
                    break # El nodo cabió perfectamente, abortar for de lugares
                else:
                    ruta_act.pop(pos) # Fracasó la prueba temporal, retroceder array
                    
            if fue_insertado:
                break # Pudo instalarse en una ruta del día, ya es inutil iterar por otros días
                
    return individuo
