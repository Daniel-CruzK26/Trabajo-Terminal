import numpy as np
from evaluacion import obtener_franja_horaria
from operadores import re_insercion_heuristica


def decodificar_posicion(
    posicion,
    df,
    matriz_distancias,
    num_rutas,
    budget_tiempo,
    max_n_categoria,
    start_time=480,
    factor_presupuesto=None,
    aplicar_reinsercion=True
):
    """
    Decodificador determinista para MOPSO y MO-CLONALG
    (Priority-Based Random Keys Decoder con Control de Amplitud de Frente).

    Transforma un vector continuo de posición en [0, 1]^D en un itinerario discreto factible
    respetando exactamente las mismas restricciones que el Algoritmo Genético (NSGA-II) en la API:
    - Hora de inicio de jornada (start_time, p. ej. 480 = 08:00 AM).
    - Presupuesto diario de tiempo por ruta (budget_tiempo / t_max, incluyendo traslados con tráfico,
      tiempos de espera, duración de servicio y retorno final al hotel/depósito en el nodo 0).
    - Ventanas de tiempo [OPENED, CLOSED] de cada POI en minutos desde medianoche.
    - Factor de tráfico dependiente del tiempo (4 franjas horarias).
    - Máximo 'max_n_categoria' nodos de la misma categoría por día/ruta.
    - Nodos únicos a través de todo el itinerario (sin repetir entre días).
    """
    categorias = df['Category'].values
    opened = df['OPENED'].values
    closed = df['CLOSED'].values
    servicio = df['SERVICE'].values

    n_pois = len(df) - 1
    pos = np.asarray(posicion, dtype=float)

    # Detección automática de dimensión extendida (N-1 prioridades de POIs + 1 factor de presupuesto)
    if len(pos) == n_pois + 1:
        pois_prioridad = pos[:-1]
        if factor_presupuesto is None:
            # Mapeo de [0.0, 1.0] a [0.15, 1.0] para cubrir desde recorridos ligeros hasta jornada completa
            factor_presupuesto = 0.15 + 0.85 * float(pos[-1])
    elif len(pos) == n_pois:
        pois_prioridad = pos
        if factor_presupuesto is None:
            factor_presupuesto = 1.0
    else:
        raise ValueError(
            f"La posición tiene dimensión {len(pos)}, pero se esperaban {n_pois} o {n_pois + 1} componentes."
        )

    factor_presupuesto = float(np.clip(factor_presupuesto, 0.15, 1.0))
    budget_efectivo = float(budget_tiempo) * factor_presupuesto
    tiempo_limite_dia = float(start_time) + budget_efectivo

    # 1. Ordenar los POIs candidatos (índices 1 a N-1) de mayor a menor prioridad continua
    nodos_candidatos = list(range(1, len(df)))
    indices_ordenados = np.argsort(-pois_prioridad)
    nodos_priorizados = [nodos_candidatos[idx] for idx in indices_ordenados]

    # 2. Construcción multi-ruta factible
    individuo = []
    nodos_visitados = set()

    for _ in range(num_rutas):
        ruta = []
        tiempo_actual = float(start_time)
        nodo_actual = 0  # Cada día inicia en el Hotel/Depósito (índice 0)
        categorias_en_ruta = {}

        for candidato in nodos_priorizados:
            if candidato in nodos_visitados:
                continue

            # a) Verificar límite por categoría en la ruta actual
            cat_candidato = categorias[candidato]
            if categorias_en_ruta.get(cat_candidato, 0) >= max_n_categoria:
                continue

            # b) Consultar franja horaria y tiempo de traslado con tráfico
            franja = obtener_franja_horaria(tiempo_actual)
            dist = matriz_distancias[nodo_actual][candidato][franja]
            tiempo_llegada = tiempo_actual + dist

            # c) Verificar ventana de cierre del POI
            if tiempo_llegada > closed[candidato]:
                continue

            # d) Calcular inicio y fin de servicio (esperando si llega antes de OPENED)
            tiempo_inicio_servicio = max(tiempo_llegada, opened[candidato])
            nuevo_tiempo = tiempo_inicio_servicio + servicio[candidato]

            # e) Verificar retorno al hotel (nodo 0) dentro del presupuesto efectivo del día
            franja_retorno = obtener_franja_horaria(nuevo_tiempo)
            dist_retorno = matriz_distancias[candidato][0][franja_retorno]
            if (nuevo_tiempo + dist_retorno) > tiempo_limite_dia:
                continue

            # Se acepta el POI en la ruta del día
            ruta.append(candidato)
            nodos_visitados.add(candidato)
            categorias_en_ruta[cat_candidato] = categorias_en_ruta.get(cat_candidato, 0) + 1

            tiempo_actual = nuevo_tiempo
            nodo_actual = candidato

        individuo.append(ruta)

    # 3. Re-inserción heurística respetando start_time y el budget_efectivo de la partícula/anticuerpo
    if aplicar_reinsercion:
        individuo = re_insercion_heuristica(
            individuo, df, matriz_distancias, max_n_categoria, budget_efectivo, start_time
        )

    return individuo


def decodificar_enjambre(
    posiciones,
    df,
    matriz_distancias,
    num_rutas,
    budget_tiempo,
    max_n_categoria,
    start_time=480,
    aplicar_reinsercion=True
):
    """
    Decodifica una colección de posiciones continuas a una lista de itinerarios discretos factibles.
    """
    poblacion = []
    for pos in posiciones:
        ind = decodificar_posicion(
            pos,
            df,
            matriz_distancias,
            num_rutas,
            budget_tiempo,
            max_n_categoria,
            start_time=start_time,
            aplicar_reinsercion=aplicar_reinsercion
        )
        poblacion.append(ind)
    return poblacion

