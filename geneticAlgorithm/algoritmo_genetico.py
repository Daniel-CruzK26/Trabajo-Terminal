import pandas as pd
import numpy as np
import random

from matriz_distancias import calcular_matriz_distancias
from geneticAlgorithm.evaluacion import evaluar_poblacion, clasificar_frentes_pareto, calcular_crowding_distance, obtener_franja_horaria
from graficas_aptitud import graficar_evolucion
from geneticAlgorithm.operadores import seleccion_torneo, cruza_rutas, aplicar_mutacion_swap, re_insercion_heuristica


def generar_poblacion_inicial(num_individuos, num_rutas, budget_tiempo, max_n_categoria, df, matriz_distancias):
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
            tiempo_actual = 0.0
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
                    if (nuevo_tiempo + dist_retorno) > budget_tiempo:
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

def ejecutar_nsga_ii(semilla, df_nodos, matriz_costos, num_individuos=80, num_rutas=3, budget_tiempo=850, max_n_categoria=3, prob_mutacion=0.2, num_generaciones=80, verbose=False):
    """
    Ejecuta una corrida completa del algoritmo NSGA-II basándose en una semilla dada.
    Retorna la lista de valores fitness (Profit, Costo) pertenecientes al Frente de Pareto de Nivel 1.
    """
    if semilla is not None:
        random.seed(semilla)
    
    if verbose:
        print("Iniciando la generación de población inicial...")
        
    poblacion_inicial = generar_poblacion_inicial(
        num_individuos, num_rutas, budget_tiempo, max_n_categoria, df_nodos, matriz_costos
    )
    
    if verbose:
        print(f"Población inicial generada: {len(poblacion_inicial)} individuos.")
        print("\nIniciando Ciclo Evolutivo NSGA-II...")
        
    historial_graficas = {}
    
    for gen in range(1, num_generaciones + 1):
        if verbose:
            print(f"-> Procesando Generación {gen}/{num_generaciones}...")
            
        fitness_actual = evaluar_poblacion(poblacion_inicial, df_nodos, matriz_costos)
        frentes_actual = clasificar_frentes_pareto(fitness_actual)
        
        frente_de_individuo = {}
        crowding_distances = {}
        for num_frente, frente in enumerate(frentes_actual):
            for idx in frente:
                frente_de_individuo[idx] = num_frente
            distancias_frente = calcular_crowding_distance(frente, fitness_actual)
            crowding_distances.update(distancias_frente)
                
        nueva_poblacion = []
        
        while len(nueva_poblacion) < num_individuos:
            padre1 = seleccion_torneo(poblacion_inicial, frente_de_individuo, crowding_distances)
            padre2 = seleccion_torneo(poblacion_inicial, frente_de_individuo, crowding_distances)
            
            hijo1, hijo2 = cruza_rutas(padre1, padre2)
            
            hijo1 = re_insercion_heuristica(hijo1, df_nodos, matriz_costos, max_n_categoria, budget_tiempo)
            hijo2 = re_insercion_heuristica(hijo2, df_nodos, matriz_costos, max_n_categoria, budget_tiempo)
            
            hijo1 = aplicar_mutacion_swap(hijo1, prob_mutacion, df_nodos, matriz_costos, budget_tiempo)
            hijo2 = aplicar_mutacion_swap(hijo2, prob_mutacion, df_nodos, matriz_costos, budget_tiempo)
            
            nueva_poblacion.append(hijo1)
            if len(nueva_poblacion) < num_individuos:
                nueva_poblacion.append(hijo2)
                
        poblacion_combinada = poblacion_inicial + nueva_poblacion
        fitness_combinado = evaluar_poblacion(poblacion_combinada, df_nodos, matriz_costos)
        frentes_combinados = clasificar_frentes_pareto(fitness_combinado)
        
        sobrevivientes = []
        
        for frente in frentes_combinados:
            if len(sobrevivientes) + len(frente) <= num_individuos:
                for idx in frente:
                    sobrevivientes.append(poblacion_combinada[idx])
            else:
                faltantes = num_individuos - len(sobrevivientes)
                distancias_frente_truncado = calcular_crowding_distance(frente, fitness_combinado)
                frente_ordenado = sorted(frente, key=lambda idx: distancias_frente_truncado[idx], reverse=True)
                
                seleccionados = frente_ordenado[:faltantes]
                for idx in seleccionados:
                    sobrevivientes.append(poblacion_combinada[idx])
                break
                
        poblacion_inicial = sobrevivientes
        
        if verbose and gen % 15 == 0:
            fit_final_gen = evaluar_poblacion(poblacion_inicial, df_nodos, matriz_costos)
            frentes_final_gen = clasificar_frentes_pareto(fit_final_gen)
            historial_graficas[gen] = (fit_final_gen, frentes_final_gen)
            
    if verbose:
        print(f"\nEvolución completada. Evaluando a la Generación Final Suprema...")
        
    fitness_final = evaluar_poblacion(poblacion_inicial, df_nodos, matriz_costos)
    frentes_finales = clasificar_frentes_pareto(fitness_final)
    
    if verbose:
        print("\n--- MEJORES INDIVIDUOS (FRENTE 1) LUEGO DE LA EVOLUCIÓN ---")
        for idx_ganador in frentes_finales[0][:5]:
            fit = np.round(fitness_final[idx_ganador], 2)
            print(f" -> Aptitud: (Profit: {fit[0]}, Costo: {fit[1]})")
        print("\nGenerando panel gráfico evolutivo 2x2...")
        graficar_evolucion(historial_graficas)
        
    # Extraer las tuplas reales (profit, costo) del frente 1
    frente_1_soluciones = [fitness_final[idx] for idx in frentes_finales[0]]
    
    # Des-duplicar por si quedaron idénticas (evita redundancias en el Reference Front)
    frente_1_soluciones = list(set(frente_1_soluciones))
    
    return frente_1_soluciones


if __name__ == "__main__":
    # Ejecución aislada para visualizar un recorrido completo
    archivo_csv = "data/rc100.csv"
    df_nodos = pd.read_csv(archivo_csv)
    matriz_costos = calcular_matriz_distancias(archivo_csv)
    
    ejecutar_nsga_ii(semilla=42, df_nodos=df_nodos, matriz_costos=matriz_costos, verbose=True)



