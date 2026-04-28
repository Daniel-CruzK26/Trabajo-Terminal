import pandas as pd
import numpy as np
import random
import json

from matriz_distancias import calcular_matriz_distancias
from evaluacion import evaluar_poblacion, clasificar_frentes_pareto, calcular_crowding_distance, obtener_franja_horaria
from graficas_aptitud import graficar_evolucion
from operadores import seleccion_torneo, cruza_rutas, aplicar_mutacion_swap, re_insercion_heuristica
from graficas_itinerario import graficar_itinerario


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

if __name__ == "__main__":
    # Semilla de aleatoriedad para reproducibilidad de experimentos
    random.seed(33)
    
    # Ruta al archivo de datos
    archivo_csv = "data/rc100.csv"
    
    # 1. Calcular la matriz de distancias (pre-procesamiento)
    matriz_costos = calcular_matriz_distancias(archivo_csv)
    df_nodos = pd.read_csv(archivo_csv)
    
    # 2. Parámetros para generar la población inicial
    num_individuos = 80     # Tamaño de la población
    num_rutas = 3          # Días del itinerario turístico
    budget_tiempo = 850    # Presupuesto de tiempo total por ruta (incluyendo servicio y retornos)
    max_n_categoria = 3    # Máximo número de nodos de una misma categoría por día
    prob_mutacion = 0.20   # Probabilidad de mutar (20%)
    num_generaciones = 80  # Número de generaciones del bucle NSGA-II
    
    print("Iniciando la generación de población inicial...")
    poblacion_inicial = generar_poblacion_inicial(
        num_individuos, 
        num_rutas, 
        budget_tiempo, 
        max_n_categoria, 
        df_nodos, 
        matriz_costos
    )
    print(f"Población inicial generada: {len(poblacion_inicial)} individuos.")
    
    # 3. Evolución Generacional (NSGA-II)
    print("\nIniciando Ciclo Evolutivo NSGA-II...")
    historial_graficas = {}
    
    for gen in range(1, num_generaciones + 1):
        print(f"-> Procesando Generación {gen}/{num_generaciones}...")
        
        # 3.1 Evaluar población principal actual
        fitness_actual = evaluar_poblacion(poblacion_inicial, df_nodos, matriz_costos)
        frentes_actual = clasificar_frentes_pareto(fitness_actual)
        
        # 3.2 Pre-calcular mapa de consulta rápida de frentes y de Crowding Distances
        frente_de_individuo = {}
        crowding_distances = {}
        for num_frente, frente in enumerate(frentes_actual):
            for idx in frente:
                frente_de_individuo[idx] = num_frente
            
            # Calculamos aislamiento geométrico para el torneo
            distancias_frente = calcular_crowding_distance(frente, fitness_actual)
            crowding_distances.update(distancias_frente)
                
        # 3.3 Creación de una Generación de Descendientes (Pool Mating)
        nueva_poblacion = []
        
        while len(nueva_poblacion) < num_individuos:
            # Dos torneos independientes
            padre1 = seleccion_torneo(poblacion_inicial, frente_de_individuo, crowding_distances)
            padre2 = seleccion_torneo(poblacion_inicial, frente_de_individuo, crowding_distances)
            
            # Cruza dependiente de rutas
            hijo1, hijo2 = cruza_rutas(padre1, padre2)
            
            # Re-inserción Heurística (Engordador)
            hijo1 = re_insercion_heuristica(hijo1, df_nodos, matriz_costos, max_n_categoria, budget_tiempo)
            hijo2 = re_insercion_heuristica(hijo2, df_nodos, matriz_costos, max_n_categoria, budget_tiempo)
            
            # Mutación Intra-ruta (Swap)
            hijo1 = aplicar_mutacion_swap(hijo1, prob_mutacion, df_nodos, matriz_costos, budget_tiempo)
            hijo2 = aplicar_mutacion_swap(hijo2, prob_mutacion, df_nodos, matriz_costos, budget_tiempo)
            
            nueva_poblacion.append(hijo1)
            if len(nueva_poblacion) < num_individuos:
                nueva_poblacion.append(hijo2)
                
        # 3.4 ELITISMO: Fusión y Selección Ambiental
        # Formar población combinada G + G' (Padres e Hijos juntos) de Tamaño 2N
        poblacion_combinada = poblacion_inicial + nueva_poblacion
        fitness_combinado = evaluar_poblacion(poblacion_combinada, df_nodos, matriz_costos)
        
        # Evaluar frentes en la piscina combinada
        frentes_combinados = clasificar_frentes_pareto(fitness_combinado)
        
        # Elegir N sobrevivientes basados puramente en su nivel de frente
        sobrevivientes = []
        
        for frente in frentes_combinados:
            if len(sobrevivientes) + len(frente) <= num_individuos:
                # Hay cupo para que el Frente íntegro pase a la siguiente generación
                for idx in frente:
                    sobrevivientes.append(poblacion_combinada[idx])
            else:
                # El Frente rebasa los cupos disponibles: seleccionar a los más aislados
                faltantes = num_individuos - len(sobrevivientes)
                
                # Calculamos crowding distance en el pool actual `fitness_combinado`
                distancias_frente_truncado = calcular_crowding_distance(frente, fitness_combinado)
                
                # Ordenamos a los individuos de este frente descendentemente según su distancia (mayor distancia = más asilado)
                frente_ordenado = sorted(frente, key=lambda idx: distancias_frente_truncado[idx], reverse=True)
                
                seleccionados = frente_ordenado[:faltantes]
                for idx in seleccionados:
                    sobrevivientes.append(poblacion_combinada[idx])
                break # Cupo lleno
                
        # Reemplazar vieja población con the Surviving Elites
        poblacion_inicial = sobrevivientes
        
        # Almacenar métricas al lograr saltos divisibles definidos (Generaciones 5, 10, 15, 20...)
        if gen % 15 == 0:
            fit_final_gen = evaluar_poblacion(poblacion_inicial, df_nodos, matriz_costos)
            frentes_final_gen = clasificar_frentes_pareto(fit_final_gen)
            historial_graficas[gen] = (fit_final_gen, frentes_final_gen)
            
    # 4. Resultados Analíticos
    print(f"\nEvolución completada. Evaluando a la Generación Final Suprema...")
    
    fitness_final = evaluar_poblacion(poblacion_inicial, df_nodos, matriz_costos)
    frentes_finales = clasificar_frentes_pareto(fitness_final)
    
    # Imprimir por curiosidad al Frente Pareto Nivel 1 de la generación #20
    print("\n--- MEJORES INDIVIDUOS (FRENTE 1) LUEGO DE LA EVOLUCIÓN ---")
    import os
    os.makedirs('Figures', exist_ok=True)
    for i, idx_ganador in enumerate(frentes_finales[0][:5]):  # Imprimimos de muestra los top 5
        fit = np.round(fitness_final[idx_ganador], 2)
        individuo = poblacion_inicial[idx_ganador]
        print(f" -> Individuo {i+1}: Aptitud: (Profit: {fit[0]}, Costo: {fit[1]})")
        print(f"    Rutas: {individuo}")
        
        # Generar gráfica de itinerario
        nombre_archivo = f"Figures/itinerario_frente1_{i+1}.png"
        graficar_itinerario(individuo, df_nodos, nombre_archivo)
        print(f"    Gráfica guardada en: {nombre_archivo}")
        
    # Guardar todos los individuos del frente 1 en un JSON
    print("\nGuardando todos los itinerarios del Frente 1 en un archivo JSON...")
    datos_frente1 = {}
    for i, idx_ganador in enumerate(frentes_finales[0]):
        fit = np.round(fitness_final[idx_ganador], 2)
        individuo = poblacion_inicial[idx_ganador]
        datos_frente1[f"Individuo_{i+1}"] = {
            "Profit": float(fit[0]),
            "Costo": float(fit[1]),
            "Rutas": individuo
        }
    
    ruta_json = "data/itinerarios_frente1.json"
    with open(ruta_json, 'w', encoding='utf-8') as f:
        json.dump(datos_frente1, f, indent=4, ensure_ascii=False)
    print(f"    Archivo guardado exitosamente en: {ruta_json}")

    print("\nGenerando panel gráfico evolutivo 2x2...")
    graficar_evolucion(historial_graficas)



