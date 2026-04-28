import json
import time
from geneticAlgorithm.evaluacion import clasificar_frentes_pareto
from geneticAlgorithm.algoritmo_genetico import ejecutar_nsga_ii
from matriz_distancias import calcular_matriz_distancias
import pandas as pd
from graficas_aptitud import graficar_aptitud
import concurrent.futures
import os
from functools import partial

def worker_ejecutar(semilla, df_nodos, matriz_costos):
    """
    Función de envoltura que se ejecutará de forma aislada en un núcleo de la CPU.
    """
    print(f"-> [Worker PID {os.getpid()}] Iniciando simulación con semilla {semilla}...")
    frente = ejecutar_nsga_ii(
        semilla=semilla, 
        df_nodos=df_nodos, 
        matriz_costos=matriz_costos, 
        verbose=False
    )
    print(f"<- [Worker PID {os.getpid()}] Finalizó semilla {semilla} aportando {len(frente)} soluciones.")
    return {"semilla": semilla, "soluciones": frente}

def ejecutar_runner():
    # 30 Semillas aleatorias pre-establecidas para el Marco Experimental (Garantizan Reproducibilidad Determinista)
    semillas = [
        11, 13, 29, 31, 37, 41, 45, 47, 53, 59,
        61, 67, 71, 73, 79, 83, 89, 97, 127, 101, 
        277, 397, 463, 521, 683, 739, 881, 919, 947, 1029
    ]
    
    todas_las_soluciones = []
    
    print(f"Iniciando fase experimental: {len(semillas)} ejecuciones del Algoritmo GA")
    print("=" * 70)
    
    print("Pre-calculando Tensores de Distancia TDVRP para uso compartido...")
    archivo_csv = "data/rc100.csv"
    df_nodos = pd.read_csv(archivo_csv)
    matriz_costos = calcular_matriz_distancias(archivo_csv)
    
    start_time = time.time()
    
    # Bucle de evaluación masiva Paralelizado
    nucleos_disponibles = os.cpu_count() or 4
    print(f"Activando procesamiento concurrente en {nucleos_disponibles} núcleos...")
    
    # Envolvemos la función con sus parámetros constantes (Tensores) para pasarla al Map
    func_paralela = partial(worker_ejecutar, df_nodos=df_nodos, matriz_costos=matriz_costos)
    
    # Estructura para guardar las "fotografías" individuales de cada corrida
    resultados_individuales = []
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=nucleos_disponibles) as executor:
        # map se encarga de repartir el arreglo de semillas entre los workers y juntar resultados
        resultados = list(executor.map(func_paralela, semillas))
        
    for resultado_worker in resultados:
        semilla_usada = resultado_worker["semilla"]
        frente_corrida = resultado_worker["soluciones"]
        
        todas_las_soluciones.extend(frente_corrida)
        
        resultados_individuales.append({
            "semilla": semilla_usada,
            "frente_aprox": [{"profit": float(p), "costo": float(c)} for p, c in frente_corrida]
        })
        
        # Guardar la gráfica del frente de Pareto de esta ejecución individual
        idx_frente_indiv = list(range(len(frente_corrida)))
        ruta_imagen = f"Figures/AG_{semilla_usada}.png"
        graficar_aptitud(frente_corrida, frentes_pareto=[idx_frente_indiv], filename=ruta_imagen)
        
    # Guardar las corridas individuales para el cálculo de Métricas
    with open("geneticAlgorithm/GA_results/frentes_individuales.json", "w") as f:
        json.dump(resultados_individuales, f, indent=4)
        
    print("=" * 70)
    tiempo_total = time.time() - start_time
    print(f"Simulaciones experimentales completadas en {tiempo_total:.2f} segundos.")
    print(f"Total de soluciones candidatas: {len(todas_las_soluciones)}")
    
    # Limpieza 1: Eliminar soluciones clonadas arrojadas por corridas que convergieron a la misma área
    soluciones_unicas = list(set(todas_las_soluciones))
    
    # Limpieza 2: Extraer el Verdadero Frente de Pareto (Nivel 1 absoluto) comparando TODAS con TODAS
    frentes_globales = clasificar_frentes_pareto(soluciones_unicas)
    frente_referencia_idx = frentes_globales[0]
    
    frente_referencia = [soluciones_unicas[idx] for idx in frente_referencia_idx]
    
    # Ordenar por Profit de mayor a menor para que el JSON quede estéticamente fácil de leer
    frente_referencia.sort(key=lambda x: x[0], reverse=True)
    
    print(f"FRENTE DE PARETO DE REFERENCIA CREADO: {len(frente_referencia)} Soluciones Supremas No-Dominadas.")
    
    # Preparar el volcado de datos JSON
    datos_exportar = {
        "metadatos": {
            "num_ejecuciones": len(semillas),
            "semillas_utilizadas": semillas,
            "frente_referencia_len": len(frente_referencia),
            "tiempo_computo_segundos": round(tiempo_total, 2)
        },
        "frente_referencia": [{"profit": float(p), "costo": float(c)} for p, c in frente_referencia]
    }
    
    with open("geneticAlgorithm/GA_results/frente_referencia.json", "w") as f:
        json.dump(datos_exportar, f, indent=4)
        
    print("\nResultados exportados a 'frente_referencia.json'.")
    
    print("\nGraficando el Frente de Pareto de Referencia Global...")
    # Creamos un índice artificial [0, 1, ..., N-1] para que grafique el frente
    idx_frente = list(range(len(frente_referencia)))
    graficar_aptitud(frente_referencia, frentes_pareto=[idx_frente])

if __name__ == "__main__":
    ejecutar_runner()
