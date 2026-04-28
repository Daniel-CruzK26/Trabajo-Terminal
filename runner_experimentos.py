import json
import time
from evaluacion import clasificar_frentes_pareto
from algoritmo_genetico import ejecutar_nsga_ii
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
        42, 101, 123, 202, 333, 404, 555, 606, 707, 888, 
        #909, 1000, 1111, 1234, 1337, 1441, 1500, 1616, 1771, 1818, 
        #1999, 2020, 2121, 2222, 2345, 2424, 2525, 2626, 2727, 2828
    ]
    
    todas_las_soluciones = []
    
    print(f"Iniciando fase experimental: {len(semillas)} ejecuciones del Algoritmo NSGA-II")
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
        
    # Guardar las corridas individuales para el cálculo de Métricas
    with open("resultados_nsga2_individuales.json", "w") as f:
        json.dump(resultados_individuales, f, indent=4)
        
    print("=" * 70)
    tiempo_total = time.time() - start_time
    print(f"Simulaciones experimentales completadas en {tiempo_total:.2f} segundos.")
    print(f"Total de soluciones candidatas unidas en el pozo global: {len(todas_las_soluciones)}")
    
    # Limpieza 1: Eliminar soluciones clonadas arrojadas por corridas que convergieron a la misma área
    soluciones_unicas = list(set(todas_las_soluciones))
    print(f"Soluciones únicas tras purgar duplicados idénticos: {len(soluciones_unicas)}")
    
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
            "tamaño_frente_referencia": len(frente_referencia),
            "tiempo_computo_segundos": round(tiempo_total, 2)
        },
        "frente_referencia": [{"profit": float(p), "costo": float(c)} for p, c in frente_referencia]
    }
    
    with open("frente_referencia.json", "w") as f:
        json.dump(datos_exportar, f, indent=4)
        
    print("\n[OK] Resultados exitosamente exportados a 'frente_referencia.json'.")
    
    print("\nGraficando el Frente de Pareto de Referencia Global...")
    # Creamos un índice artificial [0, 1, ..., N-1] para que grafique el frente
    idx_frente = list(range(len(frente_referencia)))
    graficar_aptitud(frente_referencia, frentes_pareto=[idx_frente])

if __name__ == "__main__":
    ejecutar_runner()
