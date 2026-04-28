import json
import numpy as np
import metricas

def evaluar_resultados_ga():
    print("Cargando Frente de Pareto de Referencia...")
    try:
        with open("geneticAlgorithm/GA_results/frente_referencia.json", "r") as f:
            data_ref = json.load(f)
    except FileNotFoundError:
        print("Error: No se encontró 'frente_referencia.json'. Debes ejecutar 'runner_experimentos.py' primero.")
        return
        
    # Extraer las tuplas (profit, costo)
    frente_referencia = [(sol["profit"], sol["costo"]) for sol in data_ref["frente_referencia"]]
    
    # Calcular límites normalizados (Nadir e Ideal)
    limites_profit, limites_costo = metricas.extraer_limites(frente_referencia)
    
    print("\nCargando resultados individuales de las 30 corridas...")
    try:
        with open("geneticAlgorithm/GA_results/frentes_individuales.json", "r") as f:
            data_indiv = json.load(f)
    except FileNotFoundError:
        print("Error: No se encontró 'frentes_individuales.json'. Debes ejecutar 'runner_experimentos.py' primero.")
        return
        
    resultados_igd = []
    resultados_hv = []
    resultados_spacing = []
    
    print("\nCalculando métricas experimentales (IGD, HV, Spacing)...")
    
    # Arreglo para guardar el desempeño de CADA corrida independiente
    metricas_individuales = []
    
    for corrida in data_indiv:
        frente_aprox = [(sol["profit"], sol["costo"]) for sol in corrida["frente_aprox"]]
        
        igd = metricas.calcular_igd(frente_aprox, frente_referencia, limites_profit, limites_costo)
        hv = metricas.calcular_hypervolume(frente_aprox, limites_profit, limites_costo)
        spacing = metricas.calcular_spacing(frente_aprox, limites_profit, limites_costo)
        
        resultados_igd.append(igd)
        resultados_hv.append(hv)
        resultados_spacing.append(spacing)
        
        metricas_individuales.append({
            "semilla": corrida["semilla"],
            "IGD": igd,
            "Hypervolume": hv,
            "Spacing": spacing
        })
        
    # Exportar el reporte individual por ejecución
    with open("geneticAlgorithm/GA_results/metricas_individuales.json", "w") as f:
        json.dump(metricas_individuales, f, indent=4)
        
    print("Métricas calculadas exitosamente por semilla y guardadas en 'metricas_individuales.json'.")
        
    # Calcular estadísticas finales
    stats = {
        "IGD": {
            "Media": np.mean(resultados_igd),
            "Mediana": np.median(resultados_igd),
            "Desviacion_Estandar": np.std(resultados_igd),
            "Mejor_Corrida": np.min(resultados_igd),  # IGD se minimiza
            "Peor_Corrida": np.max(resultados_igd)
        },
        "Hypervolume": {
            "Media": np.mean(resultados_hv),
            "Mediana": np.median(resultados_hv),
            "Desviacion_Estandar": np.std(resultados_hv),
            "Mejor_Corrida": np.max(resultados_hv),   # HV se maximiza
            "Peor_Corrida": np.min(resultados_hv)
        },
        "Spacing": {
            "Media": np.mean(resultados_spacing),
            "Mediana": np.median(resultados_spacing),
            "Desviacion_Estandar": np.std(resultados_spacing),
            "Mejor_Corrida": np.min(resultados_spacing), # Spacing se minimiza
            "Peor_Corrida": np.max(resultados_spacing)
        }
    }
    
    print("\n" + "="*60)
    print("      RENDIMIENTO ESTADÍSTICO FINAL DEL ALGORITMO NSGA-II")
    print("="*60)
    
    print(f"\n1. INVERSE GENERATIONAL DISTANCE (IGD) - [Menor es Mejor]")
    print(f"   Media:      {stats['IGD']['Media']:.6f}")
    print(f"   Desv_Est:   {stats['IGD']['Desviacion_Estandar']:.6f}")
    print(f"   Mejor:      {stats['IGD']['Mejor_Corrida']:.6f}")
    
    print(f"\n2. HYPERVOLUME (HV) - [Mayor es Mejor]")
    print(f"   Media:      {stats['Hypervolume']['Media']:.6f}")
    print(f"   Desv_Est:   {stats['Hypervolume']['Desviacion_Estandar']:.6f}")
    print(f"   Mejor:      {stats['Hypervolume']['Mejor_Corrida']:.6f}")
    
    print(f"\n3. SPACING (S) - [Menor es Mejor]")
    print(f"   Media:      {stats['Spacing']['Media']:.6f}")
    print(f"   Desv_Est:   {stats['Spacing']['Desviacion_Estandar']:.6f}")
    print(f"   Mejor:      {stats['Spacing']['Mejor_Corrida']:.6f}")
    
    print("\n" + "="*60)
    
    # Exportar resultados numéricos
    with open("geneticAlgorithm/GA_results/estadisticas_globales_ga.json", "w") as f:
        json.dump(stats, f, indent=4)
        
    print("Resultados estadísticos de evaluación guardados en 'geneticAlgorithm/GA_results/estadisticas_globales_ga.json'.")

if __name__ == "__main__":
    evaluar_resultados_ga()
