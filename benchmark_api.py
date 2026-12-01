import time
import numpy as np

from algoritmo_genetico import ejecutar_algoritmo_genetico
from pso import ejecutar_algoritmo_mopso, domina
from seleccion_clonal import ejecutar_algoritmo_clonalg
from profit_calculator import CDMX_POIS_CON_PROFIT, PROFIT_MODEL_METADATA

# Catálogo oficial de 21 POIs reales de prueba de la CDMX (Hotel + 20 atracciones)
# con profit calculado mediante calificación bayesiana y popularidad logarítmica de Google Maps.
CDMX_TEST_POIS = CDMX_POIS_CON_PROFIT

ALGO_DISPLAY_NAMES = {
    "genetic_algorithm": "NSGA-II (Algoritmo Genético)",
    "pso": "MOPSO (Enjambre de Partículas)",
    "clonal": "MO-CLONALG (Selección Clonal)",
}


def calcular_hipervolumen(frente, ref_profit=0.0, ref_costo=1200.0):
    """
    Calcula el Hipervolumen (HV) 2D para Maximizar Profit y Minimizar Costo,
    acotado por el punto de referencia (ref_profit, ref_costo).
    """
    puntos_validos = [f for f in frente if f[0] >= ref_profit and f[1] <= ref_costo]
    if not puntos_validos:
        return 0.0

    puntos = sorted(puntos_validos, key=lambda x: x[1])
    no_dom = []
    max_prof = -1.0
    for prof, cost in puntos:
        if prof > max_prof:
            no_dom.append((prof, cost))
            max_prof = prof

    hv = 0.0
    prev_profit = ref_profit
    for prof, cost in no_dom:
        ancho = prof - prev_profit
        alto = ref_costo - cost
        if ancho > 0 and alto > 0:
            hv += ancho * alto
        prev_profit = prof
    return float(hv)


def calcular_espaciamiento(frente):
    """
    Métrica de Espaciamiento (Spacing - S de Schott, 1995) normalizada.
    Un valor más cercano a 0 indica una distribución más uniforme en el Frente de Pareto.
    """
    n = len(frente)
    if n <= 2:
        return 0.0

    profits = np.array([f[0] for f in frente], dtype=float)
    costos = np.array([f[1] for f in frente], dtype=float)

    r_prof = (profits.max() - profits.min()) if profits.max() > profits.min() else 1.0
    r_cost = (costos.max() - costos.min()) if costos.max() > costos.min() else 1.0
    norm_pts = np.column_stack([profits / r_prof, costos / r_cost])

    d_min = []
    for i in range(n):
        dists = [np.linalg.norm(norm_pts[i] - norm_pts[j]) for j in range(n) if i != j]
        d_min.append(min(dists))

    d_mean = np.mean(d_min)
    return float(np.sqrt(np.sum((d_min - d_mean) ** 2) / (n - 1)))


def calcular_cobertura(frente_a, frente_b):
    """
    Métrica de Cobertura de Conjuntos C(A, B):
    Porcentaje de soluciones de B que son dominadas por al menos una solución de A.
    """
    if not frente_b:
        return 0.0
    dominadas = sum(1 for b in frente_b if any(domina(a, b) for a in frente_a))
    return round((dominadas / len(frente_b)) * 100.0, 2)


def _ejecutar_uno(algo_key, pois, constraints, pop_size, iterations, seed):
    inicio = time.perf_counter()
    if algo_key == "pso":
        sols = ejecutar_algoritmo_mopso(
            pois=pois,
            constraints=constraints,
            num_particulas=pop_size,
            num_iteraciones=iterations,
            capacidad_repositorio=pop_size,
            semilla=seed,
        )
    elif algo_key == "clonal":
        sols = ejecutar_algoritmo_clonalg(
            pois=pois,
            constraints=constraints,
            num_anticuerpos=pop_size,
            num_generaciones=iterations,
            capacidad_memoria=pop_size,
            clones_por_ciclo=pop_size,
            semilla=seed,
        )
    else:
        sols = ejecutar_algoritmo_genetico(
            pois=pois,
            constraints=constraints,
            poblacion_size=pop_size,
            num_generaciones=iterations,
            prob_mutacion=0.20,
            semilla=seed,
        )
    elapsed = time.perf_counter() - inicio
    return sols, elapsed


def ejecutar_benchmark_algoritmos(
    algoritmos,
    pois,
    constraints,
    population_size=40,
    iterations=40,
    seed=33,
    include_solutions=False,
):
    """
    Ejecuta uno o varios algoritmos sobre el catálogo de POIs y retorna métricas
    de desempeño multiobjetivo comparables (tiempo, tamaño de frente, hipervolumen,
    espaciamiento, rangos y cobertura cruzada C(A, B)).
    """
    raw_results = {}
    all_costs = []

    for algo in algoritmos:
        sols, elapsed = _ejecutar_uno(algo, pois, constraints, population_size, iterations, seed)
        frente = [
            (
                float(s["objectives_vector"]["total_profit"]),
                float(s["objectives_vector"]["total_travel_time_minutes"]),
            )
            for s in sols
        ]
        all_costs.extend([f[1] for f in frente])
        raw_results[algo] = (sols, frente, elapsed)

    # Punto de referencia común para que el Hipervolumen sea 100% comparable entre algoritmos
    ref_costo = max(all_costs) * 1.15 if all_costs else 1000.0
    ref_costo = max(ref_costo, 200.0)

    metrics_output = {}
    for algo, (sols, frente, elapsed) in raw_results.items():
        profits = [f[0] for f in frente]
        costos = [f[1] for f in frente]
        hv = calcular_hipervolumen(frente, ref_profit=0.0, ref_costo=ref_costo)
        sp = calcular_espaciamiento(frente)

        points = []
        for s in sols:
            total_pois = sum(len(d.get("route_sequence", [])) for d in s.get("itinerary_schedule", []))
            points.append({
                "solution_id": s["solution_id"],
                "profit": round(float(s["objectives_vector"]["total_profit"]), 2),
                "cost_minutes": round(float(s["objectives_vector"]["total_travel_time_minutes"]), 2),
                "pois_visited": total_pois,
            })

        entry = {
            "algorithm": algo,
            "display_name": ALGO_DISPLAY_NAMES.get(algo, algo),
            "execution_time_seconds": round(elapsed, 4),
            "pareto_front_size": len(frente),
            "hypervolume": round(hv, 2),
            "spacing": round(sp, 4),
            "profit_stats": {
                "min": round(min(profits), 2) if profits else 0.0,
                "max": round(max(profits), 2) if profits else 0.0,
                "mean": round(float(np.mean(profits)), 2) if profits else 0.0,
            },
            "cost_stats_minutes": {
                "min": round(min(costos), 2) if costos else 0.0,
                "max": round(max(costos), 2) if costos else 0.0,
                "mean": round(float(np.mean(costos)), 2) if costos else 0.0,
            },
            "pareto_front_points": points,
        }
        if include_solutions:
            entry["pareto_front_solutions"] = sols
        metrics_output[algo] = entry

    # Matriz de Cobertura C(A, B) y ranking cuando se prueban 2 o más algoritmos
    coverage_matrix = None
    comparison_summary = None
    if len(algoritmos) > 1:
        coverage_matrix = {}
        for a in algoritmos:
            coverage_matrix[a] = {}
            for b in algoritmos:
                if a == b:
                    coverage_matrix[a][b] = None
                else:
                    coverage_matrix[a][b] = calcular_cobertura(raw_results[a][1], raw_results[b][1])

        best_hv = max(algoritmos, key=lambda a: metrics_output[a]["hypervolume"])
        fastest = min(algoritmos, key=lambda a: metrics_output[a]["execution_time_seconds"])
        largest_front = max(algoritmos, key=lambda a: metrics_output[a]["pareto_front_size"])
        comparison_summary = {
            "best_hypervolume": best_hv,
            "fastest_algorithm": fastest,
            "largest_pareto_front": largest_front,
            "hypervolume_reference_point": {"profit": 0.0, "cost_minutes": round(ref_costo, 2)},
        }

    return {
        "configuration": {
            "algorithms_tested": algoritmos,
            "pois_count": len(pois) - 1,
            "population_size": population_size,
            "iterations": iterations,
            "seed": seed,
            "constraints": constraints,
        },
        "results": metrics_output,
        "set_coverage_matrix_pct": coverage_matrix,
        "comparison_summary": comparison_summary,
    }
