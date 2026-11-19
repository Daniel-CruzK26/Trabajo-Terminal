import os
import sys
# Asegurar que el directorio de este archivo esté en el PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import redis
import traceback
from celery_app import celery_app
from algoritmo_genetico import ejecutar_algoritmo_genetico
from pso import ejecutar_algoritmo_mopso
from seleccion_clonal import ejecutar_algoritmo_clonalg


@celery_app.task(name="generar_ruta_turistica")
def generar_ruta_turistica(job_id, pois, constraints, algorithm="genetic_algorithm"):
    """
    Celery worker task que ejecuta el algoritmo bio-inspirado seleccionado:
    - 'genetic_algorithm': Algoritmo Genético (NSGA-II)
    - 'pso': Optimización por Enjambre de Partículas Multiobjetivo (MOPSO)
    - 'clonal': Algoritmo de Selección Clonal Multiobjetivo (MO-CLONALG)

    Actualiza el estado de la tarea en Redis a RUNNING y posteriormente a COMPLETED o FAILED.
    """
    redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)

    algo_norm = (algorithm or constraints.get("algorithm") or "genetic_algorithm").strip().lower()
    if algo_norm in ("pso", "mopso"):
        algo_key = "pso"
    elif algo_norm in ("clonal", "clonalg", "mo_clonalg", "mo-clonalg"):
        algo_key = "clonal"
    else:
        algo_key = "genetic_algorithm"

    # 1. Actualizar el estado del job a RUNNING en Redis
    job_data = {
        "job_id": job_id,
        "status": "RUNNING",
        "algorithm_used": algo_key
    }
    redis_client.set(f"job:{job_id}", json.dumps(job_data), ex=86400)  # Expirar en 24 horas

    try:
        # 2. Ejecutar el algoritmo seleccionado bajo las mismas condiciones poblacionales y de iteraciones
        if algo_key == "pso":
            pareto_solutions = ejecutar_algoritmo_mopso(
                pois=pois,
                constraints=constraints,
                num_particulas=60,
                num_iteraciones=80,
                capacidad_repositorio=60
            )
        elif algo_key == "clonal":
            pareto_solutions = ejecutar_algoritmo_clonalg(
                pois=pois,
                constraints=constraints,
                num_anticuerpos=60,
                num_generaciones=80,
                capacidad_memoria=60,
                clones_por_ciclo=60
            )
        else:
            pareto_solutions = ejecutar_algoritmo_genetico(
                pois=pois,
                constraints=constraints,
                poblacion_size=60,
                num_generaciones=80,
                prob_mutacion=0.20
            )

        # 3. Guardar el resultado en Redis con estado COMPLETED
        job_data = {
            "job_id": job_id,
            "status": "COMPLETED",
            "algorithm_used": algo_key,
            "pareto_front_solutions": pareto_solutions
        }
        redis_client.set(f"job:{job_id}", json.dumps(job_data), ex=86400)

    except Exception as e:
        # 4. En caso de error, guardar estado FAILED y el traceback
        error_msg = f"Error en la ejecución del algoritmo '{algo_key}': {str(e)}"
        print(error_msg)
        traceback.print_exc()

        job_data = {
            "job_id": job_id,
            "status": "FAILED",
            "algorithm_used": algo_key,
            "error": str(e),
            "traceback": traceback.format_exc()
        }
        redis_client.set(f"job:{job_id}", json.dumps(job_data), ex=86400)
