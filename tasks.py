import os
import sys
# Asegurar que el directorio de este archivo esté en el PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import redis
import traceback
from celery_app import celery_app
from algoritmo_genetico import ejecutar_algoritmo_genetico

@celery_app.task(name="generar_ruta_turistica")
def generar_ruta_turistica(job_id, pois, constraints):
    """
    Celery worker task that executes the genetic algorithm for tourist routes.
    Updates the task's state in Redis to RUNNING, and then to COMPLETED or FAILED.
    """
    # Conectarse a Redis
    redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
    
    # 1. Actualizar el estado del job a RUNNING en Redis
    job_data = {
        "job_id": job_id,
        "status": "RUNNING",
        "algorithm_used": "genetic_algorithm"
    }
    redis_client.set(f"job:{job_id}", json.dumps(job_data), ex=86400)  # Expirar en 24 horas
    
    try:
        # 2. Ejecutar el algoritmo genético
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
            "algorithm_used": "genetic_algorithm",
            "pareto_front_solutions": pareto_solutions
        }
        redis_client.set(f"job:{job_id}", json.dumps(job_data), ex=86400)
        
    except Exception as e:
        # 4. En caso de error, guardar estado FAILED y el traceback
        error_msg = f"Error en la ejecución del algoritmo genético: {str(e)}"
        print(error_msg)
        traceback.print_exc()
        
        job_data = {
            "job_id": job_id,
            "status": "FAILED",
            "error": str(e),
            "traceback": traceback.format_exc()
        }
        redis_client.set(f"job:{job_id}", json.dumps(job_data), ex=86400)
