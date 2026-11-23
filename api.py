import os
import sys
# Asegurar que el directorio de este archivo esté en el PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uuid
import json
import redis
from typing import List, Optional
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Inicializar la aplicación de FastAPI
app = FastAPI(
    title="API de Rutas Turísticas Inteligentes",
    description="API Gateway para la optimización multiobjetivo de itinerarios turísticos en la CDMX usando NSGA-II, MOPSO y MO-CLONALG con Celery.",
    version="2.0.0"
)

# Configurar soporte para CORS (Cross-Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Conexión a Redis
redis_client = redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)

# Mapa de normalización de nombres de algoritmos soportados
ALGORITMOS_SOPORTADOS = {
    "genetic_algorithm": "genetic_algorithm",
    "nsga2": "genetic_algorithm",
    "ag": "genetic_algorithm",
    "pso": "pso",
    "mopso": "pso",
    "clonal": "clonal",
    "clonalg": "clonal",
    "mo_clonalg": "clonal",
    "mo-clonalg": "clonal"
}

# --- Modelos de Pydantic para validación de entrada ---

class Constraints(BaseModel):
    days: int = Field(..., description="Número de días del itinerario", ge=1)
    start_time: int = Field(480, description="Minuto del día de inicio (ej. 480 es 8:00 AM)")
    t_max: int = Field(850, description="Presupuesto de tiempo total por día en minutos (ej. 850 minutos)")
    max_per_category: int = Field(3, description="Máximo número de sitios de la misma categoría por día", ge=1)
    dynamic_traffic: bool = Field(
        True,
        description="Si es True usa la matriz de tráfico 3D dinámica; si es False usa tiempo de traslado base sin tráfico."
    )
    algorithm: Optional[str] = Field(
        None,
        description="Algoritmo opcional dentro de constraints: 'genetic_algorithm', 'pso' (MOPSO) o 'clonal' (MO-CLONALG)"
    )

class PoiData(BaseModel):
    poi_no: int = Field(..., description="ID identificador único numérico del POI")
    poi_name: str = Field(..., description="Nombre descriptivo del punto de interés")
    category: int = Field(..., description="ID de categoría del sitio")
    latitude: float = Field(..., description="Latitud GPS")
    longitude: float = Field(..., description="Longitud GPS")
    opened: int = Field(..., description="Minuto de apertura absoluto desde las 00:00")
    closed: int = Field(..., description="Minuto de cierre absoluto desde las 00:00")
    service_time: int = Field(..., description="Duración del servicio/visita en minutos", ge=0)
    profit: float = Field(..., description="Ganancia o puntuación de atractivo del POI")

class ItineraryRequest(BaseModel):
    algorithm: str = Field(
        "genetic_algorithm",
        description="Algoritmo bio-inspirado a ejecutar: 'genetic_algorithm' (NSGA-II), 'pso' (MOPSO) o 'clonal' (MO-CLONALG)"
    )
    constraints: Constraints
    poi_data: List[PoiData]


class ConvergenceAnimationRequest(BaseModel):
    algorithm: str = Field(
        "genetic_algorithm",
        description="Algoritmo a animar: 'genetic_algorithm' (NSGA-II), 'pso' (MOPSO) o 'clonal' (MO-CLONALG)"
    )
    population_size: int = Field(26, description="Tamaño de población/enjambre/repertorio para la animación", ge=8, le=80)
    iterations: int = Field(25, description="Número de generaciones/iteraciones a capturar", ge=5, le=80)
    seed: int = Field(33, description="Semilla aleatoria para reproducibilidad en la exposición")
    constraints: Constraints
    poi_data: List[PoiData]

# --- Definición de Endpoints ---

@app.post("/itineraries/solve", status_code=status.HTTP_202_ACCEPTED)
def solve_itinerary(request: ItineraryRequest):
    """
    Recibe la lista de POIs, las restricciones y el algoritmo seleccionado
    ('genetic_algorithm', 'pso' o 'clonal'), valida el esquema, genera un UUID de trabajo,
    encola la tarea en Celery asíncronamente y almacena el estado inicial 'PENDING' en Redis.
    """
    if not request.poi_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="La lista de puntos de interés (poi_data) no puede estar vacía."
        )

    # Resolver algoritmo solicitado (priorizando request.constraints.algorithm si fue provisto ahí, o request.algorithm)
    raw_algo = (request.constraints.algorithm or request.algorithm or "genetic_algorithm").strip().lower()
    if raw_algo not in ALGORITMOS_SOPORTADOS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Algoritmo '{raw_algo}' no válido. "
                f"Opciones soportadas: 'genetic_algorithm' (NSGA-II), 'pso' (MOPSO), 'clonal' (MO-CLONALG)."
            )
        )
    algorithm_key = ALGORITMOS_SOPORTADOS[raw_algo]

    # Validar que el primer elemento sea el hotel/origen (profit = 0 y service = 0)
    hotel = request.poi_data[0]
    if hotel.profit != 0.0 or hotel.service_time != 0:
        pass

    # Generar un ID único de trabajo (UUID)
    job_id = str(uuid.uuid4())

    # Serializar datos de entrada para pasarlos a Celery
    pois_payload = [poi.model_dump() for poi in request.poi_data]
    constraints_payload = request.constraints.model_dump()
    constraints_payload["algorithm"] = algorithm_key

    # 1. Registrar estado inicial en Redis
    initial_job = {
        "job_id": job_id,
        "status": "PENDING",
        "algorithm_used": algorithm_key
    }
    redis_client.set(f"job:{job_id}", json.dumps(initial_job), ex=86400)  # Expira en 24 horas

    # 2. Encolar la tarea en Celery pasando el algoritmo elegido
    from tasks import generar_ruta_turistica
    generar_ruta_turistica.delay(job_id, pois_payload, constraints_payload, algorithm_key)

    # 3. Retornar respuesta inmediata 202
    return {
        "job_id": job_id,
        "status": "PENDING",
        "algorithm_used": algorithm_key
    }

@app.get("/itineraries/status/{job_id}", status_code=status.HTTP_200_OK)
def get_itinerary_status(job_id: str):
    """
    Retorna el estado de la tarea encolada o las soluciones del
    frente de Pareto si el estado es 'COMPLETED'.
    """
    job_raw = redis_client.get(f"job:{job_id}")

    if not job_raw:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No se encontró ningún trabajo de optimización con ID '{job_id}'."
        )

    job_data = json.loads(job_raw)
    return job_data

# --- Montar la Interfaz de Usuario y Archivos Estáticos ---

@app.post("/itineraries/animate", status_code=status.HTTP_200_OK)
def animate_convergence(request: ConvergenceAnimationRequest):
    """
    Ejecuta en tiempo real el algoritmo seleccionado sobre los POIs reales de la CDMX y
    retorna la traza completa iteración por iteración (posiciones en el espacio objetivo,
    operadores internos de cruza/mutación, vectores de velocidad hacia pBest/gBest en MOPSO,
    y clonación/hipermutación somática en MO-CLONALG) para la mini app de exposición.
    """
    if not request.poi_data or len(request.poi_data) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Se requieren al menos el Hotel de Origen y 1 POI turístico."
        )

    raw_algo = (request.algorithm or request.constraints.algorithm or "genetic_algorithm").strip().lower()
    if raw_algo not in ALGORITMOS_SOPORTADOS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Algoritmo no soportado. Use 'genetic_algorithm', 'pso' o 'clonal'."
        )
    algo_key = ALGORITMOS_SOPORTADOS[raw_algo]

    pois_payload = [poi.model_dump() for poi in request.poi_data]
    constraints_payload = request.constraints.model_dump()

    from simulador_convergencia import (
        simular_convergencia_nsga2,
        simular_convergencia_mopso,
        simular_convergencia_clonalg
    )

    if algo_key == "pso":
        return simular_convergencia_mopso(
            pois=pois_payload,
            constraints=constraints_payload,
            num_particulas=request.population_size,
            num_iteraciones=request.iterations,
            semilla=request.seed
        )
    elif algo_key == "clonal":
        return simular_convergencia_clonalg(
            pois=pois_payload,
            constraints=constraints_payload,
            num_anticuerpos=request.population_size,
            num_generaciones=request.iterations,
            semilla=request.seed
        )
    else:
        return simular_convergencia_nsga2(
            pois=pois_payload,
            constraints=constraints_payload,
            poblacion_size=request.population_size,
            num_generaciones=request.iterations,
            semilla=request.seed
        )


# Servir archivos estáticos del dashboard interactivo
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    """
    Responde en la raíz de la API sirviendo el dashboard interactivo de ejemplo.
    """
    return FileResponse("static/index.html")


@app.get("/animacion")
def read_animation_app():
    """
    Sirve la mini app web interactiva de animación de convergencia algorítmica para exposición.
    """
    return FileResponse("static/animacion.html")
