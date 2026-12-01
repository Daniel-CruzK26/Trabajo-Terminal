import os
import sys
# Asegurar que el directorio de este archivo esté en el PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uuid
import json
import traceback
import redis
from typing import Any, Dict, List, Literal, Optional
from fastapi import BackgroundTasks, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from benchmark_api import CDMX_TEST_POIS, PROFIT_MODEL_METADATA, ejecutar_benchmark_algoritmos

# --- Metadatos y Etiquetas de Documentación OpenAPI (Swagger UI) ---

TAGS_METADATA = [
    {
        "name": "Planificación de Itinerarios",
        "description": (
            "Endpoints principales para construir itinerarios turísticos multi-día en la CDMX "
            "resolviendo el **Time-Dependent Team Orienteering Problem with Time Windows (TD-TOPTW)** "
            "mediante algoritmos bio-inspirados multiobjetivo (**NSGA-II**, **MOPSO** y **MO-CLONALG**)."
        ),
    },
    {
        "name": "Pruebas y Benchmark de Algoritmos",
        "description": (
            "Endpoints orientados a evaluar y comparar el desempeño técnico de los algoritmos "
            "(tiempo de ejecución, tamaño del Frente de Pareto, Hipervolumen, Espaciamiento de Schott "
            "y Matriz de Cobertura $C(A, B)$) sobre el conjunto integrado de 21 POIs reales de la CDMX."
        ),
    },
    {
        "name": "Simulación de Convergencia",
        "description": (
            "Endpoint que captura iteración por iteración la dinámica interna de cada algoritmo "
            "(cruza/mutación, movimiento de partículas con velocidad, clonación e hipermutación somática) "
            "para alimentar la vista interactiva de animación."
        ),
    },
    {
        "name": "Catálogo de POIs CDMX",
        "description": "Consulta el catálogo de 21 puntos de interés reales de la CDMX (Hotel + 20 atracciones) usado por defecto en pruebas y simulaciones.",
    },
]

API_DESCRIPTION = """
## API Gateway de Optimización Multiobjetivo de Rutas Turísticas (CDMX)

Esta API resuelve el problema **TD-TOPTW** (*Time-Dependent Team Orienteering Problem with Time Windows*)
optimizando simultáneamente dos objetivos en conflicto:

1. **Maximizar el atractivo turístico acumulado (`total_profit`)**.
2. **Minimizar el tiempo total de traslado (`total_travel_time_minutes`)**, considerando una **matriz de tráfico 3D** dependiente de 4 franjas horarias en la CDMX (Madrugada `×1.0`, Pico Matutino `×2.06`, Mediodía `×1.75`, Pico Nocturno `×2.67`).

### Algoritmos Bio-inspirados Soportados
| Clave | Algoritmo | Paradigma |
| :--- | :--- | :--- |
| `genetic_algorithm` (alias: `nsga2`, `ag`) | **NSGA-II** | Evolutivo (cruza de rutas RBX + mutación) |
| `pso` (alias: `mopso`) | **MOPSO** | Inteligencia de Enjambre (nichos + crowding distance) |
| `clonal` (alias: `clonalg`, `mo_clonalg`) | **MO-CLONALG** | Sistema Inmune Artificial (clonación + hipermutación inversa) |

### Interfaz Web Integrada
- **Planificador de Rutas:** `/`
- **Simulador de Convergencia:** `/animacion`
"""

app = FastAPI(
    title="API de Rutas Turísticas Inteligentes — CDMX",
    description=API_DESCRIPTION,
    version="2.1.0",
    openapi_tags=TAGS_METADATA,
)

# Configurar soporte para CORS (Cross-Origin Resource Sharing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Conexión a Redis (con respaldo automático en memoria para despliegue web sin Redis/Celery)
REDIS_URL = os.getenv("REDIS_URL")
USE_CELERY_ENV = os.getenv("USE_CELERY", "auto").strip().lower()
redis_client = (
    redis.from_url(REDIS_URL, decode_responses=True)
    if REDIS_URL
    else redis.Redis(host="localhost", port=6379, db=0, decode_responses=True)
)

# Almacén en memoria utilizado automáticamente cuando se despliega sin Redis/Celery
LOCAL_JOBS_STORE: Dict[str, Dict[str, Any]] = {}


def _celery_redis_disponible() -> bool:
    """Determina si se debe encolar en Celery+Redis o ejecutar con BackgroundTasks en memoria."""
    if USE_CELERY_ENV in ("false", "0", "no"):
        return False
    try:
        return bool(redis_client.ping())
    except Exception:
        return False


def _ejecutar_job_local(job_id: str, pois: List[dict], constraints: dict, algo_key: str):
    """
    Ejecuta el algoritmo en segundo plano dentro del mismo proceso FastAPI
    (ideal para despliegues web en un solo contenedor como Render o Railway sin Redis).
    """
    LOCAL_JOBS_STORE[job_id] = {
        "job_id": job_id,
        "status": "RUNNING",
        "algorithm_used": algo_key,
    }
    try:
        from algoritmo_genetico import ejecutar_algoritmo_genetico
        from pso import ejecutar_algoritmo_mopso
        from seleccion_clonal import ejecutar_algoritmo_clonalg

        pop_size = int(constraints.get("population_size", 60))
        num_iters = int(constraints.get("iterations", 50))

        if algo_key == "pso":
            pareto_solutions = ejecutar_algoritmo_mopso(
                pois=pois,
                constraints=constraints,
                num_particulas=pop_size,
                num_iteraciones=num_iters,
                capacidad_repositorio=pop_size,
            )
        elif algo_key == "clonal":
            pareto_solutions = ejecutar_algoritmo_clonalg(
                pois=pois,
                constraints=constraints,
                num_anticuerpos=pop_size,
                num_generaciones=num_iters,
                capacidad_memoria=pop_size,
                clones_por_ciclo=pop_size,
            )
        else:
            pareto_solutions = ejecutar_algoritmo_genetico(
                pois=pois,
                constraints=constraints,
                poblacion_size=pop_size,
                num_generaciones=num_iters,
                prob_mutacion=0.20,
            )

        LOCAL_JOBS_STORE[job_id] = {
            "job_id": job_id,
            "status": "COMPLETED",
            "algorithm_used": algo_key,
            "pareto_front_solutions": pareto_solutions,
        }
    except Exception as e:
        LOCAL_JOBS_STORE[job_id] = {
            "job_id": job_id,
            "status": "FAILED",
            "algorithm_used": algo_key,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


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
    "mo-clonalg": "clonal",
}

# Ejemplo reducido de 4 POIs reales CDMX para pre-rellenar Swagger UI ("Try it out")
SWAGGER_SAMPLE_POIS = CDMX_TEST_POIS[:5]


# --- Modelos Pydantic de Entrada y Salida (Documentados para Swagger) ---

class Constraints(BaseModel):
    days: int = Field(
        3,
        ge=1,
        le=7,
        description="Número de días del itinerario turístico (K rutas diarias).",
        examples=[3],
    )
    start_time: int = Field(
        480,
        ge=0,
        le=1380,
        description="Hora de salida diaria en minutos desde las 00:00 (ej. `480` = 08:00 AM, `540` = 09:00 AM).",
        examples=[480],
    )
    t_max: int = Field(
        600,
        ge=60,
        le=1440,
        description="Presupuesto máximo de tiempo por día en minutos (ej. `600` = 10 horas, desde 08:00 hasta 18:00).",
        examples=[600],
    )
    max_per_category: int = Field(
        3,
        ge=1,
        le=10,
        description="Máximo número de atracciones de una misma categoría permitidas en un mismo día.",
        examples=[3],
    )
    dynamic_traffic: bool = Field(
        True,
        description="Si es `true` aplica la matriz de tráfico 3D dependiente de franjas horarias; si es `false` usa el tiempo base sin tráfico.",
        examples=[True],
    )
    population_size: Optional[int] = Field(
        60,
        ge=10,
        le=120,
        description="Tamaño opcional de población/enjambre/anticuerpos (por defecto `60`).",
        examples=[60],
    )
    iterations: Optional[int] = Field(
        50,
        ge=5,
        le=120,
        description="Número opcional de generaciones/iteraciones (por defecto `50`).",
        examples=[50],
    )
    algorithm: Optional[str] = Field(
        None,
        description="Sobrescritura opcional del algoritmo dentro de constraints (`genetic_algorithm`, `pso` o `clonal`).",
        examples=[None],
    )


class PoiData(BaseModel):
    poi_no: int = Field(..., description="ID numérico único del POI. El índice `0` corresponde al Hotel de origen/retorno.", examples=[1])
    poi_name: str = Field(..., description="Nombre del punto de interés turístico.", examples=["Museo Nacional de Antropología"])
    category: int = Field(..., description="ID numérico de categoría (`0` = Hotel, `1` = Museos, `2` = Parques, `3` = Histórico, `4` = Entretenimiento, `5` = Miradores/Cultura).", examples=[1])
    latitude: float = Field(..., description="Latitud GPS (WGS84).", examples=[19.4260])
    longitude: float = Field(..., description="Longitud GPS (WGS84).", examples=[-99.1862])
    opened: int = Field(..., ge=0, le=1440, description="Hora de apertura en minutos absolutos desde las 00:00 (ej. `540` = 09:00).", examples=[540])
    closed: int = Field(..., ge=0, le=1440, description="Hora de cierre en minutos absolutos desde las 00:00 (ej. `1080` = 18:00).", examples=[1080])
    service_time: int = Field(..., ge=0, description="Duración estimada de estancia/visita en minutos (`0` para el Hotel).", examples=[110])
    profit: float = Field(..., ge=0.0, description="Puntuación de atractivo/beneficio turístico calculada a partir de calificación bayesiana y reseñas de Google Maps (`0.0` para el Hotel).", examples=[26.62])
    google_rating: Optional[float] = Field(None, ge=0.0, le=5.0, description="Calificación promedio en Google Maps (1.0 a 5.0 estrellas).", examples=[4.8])
    google_reviews: Optional[int] = Field(None, ge=0, description="Volumen aproximado de reseñas verificadas en Google Maps.", examples=[92000])
    bayesian_rating: Optional[float] = Field(None, ge=0.0, le=5.0, description="Calificación bayesiana suavizada R_bayes calculada sobre el catálogo.", examples=[4.7712])


class ItineraryRequest(BaseModel):
    algorithm: str = Field(
        "clonal",
        description="Algoritmo bio-inspirado a ejecutar: `'genetic_algorithm'` (NSGA-II), `'pso'` (MOPSO) o `'clonal'` (MO-CLONALG).",
        examples=["clonal"],
    )
    constraints: Constraints
    poi_data: List[PoiData] = Field(
        ...,
        min_length=2,
        description="Lista de POIs a optimizar. **El primer elemento (`poi_no: 0`) debe ser el Hotel de salida/regreso.**",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "algorithm": "clonal",
                "constraints": {
                    "days": 2,
                    "start_time": 480,
                    "t_max": 600,
                    "max_per_category": 3,
                    "dynamic_traffic": True,
                    "population_size": 60,
                    "iterations": 50,
                },
                "poi_data": SWAGGER_SAMPLE_POIS,
            }
        }
    )


class ConvergenceAnimationRequest(BaseModel):
    algorithm: str = Field(
        "pso",
        description="Algoritmo a simular y animar: `'genetic_algorithm'` (NSGA-II), `'pso'` (MOPSO) o `'clonal'` (MO-CLONALG).",
        examples=["pso"],
    )
    population_size: int = Field(24, description="Tamaño de población/enjambre/repertorio para la animación.", ge=8, le=80, examples=[24])
    iterations: int = Field(25, description="Número de generaciones/iteraciones a capturar fotograma a fotograma.", ge=5, le=80, examples=[25])
    seed: int = Field(33, description="Semilla aleatoria para reproducibilidad.", examples=[33])
    constraints: Constraints
    poi_data: List[PoiData] = Field(..., min_length=2, description="Lista de POIs (índice 0 = Hotel de origen).")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "algorithm": "pso",
                "population_size": 24,
                "iterations": 20,
                "seed": 33,
                "constraints": {
                    "days": 2,
                    "start_time": 480,
                    "t_max": 600,
                    "max_per_category": 3,
                    "dynamic_traffic": True,
                },
                "poi_data": SWAGGER_SAMPLE_POIS,
            }
        }
    )


class AlgorithmBenchmarkRequest(BaseModel):
    algorithm: Literal["genetic_algorithm", "pso", "clonal", "all"] = Field(
        "all",
        description=(
            "Algoritmo a probar sobre el catálogo de 21 POIs reales de la CDMX: "
            "`'genetic_algorithm'` (NSGA-II), `'pso'` (MOPSO), `'clonal'` (MO-CLONALG) "
            "o `'all'` para ejecutar los 3 bajo las mismas condiciones y generar comparativa con Matriz de Cobertura."
        ),
        examples=["all"],
    )
    population_size: int = Field(40, ge=10, le=100, description="Tamaño de población/enjambre/anticuerpos.", examples=[40])
    iterations: int = Field(40, ge=5, le=100, description="Número de generaciones/iteraciones.", examples=[40])
    days: int = Field(3, ge=1, le=7, description="Número de días del itinerario.", examples=[3])
    start_time: int = Field(480, ge=0, le=1380, description="Hora de inicio en minutos desde medianoche (`480` = 08:00).", examples=[480])
    t_max: int = Field(600, ge=60, le=1440, description="Presupuesto diario en minutos (`600` = 10h).", examples=[600])
    max_per_category: int = Field(3, ge=1, le=10, description="Límite máximo de atracciones por categoría al día.", examples=[3])
    dynamic_traffic: bool = Field(True, description="Activa (`true`) o desactiva (`false`) la matriz de tráfico 3D.", examples=[True])
    seed: int = Field(33, description="Semilla aleatoria común para garantizar una comparación justa y reproducible.", examples=[33])
    include_solutions: bool = Field(
        False,
        description="Si es `true`, incluye el detalle completo de horarios e itinerarios de cada solución del Frente de Pareto.",
        examples=[False],
    )
    custom_poi_data: Optional[List[PoiData]] = Field(
        None,
        description="Opcional. Si se omite (`null`), se utiliza automáticamente el catálogo integrado de 21 POIs reales de la CDMX.",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "algorithm": "all",
                "population_size": 40,
                "iterations": 40,
                "days": 3,
                "start_time": 480,
                "t_max": 600,
                "max_per_category": 3,
                "dynamic_traffic": True,
                "seed": 33,
                "include_solutions": False,
            }
        }
    )


# --- Modelos de Respuesta para Swagger ---

class JobSubmissionResponse(BaseModel):
    job_id: str = Field(..., description="UUID único del trabajo de optimización.")
    status: str = Field(..., description="Estado inicial del trabajo (`PENDING`).")
    algorithm_used: str = Field(..., description="Clave normalizada del algoritmo seleccionado.")
    execution_mode: str = Field(..., description="Motor de ejecución utilizado (`celery` o `local_background`).")


class StopDetailOut(BaseModel):
    poi_id: int
    poi_name: str
    arrival_time: str
    start_service_time: str
    service_duration_minutes: int
    departure_time: str


class DayScheduleOut(BaseModel):
    day: int
    route_sequence: List[StopDetailOut]
    hotel_arrival_time: str


class ObjectivesVectorOut(BaseModel):
    total_profit: float
    total_travel_time_minutes: float


class ParetoSolutionOut(BaseModel):
    solution_id: int
    objectives_vector: ObjectivesVectorOut
    itinerary_schedule: List[DayScheduleOut]


class ItineraryStatusResponse(BaseModel):
    job_id: str
    status: str = Field(..., description="Estado actual: `PENDING`, `RUNNING`, `COMPLETED` o `FAILED`.")
    algorithm_used: Optional[str] = None
    pareto_front_solutions: Optional[List[ParetoSolutionOut]] = None
    error: Optional[str] = None


class PoiCatalogResponse(BaseModel):
    total_pois: int
    profit_model: Dict[str, Any]
    hotel: PoiData
    attractions: List[PoiData]


# --- Endpoints de Planificación de Itinerarios ---

@app.post(
    "/itineraries/solve",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=JobSubmissionResponse,
    tags=["Planificación de Itinerarios"],
    summary="Solicitar generación asíncrona de itinerarios turísticos",
    responses={
        202: {"description": "Trabajo aceptado y encolado para optimización multiobjetivo."},
        400: {"description": "Algoritmo no válido o lista de POIs vacía."},
    },
)
def solve_itinerary(request: ItineraryRequest, background_tasks: BackgroundTasks):
    """
    Recibe el conjunto de POIs, las restricciones de viaje y el algoritmo deseado
    (`genetic_algorithm`, `pso` o `clonal`), genera un `job_id` único y lanza la optimización
    en segundo plano (mediante **Celery + Redis** si está disponible, o mediante **FastAPI BackgroundTasks**
    automáticamente en despliegues web sin Redis).

    Consulta posteriormente `GET /itineraries/status/{job_id}` para obtener el Frente de Pareto generado.
    """
    if not request.poi_data or len(request.poi_data) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Se requieren al menos el Hotel de origen (índice 0) y 1 POI turístico.",
        )

    raw_algo = (request.constraints.algorithm or request.algorithm or "genetic_algorithm").strip().lower()
    if raw_algo not in ALGORITMOS_SOPORTADOS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Algoritmo '{raw_algo}' no válido. "
                f"Opciones soportadas: 'genetic_algorithm' (NSGA-II), 'pso' (MOPSO), 'clonal' (MO-CLONALG)."
            ),
        )
    algorithm_key = ALGORITMOS_SOPORTADOS[raw_algo]

    job_id = str(uuid.uuid4())
    pois_payload = [poi.model_dump() for poi in request.poi_data]
    constraints_payload = request.constraints.model_dump()
    constraints_payload["algorithm"] = algorithm_key

    initial_job = {
        "job_id": job_id,
        "status": "PENDING",
        "algorithm_used": algorithm_key,
    }

    if _celery_redis_disponible():
        redis_client.set(f"job:{job_id}", json.dumps(initial_job), ex=86400)
        from tasks import generar_ruta_turistica
        generar_ruta_turistica.delay(job_id, pois_payload, constraints_payload, algorithm_key)
        mode = "celery"
    else:
        LOCAL_JOBS_STORE[job_id] = initial_job
        background_tasks.add_task(_ejecutar_job_local, job_id, pois_payload, constraints_payload, algorithm_key)
        mode = "local_background"

    return {
        "job_id": job_id,
        "status": "PENDING",
        "algorithm_used": algorithm_key,
        "execution_mode": mode,
    }


@app.get(
    "/itineraries/status/{job_id}",
    status_code=status.HTTP_200_OK,
    response_model=ItineraryStatusResponse,
    tags=["Planificación de Itinerarios"],
    summary="Consultar estado y soluciones de un trabajo de optimización",
    responses={
        200: {"description": "Estado del trabajo y, si finalizó, el Frente de Pareto completo."},
        404: {"description": "No se encontró el `job_id` solicitado."},
    },
)
def get_itinerary_status(job_id: str):
    """
    Devuelve el estado actual (`PENDING`, `RUNNING`, `COMPLETED`, `FAILED`) de un trabajo
    creado con `POST /itineraries/solve`. Cuando el estado es `COMPLETED`, incluye el arreglo
    `pareto_front_solutions` con los horarios detallados por día.
    """
    if job_id in LOCAL_JOBS_STORE:
        return LOCAL_JOBS_STORE[job_id]

    try:
        job_raw = redis_client.get(f"job:{job_id}")
    except Exception:
        job_raw = None

    if not job_raw:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No se encontró ningún trabajo de optimización con ID '{job_id}'.",
        )

    return json.loads(job_raw)


# --- Endpoints de Pruebas y Benchmark de Algoritmos ---

@app.post(
    "/algorithms/benchmark",
    status_code=status.HTTP_200_OK,
    tags=["Pruebas y Benchmark de Algoritmos"],
    summary="Probar y comparar desempeño de NSGA-II, MOPSO y MO-CLONALG",
    responses={
        200: {"description": "Métricas multiobjetivo de desempeño y comparación entre algoritmos."},
        400: {"description": "Parámetros inválidos."},
    },
)
def benchmark_algorithms(request: AlgorithmBenchmarkRequest):
    """
    Endpoint diseñado específicamente para **probar los algoritmos bio-inspirados de forma directa**
    sobre el catálogo integrado de **21 POIs reales de la CDMX** (sin necesidad de enviar manualmente los POIs).

    ### Métricas devueltas por algoritmo:
    - **`execution_time_seconds`**: Tiempo de cómputo total en segundos.
    - **`pareto_front_size`**: Cantidad de soluciones no dominadas encontradas.
    - **`hypervolume`**: Hipervolumen 2D (mayor es mejor; mide convergencia + amplitud del frente).
    - **`spacing`**: Espaciamiento de Schott (menor es mejor; mide uniformidad de distribución).
    - **`profit_stats` y `cost_stats_minutes`**: Mínimo, máximo y promedio de atractivo y tiempo de traslado.
    - **`set_coverage_matrix_pct`** *(si `algorithm="all"`)*: Matriz $C(A, B)$ indicando el % de soluciones de $B$ dominadas por $A$.
    """
    pois_payload = (
        [p.model_dump() for p in request.custom_poi_data]
        if request.custom_poi_data
        else CDMX_TEST_POIS
    )
    if len(pois_payload) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Se requieren al menos el Hotel de origen y 1 POI turístico.",
        )

    algoritmos_a_probar = (
        ["genetic_algorithm", "pso", "clonal"]
        if request.algorithm == "all"
        else [request.algorithm]
    )

    constraints_payload = {
        "days": request.days,
        "start_time": request.start_time,
        "t_max": request.t_max,
        "max_per_category": request.max_per_category,
        "dynamic_traffic": request.dynamic_traffic,
    }

    return ejecutar_benchmark_algoritmos(
        algoritmos=algoritmos_a_probar,
        pois=pois_payload,
        constraints=constraints_payload,
        population_size=request.population_size,
        iterations=request.iterations,
        seed=request.seed,
        include_solutions=request.include_solutions,
    )


# --- Endpoint de Simulación de Convergencia ---

@app.post(
    "/itineraries/animate",
    status_code=status.HTTP_200_OK,
    tags=["Simulación de Convergencia"],
    summary="Ejecutar simulación iteración por iteración para visualización",
    responses={
        200: {"description": "Traza completa de convergencia iteración por iteración."},
        400: {"description": "Algoritmo no válido o POIs insuficientes."},
    },
)
def animate_convergence(request: ConvergenceAnimationRequest):
    """
    Ejecuta en tiempo real el algoritmo seleccionado sobre los POIs proporcionados y retorna la traza
    completa fotograma a fotograma: posiciones en el espacio objetivo `(costo, atractivo)`, frentes de Pareto,
    operadores de cruza/mutación en NSGA-II, vectores de velocidad en MOPSO y progenitores/clones en MO-CLONALG.
    """
    if not request.poi_data or len(request.poi_data) < 2:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Se requieren al menos el Hotel de Origen y 1 POI turístico.",
        )

    raw_algo = (request.algorithm or request.constraints.algorithm or "genetic_algorithm").strip().lower()
    if raw_algo not in ALGORITMOS_SOPORTADOS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Algoritmo no soportado. Use 'genetic_algorithm', 'pso' o 'clonal'.",
        )
    algo_key = ALGORITMOS_SOPORTADOS[raw_algo]

    pois_payload = [poi.model_dump() for poi in request.poi_data]
    constraints_payload = request.constraints.model_dump()

    from simulador_convergencia import (
        simular_convergencia_nsga2,
        simular_convergencia_mopso,
        simular_convergencia_clonalg,
    )

    if algo_key == "pso":
        return simular_convergencia_mopso(
            pois=pois_payload,
            constraints=constraints_payload,
            num_particulas=request.population_size,
            num_iteraciones=request.iterations,
            semilla=request.seed,
        )
    elif algo_key == "clonal":
        return simular_convergencia_clonalg(
            pois=pois_payload,
            constraints=constraints_payload,
            num_anticuerpos=request.population_size,
            num_generaciones=request.iterations,
            semilla=request.seed,
        )
    else:
        return simular_convergencia_nsga2(
            pois=pois_payload,
            constraints=constraints_payload,
            poblacion_size=request.population_size,
            num_generaciones=request.iterations,
            semilla=request.seed,
        )


# --- Endpoint de Catálogo de POIs CDMX ---

@app.get(
    "/pois/catalog",
    status_code=status.HTTP_200_OK,
    response_model=PoiCatalogResponse,
    tags=["Catálogo de POIs CDMX"],
    summary="Obtener catálogo de 21 POIs reales de prueba en la CDMX",
)
def get_cdmx_pois_catalog():
    """
    Devuelve el hotel de origen (índice `0`) y las 20 atracciones turísticas reales de la CDMX
    con coordenadas GPS, categorías, ventanas horarias, duración de visita y puntuación de atractivo.
    """
    return {
        "total_pois": len(CDMX_TEST_POIS),
        "profit_model": PROFIT_MODEL_METADATA,
        "hotel": CDMX_TEST_POIS[0],
        "attractions": CDMX_TEST_POIS[1:],
    }


# --- Archivos Estáticos e Interfaz Web (Ocultos de Swagger UI) ---

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/", include_in_schema=False)
def read_root():
    """Sirve el Planificador de Rutas Turísticas CDMX."""
    return FileResponse("static/index.html")


@app.get("/animacion", include_in_schema=False)
def read_animation_app():
    """Sirve el Simulador de Convergencia Algorítmica."""
    return FileResponse("static/animacion.html")
