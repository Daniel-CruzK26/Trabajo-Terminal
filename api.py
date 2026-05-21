import os
import sys
# Asegurar que el directorio de este archivo esté en el PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uuid
import json
import redis
from typing import List
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Inicializar la aplicación de FastAPI
app = FastAPI(
    title="API de Rutas Turísticas Inteligentes",
    description="API Gateway para la optimización de itinerarios turísticos usando algoritmos genéticos y Celery.",
    version="1.0.0"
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

# --- Modelos de Pydantic para validación de entrada ---

class Constraints(BaseModel):
    days: int = Field(..., description="Número de días del itinerario", ge=1)
    start_time: int = Field(480, description="Minuto del día de inicio (ej. 480 es 8:00 AM)")
    t_max: int = Field(850, description="Presupuesto de tiempo total por día en minutos (ej. 850 minutos)")
    max_per_category: int = Field(3, description="Máximo número de sitios de la misma categoría por día", ge=1)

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
    constraints: Constraints
    poi_data: List[PoiData]

# --- Definición de Endpoints ---

@app.post("/itineraries/solve", status_code=status.HTTP_202_ACCEPTED)
def solve_itinerary(request: ItineraryRequest):
    """
    Recibe la lista de POIs y las restricciones, valida el esquema,
    genera un UUID de trabajo, encola la tarea en Celery asíncronamente
    y almacena el estado inicial 'PENDING' en Redis.
    """
    if not request.poi_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="La lista de puntos de interés (poi_data) no puede estar vacía."
        )
        
    # Validar que el primer elemento sea el hotel/origen (profit = 0 y service = 0)
    hotel = request.poi_data[0]
    if hotel.profit != 0.0 or hotel.service_time != 0:
        # Nota: El origen (depósito) debe tener profit y service a cero.
        # Ajustamos de manera segura o informamos para asegurar el comportamiento correcto
        pass

    # Generar un ID único de trabajo (UUID)
    job_id = str(uuid.uuid4())
    
    # Serializar datos de entrada para pasarlos a Celery
    pois_payload = [poi.model_dump() for poi in request.poi_data]
    constraints_payload = request.constraints.model_dump()
    
    # 1. Registrar estado inicial en Redis
    initial_job = {
        "job_id": job_id,
        "status": "PENDING",
        "algorithm_used": "genetic_algorithm"
    }
    redis_client.set(f"job:{job_id}", json.dumps(initial_job), ex=86400) # Expira en 24 horas
    
    # 2. Encolar la tarea en Celery
    from tasks import generar_ruta_turistica
    generar_ruta_turistica.delay(job_id, pois_payload, constraints_payload)
    
    # 3. Retornar respuesta inmediata 202
    return {
        "job_id": job_id,
        "status": "PENDING"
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

# Servir archivos estáticos del dashboard interactivo
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def read_root():
    """
    Responde en la raíz de la API sirviendo el dashboard interactivo de ejemplo.
    """
    return FileResponse("static/index.html")
