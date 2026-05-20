import pandas as pd
import numpy as np
import math

def calcular_matriz_distancias(archivo_csv):
    """
    Calcula una matriz de costos tridimensional (N x N x 4).
    Simula las cuatro franjas horarias del día y aplica los factores de tráfico a las distancias reales aproximadas.
    Aplica un factor de circuidad de 1.3 para aproximar el trazado de calles real en CDMX a partir de la distancia euclidiana.
    
    Franja 0: Madrugada (x1)
    Franja 1: Pico Matutino (x2.06)
    Franja 2: Mediodía (x1.75)
    Franja 3: Pico Nocturno (x2.67)
    """
    df = pd.read_csv(archivo_csv)
    n = len(df)
    
    factores_trafico = [1.0, 2.06, 1.75, 2.67]
    matriz_costos_3d = [[[0.0 for _ in range(4)] for _ in range(n)] for _ in range(n)]
    
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
                
            x1, y1 = df.loc[i, 'XCOORD.'], df.loc[i, 'YCOORD.']
            x2, y2 = df.loc[j, 'XCOORD.'], df.loc[j, 'YCOORD.']
            
            # Distancia euclidiana base
            dist_euclidiana = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            # Factor de circuidad de 1.3 para aproximar la distancia real de viaje en auto
            dist_base = dist_euclidiana * 1.3
            
            # Multiplicar distancia base por cada factor temporal
            for franja in range(4):
                matriz_costos_3d[i][j][franja] = dist_base * factores_trafico[franja]
                
    return matriz_costos_3d


def calcular_matriz_costos_pois(pois):
    """
    Calcula una matriz de costos tridimensional (N x N x 4) a partir de una lista de POIs.
    Utiliza Pyproj para transformar las coordenadas de latitud y longitud a UTM Zona 14N (EPSG:32614).
    Aplica un factor de circuidad de 1.3 para aproximar el trayecto real de calles en la CDMX.
    Divide la distancia en metros por 583.33 m/min (35 km/h) para obtener el tiempo de viaje base en minutos.
    Aplica los factores de tráfico temporales:
    Franja 0: Madrugada (x1.0)
    Franja 1: Pico Matutino (x2.06)
    Franja 2: Mediodía (x1.75)
    Franja 3: Pico Nocturno (x2.67)
    """
    from pyproj import Transformer
    n = len(pois)
    # CDMX UTM Zona 14N: EPSG:32614. GPS: EPSG:4326
    # always_xy=True para pasar (lon, lat) y recibir (x, y)
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:32614", always_xy=True)
    
    coords_proyectadas = []
    for poi in pois:
        lon = poi["longitude"]
        lat = poi["latitude"]
        x, y = transformer.transform(lon, lat)
        coords_proyectadas.append((x, y))
        
    factores_trafico = [1.0, 2.06, 1.75, 2.67]
    matriz_costos_3d = [[[0.0 for _ in range(4)] for _ in range(n)] for _ in range(n)]
    
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
                
            x1, y1 = coords_proyectadas[i]
            x2, y2 = coords_proyectadas[j]
            
            # Distancia euclidiana en metros
            dist_euclidiana = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            # Factor de circuidad de 1.3 para aproximar el recorrido por calles reales de CDMX
            dist_base = dist_euclidiana * 1.3
            
            # Tiempo base en minutos a 35 km/h (583.33 m/min)
            tiempo_base = dist_base / 583.33
            
            # Multiplicar tiempo base por cada factor de tráfico
            for franja in range(4):
                matriz_costos_3d[i][j][franja] = tiempo_base * factores_trafico[franja]
                
    return matriz_costos_3d

