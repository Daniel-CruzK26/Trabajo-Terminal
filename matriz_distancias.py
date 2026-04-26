import pandas as pd
import numpy as np
import math

def calcular_matriz_distancias(archivo_csv):
    """
    Calcula una matriz de costos tridimensional (N x N x 4).
    Simula las cuatro franjas horarias del día y aplica los factores de tráfico a las distancias euclidianas.
    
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
            dist_base = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            # Multiplicar distancia base por cada factor temporal
            for franja in range(4):
                matriz_costos_3d[i][j][franja] = dist_base * factores_trafico[franja]
                
    return matriz_costos_3d
