import pandas as pd
import numpy as np
import math

def calcular_matriz_distancias(ruta_archivo):
    """
    Lee el archivo CSV que contiene la información de los nodos y construye una 
    matriz de distancias euclidianas.
    
    Como la distancia entre A->B es la misma que B->A (costo simétrico), 
    solo se llena la parte superior de la diagonal principal.
    La diagonal principal será 0 (distancia de un nodo a sí mismo).
    La parte inferior de la diagonal también permanecerá en 0 para ahorrar cálculos.
    """
    # Leer el archivo CSV
    df = pd.read_csv(ruta_archivo)
    
    # Extraer las coordenadas X y Y
    x_coords = df['XCOORD.'].values
    y_coords = df['YCOORD.'].values
    
    num_nodos = len(df)
    
    # Inicializar una matriz de num_nodos x num_nodos con ceros
    matriz_distancias = np.zeros((num_nodos, num_nodos))
    
    # Calcular la distancia euclidiana llenando solo la parte superior de la matriz
    for i in range(num_nodos):
        for j in range(i + 1, num_nodos):
            distancia = math.sqrt((x_coords[i] - x_coords[j])**2 + (y_coords[i] - y_coords[j])**2)
            matriz_distancias[i][j] = distancia
            
    return matriz_distancias
