import math

def extraer_limites(frente_referencia):
    """
    Obtiene los límites globales (mínimos y máximos) de cada objetivo para el Frente de Pareto de Referencia.
    - frente_referencia: lista de tuplas [(profit, costo), (profit, costo), ...]
    
    Aplica un colchón del 5% al peor escenario (Punto Nadir) y al mejor escenario (Ideal)
    para evitar que las soluciones en el borde tengan mediciones nulas o de valor cero.
    
    Retorna: (limites_profit, limites_costo) -> ((nadir_p, ideal_p), (nadir_c, ideal_c))
    """
    if not frente_referencia:
        return ((0.0, 1.0), (1.0, 0.0))
        
    profits = [ind[0] for ind in frente_referencia]
    costos = [ind[1] for ind in frente_referencia]
    
    min_p, max_p = min(profits), max(profits)
    min_c, max_c = min(costos), max(costos)
    
    rango_p = max_p - min_p if max_p != min_p else 1.0
    rango_c = max_c - min_c if max_c != min_c else 1.0
    
    # PEOR escenario: Profit es mínimo, Costo es máximo. (Margen 5%)
    nadir_p = min_p - (0.05 * rango_p)
    nadir_c = max_c + (0.05 * rango_c)
    
    # MEJOR escenario: Profit es máximo, Costo es mínimo. (Margen 5%)
    ideal_p = max_p + (0.05 * rango_p)
    ideal_c = min_c - (0.05 * rango_c)
    
    return (nadir_p, ideal_p), (nadir_c, ideal_c)


def normalizar_punto(punto, limites_profit, limites_costo):
    """
    Toma las métricas reales y las estandariza al rango [0.0, 1.0] basado en los límites de Referencia.
    IMPORTANTE: Convierte ambos objetivos a "MAXIMIZACIÓN" en su forma normalizada para 
    permitir proyecciones hipervolumétricas uniformes.
    - 1.0 = Valor Ideal 
    - 0.0 = Valor Nadir (Peor escenario)
    """
    profit, costo = punto
    nadir_p, ideal_p = limites_profit
    nadir_c, ideal_c = limites_costo
    
    # Profit: (mayor profit -> más cerca de 1.0)
    rango_p = ideal_p - nadir_p
    norm_p = (profit - nadir_p) / rango_p if rango_p != 0 else 0.0
    
    # Costo: se minimiza, así que lo invertimos (menor costo -> más cerca de 1.0)
    rango_c = nadir_c - ideal_c
    norm_c = (nadir_c - costo) / rango_c if rango_c != 0 else 0.0
    
    # Capar negativos (por si una ejecución independiente genera un peor resultado que el Frente de Referencia)
    norm_p = max(0.0, min(1.0, norm_p))
    norm_c = max(0.0, min(1.0, norm_c))
    
    return (norm_p, norm_c)


def calcular_igd(frente_aprox, frente_ref, limites_profit, limites_costo):
    """
    Calcula la Inverse Generational Distance (IGD).
    Es la distancia euclidiana promedio desde CADA punto en el Frente de REFERENCIA
    hacia su punto más cercano en el Frente APROXIMADO (evaluado sobre espacio normalizado).
    """
    if not frente_aprox or not frente_ref:
        return float('inf')
        
    norm_ref = [normalizar_punto(p, limites_profit, limites_costo) for p in frente_ref]
    norm_aprox = [normalizar_punto(p, limites_profit, limites_costo) for p in frente_aprox]
    
    suma_distancias = 0.0
    
    for r in norm_ref:
        distancia_minima = float('inf')
        for a in norm_aprox:
            # Distancia euclidiana normalizada
            d = math.sqrt((r[0] - a[0])**2 + (r[1] - a[1])**2)
            if d < distancia_minima:
                distancia_minima = d
        suma_distancias += distancia_minima
        
    igd = suma_distancias / len(norm_ref)
    return igd


def calcular_hypervolume(frente_aprox, limites_profit, limites_costo):
    """
    Calcula el Hipervolumen (HV) en 2D.
    Ya que la normalización mapea AMBOS objetivos a MAXIMIZACIÓN en [0,1],
    el peor punto de referencia (Punto Nadir) se encuentra estáticamente en (0, 0).
    """
    if not frente_aprox:
        return 0.0
        
    norm_aprox = [normalizar_punto(p, limites_profit, limites_costo) for p in frente_aprox]
    
    # Ordenamos descendientemente por Profit (Eje X)
    norm_aprox.sort(key=lambda x: x[0], reverse=True)
    
    hv = 0.0
    altura_costo_actual = 0.0  # Nivel Y más alto cubierto por rectángulos anteriores
    
    for p in norm_aprox:
        profit_norm, costo_norm = p
        
        # Si este punto aporta una "altura" (Costo) que no ha sido cubierta previamente
        if costo_norm > altura_costo_actual:
            # Añadimos el área del bloque extra aportado por este individuo
            ancho = profit_norm
            alto = costo_norm - altura_costo_actual
            hv += ancho * alto
            altura_costo_actual = costo_norm
            
    return hv


def calcular_spacing(frente_aprox, limites_profit, limites_costo):
    """
    Calcula el Spacing (S), que mide la simetría y varianza de las separaciones
    geométricas entre las soluciones dentro del mismo Frente Aproximado.
    Utiliza distancia Manhattan (L1).
    """
    if len(frente_aprox) < 2:
        return 0.0
        
    norm_aprox = [normalizar_punto(p, limites_profit, limites_costo) for p in frente_aprox]
    
    distancias_vecinos = []
    
    for i, a in enumerate(norm_aprox):
        distancia_min = float('inf')
        for j, b in enumerate(norm_aprox):
            if i == j:
                continue
            # Distancia L1 (Manhattan) para cálculos de Spacing
            d = abs(a[0] - b[0]) + abs(a[1] - b[1])
            if d < distancia_min:
                distancia_min = d
        distancias_vecinos.append(distancia_min)
        
    media_d = sum(distancias_vecinos) / len(distancias_vecinos)
    
    # Varianza poblacional de distancias
    suma_errores = sum((d - media_d)**2 for d in distancias_vecinos)
    spacing = math.sqrt(suma_errores / (len(distancias_vecinos) - 1))
    
    return spacing
