import math
import numpy as np


# Catálogo base de 21 POIs reales de la CDMX (Hotel + 20 atracciones)
# con calificaciones promedio (google_rating) y volumen de reseñas (google_reviews) de Google Maps.
CDMX_POIS_RAW = [
    {
        "poi_no": 0,
        "poi_name": "Hotel Histórico Central (Zócalo)",
        "category": 0,
        "latitude": 19.4326,
        "longitude": -99.1332,
        "opened": 0,
        "closed": 1440,
        "service_time": 0,
        "google_rating": 0.0,
        "google_reviews": 0,
    },
    {
        "poi_no": 1,
        "poi_name": "Museo Nacional de Antropología",
        "category": 1,
        "latitude": 19.4260,
        "longitude": -99.1862,
        "opened": 540,
        "closed": 1080,
        "service_time": 110,
        "google_rating": 4.8,
        "google_reviews": 92000,
    },
    {
        "poi_no": 2,
        "poi_name": "Castillo de Chapultepec",
        "category": 3,
        "latitude": 19.4204,
        "longitude": -99.1818,
        "opened": 540,
        "closed": 1050,
        "service_time": 90,
        "google_rating": 4.8,
        "google_reviews": 85000,
    },
    {
        "poi_no": 3,
        "poi_name": "Palacio de Bellas Artes",
        "category": 1,
        "latitude": 19.4352,
        "longitude": -99.1412,
        "opened": 600,
        "closed": 1140,
        "service_time": 70,
        "google_rating": 4.8,
        "google_reviews": 190000,
    },
    {
        "poi_no": 4,
        "poi_name": "Templo Mayor",
        "category": 3,
        "latitude": 19.4349,
        "longitude": -99.1314,
        "opened": 540,
        "closed": 1050,
        "service_time": 80,
        "google_rating": 4.7,
        "google_reviews": 38000,
    },
    {
        "poi_no": 5,
        "poi_name": "Museo Frida Kahlo (Casa Azul)",
        "category": 1,
        "latitude": 19.3551,
        "longitude": -99.1625,
        "opened": 580,
        "closed": 1100,
        "service_time": 85,
        "google_rating": 4.6,
        "google_reviews": 58000,
    },
    {
        "poi_no": 6,
        "poi_name": "Centro de Coyoacán",
        "category": 3,
        "latitude": 19.3496,
        "longitude": -99.1624,
        "opened": 480,
        "closed": 1320,
        "service_time": 90,
        "google_rating": 4.7,
        "google_reviews": 45000,
    },
    {
        "poi_no": 7,
        "poi_name": "Museo Soumaya (Plaza Carso)",
        "category": 1,
        "latitude": 19.4407,
        "longitude": -99.2046,
        "opened": 600,
        "closed": 1140,
        "service_time": 90,
        "google_rating": 4.8,
        "google_reviews": 74000,
    },
    {
        "poi_no": 8,
        "poi_name": "Acuario Inbursa",
        "category": 4,
        "latitude": 19.4409,
        "longitude": -99.2038,
        "opened": 600,
        "closed": 1100,
        "service_time": 80,
        "google_rating": 4.5,
        "google_reviews": 62000,
    },
    {
        "poi_no": 9,
        "poi_name": "Basílica de Guadalupe",
        "category": 5,
        "latitude": 19.4848,
        "longitude": -99.1176,
        "opened": 480,
        "closed": 1200,
        "service_time": 85,
        "google_rating": 4.8,
        "google_reviews": 135000,
    },
    {
        "poi_no": 10,
        "poi_name": "Ángel de la Independencia",
        "category": 3,
        "latitude": 19.4270,
        "longitude": -99.1677,
        "opened": 420,
        "closed": 1380,
        "service_time": 35,
        "google_rating": 4.7,
        "google_reviews": 145000,
    },
    {
        "poi_no": 11,
        "poi_name": "Torre Latinoamericana (Mirador)",
        "category": 5,
        "latitude": 19.4339,
        "longitude": -99.1406,
        "opened": 540,
        "closed": 1320,
        "service_time": 55,
        "google_rating": 4.6,
        "google_reviews": 78000,
    },
    {
        "poi_no": 12,
        "poi_name": "Bosque de Chapultepec (Lago)",
        "category": 2,
        "latitude": 19.4194,
        "longitude": -99.1903,
        "opened": 420,
        "closed": 1140,
        "service_time": 75,
        "google_rating": 4.8,
        "google_reviews": 210000,
    },
    {
        "poi_no": 13,
        "poi_name": "Museo de Arte Moderno",
        "category": 1,
        "latitude": 19.4221,
        "longitude": -99.1797,
        "opened": 600,
        "closed": 1080,
        "service_time": 75,
        "google_rating": 4.7,
        "google_reviews": 19000,
    },
    {
        "poi_no": 14,
        "poi_name": "Monumento a la Revolución",
        "category": 3,
        "latitude": 19.4362,
        "longitude": -99.1546,
        "opened": 540,
        "closed": 1260,
        "service_time": 50,
        "google_rating": 4.6,
        "google_reviews": 98000,
    },
    {
        "poi_no": 15,
        "poi_name": "Parque México (Condesa)",
        "category": 2,
        "latitude": 19.4106,
        "longitude": -99.1682,
        "opened": 420,
        "closed": 1380,
        "service_time": 50,
        "google_rating": 4.7,
        "google_reviews": 46000,
    },
    {
        "poi_no": 16,
        "poi_name": "Museo Nacional de Arte (MUNAL)",
        "category": 1,
        "latitude": 19.4361,
        "longitude": -99.1397,
        "opened": 600,
        "closed": 1080,
        "service_time": 80,
        "google_rating": 4.8,
        "google_reviews": 24000,
    },
    {
        "poi_no": 17,
        "poi_name": "Alameda Central",
        "category": 2,
        "latitude": 19.4357,
        "longitude": -99.1438,
        "opened": 420,
        "closed": 1380,
        "service_time": 45,
        "google_rating": 4.6,
        "google_reviews": 88000,
    },
    {
        "poi_no": 18,
        "poi_name": "Biblioteca Vasconcelos",
        "category": 5,
        "latitude": 19.4478,
        "longitude": -99.1508,
        "opened": 510,
        "closed": 1170,
        "service_time": 65,
        "google_rating": 4.7,
        "google_reviews": 34000,
    },
    {
        "poi_no": 19,
        "poi_name": "Cineteca Nacional",
        "category": 4,
        "latitude": 19.3607,
        "longitude": -99.1672,
        "opened": 660,
        "closed": 1320,
        "service_time": 95,
        "google_rating": 4.8,
        "google_reviews": 62000,
    },
    {
        "poi_no": 20,
        "poi_name": "San Ángel y Plaza San Jacinto",
        "category": 3,
        "latitude": 19.3475,
        "longitude": -99.1914,
        "opened": 540,
        "closed": 1200,
        "service_time": 80,
        "google_rating": 4.7,
        "google_reviews": 16000,
    },
]


def calcular_profits_google_maps(
    pois_raw,
    alpha=0.60,
    beta=0.40,
    scale_min=10.0,
    scale_max=30.0,
):
    """
    Calcula el profit turístico de cada POI a partir de su calificación promedio (r_i)
    y volumen de reseñas (v_i) en Google Maps utilizando:

      1) Calificación Bayesiana (estimador IMDb / shrinkage):
             R_bayes_i = (v_i * r_i + m * C) / (v_i + m)
         donde C es la calificación promedio global del catálogo y m es el percentil 25
         de reseñas como umbral de confianza estadística.

      2) Popularidad Logarítmica:
             L_i = log10(v_i + 1)

      3) Normalización Min-Max y combinación lineal escalada a [scale_min, scale_max]:
             profit_i = scale_min + (scale_max - scale_min) * (alpha * R_norm_i + beta * L_norm_i)

    El nodo 0 (Hotel / origen) mantiene siempre profit = 0.0.
    """
    atracciones = [p for p in pois_raw if p["poi_no"] != 0]
    ratings = np.array([float(p["google_rating"]) for p in atracciones], dtype=float)
    reviews = np.array([float(p["google_reviews"]) for p in atracciones], dtype=float)

    C = float(np.mean(ratings))
    m = float(np.percentile(reviews, 25))

    r_bayes = (reviews * ratings + m * C) / (reviews + m)
    log_pop = np.log10(reviews + 1.0)

    r_min, r_max = float(r_bayes.min()), float(r_bayes.max())
    l_min, l_max = float(log_pop.min()), float(log_pop.max())

    r_span = (r_max - r_min) if r_max > r_min else 1.0
    l_span = (l_max - l_min) if l_max > l_min else 1.0

    r_norm = (r_bayes - r_min) / r_span
    l_norm = (log_pop - l_min) / l_span

    scores = scale_min + (scale_max - scale_min) * (alpha * r_norm + beta * l_norm)

    score_map = {}
    for p, sc, rb in zip(atracciones, scores, r_bayes):
        score_map[p["poi_no"]] = (round(float(sc), 2), round(float(rb), 4))

    pois_calculados = []
    for p in pois_raw:
        item = dict(p)
        if item["poi_no"] == 0:
            item["profit"] = 0.0
            item["bayesian_rating"] = 0.0
        else:
            sc, rb = score_map[item["poi_no"]]
            item["profit"] = sc
            item["bayesian_rating"] = rb
        pois_calculados.append(item)

    metadata = {
        "formula": "profit = 10 + 20 * (0.60 * R_bayes_norm + 0.40 * log10(reviews + 1)_norm)",
        "alpha_rating_weight": alpha,
        "beta_popularity_weight": beta,
        "scale_range": [scale_min, scale_max],
        "global_mean_rating_C": round(C, 4),
        "confidence_threshold_reviews_m": round(m, 1),
    }
    return pois_calculados, metadata


CDMX_POIS_CON_PROFIT, PROFIT_MODEL_METADATA = calcular_profits_google_maps(CDMX_POIS_RAW)
