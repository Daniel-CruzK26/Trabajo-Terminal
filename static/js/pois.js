// Catálogo curado de 21 POIs reales emblemáticos de la CDMX (Hotel + 20 atractivos)
// Profit calculado con Calificación Bayesiana (60%) + Popularidad Logarítmica (40%) de Google Maps en escala [10, 30]
const CDMX_POIS = [
    { poi_no: 0, poi_name: "Hotel Histórico Central (Zócalo)", category: 0, latitude: 19.4326, longitude: -99.1332, opened: 0, closed: 1440, service_time: 0, profit: 0.0, google_rating: 0.0, google_reviews: 0 },
    { poi_no: 1, poi_name: "Museo Nacional de Antropología", category: 1, latitude: 19.4260, longitude: -99.1862, opened: 540, closed: 1080, service_time: 110, profit: 26.62, google_rating: 4.8, google_reviews: 92000 },
    { poi_no: 2, poi_name: "Castillo de Chapultepec", category: 3, latitude: 19.4204, longitude: -99.1818, opened: 540, closed: 1050, service_time: 90, profit: 26.28, google_rating: 4.8, google_reviews: 85000 },
    { poi_no: 3, poi_name: "Palacio de Bellas Artes", category: 1, latitude: 19.4352, longitude: -99.1412, opened: 600, closed: 1140, service_time: 70, profit: 29.61, google_rating: 4.8, google_reviews: 190000 },
    { poi_no: 4, poi_name: "Templo Mayor", category: 3, latitude: 19.4349, longitude: -99.1314, opened: 540, closed: 1050, service_time: 80, profit: 19.89, google_rating: 4.7, google_reviews: 38000 },
    { poi_no: 5, poi_name: "Museo Frida Kahlo (Casa Azul)", category: 1, latitude: 19.3551, longitude: -99.1625, opened: 580, closed: 1100, service_time: 85, profit: 17.67, google_rating: 4.6, google_reviews: 58000 },
    { poi_no: 6, poi_name: "Centro de Coyoacán", category: 3, latitude: 19.3496, longitude: -99.1624, opened: 480, closed: 1320, service_time: 90, profit: 20.39, google_rating: 4.7, google_reviews: 45000 },
    { poi_no: 7, poi_name: "Museo Soumaya (Plaza Carso)", category: 1, latitude: 19.4407, longitude: -99.2046, opened: 600, closed: 1140, service_time: 90, profit: 25.68, google_rating: 4.8, google_reviews: 74000 },
    { poi_no: 8, poi_name: "Acuario Inbursa", category: 4, latitude: 19.4409, longitude: -99.2038, opened: 600, closed: 1100, service_time: 80, profit: 14.21, google_rating: 4.5, google_reviews: 62000 },
    { poi_no: 9, poi_name: "Basílica de Guadalupe", category: 5, latitude: 19.4848, longitude: -99.1176, opened: 480, closed: 1200, service_time: 85, profit: 28.24, google_rating: 4.8, google_reviews: 135000 },
    { poi_no: 10, poi_name: "Ángel de la Independencia", category: 3, latitude: 19.4270, longitude: -99.1677, opened: 420, closed: 1380, service_time: 35, profit: 23.87, google_rating: 4.7, google_reviews: 145000 },
    { poi_no: 11, poi_name: "Torre Latinoamericana (Mirador)", category: 5, latitude: 19.4339, longitude: -99.1406, opened: 540, closed: 1320, service_time: 55, profit: 18.13, google_rating: 4.6, google_reviews: 78000 },
    { poi_no: 12, poi_name: "Bosque de Chapultepec (Lago)", category: 2, latitude: 19.4194, longitude: -99.1903, opened: 420, closed: 1140, service_time: 75, profit: 30.00, google_rating: 4.8, google_reviews: 210000 },
    { poi_no: 13, poi_name: "Museo de Arte Moderno", category: 1, latitude: 19.4221, longitude: -99.1797, opened: 600, closed: 1080, service_time: 75, profit: 17.83, google_rating: 4.7, google_reviews: 19000 },
    { poi_no: 14, poi_name: "Monumento a la Revolución", category: 3, latitude: 19.4362, longitude: -99.1546, opened: 540, closed: 1260, service_time: 50, profit: 18.50, google_rating: 4.6, google_reviews: 98000 },
    { poi_no: 15, poi_name: "Parque México (Condesa)", category: 2, latitude: 19.4106, longitude: -99.1682, opened: 420, closed: 1380, service_time: 50, profit: 20.45, google_rating: 4.7, google_reviews: 46000 },
    { poi_no: 16, poi_name: "Museo Nacional de Arte (MUNAL)", category: 1, latitude: 19.4361, longitude: -99.1397, opened: 600, closed: 1080, service_time: 80, profit: 20.69, google_rating: 4.8, google_reviews: 24000 },
    { poi_no: 17, poi_name: "Alameda Central", category: 2, latitude: 19.4357, longitude: -99.1438, opened: 420, closed: 1380, service_time: 45, profit: 18.32, google_rating: 4.6, google_reviews: 88000 },
    { poi_no: 18, poi_name: "Biblioteca Vasconcelos", category: 5, latitude: 19.4478, longitude: -99.1508, opened: 510, closed: 1170, service_time: 65, profit: 19.56, google_rating: 4.7, google_reviews: 34000 },
    { poi_no: 19, poi_name: "Cineteca Nacional", category: 4, latitude: 19.3607, longitude: -99.1672, opened: 660, closed: 1320, service_time: 95, profit: 24.90, google_rating: 4.8, google_reviews: 62000 },
    { poi_no: 20, poi_name: "San Ángel y Plaza San Jacinto", category: 3, latitude: 19.3475, longitude: -99.1914, opened: 540, closed: 1200, service_time: 80, profit: 17.32, google_rating: 4.7, google_reviews: 16000 }
];

// Paleta de colores por día en el mapa vial
const DAY_COLORS = ['#06b6d4', '#8b5cf6', '#10b981', '#f59e0b', '#f43f5e'];
