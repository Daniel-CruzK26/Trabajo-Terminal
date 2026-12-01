// Catálogo interno de POIs reales de la CDMX (no visible como lista en la interfaz)
// Profit calculado con Calificación Bayesiana (60%) + Popularidad Logarítmica (40%) de Google Maps en escala [10, 30]
const PLANNER_POIS = [
    { poi_no: 0, poi_name: "Hotel Histórico Central (Zócalo)", category: 0, latitude: 19.4326, longitude: -99.1332, opened: 0, closed: 1440, service_time: 0, profit: 0.0, google_rating: 0.0, google_reviews: 0, image: null },
    { poi_no: 1, poi_name: "Museo Nacional de Antropología", category: 1, latitude: 19.4260, longitude: -99.1862, opened: 540, closed: 1080, service_time: 110, profit: 26.62, google_rating: 4.8, google_reviews: 92000, image: "/static/img/museo_antropolgia.jpeg" },
    { poi_no: 2, poi_name: "Castillo de Chapultepec", category: 3, latitude: 19.4204, longitude: -99.1818, opened: 540, closed: 1050, service_time: 90, profit: 26.28, google_rating: 4.8, google_reviews: 85000, image: "/static/img/castillo_chapultepec.jpeg" },
    { poi_no: 3, poi_name: "Palacio de Bellas Artes", category: 1, latitude: 19.4352, longitude: -99.1412, opened: 600, closed: 1140, service_time: 70, profit: 29.61, google_rating: 4.8, google_reviews: 190000, image: "/static/img/palacio_bellas_artes.jpg" },
    { poi_no: 4, poi_name: "Templo Mayor", category: 3, latitude: 19.4349, longitude: -99.1314, opened: 540, closed: 1050, service_time: 80, profit: 19.89, google_rating: 4.7, google_reviews: 38000, image: "/static/img/templo_mayor.jpg" },
    { poi_no: 5, poi_name: "Museo Frida Kahlo (Casa Azul)", category: 1, latitude: 19.3551, longitude: -99.1625, opened: 580, closed: 1100, service_time: 85, profit: 17.67, google_rating: 4.6, google_reviews: 58000, image: "/static/img/museo_frida_khalo.jpeg" },
    { poi_no: 6, poi_name: "Centro de Coyoacán", category: 3, latitude: 19.3496, longitude: -99.1624, opened: 480, closed: 1320, service_time: 90, profit: 20.39, google_rating: 4.7, google_reviews: 45000, image: "/static/img/centro_coyoacan.jpeg" },
    { poi_no: 7, poi_name: "Museo Soumaya (Plaza Carso)", category: 1, latitude: 19.4407, longitude: -99.2046, opened: 600, closed: 1140, service_time: 90, profit: 25.68, google_rating: 4.8, google_reviews: 74000, image: "/static/img/museo_soumaya.jpeg" },
    { poi_no: 8, poi_name: "Acuario Inbursa", category: 4, latitude: 19.4409, longitude: -99.2038, opened: 600, closed: 1100, service_time: 80, profit: 14.21, google_rating: 4.5, google_reviews: 62000, image: "/static/img/acuario.jpeg" },
    { poi_no: 9, poi_name: "Basílica de Guadalupe", category: 5, latitude: 19.4848, longitude: -99.1176, opened: 480, closed: 1200, service_time: 85, profit: 28.24, google_rating: 4.8, google_reviews: 135000, image: "/static/img/basilica.jpeg" },
    { poi_no: 10, poi_name: "Ángel de la Independencia", category: 3, latitude: 19.4270, longitude: -99.1677, opened: 420, closed: 1380, service_time: 35, profit: 23.87, google_rating: 4.7, google_reviews: 145000, image: "/static/img/angel_independencia.jpg" },
    { poi_no: 11, poi_name: "Torre Latinoamericana (Mirador)", category: 5, latitude: 19.4339, longitude: -99.1406, opened: 540, closed: 1320, service_time: 55, profit: 18.13, google_rating: 4.6, google_reviews: 78000, image: "/static/img/mirador_torre.jpeg" },
    { poi_no: 12, poi_name: "Bosque de Chapultepec (Lago)", category: 2, latitude: 19.4194, longitude: -99.1903, opened: 420, closed: 1140, service_time: 75, profit: 30.00, google_rating: 4.8, google_reviews: 210000, image: "/static/img/Bosque_chapultepec_lago.jpeg" },
    { poi_no: 13, poi_name: "Museo de Arte Moderno", category: 1, latitude: 19.4221, longitude: -99.1797, opened: 600, closed: 1080, service_time: 75, profit: 17.83, google_rating: 4.7, google_reviews: 19000, image: "/static/img/museo_arte_moderno.jpeg" },
    { poi_no: 14, poi_name: "Monumento a la Revolución", category: 3, latitude: 19.4362, longitude: -99.1546, opened: 540, closed: 1260, service_time: 50, profit: 18.50, google_rating: 4.6, google_reviews: 98000, image: "/static/img/monumento.jpg" },
    { poi_no: 15, poi_name: "Parque México (Condesa)", category: 2, latitude: 19.4106, longitude: -99.1682, opened: 420, closed: 1380, service_time: 50, profit: 20.45, google_rating: 4.7, google_reviews: 46000, image: "/static/img/parque_mexico.jpeg" },
    { poi_no: 16, poi_name: "Museo Nacional de Arte (MUNAL)", category: 1, latitude: 19.4361, longitude: -99.1397, opened: 600, closed: 1080, service_time: 80, profit: 20.69, google_rating: 4.8, google_reviews: 24000, image: "/static/img/museo_nacional_arte.jpg.webp" },
    { poi_no: 17, poi_name: "Alameda Central", category: 2, latitude: 19.4357, longitude: -99.1438, opened: 420, closed: 1380, service_time: 45, profit: 18.32, google_rating: 4.6, google_reviews: 88000, image: "/static/img/alameda.jpeg" },
    { poi_no: 18, poi_name: "Biblioteca Vasconcelos", category: 5, latitude: 19.4478, longitude: -99.1508, opened: 510, closed: 1170, service_time: 65, profit: 19.56, google_rating: 4.7, google_reviews: 34000, image: "/static/img/biblioteca_vasconcelos.jpeg" },
    { poi_no: 19, poi_name: "Cineteca Nacional", category: 4, latitude: 19.3607, longitude: -99.1672, opened: 660, closed: 1320, service_time: 95, profit: 24.90, google_rating: 4.8, google_reviews: 62000, image: "/static/img/cineteca_nacional.jpeg" },
    { poi_no: 20, poi_name: "San Ángel y Plaza San Jacinto", category: 3, latitude: 19.3475, longitude: -99.1914, opened: 540, closed: 1200, service_time: 80, profit: 17.32, google_rating: 4.7, google_reviews: 16000, image: "/static/img/san_angel.jpeg" }
];

const POI_BY_ID = new Map(PLANNER_POIS.map(p => [p.poi_no, p]));
const OSRM_CACHE = new Map();

// Estado de la interfaz
let selectedItineraries = [];
let activeItineraryIdx = 0;
let activeDayNumber = 1;
let currentStartTimeStr = "08:00";

let plannerMap = null;
let routeLayer = null;
let markersLayer = null;
let currentRenderToken = 0;

document.addEventListener('DOMContentLoaded', () => {
    initPlannerMap();
    window.addEventListener('resize', () => {
        if (plannerMap) plannerMap.invalidateSize();
    });
});

function initPlannerMap() {
    plannerMap = L.map('plannerMap', {
        center: [19.4200, -99.1600],
        zoom: 12,
        zoomControl: true
    });

    // Capa oficial de OpenStreetMap (100% libre, sin API Key)
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
        maxZoom: 19
    }).addTo(plannerMap);

    routeLayer = L.layerGroup().addTo(plannerMap);
    markersLayer = L.layerGroup().addTo(plannerMap);
}

function parseTimeToMinutes(hhmmStr) {
    if (!hhmmStr) return null;
    const match = hhmmStr.trim().match(/^(\d{1,2}):(\d{2})$/);
    if (!match) return null;
    const h = parseInt(match[1], 10);
    const m = parseInt(match[2], 10);
    if (h < 0 || h > 23 || m < 0 || m > 59) return null;
    return h * 60 + m;
}

function formatDuration(minutes) {
    const mins = Math.round(minutes);
    const h = Math.floor(mins / 60);
    const m = mins % 60;
    if (h === 0) return `${m} min`;
    if (m === 0) return `${h} h`;
    return `${h} h ${m} min`;
}

// Selecciona únicamente 5 itinerarios inclinados hacia el espacio de alto costo
function selectFiveMidCostItineraries(solutions) {
    if (!Array.isArray(solutions) || solutions.length === 0) return [];

    // Filtrar soluciones con al menos 1 atracción real
    const valid = solutions.filter(sol => {
        const stops = (sol.itinerary_schedule || []).reduce(
            (acc, d) => acc + (d.route_sequence ? d.route_sequence.length : 0),
            0
        );
        return stops > 0;
    });

    if (valid.length === 0) return [];

    // Ordenar por costo (tiempo de traslado) ascendente
    const sorted = [...valid].sort((a, b) => {
        const ca = a.objectives_vector?.total_travel_time_minutes ?? 0;
        const cb = b.objectives_vector?.total_travel_time_minutes ?? 0;
        return ca - cb;
    });

    const n = sorted.length;
    if (n <= 5) return sorted;

    // Tomar 5 itinerarios ubicados en la zona de alto costo del frente de Pareto
    return sorted.slice(n - 5, n);
}

async function generateItineraries() {
    const days = parseInt(document.getElementById('inp-days').value, 10);
    const startStr = document.getElementById('inp-start-time').value.trim();
    const endStr = document.getElementById('inp-end-time').value.trim();

    if (isNaN(days) || days < 1 || days > 7) {
        alert('Ingresa una duración válida (entre 1 y 7 días).');
        return;
    }

    const startMin = parseTimeToMinutes(startStr);
    const endMin = parseTimeToMinutes(endStr);

    if (startMin === null || endMin === null) {
        alert('Ingresa horarios válidos en formato HH:MM (ej. 08:00 y 18:00).');
        return;
    }

    const tMax = endMin - startMin;
    if (tMax <= 0) {
        alert('La hora de regreso debe ser posterior a la hora de inicio.');
        return;
    }

    currentStartTimeStr = startStr;

    const btn = document.getElementById('btn-generate');
    const stateBox = document.getElementById('state-box');
    const resultsSection = document.getElementById('results-section');

    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Generando...';
    resultsSection.classList.remove('visible');
    stateBox.style.display = 'flex';
    stateBox.innerHTML = '<div class="state-spinner"></div><span>Generando itinerarios...</span>';

    const payloadPois = PLANNER_POIS.map(({ image, ...rest }) => rest);

    try {
        const resp = await fetch('/itineraries/solve', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                algorithm: 'clonal',
                constraints: {
                    days: days,
                    start_time: startMin,
                    t_max: tMax,
                    max_per_category: 3
                },
                poi_data: payloadPois
            })
        });

        if (!resp.ok) {
            throw new Error(`Error HTTP ${resp.status}`);
        }

        const data = await resp.json();
        const result = await pollJobStatus(data.job_id);

        selectedItineraries = selectFiveMidCostItineraries(result.pareto_front_solutions || []);

        if (selectedItineraries.length === 0) {
            stateBox.innerHTML = '<span>No se encontraron rutas factibles para el horario seleccionado.</span>';
            return;
        }

        activeItineraryIdx = 0;
        activeDayNumber = 1;

        stateBox.style.display = 'none';
        resultsSection.classList.add('visible');

        renderItineraryCards();
        renderActiveItinerary();

        setTimeout(() => {
            if (plannerMap) plannerMap.invalidateSize();
        }, 120);
    } catch (err) {
        console.error(err);
        stateBox.style.display = 'flex';
        stateBox.innerHTML = `<span>No fue posible generar los itinerarios (${err.message}).</span>`;
    } finally {
        btn.disabled = false;
        btn.innerHTML = 'Generar itinerarios';
    }
}

async function pollJobStatus(jobId) {
    const maxAttempts = 120;
    for (let i = 0; i < maxAttempts; i++) {
        const res = await fetch(`/itineraries/status/${jobId}`);
        if (!res.ok) throw new Error(`Error consultando estado (${res.status})`);
        const data = await res.json();
        if (data.status === 'COMPLETED') return data;
        if (data.status === 'FAILED') throw new Error(data.error || 'Error interno en el algoritmo');
        await new Promise(resolve => setTimeout(resolve, 650));
    }
    throw new Error('Tiempo de espera agotado');
}

function renderItineraryCards() {
    const grid = document.getElementById('itineraries-grid');
    grid.innerHTML = '';

    selectedItineraries.forEach((sol, idx) => {
        const schedule = sol.itinerary_schedule || [];
        const totalStops = schedule.reduce((acc, d) => acc + (d.route_sequence?.length || 0), 0);
        const travelMin = sol.objectives_vector?.total_travel_time_minutes ?? 0;

        const card = document.createElement('button');
        card.type = 'button';
        card.className = `itinerary-card ${idx === activeItineraryIdx ? 'active' : ''}`;
        card.onclick = () => {
            activeItineraryIdx = idx;
            activeDayNumber = 1;
            renderItineraryCards();
            renderActiveItinerary();
        };

        card.innerHTML = `
            <div class="itinerary-card-top">
                <span class="itinerary-title">Itinerario ${idx + 1}</span>
                <span class="itinerary-badge">${totalStops} sitios</span>
            </div>
            <div class="itinerary-meta">
                <span>${schedule.length} ${schedule.length === 1 ? 'día' : 'días'}</span>
                <span>Traslado total: ${formatDuration(travelMin)}</span>
            </div>
        `;
        grid.appendChild(card);
    });
}

function renderActiveItinerary() {
    const sol = selectedItineraries[activeItineraryIdx];
    if (!sol) return;

    const schedule = sol.itinerary_schedule || [];
    if (activeDayNumber > schedule.length) activeDayNumber = 1;

    renderDayTabs(schedule);

    const dayObj = schedule.find(d => d.day === activeDayNumber) || schedule[0];
    if (!dayObj) return;

    renderAttractionsList(dayObj);
    renderDayOnMap(dayObj);
}

function renderDayTabs(schedule) {
    const container = document.getElementById('day-tabs');
    container.innerHTML = '';

    schedule.forEach(d => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `day-tab ${d.day === activeDayNumber ? 'active' : ''}`;
        btn.textContent = `Día ${d.day}`;
        btn.onclick = () => {
            activeDayNumber = d.day;
            renderActiveItinerary();
        };
        container.appendChild(btn);
    });
}

function getInitials(name) {
    return (name || 'CDMX')
        .split(' ')
        .filter(w => w.length > 2)
        .slice(0, 2)
        .map(w => w[0].toUpperCase())
        .join('') || 'POI';
}

function renderAttractionsList(dayObj) {
    const listEl = document.getElementById('attractions-list');
    const titleEl = document.getElementById('attractions-title');
    titleEl.textContent = `Día ${dayObj.day}`;
    listEl.innerHTML = '';

    const hotel = PLANNER_POIS[0];
    const stops = dayObj.route_sequence || [];

    // Salida del punto de origen
    const startEl = document.createElement('div');
    startEl.className = 'stop-endpoint';
    startEl.onclick = () => plannerMap && plannerMap.flyTo([hotel.latitude, hotel.longitude], 15);
    startEl.innerHTML = `
        <strong>Salida · ${hotel.poi_name}</strong>
        <span>${currentStartTimeStr}</span>
    `;
    listEl.appendChild(startEl);

    if (stops.length === 0) {
        const empty = document.createElement('div');
        empty.style.cssText = 'padding:1.5rem; text-align:center; color:var(--text-muted); font-size:0.86rem;';
        empty.textContent = 'Sin atracciones asignadas para este día.';
        listEl.appendChild(empty);
        return;
    }

    stops.forEach((st, idx) => {
        const poiMeta = POI_BY_ID.get(st.poi_id) || {};
        const card = document.createElement('div');
        card.className = 'attraction-card';

        if (poiMeta.latitude && poiMeta.longitude) {
            card.onclick = () => plannerMap && plannerMap.flyTo([poiMeta.latitude, poiMeta.longitude], 16);
        }

        const initials = getInitials(st.poi_name);
        const thumbHtml = poiMeta.image
            ? `<img src="${poiMeta.image}" alt="${st.poi_name}" loading="lazy" onerror="this.remove()">`
            : `<div class="attraction-thumb-fallback">${initials}</div>`;

        card.innerHTML = `
            <div class="attraction-thumb">
                ${thumbHtml}
                <span class="stop-index-pill">${idx + 1}</span>
            </div>
            <div class="attraction-body">
                <div class="attraction-name">${st.poi_name}</div>
                <div class="attraction-times">
                    <div class="time-chip">
                        <span class="time-chip-label">Llegada</span>
                        <span class="time-chip-value">${st.arrival_time}</span>
                    </div>
                    <div class="time-chip">
                        <span class="time-chip-label">Partida</span>
                        <span class="time-chip-value">${st.departure_time}</span>
                    </div>
                    <div class="time-chip">
                        <span class="time-chip-label">Estancia</span>
                        <span class="time-chip-value">${st.service_duration_minutes} min</span>
                    </div>
                </div>
            </div>
        `;
        listEl.appendChild(card);
    });

    // Regreso al hotel
    const endEl = document.createElement('div');
    endEl.className = 'stop-endpoint';
    endEl.onclick = () => plannerMap && plannerMap.flyTo([hotel.latitude, hotel.longitude], 15);
    endEl.innerHTML = `
        <strong>Regreso · ${hotel.poi_name}</strong>
        <span>${dayObj.hotel_arrival_time || '--:--'}</span>
    `;
    listEl.appendChild(endEl);
}

async function fetchOsrmRoute(waypoints) {
    const query = waypoints.map(w => `${w.lon.toFixed(6)},${w.lat.toFixed(6)}`).join(';');
    if (OSRM_CACHE.has(query)) return OSRM_CACHE.get(query);

    const url = `https://router.project-osrm.org/route/v1/driving/${query}?overview=full&geometries=geojson&steps=false`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`OSRM ${res.status}`);
    const data = await res.json();
    if (!data.routes || !data.routes.length) throw new Error('Sin ruta');

    const result = {
        latlngs: data.routes[0].geometry.coordinates.map(c => [c[1], c[0]]),
        distanceKm: (data.routes[0].distance / 1000).toFixed(1)
    };
    OSRM_CACHE.set(query, result);
    return result;
}

async function renderDayOnMap(dayObj) {
    if (!plannerMap) return;

    const token = ++currentRenderToken;
    routeLayer.clearLayers();
    markersLayer.clearLayers();

    const hotel = PLANNER_POIS[0];
    const stops = dayObj.route_sequence || [];
    const distBadge = document.getElementById('map-distance-badge');

    // Marcador del hotel
    const hotelIcon = L.divIcon({
        className: '',
        html: '<div class="map-marker-pin map-marker-hotel" style="width:30px;height:30px;font-size:0.78rem;">H</div>',
        iconSize: [30, 30],
        iconAnchor: [15, 15]
    });

    L.marker([hotel.latitude, hotel.longitude], { icon: hotelIcon })
        .bindPopup(`<strong>${hotel.poi_name}</strong>`)
        .addTo(markersLayer);

    if (stops.length === 0) {
        distBadge.style.display = 'none';
        plannerMap.setView([hotel.latitude, hotel.longitude], 13);
        return;
    }

    const waypoints = [{ lat: hotel.latitude, lon: hotel.longitude }];

    stops.forEach((st, idx) => {
        const meta = POI_BY_ID.get(st.poi_id);
        if (!meta) return;

        waypoints.push({ lat: meta.latitude, lon: meta.longitude });

        const pinIcon = L.divIcon({
            className: '',
            html: `<div class="map-marker-pin" style="width:28px;height:28px;font-size:0.78rem;">${idx + 1}</div>`,
            iconSize: [28, 28],
            iconAnchor: [14, 14]
        });

        L.marker([meta.latitude, meta.longitude], { icon: pinIcon })
            .bindPopup(`
                <div style="font-family:'Plus Jakarta Sans',sans-serif; line-height:1.45;">
                    <strong>${idx + 1}. ${st.poi_name}</strong><br>
                    Llegada: ${st.arrival_time} · Partida: ${st.departure_time}<br>
                    Estancia: ${st.service_duration_minutes} min
                </div>
            `)
            .addTo(markersLayer);
    });

    waypoints.push({ lat: hotel.latitude, lon: hotel.longitude });

    const latlngs = waypoints.map(w => [w.lat, w.lon]);
    plannerMap.fitBounds(latlngs, { padding: [44, 44], maxZoom: 15 });

    distBadge.style.display = 'inline-block';
    distBadge.textContent = 'Trazando ruta...';

    try {
        const route = await fetchOsrmRoute(waypoints);
        if (token !== currentRenderToken) return;

        L.polyline(route.latlngs, {
            color: '#2563eb',
            weight: 4.5,
            opacity: 0.9,
            lineCap: 'round',
            lineJoin: 'round'
        }).addTo(routeLayer);

        distBadge.textContent = `Distancia vial: ${route.distanceKm} km`;
    } catch {
        if (token !== currentRenderToken) return;
        L.polyline(latlngs, {
            color: '#2563eb',
            weight: 3.5,
            dashArray: '6, 6',
            opacity: 0.8
        }).addTo(routeLayer);
        distBadge.style.display = 'none';
    }
}
