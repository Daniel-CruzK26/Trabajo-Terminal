// =========================================================================
// MAPA VIAL REAL DE LA CDMX (LEAFLET + OSRM) Y CRONOGRAMA DIARIO
// =========================================================================

// Estado del Mapa Real Leaflet y caché de rutas viales OSRM
let leafletMap = null;
let mapMarkersLayer = null;
let mapRouteLayer = null;
const osrmRouteCache = new Map();
let lastRenderedRouteKey = null;

// Inicializar el mapa real interactivo de la CDMX con Leaflet y OpenStreetMap directo (100% libre, sin API Key)
function initRealCdmxMap() {
    leafletMap = L.map('realCdmxMap', {
        center: [19.4200, -99.1600],
        zoom: 12,
        zoomControl: true
    });

    // Capa oficial de OpenStreetMap (no requiere API Key nunca)
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors | Rutas OSRM',
        maxZoom: 19
    }).addTo(leafletMap);

    mapRouteLayer = L.layerGroup().addTo(leafletMap);
    mapMarkersLayer = L.layerGroup().addTo(leafletMap);
}

function renderDayButtons(solution) {
    const container = document.getElementById('day-buttons-container');
    container.innerHTML = '';

    if (!solution || !solution.days) return;

    if (selectedDayNum > solution.days.length) {
        selectedDayNum = 1;
    }

    solution.days.forEach((dayObj) => {
        const m = dayObj.day;
        const countStops = (dayObj.stops || []).length;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `day-btn ${selectedDayNum === m ? 'active' : ''}`;
        btn.onclick = () => selectMthDay(m);
        btn.innerHTML = `
            <span>Día ${m}</span>
            <span style="font-size:0.74rem; opacity:0.85;">(${countStops} POIs)</span>
        `;
        container.appendChild(btn);
    });
}

// Obtiene la geometría vial real sobre las calles de la CDMX usando el motor público OSRM
async function fetchOsrmRoadGeometry(waypoints) {
    // Formato OSRM: lon1,lat1;lon2,lat2;...
    const coordsQuery = waypoints.map(wp => `${wp.lon.toFixed(6)},${wp.lat.toFixed(6)}`).join(';');
    if (osrmRouteCache.has(coordsQuery)) {
        return osrmRouteCache.get(coordsQuery);
    }

    const url = `https://router.project-osrm.org/route/v1/driving/${coordsQuery}?overview=full&geometries=geojson&steps=false`;
    const response = await fetch(url);
    if (!response.ok) {
        throw new Error(`OSRM HTTP ${response.status}`);
    }
    const data = await response.json();
    if (!data.routes || !data.routes.length) {
        throw new Error('Sin ruta OSRM');
    }

    const geoCoords = data.routes[0].geometry.coordinates.map(c => [c[1], c[0]]); // [lat, lon] para Leaflet
    const result = {
        latlngs: geoCoords,
        distanceKm: (data.routes[0].distance / 1000).toFixed(1)
    };
    osrmRouteCache.set(coordsQuery, result);
    return result;
}

// Dibuja únicamente la ruta del m-ésimo día de la N-ésima solución sobre el Mapa Real de la CDMX
async function updateRealMapDayRoute(solution, dayNumber) {
    if (!leafletMap || !solution || !solution.days) return;

    const dayObj = solution.days.find(d => d.day === dayNumber) || solution.days[0];
    if (!dayObj) return;

    const stops = dayObj.stops || [];
    const routeKey = `${selectedParetoSolIdx}-${dayNumber}-${stops.map(s => s.node_idx).join('_')}`;

    // Actualizar panel lateral con el cronograma del día M
    renderDaySequenceSidebar(solution, dayObj);

    // Evitar re-dibujar si la ruta del día M ya está en pantalla
    if (lastRenderedRouteKey === routeKey) return;
    lastRenderedRouteKey = routeKey;

    mapRouteLayer.clearLayers();
    mapMarkersLayer.clearLayers();

    const hotel = CDMX_POIS[0];
    const routeColor = DAY_COLORS[(dayNumber - 1) % DAY_COLORS.length];
    const statusPill = document.getElementById('osrm-status-pill');

    // 1. Marcador del Hotel de Origen / Retorno
    const hotelIcon = L.divIcon({
        className: '',
        html: `<div class="custom-poi-marker" style="width:30px;height:30px;background:#ffffff;color:#2563eb;border:2.5px solid #2563eb;font-size:0.8rem;">H</div>`,
        iconSize: [30, 30],
        iconAnchor: [15, 15]
    });

    L.marker([hotel.latitude, hotel.longitude], { icon: hotelIcon })
        .bindPopup(`
            <div style="font-family:'Plus Jakarta Sans',sans-serif; color:#0f172a;">
                <strong>${hotel.poi_name}</strong><br>
                <small>Salida Día ${dayNumber}: ${dayObj.start_time || '08:00'} | Retorno: ${dayObj.hotel_return || '--'}</small>
            </div>
        `)
        .addTo(mapMarkersLayer);

    if (stops.length === 0) {
        statusPill.innerText = `Día ${dayNumber}: Sin visitas programadas (Día Libre)`;
        leafletMap.setView([hotel.latitude, hotel.longitude], 13);
        return;
    }

    // 2. Marcadores numerados en orden (1, 2, ..., K) para cada POI visitado ese día
    const waypoints = [{ lat: hotel.latitude, lon: hotel.longitude, name: hotel.poi_name }];

    stops.forEach((st, idx) => {
        waypoints.push({ lat: st.lat, lon: st.lon, name: st.name });

        const stepIcon = L.divIcon({
            className: '',
            html: `<div class="custom-poi-marker" style="width:29px;height:29px;background:${routeColor};font-size:0.8rem;">${idx + 1}</div>`,
            iconSize: [29, 29],
            iconAnchor: [14, 14]
        });

        L.marker([st.lat, st.lon], { icon: stepIcon })
            .bindPopup(`
                <div style="font-family:'Plus Jakarta Sans',sans-serif; color:#0f172a; line-height:1.45;">
                    <strong>Parada #${idx + 1}: ${st.name}</strong><br>
                    <span>Llegada: <strong>${st.arrival}</strong> | Salida: <strong>${st.departure}</strong></span><br>
                    <small>Estancia: ${st.service_time || 60} min ${st.wait_min > 0 ? `(Espera: ${st.wait_min}m)` : ''}</small>
                </div>
            `)
            .addTo(mapMarkersLayer);
    });

    // Cerrar el circuito regresando al Hotel al final del día
    waypoints.push({ lat: hotel.latitude, lon: hotel.longitude, name: hotel.poi_name });

    // Ajustar encuadre del mapa a los puntos del día M
    const boundsLatLngs = waypoints.map(w => [w.lat, w.lon]);
    leafletMap.fitBounds(boundsLatLngs, { padding: [42, 42], maxZoom: 15 });

    // 3. Consultar API OSRM para trazar la ruta por las calles reales de la CDMX
    statusPill.innerText = `🛣️ Trazando ruta vial CDMX (Día ${dayNumber})...`;
    try {
        const roadRoute = await fetchOsrmRoadGeometry(waypoints);
        // Verificar que el usuario no haya cambiado de día mientras respondía OSRM
        if (lastRenderedRouteKey !== routeKey) return;

        // Borde blanco sutil para contraste limpio sobre el mapa
        L.polyline(roadRoute.latlngs, {
            color: '#ffffff',
            weight: 7,
            opacity: 0.75,
            lineCap: 'round',
            lineJoin: 'round'
        }).addTo(mapRouteLayer);

        // Línea principal de la ruta vial del Día M
        L.polyline(roadRoute.latlngs, {
            color: routeColor,
            weight: 4.5,
            opacity: 0.92,
            lineCap: 'round',
            lineJoin: 'round'
        }).addTo(mapRouteLayer);

        statusPill.innerText = `Día ${dayNumber}: ${roadRoute.distanceKm} km`;
    } catch (err) {
        // Fallback geométrico directo si no hay conexión externa a OSRM
        if (lastRenderedRouteKey !== routeKey) return;
        L.polyline(boundsLatLngs, {
            color: routeColor,
            weight: 3.5,
            dashArray: '8, 6',
            opacity: 0.85
        }).addTo(mapRouteLayer);
        statusPill.innerText = `Ruta directa (Día ${dayNumber})`;
    }
}

// Renderiza la lista cronológica de paradas del Día M al lado derecho del mapa
function renderDaySequenceSidebar(solution, dayObj) {
    const listEl = document.getElementById('day-sequence-list');
    const titleEl = document.getElementById('seq-day-title');
    const metricsEl = document.getElementById('seq-day-metrics');
    const subEl = document.getElementById('seq-sol-subtitle');

    const stops = dayObj.stops || [];
    const dayProfit = stops.reduce((acc, s) => acc + s.profit, 0);

    titleEl.innerText = `Itinerario del Día ${dayObj.day}`;
    listEl.innerHTML = '';

    const hotel = CDMX_POIS[0];

    // Tarjeta de Salida del Hotel
    const startCard = document.createElement('div');
    startCard.className = 'seq-stop-card hotel-card';
    startCard.onclick = () => leafletMap.flyTo([hotel.latitude, hotel.longitude], 15);
    startCard.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <strong>Salida · ${hotel.poi_name}</strong>
            <span style="font-family:'JetBrains Mono',monospace; color:var(--primary); font-weight:700;">${dayObj.start_time || '08:00'}</span>
        </div>
    `;
    listEl.appendChild(startCard);

    if (stops.length === 0) {
        const emptyDiv = document.createElement('div');
        emptyDiv.style.cssText = 'padding:1.5rem; text-align:center; color:var(--text-muted); font-size:0.82rem;';
        emptyDiv.innerText = 'No hay POIs asignados a este día.';
        listEl.appendChild(emptyDiv);
        return;
    }

    const dayColor = DAY_COLORS[(dayObj.day - 1) % DAY_COLORS.length];

    stops.forEach((st, idx) => {
        const card = document.createElement('div');
        card.className = 'seq-stop-card';
        card.style.borderLeftColor = dayColor;
        card.onclick = () => leafletMap.flyTo([st.lat, st.lon], 16);
        card.innerHTML = `
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.3rem;">
                <div>
                    <span class="stop-order-badge" style="background:${dayColor}; color:#fff;">${idx + 1}</span>
                    <strong>${st.name}</strong>
                </div>
            </div>
            <div style="display:flex; justify-content:space-between; font-size:0.74rem; color:var(--text-sec); font-family:'JetBrains Mono',monospace;">
                <span>Llegada: ${st.arrival}</span>
                <span>Estancia: ${st.service_time || 60}m</span>
                <span>Salida: ${st.departure}</span>
            </div>
        `;
        listEl.appendChild(card);
    });

    // Tarjeta de Retorno al Hotel
    const endCard = document.createElement('div');
    endCard.className = 'seq-stop-card hotel-card';
    endCard.onclick = () => leafletMap.flyTo([hotel.latitude, hotel.longitude], 15);
    endCard.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <strong>Retorno · ${hotel.poi_name}</strong>
            <span style="font-family:'JetBrains Mono',monospace; color:var(--primary); font-weight:700;">${dayObj.hotel_return || '--'}</span>
        </div>
    `;
    listEl.appendChild(endCard);
}
