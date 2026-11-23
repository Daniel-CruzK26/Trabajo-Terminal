// =========================================================================
// CONTROLADOR PRINCIPAL DE LA SIMULACIÓN Y REPRODUCTOR DE CONVERGENCIA
// =========================================================================

// Estado global de la mini app
let currentAlgo = 'pso';
let simulationData = null;
let currentFrameIdx = 0;
let isPlaying = true;
let playTimer = null;
let playbackSpeedMs = 1400;
let selectedParetoSolIdx = null; // Índice N de la solución seleccionada en el Frente de Pareto
let selectedDayNum = 1;          // Día M seleccionado (1..days)
let boundsCache = null;

// Interpolación suave entre fotogramas (0.0 a 1.0)
let subFrameProgress = 1.0;
let animReqId = null;
let subFrameStartTime = 0;

document.addEventListener('DOMContentLoaded', () => {
    initRealCdmxMap();
    setupCanvasClick();
    document.querySelectorAll('.algo-card').forEach(c => {
        c.classList.toggle('active', c.dataset.algo === currentAlgo);
    });
    runConvergenceSimulation();
    window.addEventListener('resize', () => {
        if (simulationData && simulationData.frames[currentFrameIdx]) {
            const fr = simulationData.frames[currentFrameIdx];
            drawConvergenceScatter(fr, subFrameProgress, getDisplayedParetoFront(fr, currentFrameIdx));
        }
        if (leafletMap) leafletMap.invalidateSize();
    });
});

function chooseAlgo(algoKey) {
    currentAlgo = algoKey;
    document.querySelectorAll('.algo-card').forEach(c => {
        c.classList.toggle('active', c.dataset.algo === algoKey);
    });
    runConvergenceSimulation();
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

async function runConvergenceSimulation() {
    stopPlayTimer();
    const startMin = parseTimeToMinutes(document.getElementById('inp-start-time').value);
    const endMin = parseTimeToMinutes(document.getElementById('inp-end-time').value);

    if (startMin === null || endMin === null) {
        alert('Ingresa horarios válidos en formato HH:MM (ej. 08:00 y 18:00).');
        return;
    }

    const tMax = endMin - startMin;

    if (tMax <= 0) {
        alert('La hora de llegada debe ser posterior a la hora de salida.');
        return;
    }

    const btn = document.getElementById('btn-run-sim');
    btn.disabled = true;
    btn.innerText = 'Calculando traza evolutiva...';

    const iterations = parseInt(document.getElementById('inp-iterations').value) || 25;
    const popSize = parseInt(document.getElementById('inp-popsize').value) || 24;
    const days = parseInt(document.getElementById('inp-days').value) || 3;
    const dynamicTraffic = document.getElementById('inp-dynamic-traffic').checked;

    try {
        const response = await fetch('/itineraries/animate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                algorithm: currentAlgo,
                population_size: popSize,
                iterations: iterations,
                seed: 33,
                constraints: {
                    days: days,
                    start_time: startMin,
                    t_max: tMax,
                    max_per_category: 3,
                    dynamic_traffic: dynamicTraffic
                },
                poi_data: CDMX_POIS
            })
        });

        if (!response.ok) {
            throw new Error(`Error HTTP ${response.status}`);
        }

        simulationData = await response.json();
        computeGlobalAxisBounds(simulationData);
        updateLegendForAlgo(currentAlgo);

        const slider = document.getElementById('iter-slider');
        slider.max = simulationData.frames.length - 1;
        slider.value = 0;
        currentFrameIdx = 0;
        selectedParetoSolIdx = null;
        selectedDayNum = 1;
        lastRenderedRouteKey = null;

        renderFrame(0, false);
        isPlaying = true;
        document.getElementById('btn-play-pause').innerText = '⏸ Pausar';
        startPlayTimer();
    } catch (err) {
        console.error(err);
        alert('Error al ejecutar la simulación: ' + err.message);
    } finally {
        btn.disabled = false;
        btn.innerText = '▶ Ejecutar Simulación';
    }
}

function startPlayTimer() {
    stopPlayTimer();
    playTimer = setInterval(() => {
        if (!simulationData) return;
        if (currentFrameIdx < simulationData.frames.length - 1) {
            currentFrameIdx++;
            document.getElementById('iter-slider').value = currentFrameIdx;
            renderFrame(currentFrameIdx, true);
        } else {
            isPlaying = false;
            document.getElementById('btn-play-pause').innerText = '▶ Reproducir';
            stopPlayTimer();
        }
    }, playbackSpeedMs);
}

function stopPlayTimer() {
    if (playTimer) {
        clearInterval(playTimer);
        playTimer = null;
    }
}

function togglePlay() {
    if (!simulationData) return;
    isPlaying = !isPlaying;
    const btn = document.getElementById('btn-play-pause');
    if (isPlaying) {
        if (currentFrameIdx >= simulationData.frames.length - 1) {
            currentFrameIdx = 0;
        }
        btn.innerText = '⏸ Pausar';
        startPlayTimer();
    } else {
        btn.innerText = '▶ Reproducir';
        stopPlayTimer();
    }
}

function stepFrame(delta) {
    if (!simulationData) return;
    isPlaying = false;
    document.getElementById('btn-play-pause').innerText = '▶ Reproducir';
    stopPlayTimer();

    currentFrameIdx = Math.max(0, Math.min(simulationData.frames.length - 1, currentFrameIdx + delta));
    document.getElementById('iter-slider').value = currentFrameIdx;
    renderFrame(currentFrameIdx, true);
}

function restartAnimation() {
    if (!simulationData) return;
    currentFrameIdx = 0;
    document.getElementById('iter-slider').value = 0;
    renderFrame(0, false);
    isPlaying = true;
    document.getElementById('btn-play-pause').innerText = '⏸ Pausar';
    startPlayTimer();
}

function onSliderChange(val) {
    if (!simulationData) return;
    isPlaying = false;
    document.getElementById('btn-play-pause').innerText = '▶ Reproducir';
    stopPlayTimer();
    currentFrameIdx = parseInt(val);
    renderFrame(currentFrameIdx, false);
}

function changeSpeed(ms) {
    playbackSpeedMs = parseInt(ms);
    if (isPlaying) {
        startPlayTimer();
    }
}

// (En la última iteración mostramos el frente final completo; en las intermedias de PSO/CLONALG el de t-1)
function getDisplayedParetoFront(frame, idx) {
    const isLastFrame = idx === simulationData.frames.length - 1;
    const usesPrevArchive = (simulationData.algorithm === 'pso' || simulationData.algorithm === 'clonal') && !isLastFrame;
    return (usesPrevArchive && frame.prev_pareto_front) ? frame.prev_pareto_front : (frame.pareto_front || []);
}

function renderFrame(idx, animateTransition) {
    if (!simulationData || !simulationData.frames[idx]) return;
    const frame = simulationData.frames[idx];
    const prevFrame = idx > 0 ? simulationData.frames[idx - 1] : null;

    const displayPareto = getDisplayedParetoFront(frame, idx);

    // Si no hay solución seleccionada o el índice quedó fuera de rango, elegir la de mayor Profit por defecto
    if (selectedParetoSolIdx === null || selectedParetoSolIdx >= displayPareto.length) {
        if (displayPareto.length > 0) {
            let maxIdx = 0;
            displayPareto.forEach((s, i) => {
                if (s.profit > displayPareto[maxIdx].profit) maxIdx = i;
            });
            selectedParetoSolIdx = maxIdx;
        } else {
            selectedParetoSolIdx = null;
        }
    }

    const activeSol = (selectedParetoSolIdx !== null && displayPareto[selectedParetoSolIdx])
        ? displayPareto[selectedParetoSolIdx]
        : frame.best_solution;

    // Actualizar contadores superiores
    const maxP = displayPareto.length ? Math.max(...displayPareto.map(s => s.profit)) : frame.stats.max_profit;
    const minC = displayPareto.length ? Math.min(...displayPareto.map(s => s.cost)) : frame.stats.min_cost;

    document.getElementById('iter-label').innerText = `Iteración ${frame.iteration} / ${simulationData.total_iterations}`;
    document.getElementById('kpi-pareto').innerText = `${displayPareto.length} sols`;
    document.getElementById('kpi-profit').innerText = `${Math.round(maxP)} pts`;
    document.getElementById('kpi-cost').innerText = `${Math.round(minC)} min`;

    // Animación continua interpolada en el lienzo de convergencia
    if (animReqId) cancelAnimationFrame(animReqId);
    if (animateTransition) {
        subFrameProgress = 0.0;
        subFrameStartTime = performance.now();
        const duration = Math.max(300, playbackSpeedMs * 0.94);

        const animateLoop = (now) => {
            const rawT = Math.min(1.0, (now - subFrameStartTime) / duration);
            subFrameProgress = easeInOutCubic(rawT);
            drawConvergenceScatter(frame, subFrameProgress, displayPareto);
            if (rawT < 1.0) {
                animReqId = requestAnimationFrame(animateLoop);
            }
        };
        animReqId = requestAnimationFrame(animateLoop);
    } else {
        subFrameProgress = 1.0;
        drawConvergenceScatter(frame, 1.0, displayPareto);
    }

    // Actualizar botones de días M y trazar ruta del día M en el mapa real CDMX
    renderDayButtons(activeSol);
    updateRealMapDayRoute(activeSol, selectedDayNum);
}

// =========================================================================
// 1. LIENZO DEL ESPACIO OBJETIVO (CONVERGENCIA AL FRENTE DE PARETO)

function selectNthSolution(solIdx) {
    // Pausar animación si el usuario selecciona manualmente una solución para inspeccionar su ruta
    if (isPlaying) {
        isPlaying = false;
        document.getElementById('btn-play-pause').innerText = '▶ Reproducir';
        stopPlayTimer();
    }
    selectedParetoSolIdx = solIdx;
    lastRenderedRouteKey = null;
    renderFrame(currentFrameIdx, false);
}

function selectMthDay(dayNumber) {
    selectedDayNum = dayNumber;
    lastRenderedRouteKey = null;
    const frame = simulationData.frames[currentFrameIdx];
    const displayPareto = getDisplayedParetoFront(frame, currentFrameIdx);
    const activeSol = (selectedParetoSolIdx !== null && displayPareto[selectedParetoSolIdx])
        ? displayPareto[selectedParetoSolIdx]
        : frame.best_solution;

    renderDayButtons(activeSol);
    updateRealMapDayRoute(activeSol, selectedDayNum);
}
