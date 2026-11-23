// =========================================================================
// GRÁFICA DE CONVERGENCIA AL FRENTE DE PARETO (CANVAS 2D)
// =========================================================================

function computeGlobalAxisBounds(sim) {
    let minCost = Infinity, maxCost = -Infinity;
    let minProfit = Infinity, maxProfit = -Infinity;

    sim.frames.forEach(fr => {
        const lists = [
            fr.population || [],
            fr.offspring || [],
            fr.particles || [],
            fr.antibodies || [],
            fr.clones || [],
            fr.pareto_front || [],
            fr.prev_pareto_front || []
        ];
        lists.forEach(arr => {
            arr.forEach(pt => {
                if (pt.cost !== undefined && pt.profit !== undefined) {
                    if (pt.cost < minCost) minCost = pt.cost;
                    if (pt.cost > maxCost) maxCost = pt.cost;
                    if (pt.profit < minProfit) minProfit = pt.profit;
                    if (pt.profit > maxProfit) maxProfit = pt.profit;
                }
            });
        });
    });

    if (!isFinite(minCost)) { minCost = 0; maxCost = 500; minProfit = 0; maxProfit = 200; }
    const padC = Math.max(25, (maxCost - minCost) * 0.12);
    const padP = Math.max(20, (maxProfit - minProfit) * 0.14);

    boundsCache = {
        minCost: Math.max(0, minCost - padC),
        maxCost: maxCost + padC,
        minProfit: Math.max(0, minProfit - padP),
        maxProfit: maxProfit + padP
    };
}

function updateLegendForAlgo(algo) {
    const leg = document.getElementById('scatter-legend');
    if (algo === 'genetic_algorithm') {
        leg.innerHTML = `
            <span class="legend-item"><i class="legend-dot" style="background:#2563eb;"></i> Frente 1 (No Dominados)</span>
            <span class="legend-item"><i class="legend-dot" style="background:#6366f1;"></i> Frente 2</span>
            <span class="legend-item"><i class="legend-dot" style="background:#94a3b8;"></i> Frentes Dominados</span>
            <span class="legend-item"><i class="legend-dot" style="background:#d97706;"></i> Descendencia</span>
        `;
    } else if (algo === 'pso') {
        leg.innerHTML = `
            <span class="legend-item"><i class="legend-dot" style="background:#d97706;"></i> Líderes</span>
            <span class="legend-item"><i class="legend-dot" style="background:#e11d48;"></i> Partículas</span>
            <span class="legend-item"><span style="color:#2563eb; font-weight:700; font-size:0.9rem;">➔</span> Dirección</span>
        `;
    } else {
        leg.innerHTML = `
            <span class="legend-item"><i class="legend-dot" style="background:#059669;"></i> Memoria Inmunológica</span>
            <span class="legend-item"><i class="legend-dot" style="background:#2563eb;"></i> Progenitores</span>
            <span class="legend-item"><i class="legend-dot" style="background:#7c3aed;"></i> Clones</span>
        `;
    }
}

function easeInOutCubic(x) {
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

function drawDirectionArrow(ctx, cx, cy, angleRad, lengthPx, color, alpha = 0.92) {
    const startOffset = 7.5;
    const sx = cx + Math.cos(angleRad) * startOffset;
    const sy = cy + Math.sin(angleRad) * startOffset;
    const ex = cx + Math.cos(angleRad) * (startOffset + lengthPx);
    const ey = cy + Math.sin(angleRad) * (startOffset + lengthPx);

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2.0;
    ctx.lineCap = 'round';

    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(ex, ey);
    ctx.stroke();

    const headLen = 6.5;
    const headAngle = Math.PI / 6;
    ctx.beginPath();
    ctx.moveTo(ex, ey);
    ctx.lineTo(
        ex - headLen * Math.cos(angleRad - headAngle),
        ey - headLen * Math.sin(angleRad - headAngle)
    );
    ctx.lineTo(
        ex - headLen * Math.cos(angleRad + headAngle),
        ey - headLen * Math.sin(angleRad + headAngle)
    );
    ctx.closePath();
    ctx.fill();
    ctx.restore();
}

// Obtener el Frente de Pareto visible en la iteración actual

function drawConvergenceScatter(frame, t, pf) {
    const canvas = document.getElementById('convergenceCanvas');
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
    }

    const ctx = canvas.getContext('2d');
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = rect.width;
    const H = rect.height;

    ctx.clearRect(0, 0, W, H);

    const padL = 58, padR = 26, padT = 26, padB = 44;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const toX = (cost) => padL + ((cost - boundsCache.minCost) / (boundsCache.maxCost - boundsCache.minCost)) * plotW;
    const toY = (profit) => padT + plotH - ((profit - boundsCache.minProfit) / (boundsCache.maxProfit - boundsCache.minProfit)) * plotH;

    // Cuadrícula de fondo (tema claro minimalista)
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.fillStyle = '#64748b';

    for (let i = 0; i <= 5; i++) {
        const yVal = boundsCache.minProfit + (i / 5) * (boundsCache.maxProfit - boundsCache.minProfit);
        const yPx = toY(yVal);
        ctx.beginPath();
        ctx.moveTo(padL, yPx);
        ctx.lineTo(W - padR, yPx);
        ctx.stroke();
        ctx.fillText(Math.round(yVal), 14, yPx + 4);

        const xVal = boundsCache.minCost + (i / 5) * (boundsCache.maxCost - boundsCache.minCost);
        const xPx = toX(xVal);
        ctx.beginPath();
        ctx.moveTo(xPx, padT);
        ctx.lineTo(xPx, H - padB);
        ctx.stroke();
        ctx.fillText(`${Math.round(xVal)}m`, xPx - 16, H - 16);
    }

    // Etiquetas de ejes
    ctx.fillStyle = '#334155';
    ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('← Menor Tiempo de Traslado', padL + 8, H - 4);

    ctx.save();
    ctx.translate(12, padT + plotH * 0.72);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Mayor Atractivo →', 0, 0);
    ctx.restore();

    // Indicador de esquina ideal (Utopía)
    ctx.fillStyle = 'rgba(5, 150, 105, 0.10)';
    ctx.beginPath();
    ctx.arc(padL + 18, padT + 18, 13, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#059669';
    ctx.font = '700 10px "Plus Jakarta Sans", sans-serif';
    ctx.fillText('★ Dirección Ideal', padL + 8, padT + 21);

    const algo = simulationData.algorithm;

    // --- A) Renderizado específico de NSGA-II ---
    if (algo === 'genetic_algorithm') {
        (frame.offspring || []).forEach(ch => {
            const cx = toX(ch.cost);
            const cy = toY(ch.profit);
            ctx.fillStyle = `rgba(217, 119, 6, ${0.42 * t})`;
            ctx.beginPath();
            ctx.arc(cx, cy, 4.5, 0, Math.PI * 2);
            ctx.fill();
        });

        (frame.population || []).forEach(ind => {
            const x = toX(ind.cost);
            const y = toY(ind.profit);
            if (ind.front === 1) return;
            ctx.fillStyle = ind.front === 2 ? 'rgba(99, 102, 241, 0.75)' : 'rgba(148, 163, 184, 0.65)';
            ctx.beginPath();
            ctx.arc(x, y, ind.front === 2 ? 5.2 : 4.0, 0, Math.PI * 2);
            ctx.fill();
        });
    }

    // --- B) Renderizado específico de MOPSO ---
    if (algo === 'pso') {
        (frame.particles || []).forEach(p => {
            const x0 = toX(p.prev_cost);
            const y0 = toY(p.prev_profit);
            const x1 = toX(p.cost);
            const y1 = toY(p.profit);

            const curX = x0 + (x1 - x0) * t;
            const curY = y0 + (y1 - y0) * t;

            let dx = x1 - x0;
            let dy = y1 - y0;
            let distMove = Math.hypot(dx, dy);

            const gx = toX(p.gbest_cost);
            const gy = toY(p.gbest_profit);
            const dxLeader = gx - curX;
            const dyLeader = gy - curY;
            const distLeader = Math.hypot(dxLeader, dyLeader);

            let angleRad = null;
            let arrowLen = 13;
            let arrowColor = '#2563eb';

            if (distMove > 2.0) {
                angleRad = Math.atan2(dy, dx);
                arrowLen = Math.min(20, Math.max(11, distMove * 0.28));
                arrowColor = '#e11d48';
            } else if (distLeader > 4.0) {
                angleRad = Math.atan2(dyLeader, dxLeader);
                arrowLen = 11;
                arrowColor = 'rgba(37, 99, 235, 0.85)';
            }

            if (angleRad !== null) {
                drawDirectionArrow(ctx, curX, curY, angleRad, arrowLen, arrowColor, 0.9);
            }

            ctx.fillStyle = '#e11d48';
            ctx.beginPath();
            ctx.arc(curX, curY, 5.8, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.6;
            ctx.stroke();
        });
    }

    // --- C) Renderizado específico de MO-CLONALG ---
    if (algo === 'clonal') {
        (frame.progenitors || []).forEach(prog => {
            const px = toX(prog.cost);
            const py = toY(prog.profit);
            const radiusPx = Math.max(12, Math.min(58, prog.sigma * 260)) * t;

            ctx.strokeStyle = 'rgba(37, 99, 235, 0.24)';
            ctx.fillStyle = 'rgba(37, 99, 235, 0.05)';
            ctx.lineWidth = 1.2;
            ctx.beginPath();
            ctx.arc(px, py, radiusPx, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = '#2563eb';
            ctx.beginPath();
            ctx.arc(px, py, 5.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.5;
            ctx.stroke();
        });

        (frame.clones || []).forEach(cl => {
            const px = toX(cl.parent_cost);
            const py = toY(cl.parent_profit);
            const tx = toX(cl.cost);
            const ty = toY(cl.profit);
            const cx = px + (tx - px) * t;
            const cy = py + (ty - py) * t;

            ctx.fillStyle = '#7c3aed';
            ctx.beginPath();
            ctx.arc(cx, cy, 4.8, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.3;
            ctx.stroke();
        });
    }

    // --- D) Curva y Soluciones del Frente de Pareto ---
    if (pf && pf.length > 0) {
        const frontColor = algo === 'pso' ? '#d97706' : (algo === 'clonal' ? '#059669' : '#2563eb');
        ctx.strokeStyle = frontColor;
        ctx.lineWidth = 2.6;
        ctx.beginPath();
        pf.forEach((sol, i) => {
            const x = toX(sol.cost);
            const y = toY(sol.profit);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        });
        ctx.stroke();

        pf.forEach((sol, i) => {
            const x = toX(sol.cost);
            const y = toY(sol.profit);
            const isSelected = (selectedParetoSolIdx === i);

            if (isSelected) {
                ctx.fillStyle = 'rgba(37, 99, 235, 0.18)';
                ctx.beginPath();
                ctx.arc(x, y, 14, 0, Math.PI * 2);
                ctx.fill();
            }

            ctx.fillStyle = isSelected ? '#1d4ed8' : frontColor;
            ctx.beginPath();
            ctx.arc(x, y, isSelected ? 8.0 : 6.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2.0;
            ctx.stroke();

            // Etiqueta #N sobre el punto del Frente de Pareto
            ctx.fillStyle = isSelected ? '#1d4ed8' : '#334155';
            ctx.font = isSelected ? '700 11px "JetBrains Mono"' : '600 9.5px "JetBrains Mono"';
            ctx.fillText(`S${i + 1}`, x + 9, y - 6);
        });
    }
    ctx.restore();
}

// Clic sobre la N-ésima solución en la gráfica de convergencia
function setupCanvasClick() {
    const canvas = document.getElementById('convergenceCanvas');
    canvas.addEventListener('click', (evt) => {
        if (!simulationData || !boundsCache) return;
        const frame = simulationData.frames[currentFrameIdx];
        const pf = getDisplayedParetoFront(frame, currentFrameIdx);
        if (!pf.length) return;

        const rect = canvas.getBoundingClientRect();
        const clickX = evt.clientX - rect.left;
        const clickY = evt.clientY - rect.top;

        const padL = 58, padR = 26, padT = 26, padB = 44;
        const plotW = rect.width - padL - padR;
        const plotH = rect.height - padT - padB;
        const toX = (cost) => padL + ((cost - boundsCache.minCost) / (boundsCache.maxCost - boundsCache.minCost)) * plotW;
        const toY = (profit) => padT + plotH - ((profit - boundsCache.minProfit) / (boundsCache.maxProfit - boundsCache.minProfit)) * plotH;

        let bestIdx = null;
        let minDist = 22;
        pf.forEach((sol, idx) => {
            const dx = toX(sol.cost) - clickX;
            const dy = toY(sol.profit) - clickY;
            const d = Math.hypot(dx, dy);
            if (d < minDist) {
                minDist = d;
                bestIdx = idx;
            }
        });

        if (bestIdx !== null) {
            selectNthSolution(bestIdx);
        }
    });
}
