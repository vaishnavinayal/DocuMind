/* ===== DocuMind AI — Chart.js helpers ===== */
var CAT_COLORS = {
    'Invoice': '#3b82f6', 'Receipt': '#14b8a6', 'Report': '#f59e0b',
    'Letter': '#a855f7', 'General Document': '#64748b'
};
var isDark = function(){ return !document.body.classList.contains('light-theme'); };
var gridColor = function(){ return isDark() ? 'rgba(51,65,85,.5)' : 'rgba(226,232,240,.8)'; };
var labelColor = function(){ return isDark() ? '#94a3b8' : '#64748b'; };

/* Doughnut – Category distribution */
function initCategoryChart(canvasId, catData){
    var canvas = document.getElementById(canvasId);
    if(!canvas) return null;
    var labels = Object.keys(catData);
    var values = Object.values(catData);
    var colors = labels.map(function(l){ return CAT_COLORS[l] || '#64748b'; });
    return new Chart(canvas, {
        type: 'doughnut',
        data: { labels: labels, datasets: [{ data: values, backgroundColor: colors, borderWidth: 0, hoverOffset: 8 }] },
        options: {
            responsive: true, maintainAspectRatio: false,
            cutout: '62%',
            plugins: { legend: { position: 'bottom', labels: { color: labelColor(), padding: 14, usePointStyle: true, pointStyleWidth: 10, font:{size:12} } } }
        }
    });
}

/* Bar – Monthly activity */
function initMonthlyChart(canvasId, monthlyData){
    var canvas = document.getElementById(canvasId);
    if(!canvas) return null;
    var labels = monthlyData.map(function(m){ return m.month; });
    var values = monthlyData.map(function(m){ return m.count; });
    return new Chart(canvas, {
        type: 'bar',
        data: { labels: labels, datasets: [{ label: 'Documents', data: values, backgroundColor: '#3b82f6', borderRadius: 6, barPercentage: .6 }] },
        options: {
            responsive: true, maintainAspectRatio: false,
            scales: {
                x: { grid:{ color: gridColor() }, ticks:{ color: labelColor() } },
                y: { beginAtZero: true, grid:{ color: gridColor() }, ticks:{ color: labelColor(), stepSize: 1 } }
            },
            plugins: { legend: { display: false } }
        }
    });
}

/* Horizontal bar – Category breakdown */
function initCategoryBarChart(canvasId, catData){
    var canvas = document.getElementById(canvasId);
    if(!canvas) return null;
    var labels = Object.keys(catData);
    var values = Object.values(catData);
    var colors = labels.map(function(l){ return CAT_COLORS[l] || '#64748b'; });
    return new Chart(canvas, {
        type: 'bar',
        data: { labels: labels, datasets: [{ data: values, backgroundColor: colors, borderRadius: 6, barPercentage: .5 }] },
        options: {
            indexAxis: 'y', responsive: true, maintainAspectRatio: false,
            scales: {
                x: { beginAtZero:true, grid:{color:gridColor()}, ticks:{color:labelColor(), stepSize:1} },
                y: { grid:{display:false}, ticks:{color:labelColor()} }
            },
            plugins: { legend:{display:false} }
        }
    });
}
