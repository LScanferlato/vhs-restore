// State
const state = {
    pipelineRunning: false,
    currentTaskId: null,
    logs: [],
    results: [],
    files: { images: [], videos: [] },
    status: 'idle',
};

// DOM refs
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// Toast notification
function showToast(message, type = 'info') {
    const toast = document.getElementById('toast') || createToast();
    toast.className = `toast ${type}`;
    toast.querySelector('.toast-msg').textContent = message;
    toast.classList.add('show');
    clearTimeout(toast._hideTimer);
    toast._hideTimer = setTimeout(() => toast.classList.remove('show'), 4000);
}

function createToast() {
    const el = document.createElement('div');
    el.id = 'toast';
    el.className = 'toast';
    el.innerHTML = '<span class="toast-msg"></span>';
    document.body.appendChild(el);
    return el;
}

// API helpers
async function api(method, path, body) {
    const opts = {
        method,
        headers: { 'Accept': 'application/json' },
    };
    if (body) {
        opts.headers['Content-Type'] = 'application/json';
        opts.body = JSON.stringify(body);
    }
    const res = await fetch(path, opts);
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || 'API error');
    }
    return res.json();
}

// Load dashboard stats
async function loadDashboard() {
    try {
        const data = await api('GET', '/api/stats');
        document.getElementById('stat-images').textContent = data.images ?? 0;
        document.getElementById('stat-videos').textContent = data.videos ?? 0;
        document.getElementById('stat-processed').textContent = data.processed ?? 0;
        document.getElementById('stat-status').innerHTML =
            `<span class="status-dot ${data.status}"></span>${data.status_label}`;
    } catch (e) {
        console.error('Failed to load stats:', e);
    }
}

// Load file browser
async function loadFiles() {
    try {
        const data = await api('GET', '/api/files');
        state.files = data;
        renderFileList('image-files', data.images, '🖼️');
        renderFileList('video-files', data.videos, '🎬');
    } catch (e) {
        console.error('Failed to load files:', e);
    }
}

function renderFileList(containerId, files, icon) {
    const container = document.getElementById(containerId);
    if (!container) return;
    if (!files || files.length === 0) {
        container.innerHTML = `<div class="empty-state"><div class="empty-icon">${icon}</div><h3>No files found</h3><p>Place media files in the input directory</p></div>`;
        return;
    }
    container.innerHTML = files.map(f => `
        <div class="file-item" onclick="previewFile('${f.path}')">
            <div class="file-icon">${icon}</div>
            <div class="file-name">${f.name}</div>
            <div class="file-size">${f.size}</div>
        </div>
    `).join('');
}

async function previewFile(path) {
    // Could show a modal with preview - simplified for now
    showToast(`Selected: ${path.split('/').pop()}`, 'info');
}

// Load results gallery
async function loadResults() {
    try {
        const data = await api('GET', '/api/results');
        state.results = data;
        const container = document.getElementById('results-gallery');
        if (!container) return;
        if (!data || data.length === 0) {
            container.innerHTML = `<div class="empty-state"><div class="empty-icon">🎯</div><h3>No results yet</h3><p>Run the pipeline to see restored media here</p></div>`;
            return;
        }
        container.innerHTML = data.map(r => `
            <div class="gallery-item">
                <div class="gallery-preview">
                    <div class="comparison">
                        <img src="/api/media/${r.before}" alt="Before" loading="lazy">
                        <img src="/api/media/${r.after}" alt="After" loading="lazy">
                    </div>
                    ${r.quality ? `<div class="badge-overlay">${r.quality}</div>` : ''}
                </div>
                <div class="gallery-info">
                    <h4>${r.name}</h4>
                    <p>${r.type} &middot; ${r.date}</p>
                </div>
            </div>
        `).join('');
    } catch (e) {
        console.error('Failed to load results:', e);
    }
}

// Load logs
async function loadLogs() {
    try {
        const data = await api('GET', '/api/logs');
        state.logs = data.logs || [];
        const container = document.getElementById('log-container');
        if (!container) return;
        container.innerHTML = state.logs.map(log =>
            `<div class="log-entry">
                <span class="timestamp">${log.t}</span>
                <span class="level-${log.l}">[${log.l.toUpperCase()}]</span>
                ${log.msg}
            </div>`
        ).join('');
        container.scrollTop = container.scrollHeight;
    } catch (e) {
        console.error('Failed to load logs:', e);
    }
}

// Load config into form
async function loadConfig() {
    try {
        const cfg = await api('GET', '/api/config');
        Object.entries(cfg).forEach(([key, value]) => {
            const el = document.getElementById(`cfg-${key}`);
            if (!el) return;
            if (el.type === 'checkbox') {
                el.checked = !!value;
            } else {
                el.value = value;
            }
        });
    } catch (e) {
        console.error('Failed to load config:', e);
    }
}

// Save config
async function saveConfig() {
    const form = document.getElementById('config-form');
    if (!form) return;
    const data = {};
    new FormData(form).forEach((value, key) => {
        const el = form.querySelector(`[name="${key}"]`);
        if (el?.type === 'checkbox') {
            data[key.replace('cfg-', '')] = el.checked;
        } else {
            const num = parseFloat(value);
            data[key.replace('cfg-', '')] = isNaN(num) ? value : num;
        }
    });
    try {
        await api('POST', '/api/config', data);
        showToast('Configuration saved', 'success');
    } catch (e) {
        showToast('Failed to save config: ' + e.message, 'error');
    }
}

// Start pipeline
async function startPipeline() {
    if (state.pipelineRunning) return;
    try {
        const result = await api('POST', '/api/pipeline/start');
        state.pipelineRunning = true;
        state.currentTaskId = result.task_id;
        showToast('Pipeline started', 'info');
        updatePipelineUI();
        pollProgress();
    } catch (e) {
        showToast('Failed to start pipeline: ' + e.message, 'error');
    }
}

// Stop pipeline
async function stopPipeline() {
    if (!state.pipelineRunning) return;
    try {
        await api('POST', '/api/pipeline/stop');
        showToast('Pipeline stopped', 'warning');
    } catch (e) {
        showToast('Failed to stop pipeline: ' + e.message, 'error');
    }
}

// Poll pipeline progress
async function pollProgress() {
    if (!state.pipelineRunning) return;

    try {
        const data = await api('GET', '/api/pipeline/status');

        // Update progress bar
        const fill = document.getElementById('progress-fill');
        const text = document.getElementById('progress-text');
        const stage = document.getElementById('progress-stage');
        if (fill) fill.style.width = `${data.progress}%`;
        if (text) text.textContent = `${data.progress.toFixed(1)}%`;
        if (stage) stage.textContent = data.stage || 'Initializing...';

        // Update logs
        loadLogs();
        loadDashboard();
        loadResults();

        if (data.status === 'completed') {
            state.pipelineRunning = false;
            state.status = 'success';
            updatePipelineUI();
            showToast('Pipeline completed successfully!', 'success');
            loadResults();
            loadDashboard();
        } else if (data.status === 'error') {
            state.pipelineRunning = false;
            state.status = 'error';
            updatePipelineUI();
            showToast('Pipeline failed: ' + (data.error || 'Unknown error'), 'error');
        } else if (data.status === 'running') {
            setTimeout(pollProgress, 1000);
        }
    } catch (e) {
        console.error('Progress poll error:', e);
        if (state.pipelineRunning) {
            setTimeout(pollProgress, 2000);
        }
    }
}

function updatePipelineUI() {
    const startBtn = document.getElementById('btn-start');
    const stopBtn = document.getElementById('btn-stop');
    if (startBtn) startBtn.disabled = state.pipelineRunning;
    if (stopBtn) stopBtn.disabled = !state.pipelineRunning;
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    // Sidebar nav active state
    $$('.sidebar-nav a').forEach(a => {
        if (a.href === location.href || a.href === location.href.split('?')[0]) {
            a.classList.add('active');
        }
    });

    // Load data based on page
    if (document.getElementById('stat-images')) loadDashboard();
    if (document.getElementById('image-files')) loadFiles();
    if (document.getElementById('results-gallery')) loadResults();
    if (document.getElementById('log-container')) loadLogs();
    if (document.getElementById('cfg-chunk_minutes')) loadConfig();

    // Start button
    const startBtn = document.getElementById('btn-start');
    if (startBtn) startBtn.addEventListener('click', startPipeline);

    const stopBtn = document.getElementById('btn-stop');
    if (stopBtn) stopBtn.addEventListener('click', stopPipeline);

    const saveCfgBtn = document.getElementById('btn-save-config');
    if (saveCfgBtn) saveCfgBtn.addEventListener('click', saveConfig);

    // Auto-refresh dashboard every 10s
    if (document.getElementById('stat-images')) {
        setInterval(loadDashboard, 10000);
    }
});
