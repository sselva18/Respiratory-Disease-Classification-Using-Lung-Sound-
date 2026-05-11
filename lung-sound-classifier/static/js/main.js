/**
 * main.js
 * LungAI — Frontend logic for audio upload, prediction, and result display.
 */

// ── DOM Elements ───────────────────────────────────────────────
const uploadZone     = document.getElementById('uploadZone');
const audioInput     = document.getElementById('audioInput');
const fileInfo       = document.getElementById('fileInfo');
const fileName       = document.getElementById('fileName');
const fileSize       = document.getElementById('fileSize');
const analyzeBtn     = document.getElementById('analyzeBtn');
const btnLoader      = document.getElementById('btnLoader');

const uploadSection  = document.getElementById('uploadSection');
const loadingSection = document.getElementById('loadingSection');
const resultsSection = document.getElementById('resultsSection');

let selectedFile = null;


// ── Color Map for disease classes ──────────────────────────────
const classColors = {
    'Asthma':           '#F59E0B',
    'Bronchiectasis':   '#EC4899',
    'COPD':             '#EF4444',
    'Heart_Failure':    '#DC2626',
    'Lung_Fibrosis':    '#6366F1',
    'Normal':           '#10B981',
    'Pleural_Effusion': '#8B5CF6',
    'Pneumonia':        '#F97316'
};

const defaultColor = '#3B82F6';


// ── File Upload Handling ───────────────────────────────────────

// Click to browse
uploadZone.addEventListener('click', () => audioInput.click());

// File selected via browse dialog
audioInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

// Drag and drop
uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});


function handleFile(file) {
    const allowed = ['wav', 'mp3', 'ogg', 'flac', 'm4a'];
    const ext = file.name.split('.').pop().toLowerCase();

    if (!allowed.includes(ext)) {
        alert(`Invalid file type: .${ext}\nAllowed: .wav, .mp3, .ogg, .flac, .m4a`);
        return;
    }

    selectedFile = file;

    // Update UI
    fileName.textContent = file.name;
    fileSize.textContent = formatFileSize(file.size);
    fileInfo.style.display = 'inline-flex';
    uploadZone.classList.add('has-file');
    analyzeBtn.disabled = false;

    // Hide previous results
    resultsSection.style.display = 'none';
}


function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}


// ── Analyze Button ─────────────────────────────────────────────

analyzeBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    // Show loading state
    analyzeBtn.classList.add('loading');
    analyzeBtn.disabled = true;
    uploadSection.style.display = 'none';
    loadingSection.style.display = 'block';
    resultsSection.style.display = 'none';

    // Animate loading steps
    animateLoadingSteps();

    // Build form data
    const formData = new FormData();
    formData.append('audio_file', selectedFile);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            showResults(data);
        } else {
            alert('Error: ' + (data.error || 'Unknown error occurred'));
            resetToUpload();
        }

    } catch (error) {
        console.error('Prediction error:', error);
        alert('Failed to connect to server. Make sure Flask is running.');
        resetToUpload();
    }
});


// ── Loading Animation ──────────────────────────────────────────

function animateLoadingSteps() {
    const steps = ['step1', 'step2', 'step3', 'step4'];
    let current = 0;

    const interval = setInterval(() => {
        if (current > 0) {
            document.getElementById(steps[current - 1]).classList.remove('active');
            document.getElementById(steps[current - 1]).classList.add('done');
        }
        if (current < steps.length) {
            document.getElementById(steps[current]).classList.add('active');
            current++;
        } else {
            clearInterval(interval);
        }
    }, 800);
}


// ── Display Results ────────────────────────────────────────────

function showResults(data) {
    // Hide loading, show results
    loadingSection.style.display = 'none';
    resultsSection.style.display = 'block';

    // Demo mode banner
    const demoBanner = document.getElementById('demoBanner');
    demoBanner.style.display = data.demo_mode ? 'block' : 'none';

    // Primary result color
    const color = data.color || classColors[data.prediction] || defaultColor;
    const primaryResult = document.getElementById('primaryResult');
    primaryResult.style.borderColor = color + '40';

    // Disease name
    const displayName = data.prediction.replace(/_/g, ' ');
    document.getElementById('diseaseName').textContent = displayName;
    document.getElementById('diseaseName').style.color = color;

    // Description
    document.getElementById('diseaseDesc').textContent = data.description;

    // Severity tag
    const severityTag = document.getElementById('severityTag');
    severityTag.textContent = data.severity;
    severityTag.style.borderColor = color + '40';
    severityTag.style.color = color;

    // Confidence ring animation
    animateConfidenceRing(data.confidence, color);

    // Probability bars
    buildProbabilityBars(data.probabilities);

    // Symptoms
    const symptomList = document.getElementById('symptomList');
    symptomList.innerHTML = '';
    (data.symptoms || []).forEach(s => {
        const li = document.createElement('li');
        li.textContent = s;
        symptomList.appendChild(li);
    });

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}


function animateConfidenceRing(confidence, color) {
    const ringFill = document.getElementById('ringFill');
    const ringValue = document.getElementById('confidenceValue');

    // Set color
    ringFill.style.stroke = color;

    // Animate ring (circumference = 2 * PI * 52 ≈ 326.73)
    const circumference = 326.73;
    const offset = circumference - (confidence / 100) * circumference;

    // Trigger animation after brief delay
    setTimeout(() => {
        ringFill.style.strokeDashoffset = offset;
    }, 100);

    // Animate counter
    animateCounter(ringValue, 0, Math.round(confidence), 1200);
}


function animateCounter(element, start, end, duration) {
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);

        // Ease out cubic
        const eased = 1 - Math.pow(1 - progress, 3);
        const value = Math.round(start + (end - start) * eased);

        element.textContent = value;

        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}


function buildProbabilityBars(probabilities) {
    const container = document.getElementById('probBars');
    container.innerHTML = '';

    probabilities.forEach((item, index) => {
        const color = classColors[item.class] || defaultColor;
        const displayClass = item.class.replace(/_/g, ' ');

        const row = document.createElement('div');
        row.className = 'prob-bar-item';
        row.innerHTML = `
            <span class="prob-class">${displayClass}</span>
            <div class="prob-bar-track">
                <div class="prob-bar-fill" style="background: ${color};" data-width="${item.probability}"></div>
            </div>
            <span class="prob-value" style="color: ${color};">${item.probability}%</span>
        `;

        container.appendChild(row);

        // Animate bar width after DOM insert
        setTimeout(() => {
            const fill = row.querySelector('.prob-bar-fill');
            fill.style.width = item.probability + '%';
        }, 150 + index * 100);
    });
}


// ── Reset / New Analysis ───────────────────────────────────────

function resetApp() {
    // Reset file state
    selectedFile = null;
    audioInput.value = '';
    fileInfo.style.display = 'none';
    uploadZone.classList.remove('has-file');
    analyzeBtn.disabled = true;
    analyzeBtn.classList.remove('loading');

    // Reset loading steps
    ['step1', 'step2', 'step3', 'step4'].forEach(id => {
        const el = document.getElementById(id);
        el.classList.remove('active', 'done');
    });

    // Reset confidence ring
    document.getElementById('ringFill').style.strokeDashoffset = 326.73;
    document.getElementById('confidenceValue').textContent = '0';

    // Show upload, hide others
    uploadSection.style.display = 'block';
    loadingSection.style.display = 'none';
    resultsSection.style.display = 'none';

    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}


function resetToUpload() {
    analyzeBtn.classList.remove('loading');
    analyzeBtn.disabled = false;
    uploadSection.style.display = 'block';
    loadingSection.style.display = 'none';
}
