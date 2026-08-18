document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const smsInput = document.getElementById('smsInput');
    const modelSelect = document.getElementById('modelSelect');
    const btnAnalyze = document.getElementById('btnAnalyze');
    const btnClear = document.getElementById('btnClear');
    const analyzeSpinner = document.getElementById('analyzeSpinner');
    
    const resultCard = document.getElementById('resultCard');
    const resultBadge = document.getElementById('resultBadge');
    const resultBanner = document.getElementById('resultBanner');
    const predictionTag = document.getElementById('predictionTag');
    const modelUsedTag = document.getElementById('modelUsedTag');
    const guidanceBox = document.getElementById('guidanceBox');
    const confidencePercentage = document.getElementById('confidencePercentage');
    const confidenceFill = document.getElementById('confidenceFill');
    
    const explRating = document.getElementById('explRating');
    const explKeywords = document.getElementById('explKeywords');
    const explLength = document.getElementById('explLength');

    const statusText = document.getElementById('statusText');
    const systemStatus = document.getElementById('systemStatus');
    const statusDot = systemStatus.querySelector('.status-dot');

    const bestModelName = document.getElementById('bestModelName');
    const bestF1 = document.getElementById('bestF1');
    const bestAcc = document.getElementById('bestAcc');
    const bestPrec = document.getElementById('bestPrec');
    const bestRec = document.getElementById('bestRec');

    const comparisonTableBody = document.querySelector('#comparisonTable tbody');
    const historyTableBody = document.querySelector('#historyTable tbody');
    const emptyHistoryRow = document.getElementById('emptyHistoryRow');
    const btnClearHistory = document.getElementById('btnClearHistory');

    const batchInput = document.getElementById('batchInput');
    const btnBatchAnalyze = document.getElementById('btnBatchAnalyze');
    const batchResultsContainer = document.getElementById('batchResultsContainer');
    const batchTableBody = document.querySelector('#batchTable tbody');

    // Preset Sample Messages
    const sampleMessages = {
        spam: "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341.",
        ham: "Hey, are we still meeting for lunch at 1pm near the central plaza?",
        bank: "URGENT: Your bank account has been locked due to suspicious activity. Verify credentials immediately at http://secure-bank-login.com"
    };

    // Initialize System Data
    initSystem();

    function initSystem() {
        checkHealth();
        loadDatasetStats();
        loadMetrics();
        loadBestModel();
        setupSampleButtons();
    }

    // Health Check
    async function checkHealth() {
        try {
            const res = await fetch('/api/health');
            const data = await res.json();
            if (data.status === 'online') {
                statusDot.classList.add('online');
                statusText.textContent = `Online (${data.active_model})`;
            } else {
                statusText.textContent = 'System Offline';
            }
        } catch (err) {
            statusText.textContent = 'Backend Disconnected';
        }
    }

    // Load Dataset Stats
    async function loadDatasetStats() {
        try {
            const res = await fetch('/api/dataset-stats');
            if (!res.ok) return;
            const data = await res.json();
            
            document.getElementById('statTotal').textContent = data.total_messages.toLocaleString();
            document.getElementById('statHam').textContent = data.ham_count.toLocaleString();
            document.getElementById('statSpam').textContent = data.spam_count.toLocaleString();
            document.getElementById('statHamPct').textContent = `${data.ham_percentage}%`;
            document.getElementById('statSpamPct').textContent = `${data.spam_percentage}%`;

            document.getElementById('statTrain').textContent = data.train_samples.toLocaleString();
            document.getElementById('statVal').textContent = data.validation_samples.toLocaleString();
            document.getElementById('statTest').textContent = data.test_samples.toLocaleString();
        } catch (err) {
            console.error('Error loading dataset stats:', err);
        }
    }

    // Load Best Model Info
    async function loadBestModel() {
        try {
            const res = await fetch('/api/best-model');
            if (!res.ok) return;
            const data = await res.json();
            if (data.model) {
                bestModelName.textContent = data.model;
                bestF1.textContent = data.score.toFixed(4);
                bestAcc.textContent = data.accuracy.toFixed(4);
                bestPrec.textContent = data.precision.toFixed(4);
                bestRec.textContent = data.recall.toFixed(4);
            }
        } catch (err) {
            console.error('Error loading best model info:', err);
        }
    }

    // Load Model Metrics Comparison Table
    async function loadMetrics() {
        try {
            const res = await fetch('/api/metrics');
            if (!res.ok) return;
            const metrics = await res.json();

            if (metrics.message) {
                comparisonTableBody.innerHTML = `<tr><td colspan="6" class="text-center text-muted">${metrics.message}</td></tr>`;
                return;
            }

            // Fetch best model key
            const bestRes = await fetch('/api/best-model');
            const bestData = await bestRes.json();
            const bestKey = bestData.model_key || '';

            comparisonTableBody.innerHTML = '';

            Object.keys(metrics).forEach(key => {
                const item = metrics[key];
                const tr = document.createElement('tr');
                if (key === bestKey) {
                    tr.classList.add('best-row');
                }

                tr.innerHTML = `
                    <td><strong>${item.model}</strong> ${key === bestKey ? '🏆' : ''}</td>
                    <td>${item.accuracy.toFixed(4)}</td>
                    <td>${item.precision.toFixed(4)}</td>
                    <td>${item.recall.toFixed(4)}</td>
                    <td><strong>${item.f1.toFixed(4)}</strong></td>
                    <td>${item.roc_auc.toFixed(4)}</td>
                `;
                comparisonTableBody.appendChild(tr);
            });
        } catch (err) {
            console.error('Error loading metrics:', err);
        }
    }

    // Analyze Single SMS
    btnAnalyze.addEventListener('click', analyzeSingleSMS);

    async function analyzeSingleSMS() {
        const message = smsInput.value.trim();
        if (!message) {
            alert('Please enter an SMS message to analyze.');
            return;
        }

        const selectedModel = modelSelect.value || null;

        // UI Loading State
        btnAnalyze.disabled = true;
        analyzeSpinner.style.display = 'inline-block';

        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ message: message, model: selectedModel })
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || 'Prediction request failed');
            }

            const data = await response.json();
            displayResult(data);
            addToHistory(data);

        } catch (err) {
            alert(`Error: ${err.message}`);
        } finally {
            btnAnalyze.disabled = false;
            analyzeSpinner.style.display = 'none';
        }
    }

    function displayResult(data) {
        resultCard.style.display = 'block';

        const isSpam = data.prediction === 'SPAM';
        resultBanner.className = `result-banner ${isSpam ? 'spam' : 'ham'}`;
        
        resultBadge.className = `badge ${isSpam ? 'badge-spam' : 'badge-ham'}`;
        resultBadge.textContent = data.prediction;
        resultBadge.style.backgroundColor = isSpam ? 'var(--spam-color)' : 'var(--ham-color)';

        predictionTag.textContent = isSpam ? '🔴 SPAM DETECTED' : '🟢 SAFE / HAM';
        modelUsedTag.textContent = `Model: ${data.model}`;
        guidanceBox.textContent = data.guidance;

        const pct = (data.confidence * 100).toFixed(1);
        confidencePercentage.textContent = `${pct}%`;
        confidenceFill.style.width = `${pct}%`;

        explRating.textContent = data.explanation.confidence_rating;
        explKeywords.textContent = data.explanation.spam_keywords_detected ? 'Detected' : 'None';
        explLength.textContent = `${data.explanation.message_length} chars`;

        // Smooth scroll to result
        resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    // Sample Preset Pills Handler
    function setupSampleButtons() {
        document.querySelectorAll('.sample-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const type = btn.getAttribute('data-type');
                if (sampleMessages[type]) {
                    smsInput.value = sampleMessages[type];
                }
            });
        });
    }

    // Clear Inputs
    btnClear.addEventListener('click', () => {
        smsInput.value = '';
        resultCard.style.display = 'none';
    });

    // Session History Management
    function addToHistory(data) {
        if (emptyHistoryRow) {
            emptyHistoryRow.remove();
        }

        const tr = document.createElement('tr');
        const isSpam = data.prediction === 'SPAM';
        const preview = data.message.length > 30 ? data.message.substring(0, 30) + '...' : data.message;

        tr.innerHTML = `
            <td title="${escapeHtml(data.message)}">${escapeHtml(preview)}</td>
            <td><span class="badge" style="background:${isSpam ? 'var(--spam-color)' : 'var(--ham-color)'}">${data.prediction}</span></td>
            <td>${(data.confidence * 100).toFixed(1)}%</td>
            <td><small>${data.model}</small></td>
        `;
        historyTableBody.insertBefore(tr, historyTableBody.firstChild);
    }

    btnClearHistory.addEventListener('click', () => {
        historyTableBody.innerHTML = '<tr id="emptyHistoryRow"><td colspan="4" class="text-center text-muted">No predictions made in this session yet.</td></tr>';
    });

    // Batch SMS Predictions
    btnBatchAnalyze.addEventListener('click', async () => {
        const raw = batchInput.value.trim();
        if (!raw) {
            alert('Please enter at least one SMS message for batch analysis.');
            return;
        }

        const lines = raw.split('\n').map(l => l.trim()).filter(l => l.length > 0);
        if (lines.length === 0) return;

        btnBatchAnalyze.disabled = true;
        btnBatchAnalyze.textContent = 'Processing Batch...';

        try {
            const res = await fetch('/api/predict/batch', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ messages: lines, model: modelSelect.value || null })
            });

            if (!res.ok) throw new Error('Batch request failed');
            const data = await res.json();

            batchResultsContainer.style.display = 'block';
            batchTableBody.innerHTML = '';

            data.predictions.forEach(item => {
                const tr = document.createElement('tr');
                const isSpam = item.prediction === 'SPAM';
                tr.innerHTML = `
                    <td title="${escapeHtml(item.message)}">${escapeHtml(item.message.length > 40 ? item.message.substring(0, 40) + '...' : item.message)}</td>
                    <td><span class="badge" style="background:${isSpam ? 'var(--spam-color)' : 'var(--ham-color)'}">${item.prediction}</span></td>
                    <td>${(item.confidence * 100).toFixed(1)}%</td>
                    <td><small>${item.model}</small></td>
                `;
                batchTableBody.appendChild(tr);
            });
        } catch (err) {
            alert(`Batch Error: ${err.message}`);
        } finally {
            btnBatchAnalyze.disabled = false;
            btnBatchAnalyze.textContent = 'Run Batch Predictions';
        }
    });

    function escapeHtml(text) {
        return text.replace(/&/g, "&amp;")
                   .replace(/</g, "&lt;")
                   .replace(/>/g, "&gt;")
                   .replace(/"/g, "&quot;")
                   .replace(/'/g, "&#039;");
    }
});
