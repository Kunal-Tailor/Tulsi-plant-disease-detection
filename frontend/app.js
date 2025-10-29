const fileInput = document.getElementById('fileInput');
const dropzone = document.getElementById('dropzone');
const browseBtn = document.getElementById('browseBtn');
const predictBtn = document.getElementById('predictBtn');
const clearBtn = document.getElementById('clearBtn');
const preview = document.getElementById('preview');
const resultSection = document.getElementById('resultSection');
const summary = document.getElementById('summary');
const probs = document.getElementById('probs');
const recommendation = document.getElementById('recommendation');
const loading = document.getElementById('loading');
const toasts = document.getElementById('toasts');
const themeToggle = document.getElementById('themeToggle');
const confidencePill = document.getElementById('confidencePill');

// Chatbot elements
const chatbotToggle = document.getElementById('chatbotToggle');
const chatbotPanel = document.getElementById('chatbotPanel');
const chatbotClose = document.getElementById('chatbotClose');
const chatbotMessages = document.getElementById('chatbotMessages');
const chatbotInput = document.getElementById('chatbotInput');
const chatbotSend = document.getElementById('chatbotSend');
const helpBtn = document.getElementById('helpBtn');

let selectedFile = null;
let selectedModel = 'vgg16'; // Default model

// Initialize model selection
document.querySelectorAll('.model-radio').forEach(radio => {
    radio.addEventListener('change', (e) => {
        selectedModel = e.target.value;
    });
});

// Set default model
document.getElementById('model-vgg16').checked = true;

// Load models on startup
window.addEventListener('load', async () => {
    showLoading(false);
    // Check API health
    try {
        const response = await fetch((window.API_BASE || '') + '/health');
        if (response.ok) {
            const health = await response.json();
            console.log('API Health:', health);
            if (health.models_loaded === 0) {
                toast('Warning: No AI models loaded. Please restart the server.', true);
            }
        } else {
            console.warn('API health check failed');
        }
    } catch (error) {
        console.warn('Could not check API health:', error);
        toast('Warning: Could not connect to AI service. Please check if the server is running.', true);
    }
});

function resetResults() {
    resultSection.classList.add('hidden');
    summary.innerHTML = '';
    probs.innerHTML = '';
    recommendation.textContent = '';
    confidencePill.classList.add('hidden');
}

function setPreview(file) {
    const url = URL.createObjectURL(file);
    preview.src = url;
    preview.classList.remove('hidden');
    dropzone.querySelector('.upload-placeholder').classList.add('hidden');
    predictBtn.disabled = false;
    clearBtn.disabled = false;
    preview.addEventListener('load', () => URL.revokeObjectURL(url), { once: true });
}

// Dropzone events
dropzone.addEventListener('click', () => fileInput.click());
browseBtn.addEventListener('click', (e) => {
    e.preventDefault();
    fileInput.click();
});

dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
});

dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('dragover');
});

dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        selectedFile = file;
        setPreview(file);
        resetResults();
    }
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file && file.type.startsWith('image/')) {
        selectedFile = file;
        setPreview(file);
        resetResults();
    } else if (file) {
        toast('Please select a valid image file', true);
    }
});

clearBtn.addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    preview.classList.add('hidden');
    dropzone.querySelector('.upload-placeholder').classList.remove('hidden');
    predictBtn.disabled = true;
    clearBtn.disabled = true;
    resetResults();
});

async function predict() {
    if (!selectedFile) {
        toast('Please select an image first');
        return;
    }

    if (!selectedModel) {
        toast('Please select an AI model', true);
        return;
    }

    predictBtn.disabled = true;
    clearBtn.disabled = true;
    showLoading(true);
    
    try {
        const form = new FormData();
        form.append('file', selectedFile);
        form.append('model_name', selectedModel);

        const res = await fetch((window.API_BASE || '') + '/predict', {
            method: 'POST',
            body: form
        });
        
        if (!res.ok) {
            let errorMessage = 'Prediction failed';
            try {
                const err = await res.json();
                errorMessage = err.detail || errorMessage;
            } catch {
                errorMessage = `Server error (${res.status}): ${res.statusText}`;
            }
            throw new Error(errorMessage);
        }
        
        const data = await res.json();
        renderResult(data);
        toast('Analysis complete!');
        
    } catch (err) {
        toast(err.message || 'Prediction failed', true);
    } finally {
        showLoading(false);
        predictBtn.disabled = false;
        clearBtn.disabled = false;
    }
}

function renderResult(data) {
    resultSection.classList.remove('hidden');
    const pred = data.prediction || {};
    const disease = pred.predicted_disease;
    const conf = Number(pred.confidence || 0);
    const confPct = (conf * 100).toFixed(1) + '%';
    const isHealthy = !!pred.is_healthy;

    // Format model name for display
    const modelUsed = (data.model_used || 'N/A').replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    
    summary.innerHTML = `
        <div class="summary-value">${disease || 'No disease detected'}</div>
    `;
    
    confidencePill.querySelector('.confidence-text').textContent = `Confidence: ${confPct}`;
    confidencePill.classList.remove('hidden');

    // Update probabilities
    const probsObj = pred.all_class_probabilities || {};
    probs.innerHTML = '';
    
    Object.entries(probsObj)
        .sort((a, b) => b[1] - a[1])
        .forEach(([cls, p]) => {
            const pct = Math.round(p * 100);
            const row = document.createElement('div');
            row.className = 'prob-item';
            row.innerHTML = `
                <span>${cls}</span>
                <div class="bar"><span style="width: ${pct}%"></span></div>
                <span>${pct}%</span>
            `;
            probs.appendChild(row);
        });

    recommendation.textContent = data.recommendation || 'No specific recommendations available.';
    
    // Smooth scroll to results
    resultSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

predictBtn.addEventListener('click', predict);

function showLoading(show) {
    if (show) {
        loading.classList.remove('hidden');
    } else {
        loading.classList.add('hidden');
    }
}

function toast(message, isError = false) {
    const el = document.createElement('div');
    el.className = `toast ${isError ? 'error' : ''}`;
    el.innerHTML = `
        <i class="fas ${isError ? 'fa-exclamation-circle' : 'fa-check-circle'}"></i>
        <span>${message}</span>
    `;
    toasts.appendChild(el);
    
    setTimeout(() => {
        el.style.opacity = '0';
        setTimeout(() => el.remove(), 300);
    }, 4000);
}

// Copy recommendation functionality
recommendation.addEventListener('click', async () => {
    const text = recommendation.textContent || '';
    if (!text.trim()) return;
    try {
        await navigator.clipboard.writeText(text);
        toast('Recommendation copied to clipboard');
    } catch {
        toast('Copy failed', true);
    }
});

// Theme toggle
themeToggle.addEventListener('click', () => {
    const isLight = document.documentElement.classList.toggle('light');
    themeToggle.innerHTML = isLight ? '<i class="fas fa-sun"></i>' : '<i class="fas fa-moon"></i>';
    localStorage.setItem('theme', isLight ? 'light' : 'dark');
});

// Load saved theme
const savedTheme = localStorage.getItem('theme');
if (savedTheme === 'light') {
    document.documentElement.classList.add('light');
    themeToggle.innerHTML = '<i class="fas fa-sun"></i>';
}

// Chatbot functionality
function openChatbot() {
    chatbotPanel.classList.remove('hidden');
    chatbotToggle.style.display = 'none';
}

function closeChatbot() {
    chatbotPanel.classList.add('hidden');
    chatbotToggle.style.display = 'flex';
}

function addBotMessage(message) {
    const messageEl = document.createElement('div');
    messageEl.className = 'chat-message bot-message';
    messageEl.innerHTML = `
        <div class="message-avatar">
            <i class="fas fa-robot"></i>
        </div>
        <div class="message-content">
            <p>${message}</p>
        </div>
    `;
    chatbotMessages.appendChild(messageEl);
    chatbotMessages.scrollTop = chatbotMessages.scrollHeight;
}

function addUserMessage(message) {
    const messageEl = document.createElement('div');
    messageEl.className = 'chat-message user-message';
    messageEl.innerHTML = `
        <div class="message-avatar">
            <i class="fas fa-user"></i>
        </div>
        <div class="message-content">
            <p>${message}</p>
        </div>
    `;
    chatbotMessages.appendChild(messageEl);
    chatbotMessages.scrollTop = chatbotMessages.scrollHeight;
}

async function sendChatMessage() {
    const message = chatbotInput.value.trim();
    if (!message) return;

    addUserMessage(message);
    chatbotInput.value = '';

    // Show typing indicator
    const typingIndicator = document.createElement('div');
    typingIndicator.className = 'chat-message bot-message';
    typingIndicator.innerHTML = `
        <div class="message-avatar">
            <i class="fas fa-robot"></i>
        </div>
        <div class="message-content">
            <p><i>Typing...</i></p>
        </div>
    `;
    chatbotMessages.appendChild(typingIndicator);
    chatbotMessages.scrollTop = chatbotMessages.scrollHeight;

    try {
        // Send message to chatbot API
        const response = await fetch((window.API_BASE || '') + '/chat', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                message: message,
                context: getChatContext()
            })
        });

        typingIndicator.remove();

        if (response.ok) {
            const data = await response.json();
            addBotMessage(data.response);
        } else {
            addBotMessage("I'm having trouble connecting right now. Please try again later.");
        }
    } catch (error) {
        typingIndicator.remove();
        addBotMessage("I'm currently unavailable. Please check your connection and try again.");
    }
}

function getChatContext() {
    // Get current analysis results for context
    const summaryText = summary.textContent || '';
    const recommendationText = recommendation.textContent || '';
    
    return {
        hasAnalysis: !resultSection.classList.contains('hidden'),
        diagnosis: summaryText,
        recommendation: recommendationText,
        modelUsed: selectedModel
    };
}

// Chatbot event listeners
chatbotToggle.addEventListener('click', openChatbot);
chatbotClose.addEventListener('click', closeChatbot);
chatbotSend.addEventListener('click', sendChatMessage);
chatbotInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        sendChatMessage();
    }
});

// Help button opens chatbot with greeting
helpBtn.addEventListener('click', () => {
    openChatbot();
    addBotMessage("Hello! I'm your Tulsi plant assistant. I can help you with:\n\n• Plant care advice\n• Disease information\n• Treatment recommendations\n• Growing tips\n\nWhat would you like to know about Tulsi plant care?");
});

// Sample questions for quick start
const sampleQuestions = [
    "How do I prevent common Tulsi diseases?",
    "What's the best soil for Tulsi plants?",
    "How often should I water my Tulsi plant?",
    "Tell me about organic pest control for Tulsi"
];

// Add sample questions to chatbot when opened
chatbotPanel.addEventListener('animationend', () => {
    if (!chatbotPanel.classList.contains('hidden')) {
        // Could add quick question buttons here
    }
});