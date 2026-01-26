class SoundPipe {
    constructor(src) {
        this.pipe = null;
        this.active = false;
        this.data = null;
        this.uri = src;
        this.absent = false;
        this.tempo = 72;
    }

    async bootstrap() {
        if (this.pipe) return;
        const Context = window.AudioContext || window.webkitAudioContext;
        this.pipe = new Context();
        this.active = true;

        try {
            const raw = await fetch(this.uri);
            const array = await raw.arrayBuffer();
            this.data = await this.pipe.decodeAudioData(array);
        } catch (e) {
            console.error("Pipe Load Error:", e);
        }
    }

    setTempo(val) {
        this.tempo = val;
    }

    mute() {
        this.absent = !this.absent;
        if (this.pipe) {
            if (this.absent) this.pipe.suspend();
            else this.pipe.resume();
        }
        return this.absent;
    }

    emit() {
        if (this.absent || !this.pipe || !this.data || this.pipe.state === 'suspended') return;
        const node = this.pipe.createBufferSource();
        node.buffer = this.data;
        node.connect(this.pipe.destination);
        node.start(0);
    }
}

class PulseVisualizer {
    constructor(id) {
        this.stage = document.getElementById(id);
        if (!this.stage) return;
        this.pen = this.stage.getContext('2d');
        this.audio = new SoundPipe('./assets/sounds/heartbeat-clean.wav');

        this.fpsTarget = document.getElementById('speed');
        this.temSlider = document.getElementById('bpm-input');
        this.temDisplay = document.getElementById('bpm-display');
        this.audioTrigger = document.getElementById('mute-btn');

        this.pulse = 72;

        if (this.audioTrigger) {
            this.audioTrigger.addEventListener('click', () => {
                const isSilent = this.audio.mute();
                this.audioTrigger.classList.toggle('off', isSilent);
                if (!this.audio.active) this.audio.bootstrap();
            });
        }

        if (this.temSlider) {
            this.pulse = parseFloat(this.temSlider.value);
            this.audio.setTempo(this.pulse);

            this.temSlider.addEventListener('input', (e) => {
                const n = parseFloat(e.target.value);
                this.pulse = n;
                this.audio.setTempo(n);
                if (this.temDisplay) this.temDisplay.innerText = n;
                if (this.fpsTarget) {
                    this.fpsTarget.value = n / 90;
                    this.fpsTarget.dispatchEvent(new Event('input', { bubbles: true }));
                }
                if (!this.audio.active) this.audio.bootstrap();
            });
        }

        this.scanSpeed = 2;
        this.pointer = 0;
        this.toneA = '#3b82f6';
        this.toneB = '#00d1ff';

        this.lastHit = 0;
        this.activeHit = false;

        this.baseA = 0;
        this.baseB = 0;
        this.amp = 1;

        this.prevA = 0;
        this.prevB = 0;

        this.resize();
        window.addEventListener('resize', () => this.resize());
        this.engine();
    }

    resize() {
        const dpr = window.devicePixelRatio || 1;
        const box = this.stage.getBoundingClientRect();
        this.stage.width = box.width * dpr;
        this.stage.height = box.height * dpr;
        this.pen.scale(dpr, dpr);
        this.dim = box;
        this.baseA = box.height * 0.35;
        this.baseB = box.height * 0.75;
        this.amp = -(box.height * 0.25);
        this.pen.clearRect(0, 0, box.width, box.height);
        this.prevA = this.baseA;
        this.prevB = this.baseB;
    }

    gauss(t, c, w, h) {
        return h * Math.exp(-Math.pow(t - c, 2) / (2 * Math.pow(w, 2)));
    }

    getWave(t) {
        let s = 0;
        s += this.gauss(t, 0.15, 0.02, 0.15);
        s -= this.gauss(t, 0.28, 0.005, 0.1);
        s += this.gauss(t, 0.30, 0.005, 1.2);
        s -= this.gauss(t, 0.32, 0.005, 0.2);
        s += this.gauss(t, 0.60, 0.04, 0.3);
        s += (Math.random() - 0.5) * 0.02;
        return s;
    }

    getMech(t) {
        let s = 0;
        if (t > 0.35 && t < 0.65) {
            let p = (t - 0.35) / 0.30;
            s = Math.sin(p * Math.PI) * 0.8;
            if (p > 0.7) s += 0.1;
        }
        s += this.gauss(t, 0.68, 0.03, 0.15);
        return s * 0.6;
    }

    engine() {
        requestAnimationFrame(() => this.engine());
        const now = Date.now();
        const gap = 60000 / this.pulse;

        if (!this.activeHit && now - this.lastHit > gap) {
            this.activeHit = true;
            this.lastHit = now;
            const obj = document.getElementById('ecg-bpm-val');
            if (obj) obj.innerText = Math.round(this.pulse);
            if (this.audio) this.audio.emit();
        }

        let progress = 0;
        if (this.activeHit) {
            const span = now - this.lastHit;
            const limit = 800 * (72 / this.pulse);
            progress = span / limit;
            if (progress > 1) {
                this.activeHit = false;
                progress = 0;
            }
        }

        const yA = this.baseA + (this.getWave(progress) * this.amp);
        const yB = this.baseB + (this.getMech(progress) * this.amp);

        const gapSize = 5;
        this.pen.clearRect(this.pointer, 0, gapSize, this.dim.height);
        this.pen.fillStyle = 'rgba(255, 255, 255, 0.1)';
        this.pen.fillRect(this.pointer + gapSize - 2, 0, 2, this.dim.height);

        if (this.pointer > this.scanSpeed) {
            this.pen.beginPath();
            this.pen.strokeStyle = this.toneA;
            this.pen.lineWidth = 2;
            this.pen.moveTo(this.pointer - this.scanSpeed, this.prevA);
            this.pen.lineTo(this.pointer, yA);
            this.pen.stroke();

            this.pen.beginPath();
            this.pen.strokeStyle = this.toneB;
            this.pen.lineWidth = 2;
            this.pen.moveTo(this.pointer - this.scanSpeed, this.prevB);
            this.pen.lineTo(this.pointer, yB);
            this.pen.stroke();
        }

        this.prevA = yA;
        this.prevB = yB;
        this.pointer += this.scanSpeed;
        if (this.pointer > this.dim.width) this.pointer = 0;
    }
}

function renderMiniCharts(bpm) {
    const tBox = document.getElementById('live-analysis-charts');
    if (!tBox) return;
    tBox.style.display = 'block';

    const tach = document.getElementById('live-tachogram');
    const dist = document.getElementById('live-distribution');
    if (!tach || !dist) return;

    const ctxT = tach.getContext('2d');
    const ctxD = dist.getContext('2d');

    const dpr = window.devicePixelRatio || 1;
    const w = tach.clientWidth * dpr;
    const h = tach.clientHeight * dpr;

    tach.width = w; tach.height = h;
    dist.width = w; dist.height = h;

    ctxT.scale(dpr, dpr);
    ctxD.scale(dpr, dpr);

    const sw = tach.clientWidth;
    const sh = tach.clientHeight;

    const baseInterval = 60000 / bpm;
    const intervals = Array.from({ length: 12 }, () => baseInterval + (Math.random() - 0.5) * 40);

    ctxT.clearRect(0, 0, sw, sh);
    ctxT.strokeStyle = '#facc15';
    ctxT.lineWidth = 1.5;
    ctxT.beginPath();
    intervals.forEach((val, i) => {
        const x = (i / (intervals.length - 1)) * sw;
        const y = sh - ((val - 600) / 400) * sh;
        if (i === 0) ctxT.moveTo(x, y);
        else ctxT.lineTo(x, y);

        ctxT.fillStyle = '#facc15';
        ctxT.beginPath();
        ctxT.arc(x, y, 2.5, 0, Math.PI * 2);
        ctxT.fill();
    });
    ctxT.stroke();

    ctxD.clearRect(0, 0, sw, sh);
    ctxD.fillStyle = '#00d1ff';
    const bars = 10;
    for (let i = 0; i < bars; i++) {
        const bh = Math.random() * sh * 0.7 + (sh * 0.2);
        ctxD.fillRect((i * sw / bars) + 1.5, sh - bh, (sw / bars) - 3, bh);
    }
}

function renderAdvancedCharts(rhythm) {
    const sync = document.getElementById('advanced-analysis-section');
    if (!sync) return;
    sync.style.display = 'block';

    document.getElementById('adv-bpm').innerText = rhythm.bpm;
    document.getElementById('adv-peaks').innerText = rhythm.peak_count;
    document.getElementById('adv-hrv').innerText = rhythm.hrv;
    document.getElementById('adv-duration').innerText = rhythm.duration;

    const trace = document.getElementById('main-signal-trace');
    const tach = document.getElementById('main-tachogram');
    const dist = document.getElementById('main-distribution');
    if (!trace || !tach || !dist) return;

    const ctxS = trace.getContext('2d');
    const ctxT = tach.getContext('2d');
    const ctxD = dist.getContext('2d');

    const dpr = window.devicePixelRatio || 1;
    [trace, tach, dist].forEach(c => {
        c.width = c.clientWidth * dpr;
        c.height = c.clientHeight * dpr;
    });

    [ctxS, ctxT, ctxD].forEach(c => c.scale(dpr, dpr));

    const sw = trace.clientWidth;
    const sh = trace.clientHeight;

    // 1. ECG Signal Trace
    ctxS.clearRect(0, 0, sw, sh);

    // Grid lines
    ctxS.strokeStyle = 'rgba(255,255,255,0.05)';
    ctxS.lineWidth = 1;
    for (let i = 0; i < 10; i++) {
        const y = (i / 10) * sh;
        ctxS.beginPath(); ctxS.moveTo(0, y); ctxS.lineTo(sw, y); ctxS.stroke();
    }

    // The Signal
    ctxS.strokeStyle = '#00d1ff';
    ctxS.lineWidth = 2;
    ctxS.beginPath();
    rhythm.signal.forEach((val, i) => {
        const x = (i / (rhythm.signal.length - 1)) * sw;
        const y = sh - (val * (sh * 0.8) + (sh * 0.1));
        if (i === 0) ctxS.moveTo(x, y);
        else ctxS.lineTo(x, y);
    });
    ctxS.stroke();

    // R-Peaks (Red circles)
    ctxS.fillStyle = '#ef4444';
    rhythm.peaks.forEach(idx => {
        const x = (idx / (rhythm.signal.length - 1)) * sw;
        const val = rhythm.signal[idx];
        const y = sh - (val * (sh * 0.8) + (sh * 0.1));
        ctxS.beginPath();
        ctxS.arc(x, y, 6, 0, Math.PI * 2);
        ctxS.fill();
        // Glow effect
        ctxS.shadowBlur = 10; ctxS.shadowColor = '#ef4444';
        ctxS.fill();
        ctxS.shadowBlur = 0;
    });

    // 2. Plot Tachogram
    const tw = tach.clientWidth;
    const th = tach.clientHeight;
    ctxT.clearRect(0, 0, tw, th);

    if (rhythm.intervals.length > 0) {
        const minVal = Math.min(...rhythm.intervals);
        const maxVal = Math.max(...rhythm.intervals);
        const rangeVal = (maxVal - minVal) || 200;
        const pad = rangeVal * 0.3;

        ctxT.strokeStyle = '#facc15';
        ctxT.lineWidth = 2;
        ctxT.beginPath();
        rhythm.intervals.forEach((val, i) => {
            const x = (rhythm.intervals.length > 1) ? (i / (rhythm.intervals.length - 1)) * tw : tw / 2;
            const y = th - ((val - (minVal - pad)) / (rangeVal + 2 * pad)) * th;
            if (i === 0) ctxT.moveTo(x, y);
            else ctxT.lineTo(x, y);

            ctxT.fillStyle = '#facc15';
            ctxT.beginPath(); ctxT.arc(x, y, 4, 0, Math.PI * 2); ctxT.fill();
        });
        ctxT.stroke();
    }

    // 3. Plot Distribution (Histogram)
    const dw = dist.clientWidth;
    const dh = dist.clientHeight;
    ctxD.clearRect(0, 0, dw, dh);
    ctxD.fillStyle = '#3b82f6';

    if (rhythm.intervals.length > 0) {
        const bins = 15;
        const hist = new Array(bins).fill(0);
        const minDist = Math.min(...rhythm.intervals);
        const maxDist = Math.max(...rhythm.intervals);
        const rangeDist = (maxDist - minDist) || 100;

        rhythm.intervals.forEach(v => {
            const b = Math.min(bins - 1, Math.floor(((v - minDist) / rangeDist) * bins));
            hist[b]++;
        });

        const maxH = Math.max(...hist) || 1;
        hist.forEach((h, i) => {
            const bw = (dw / bins) - 8;
            const bh = (h / maxH) * (dh * 0.8);
            const x = (i * (dw / bins)) + 4;
            const y = dh - bh;
            ctxD.fillRect(x, y, bw, bh);
        });
    }
}

function setupTelemetry() {
    const btn = document.getElementById('upload-ecg-btn');
    const input = document.getElementById('ecg-upload-input');
    const modal = document.getElementById('ecg-modal');
    const exit = document.getElementById('close-ecg-modal');
    const spin = document.getElementById('ecg-loading');
    const view = document.getElementById('ecg-results');
    const diag = document.getElementById('prediction-text');

    if (!btn || !input || !modal) return;

    btn.onclick = () => input.click();
    exit.onclick = () => modal.classList.remove('active');

    input.onchange = async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        modal.classList.add('active');
        spin.style.display = 'flex';
        view.style.display = 'none';

        const data = new FormData();
        data.append('file', file);

        try {
            const raw = await fetch('/predict-ecg', {
                method: 'POST',
                body: data
            });

            if (!raw.ok) throw new Error('Bridge unreachable');

            const res = await raw.json();
            diag.innerText = res.prediction;

            document.getElementById('res-original').src = res.images.original;
            document.getElementById('res-grayscale').src = res.images.grayscale;
            document.getElementById('res-leads').src = res.images.leads;
            document.getElementById('res-long-lead').src = res.images.long_lead;
            document.getElementById('res-processed').src = res.images.preprocessed;
            document.getElementById('res-processed-long').src = res.images.preprocessed_long;
            document.getElementById('res-contours').src = res.images.contours;

            document.getElementById('res-signal-data').innerText = JSON.stringify(res.signal_1d, null, 2);
            document.getElementById('res-dimensionality').innerText = JSON.stringify(res.dimensional_reduction, null, 2);

            const lab = document.getElementById('monitor-diagnosis');
            const txt = document.getElementById('monitor-diagnosis-text');
            const mon = document.getElementById('monitor-summary-box');
            const rep = document.getElementById('summary-text');

            if (lab && txt) {
                lab.style.display = 'block';
                txt.innerText = res.prediction;
                txt.style.color = res.prediction.toLowerCase().includes('healthy') ? '#00d1ff' : '#ef4444';
            }

            if (mon && rep) {
                mon.style.display = 'block';
                const update = () => {
                    const l = document.getElementById('summary-lang').value;
                    const b = res.bpm || 72;
                    const d = res.prediction;
                    const h = res.rhythm.hrv || 0;
                    const tmpl = {
                        'en-US': `CARDIAC SCAN SUCCESSFUL.\nAnalyzed Heart Rate: ${b} BPM.\nDiagnostic Conclusion: ${d}.\nPulse Variability (HRV): ${h} ms.\nStatus: Neural signal digitized and committed to patient record. Continuous monitoring active. Recommend reviewing advanced R-R tachogram for further rhythm insights.`,
                        'hi-IN': `कार्डियक स्कैन सफल रहा।\nविश्लेषित हृदय गति: ${b} बीपीएम।\nनैदानिक निष्कर्ष: ${d}।\nपल्स वेरिएबिलिटी (HRV): ${h} एमएस।\nस्थिति: तंत्रिका संकेत डिजीटल और रोगी रिकॉर्ड में सहेजा गया। निरंतर निगरानी सक्रिय है।`,
                        'ta-IN': `இதய ஸ்கேன் வெற்றிகரமாக முடிந்தது.\nஇதயத் துடிப்பு: ${b} பிபிஎம்.\nகண்டறியப்பட்ட நிலை: ${d}.\nதுடிப்பு மாறுபாடு (HRV): ${h} மி.செ.\nநிலை: நரம்பு சிக்னல் டிஜிட்டல் மயமாக்கப்பட்டது. தொடர்ச்சியான கண்காணிப்பு செயலில் உள்ளது.`
                    };
                    rep.innerText = tmpl[l] || tmpl['en-US'];
                };
                update();
                document.getElementById('summary-lang').onchange = update;
                document.getElementById('summary-speak-btn').onclick = () => {
                    const ut = new SpeechSynthesisUtterance(rep.innerText);
                    ut.lang = document.getElementById('summary-lang').value;
                    window.speechSynthesis.speak(ut);
                };
            }

            const twin = document.getElementById('digital-twin-bridge');
            const trigger = document.getElementById('approve-digital-twin');
            const sync = document.getElementById('advanced-analysis-section');
            const commit = document.getElementById('apply-to-simulation');

            if (twin) {
                twin.style.display = 'block';
                trigger.onclick = () => {
                    const frame = document.getElementById('analysis-iframe');
                    if (sync && frame) {
                        sync.style.display = 'block';
                        // Streamlit running on default port 8501
                        frame.src = 'http://localhost:8501/?file=' + encodeURIComponent('results/history/' + res.mat_file_generated);

                        commit.onclick = () => {
                            const ctrl = document.getElementById('bpm-input');
                            if (ctrl) {
                                ctrl.value = res.bpm || 72;
                                ctrl.dispatchEvent(new Event('input', { bubbles: true }));
                                renderMiniCharts(res.bpm || 72);
                                modal.classList.remove('active');
                            }
                        };
                        sync.scrollIntoView({ behavior: 'smooth' });
                    }
                };
            }

            spin.style.display = 'none';
            view.style.display = 'block';

        } catch (err) {
            console.error(err);
            modal.classList.remove('active');
        } finally {
            input.value = '';
        }
    };
}

function setupTissueInspector() {
    const trigger = document.getElementById('view-anatomy-btn');
    const panel = document.getElementById('detailed-inspection-section');
    const nexus = document.getElementById('inspection-parts-list');
    const reset = document.getElementById('reset-inspection-btn');
    const close = document.getElementById('close-inspector-btn');

    const map = {
        'la': 'Left Atrium', 'ra': 'Right Atrium', 'lv': 'Left Ventricle', 'rv': 'Right Ventricle',
        'Largevessels': 'Aortic Arc', 'Smallvessels': 'Micro-vessel', 'SVenaCava': 'Sup. Vena Cava', 'IVenaCava': 'Inf. Vena Cava', 'Pulmonaryvessels': 'Pulmonary Trunk',
        'Heartmuscles': 'Myocardium', 'sanvan': 'Conduction Nodes', 'internal': 'Interior Lattice',
        'bicuspid': 'Mitral Valve', 'tricuspid': 'Tricuspid Valve', 'valves': 'General Valves'
    };

    const build = () => {
        nexus.innerHTML = '';
        Object.entries(map).forEach(([id, name]) => {
            const div = document.createElement('div');
            div.className = 'part-entry';
            div.innerHTML = `
                <div class="part-meta"><span class="part-name">${name}</span></div>
                <div class="eye-icon"></div>
            `;
            // Single click to Solo (Isolate)
            div.onclick = () => {
                const el = document.getElementById(id);
                if (el) {
                    const isClosing = el.value == 1;

                    // Hide everything first
                    Object.keys(map).forEach(partId => {
                        const partEl = document.getElementById(partId);
                        if (partEl) {
                            partEl.value = 0;
                            partEl.dispatchEvent(new Event('input', { bubbles: true }));
                        }
                    });

                    // If it wasn't already open, open ONLY this one
                    if (!isClosing) {
                        el.value = 1;
                        el.dispatchEvent(new Event('input', { bubbles: true }));
                    }
                    build();
                }
            };

            nexus.appendChild(div);

            // Check current state for active class
            const el = document.getElementById(id);
            if (el && el.value == 1) {
                const visibleCount = Object.keys(map).filter(pid => {
                    const e = document.getElementById(pid);
                    return e && e.value == 1;
                }).length;
                if (visibleCount === 1) div.classList.add('active-selection');
            }
        });
    };

    if (trigger) {
        trigger.onclick = () => {
            panel.style.display = 'block';
            build();
        };
    }

    if (close) {
        close.onclick = () => panel.style.display = 'none';
    }

    if (reset) {
        reset.onclick = () => {
            Object.keys(map).forEach(id => {
                const el = document.getElementById(id);
                if (el) {
                    el.value = 1;
                    el.dispatchEvent(new Event('input', { bubbles: true }));
                }
            });
            build();
        };
    }

    // Sidebar Eye Toggles
    document.querySelectorAll('.eye-toggle').forEach(eye => {
        const id = eye.getAttribute('data-target');
        const el = document.getElementById(id);

        eye.onclick = (e) => {
            if (el) {
                const isOff = el.value == 0;
                el.value = isOff ? 1 : 0;
                el.dispatchEvent(new Event('input', { bubbles: true }));
                eye.classList.toggle('active', !isOff);
            }
            e.stopPropagation();
        };

        // Double Click to Delete from sidebar
        eye.parentElement.ondblclick = (e) => {
            if (el) {
                el.value = 0;
                el.dispatchEvent(new Event('input', { bubbles: true }));
                eye.classList.remove('active');
            }
            e.stopPropagation();
        };
    });
}

function setupHeartViewerMode() {
    const selector = document.getElementById('heartview-mode');
    const container = document.getElementById('canvas-container');
    const opacityCtrl = document.getElementById('opacitySlider');

    if (!selector || !container) return;

    selector.addEventListener('change', (e) => {
        const mode = e.target.value;
        const targetCanvas = container.querySelector('canvas');

        // Reset styles on both container and internal canvas
        container.style.filter = 'none';
        container.style.background = '#000'; // Force black background

        if (targetCanvas) {
            targetCanvas.style.filter = 'none';
        }

        const applyOpacity = (val) => {
            if (opacityCtrl) {
                opacityCtrl.value = val;
                opacityCtrl.dispatchEvent(new Event('change', { bubbles: true }));
            }
        };

        const activeTarget = targetCanvas || container;

        switch (mode) {
            case 'solid':
                applyOpacity(1);
                break;
            case 'wire':
                // NEW WIRE LOOK: Grayscale + Extreme Contrast + Brightness Boost
                // This preserves the #000 background while turning heart lines white
                activeTarget.style.filter = 'grayscale(1) contrast(8) brightness(2)';
                applyOpacity(0.4);
                break;
            case 'xray':
                activeTarget.style.filter = 'opacity(0.3) brightness(1.5) saturate(0)';
                applyOpacity(0.3);
                break;
            case 'blueprint':
                activeTarget.style.filter = 'hue-rotate(200deg) contrast(2) brightness(1.2) saturate(5)';
                applyOpacity(0.8);
                break;
            case 'thermal':
                activeTarget.style.filter = 'contrast(2) saturate(3) hue-rotate(260deg)';
                applyOpacity(1);
                break;
            case 'contrast':
                activeTarget.style.filter = 'grayscale(1) contrast(10) brightness(0.7)';
                applyOpacity(1);
                break;
        }
    });
}

function init() {
    new PulseVisualizer('ecg-canvas');
    const ws = document.getElementById('wait-screen');
    if (ws) {
        setTimeout(() => {
            ws.style.opacity = '0';
            setTimeout(() => ws.style.display = 'none', 500);
        }, 1000);
    }
    setupTelemetry();
    setupTissueInspector();
    setupHeartViewerMode();

    // Legacy Hooks for Engine
    window.opacitySlider = document.getElementById('opacitySlider');
    window.speed = document.getElementById('speed');
}

window.onload = init;
