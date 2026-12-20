// FogSense AI — Interactive GitHub Pages Companion (Static + Live Open-Meteo Browser Feed)

const CITIES = [
  { name: "Delhi", state: "Delhi NCR", lat: 28.6139, lon: 77.2090, sample: { t: 9.4, rh: 91, wind: 3.6, vis: 320 } },
  { name: "Agra", state: "Uttar Pradesh", lat: 27.1767, lon: 78.0081, sample: { t: 8.8, rh: 95, wind: 2.4, vis: 160 } },
  { name: "Chandigarh", state: "Chandigarh UT", lat: 30.7333, lon: 76.7794, sample: { t: 8.2, rh: 87, wind: 4.2, vis: 580 } },
  { name: "Amritsar", state: "Punjab", lat: 31.6340, lon: 74.8723, sample: { t: 6.9, rh: 94, wind: 2.1, vis: 180 } },
  { name: "Jaipur", state: "Rajasthan", lat: 26.9124, lon: 75.7873, sample: { t: 13.8, rh: 56, wind: 9.4, vis: 4500 } },
  { name: "Lucknow", state: "Uttar Pradesh", lat: 26.8467, lon: 80.9462, sample: { t: 10.1, rh: 90, wind: 3.2, vis: 390 } },
  { name: "Kanpur", state: "Uttar Pradesh", lat: 26.4499, lon: 80.3319, sample: { t: 9.6, rh: 93, wind: 2.8, vis: 240 } },
  { name: "Varanasi", state: "Uttar Pradesh", lat: 25.3176, lon: 82.9739, sample: { t: 11.2, rh: 88, wind: 4.5, vis: 680 } },
];

// Real 6-model benchmark leaderboard from models/model_benchmark.json (deduplicated: 5,759 rows)
const BENCHMARK_ROWS = [
  { rank: 1, name: "Logistic Regression", winner: true, score: 0.7712, f1: 0.7404, acc: 0.8160, hsRec: 0.7726, fnr: 0.0574, cvF1: 0.7177, trainMs: 179 },
  { rank: 2, name: "SVM (RBF)", winner: false, score: 0.7602, f1: 0.7136, acc: 0.7943, hsRec: 0.7641, fnr: 0.0617, cvF1: 0.7011, trainMs: 1355 },
  { rank: 3, name: "Random Forest", winner: false, score: 0.7580, f1: 0.7116, acc: 0.8177, hsRec: 0.7576, fnr: 0.0473, cvF1: 0.7033, trainMs: 1493 },
  { rank: 4, name: "Gradient Boosting", winner: false, score: 0.7399, f1: 0.6772, acc: 0.8056, hsRec: 0.7303, fnr: 0.0445, cvF1: 0.6856, trainMs: 11280 },
  { rank: 5, name: "XGBoost", winner: false, score: 0.7288, f1: 0.6698, acc: 0.8021, hsRec: 0.7021, fnr: 0.0459, cvF1: 0.6809, trainMs: 1083 },
  { rank: 6, name: "Decision Tree", winner: false, score: 0.6732, f1: 0.6907, acc: 0.7769, hsRec: 0.7288, fnr: 0.0775, cvF1: 0.6493, trainMs: 30 },
];

// Global tree-reference feature importances (from Random Forest baseline, NO visibility leakage)
const FEATURE_IMPORTANCES = [
  { label: "Dew Point Spread (T − Td)", pct: 22.6 },
  { label: "Relative Humidity (%)", pct: 22.0 },
  { label: "Vapour Pressure Deficit (hPa)", pct: 16.3 },
  { label: "Air Stagnation Index", pct: 11.5 },
  { label: "Wind Speed (km/h)", pct: 6.0 },
  { label: "Temperature (°C)", pct: 5.1 },
];

const SAFETY_TIPS = {
  en: [
    { title: "Use Low-Beam & Fog Lamps", body: "Never drive with high beams in fog — glare bounces straight off droplets back into your eyes.", color: "#f59e0b" },
    { title: "Keep 3–4× Spacing", body: "Double or triple your following distance so sudden slowdowns ahead leave calm braking room.", color: "#38bdf8" },
    { title: "Follow Lane Reflectors", body: "Track painted lines and glowing cat-eye studs rather than chasing taillights of the car ahead.", color: "#22c55e" },
    { title: "Delay Dawn Trips", body: "North India radiation fog peaks between 10 PM and 9 AM. Always check official IMD & traffic advisories.", color: "#a78bfa" },
  ],
  hi: [
    { title: "लो-बीम और फॉग लैंप का प्रयोग", body: "कोहरे में हाई-बीम कभी न चलाएँ — तेज़ रोशनी धुंध से टकराकर आँखों पर वापस लौटती है।", color: "#f59e0b" },
    { title: "3–4 गुना अधिक दूरी रखें", body: "आगे वाली गाड़ी से अतिरिक्त दूरी बनाए रखें ताकि अचानक ब्रेक लगने पर पर्याप्त समय मिले।", color: "#38bdf8" },
    { title: "लेन रिफ्लेक्टर का सहारा लें", body: "सड़क के किनारों पर लगे चमकते रिफ्लेक्टर और सफेद पट्टियों को देखकर सुरक्षित दिशा में बढ़ें।", color: "#22c55e" },
    { title: "गैर-ज़रूरी यात्रा टालें", body: "उत्तर भारत में घना कोहरा रात 10 बजे से सुबह 9 बजे तक रहता है। IMD और ट्रैफ़िक एडवाइजरी अवश्य जाँचें।", color: "#a78bfa" },
  ],
};

function computeDewPoint(tempC, rh) {
  const safeRh = Math.max(1, Math.min(100, rh)) / 100;
  const a = 17.67, b = 243.5;
  const gamma = Math.log(safeRh) + (a * tempC) / (b + tempC);
  return (b * gamma) / (a - gamma);
}

// Transparent client-side preview heuristic (distinct from the Python SVM/RF/XGBoost models)
function estimatePreviewRisk(tempC, rh, windKmh, hour) {
  const dp = Math.min(tempC, computeDewPoint(tempC, rh));
  const spread = Math.max(0, tempC - dp);
  const cooling = (hour >= 21 || hour <= 9) ? 1 : 0;
  const score =
    42 * (1 - Math.min(spread / 8, 1)) +
    30 * Math.max(0, Math.min((rh - 50) / 50, 1)) +
    20 * Math.exp(-windKmh / 5) +
    8 * cooling;
  const clamped = Math.max(4, Math.min(99, score));
  let label = "LOW RISK", short = "LOW", cls = "risk-low", advice = "Lower fog risk from these inputs, though localized patches can form near rivers and fields after sunset.";
  if (clamped >= 76) {
    label = "SEVERE RISK"; short = "SEV"; cls = "risk-severe";
    advice = "High danger of very dense fog. Delay non-essential highway travel and verify official IMD & expressway advisories.";
  } else if (clamped >= 56) {
    label = "HIGH RISK"; short = "HIGH"; cls = "risk-high";
    advice = "Elevated fog risk with calm air near saturation. Reduce speed, use low beams/fog lamps, and keep 3–4× following distance.";
  } else if (clamped >= 36) {
    label = "MODERATE RISK"; short = "MOD"; cls = "risk-moderate";
    advice = "Patchy mist or shallow fog possible. Drive defensively and watch for sudden visibility drops.";
  }
  return { label, short, cls, score: clamped, spread, advice };
}

async function fetchLiveCorridors() {
  const grid = document.getElementById("corridorGrid");
  const status = document.getElementById("feedStatus");
  status.textContent = "Fetching Open-Meteo…";
  status.className = "status-badge";

  const results = await Promise.all(
    CITIES.map(async (c) => {
      try {
        const url = `https://api.open-meteo.com/v1/forecast?latitude=${c.lat}&longitude=${c.lon}&current=temperature_2m,relative_humidity_2m,wind_speed_10m,visibility&timezone=Asia/Kolkata`;
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json = await res.json();
        const cur = json.current || {};
        const obsHour = cur.time ? Number(cur.time.slice(11, 13)) : 6;
        return {
          ...c,
          live: true,
          t: Number(cur.temperature_2m),
          rh: Number(cur.relative_humidity_2m),
          wind: Number(cur.wind_speed_10m),
          vis: cur.visibility != null ? Number(cur.visibility) : null,
          hour: obsHour,
        };
      } catch {
        return { ...c, live: false, ...c.sample, hour: 6 };
      }
    })
  );

  const liveCount = results.filter((r) => r.live).length;
  if (liveCount > 0) {
    status.textContent = `● LIVE · ${liveCount}/${results.length} Open-Meteo`;
    status.className = "status-badge status-live";
  } else {
    status.textContent = "● DEMO SAMPLE (API offline)";
    status.className = "status-badge status-demo";
  }

  grid.innerHTML = results.map((r) => {
    const p = estimatePreviewRisk(r.t, r.rh, r.wind, r.hour);
    const visText = r.vis != null ? `${Math.round(r.vis)} m` : "N/A";
    const src = r.live ? "LIVE" : "SAMPLE";
    return `
      <div class="city-card glass">
        <div class="city-top">
          <span class="city-name">${r.name}</span>
          <span style="font-size:0.68rem;font-weight:700;color:${r.live ? "#22c55e" : "#f59e0b"};">● ${src}</span>
        </div>
        <span class="risk-pill ${p.cls}">${p.label}</span>
        <div class="city-metrics">
          <span>Temp: <b>${r.t.toFixed(1)}°C</b></span>
          <span>RH: <b>${Math.round(r.rh)}%</b></span>
          <span>Wind: <b>${r.wind.toFixed(1)} km/h</b></span>
          <span>Vis: <b>${visText}</b></span>
        </div>
      </div>
    `;
  }).join("");
}

function renderBenchmarkTable() {
  const body = document.getElementById("benchmarkBody");
  body.innerHTML = BENCHMARK_ROWS.map((r) => `
    <tr class="${r.winner ? "row-winner" : ""}">
      <td>${r.rank}</td>
      <td><strong>${r.name}</strong>${r.winner ? ' <span class="winner-chip">Selected</span>' : ""}</td>
      <td><strong>${r.score.toFixed(4)}</strong></td>
      <td>${r.f1.toFixed(4)}</td>
      <td>${(r.acc * 100).toFixed(2)}%</td>
      <td>${(r.hsRec * 100).toFixed(1)}%</td>
      <td>${(r.fnr * 100).toFixed(1)}%</td>
      <td>${r.cvF1.toFixed(4)}</td>
      <td>${r.trainMs.toLocaleString()}</td>
    </tr>
  `).join("");
}

function renderImportances() {
  const host = document.getElementById("importanceBars");
  const maxPct = FEATURE_IMPORTANCES[0].pct;
  host.innerHTML = FEATURE_IMPORTANCES.map((f) => `
    <div class="bar-row">
      <div class="bar-meta"><span>${f.label}</span><strong>${f.pct.toFixed(1)}%</strong></div>
      <div class="bar-track"><div class="bar-fill" style="width:${(f.pct / maxPct) * 100}%;"></div></div>
    </div>
  `).join("");
}

function renderSafetyTips(lang) {
  const host = document.getElementById("safetyTipsGrid");
  host.innerHTML = SAFETY_TIPS[lang].map((tip) => `
    <div class="tip-item" style="border-top: 2.5px solid ${tip.color};">
      <h4>${tip.title}</h4>
      <p>${tip.body}</p>
    </div>
  `).join("");
}

function updateSimulator() {
  const t = Number(document.getElementById("inTemp").value);
  const rh = Number(document.getElementById("inRh").value);
  const wind = Number(document.getElementById("inWind").value);
  const hour = Number(document.getElementById("inHour").value);

  document.getElementById("lblTemp").textContent = `${t.toFixed(1)}°C`;
  document.getElementById("lblRh").textContent = `${rh}%`;
  document.getElementById("lblWind").textContent = `${wind.toFixed(1)} km/h`;
  document.getElementById("lblHour").textContent = `${hour}:00`;

  const p = estimatePreviewRisk(t, rh, wind, hour);
  const badge = document.getElementById("simBadge");
  badge.textContent = p.label;
  badge.className = `risk-pill ${p.cls}`;
  document.getElementById("simSpread").textContent = `${p.spread.toFixed(1)}°C`;
  document.getElementById("simBar").style.width = `${p.score}%`;
  document.getElementById("simAdvice").textContent = p.advice;

  // Simulated diurnal +1h/+3h/+6h/+12h/+24h outlook strip
  const offsets = [0, 1, 3, 6, 12, 24];
  const baseWave = -4.2 * Math.cos((2 * Math.PI * (hour - 5)) / 24);
  document.getElementById("horizonStrip").innerHTML = offsets.map((h) => {
    const fh = (hour + h) % 24;
    const wave = -4.2 * Math.cos((2 * Math.PI * (fh - 5)) / 24);
    const ft = Math.max(1, Math.min(28, t + (wave - baseWave)));
    const frh = Math.max(25, Math.min(100, rh - (wave - baseWave) * 3.1));
    const fw = Math.max(0.5, wind + (wave - baseWave) * 0.45);
    const fp = estimatePreviewRisk(ft, frh, fw, fh);
    return `
      <div class="horizon-pill ${fp.cls}">
        <small>${h === 0 ? "Now" : `+${h}h`}</small>
        <strong>${fp.short}</strong>
      </div>
    `;
  }).join("");
}

const PRESETS = {
  dense: { t: 6.8, rh: 97, wind: 1.4, hour: 5 },
  cold: { t: 5.2, rh: 93, wind: 2.6, hour: 6 },
  mist: { t: 12.6, rh: 83, wind: 5.4, hour: 20 },
  clear: { t: 22.4, rh: 40, wind: 14.0, hour: 14 },
};

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("fogsense-theme", theme);
  document.getElementById("themeIcon").textContent = theme === "light" ? "🌙" : "☀️";
  document.getElementById("themeLabel").textContent = theme === "light" ? "Dark" : "Light";
}

document.addEventListener("DOMContentLoaded", () => {
  const saved = localStorage.getItem("fogsense-theme") || "dark";
  applyTheme(saved);

  document.getElementById("themeToggle").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
    applyTheme(next);
  });

  document.getElementById("refreshWeather").addEventListener("click", fetchLiveCorridors);

  ["inTemp", "inRh", "inWind", "inHour"].forEach((id) => {
    document.getElementById(id).addEventListener("input", updateSimulator);
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = PRESETS[btn.dataset.preset];
      if (!p) return;
      document.getElementById("inTemp").value = p.t;
      document.getElementById("inRh").value = p.rh;
      document.getElementById("inWind").value = p.wind;
      document.getElementById("inHour").value = p.hour;
      updateSimulator();
    });
  });

  const btnEn = document.getElementById("langEn");
  const btnHi = document.getElementById("langHi");
  btnEn.addEventListener("click", () => {
    btnEn.classList.add("active");
    btnHi.classList.remove("active");
    renderSafetyTips("en");
  });
  btnHi.addEventListener("click", () => {
    btnHi.classList.add("active");
    btnEn.classList.remove("active");
    renderSafetyTips("hi");
  });

  renderBenchmarkTable();
  renderImportances();
  renderSafetyTips("en");
  updateSimulator();
  fetchLiveCorridors();
});
