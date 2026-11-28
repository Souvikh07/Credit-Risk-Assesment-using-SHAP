(() => {
  const form = document.getElementById("riskForm");
  const submitBtn = document.getElementById("submitBtn");
  const errorNote = document.getElementById("errorNote");
  const verdict = document.getElementById("verdict");

  const incomeInput = document.getElementById("person_income");
  const amountInput = document.getElementById("loan_amnt");
  const percentInput = document.getElementById("loan_percent_income");
  const percentHint = document.getElementById("percentHint");

  const gaugeFill = document.getElementById("gaugeFill");
  const gaugeThreshold = document.getElementById("gaugeThreshold");
  const probNumber = document.getElementById("probNumber");
  const stampBadge = document.getElementById("stampBadge");
  const stampText = document.getElementById("stampText");

  const factProb = document.getElementById("factProb");
  const factThreshold = document.getElementById("factThreshold");
  const factResult = document.getElementById("factResult");

  const shapPanel = document.getElementById("shapPanel");
  const shapSummary = document.getElementById("shapSummary");
  const shapList = document.getElementById("shapList");

  const apiDot = document.getElementById("apiDot");
  const apiStatusText = document.getElementById("apiStatusText");

  const apiMeta = document.querySelector('meta[name="api-base-url"]');
  const API_BASE = ((window.API_BASE_URL ?? (apiMeta ? apiMeta.content : "")) || "").replace(/\/+$/, "");
  const GAUGE_CIRCUMFERENCE = 540.35; // 2 * PI * 86, matches CSS

  const PRESETS = {
    low: {
      person_age: 30,
      person_income: 600000,
      person_home_ownership: "RENT",
      person_emp_length: 5,
      loan_intent: "PERSONAL",
      loan_grade: "A",
      loan_amnt: 100000,
      loan_int_rate: 11.5,
      loan_percent_income: 0.17,
      cb_person_default_on_file: "N",
      cb_person_cred_hist_length: 6,
    },
    high: {
      person_age: 22,
      person_income: 20000,
      person_home_ownership: "RENT",
      person_emp_length: 0.5,
      loan_intent: "VENTURE",
      loan_grade: "G",
      loan_amnt: 15000,
      loan_int_rate: 22.0,
      loan_percent_income: 0.75,
      cb_person_default_on_file: "Y",
      cb_person_cred_hist_length: 2,
    },
  };

  // ---------- Preset buttons ----------
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const preset = PRESETS[btn.dataset.preset];
      if (!preset) return;
      Object.entries(preset).forEach(([key, val]) => {
        const el = document.getElementById(key);
        if (el) el.value = String(val);
      });
      clearError();
    });
  });

  // ---------- Auto-calculate loan-to-income ratio ----------
  function recalcPercent() {
    const income = parseFloat(incomeInput.value);
    const amount = parseFloat(amountInput.value);
    if (income > 0 && amount >= 0) {
      const rawRatio = amount / income;
      percentInput.value = Math.min(1, rawRatio).toFixed(2);
      if (percentHint) {
        percentHint.textContent = rawRatio > 1
          ? "Loan exceeds annual income — ratio clamped to 1.00 (model upper bound)."
          : "Calculated from income and loan amount — edit if you need to override it.";
      }
    }
  }
  incomeInput.addEventListener("input", recalcPercent);
  amountInput.addEventListener("input", recalcPercent);
  recalcPercent();

  // ---------- Service status check ----------
  fetch(`${API_BASE}/health`, { method: "GET" })
    .then((res) => {
      if (res.ok) {
        apiDot.classList.add("ok");
        apiStatusText.textContent = "service ready";
      } else {
        throw new Error("bad status");
      }
    })
    .catch(() => {
      apiDot.classList.add("down");
      apiStatusText.textContent = "service unreachable";
    });

  // ---------- Helpers ----------
  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    submitBtn.classList.toggle("loading", isLoading);
    submitBtn.querySelector(".btn-label").textContent = isLoading
      ? "Reviewing file…"
      : "Assess risk";
  }

  function showError(message) {
    errorNote.textContent = message;
    errorNote.hidden = false;
  }

  function clearError() {
    errorNote.hidden = true;
    errorNote.textContent = "";
  }

  function formatApiError(detail, status) {
    if (Array.isArray(detail)) {
      return detail
        .map((err) => {
          const field = Array.isArray(err.loc) ? err.loc[err.loc.length - 1] : "field";
          return `${field}: ${err.msg}`;
        })
        .join("; ");
    }
    if (typeof detail === "string") return detail;
    return `HTTP ${status}`;
  }

  function formatFeatureValue(feature, value) {
    if (feature === "person_income" || feature === "loan_amnt") {
      return `₹${Number(value).toLocaleString("en-IN")}`;
    }
    if (feature === "loan_int_rate") return `${value}%`;
    if (feature === "person_age" || feature === "person_emp_length" || feature === "cb_person_cred_hist_length") {
      return `${value} yrs`;
    }
    return String(value);
  }

  function animateNumber(el, from, to, duration) {
    const start = performance.now();
    function tick(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      const value = from + (to - from) * eased;
      el.textContent = value.toFixed(1);
      if (t < 1) requestAnimationFrame(tick);
      else el.textContent = to.toFixed(1);
    }
    requestAnimationFrame(tick);
  }

  function renderShap(explanations) {
    if (!Array.isArray(explanations) || explanations.length === 0) {
      shapPanel.hidden = true;
      return;
    }

    shapPanel.hidden = false;
    shapList.innerHTML = "";

    const maxAbs = Math.max(
      0.01,
      ...explanations.map((item) => Math.abs(item.shap_value))
    );

    const topRisk = explanations.filter((item) => item.shap_value > 0).slice(0, 2);
    const topSafe = explanations.filter((item) => item.shap_value < 0).slice(0, 2);
    const parts = [];
    if (topRisk.length) {
      parts.push(`Risk raised most by ${topRisk.map((i) => i.label.toLowerCase()).join(" & ")}`);
    }
    if (topSafe.length) {
      parts.push(`mitigated by ${topSafe.map((i) => i.label.toLowerCase()).join(" & ")}`);
    }
    shapSummary.textContent = parts.length
      ? `${parts.join("; ")}.`
      : "TreeSHAP log-odds contributions averaged across cross-validation folds.";

    explanations.forEach((item) => {
      const row = document.createElement("div");
      row.className = "shap-row";

      const meta = document.createElement("div");
      meta.className = "shap-row__meta";

      const name = document.createElement("span");
      name.className = "shap-row__name";
      name.textContent = item.label;

      const val = document.createElement("span");
      val.className = "shap-row__val";
      val.textContent = formatFeatureValue(item.feature, item.value);

      meta.appendChild(name);
      meta.appendChild(val);

      const track = document.createElement("div");
      track.className = "shap-track";

      const negHalf = document.createElement("div");
      negHalf.className = "shap-track__half shap-track__half--neg";

      const posHalf = document.createElement("div");
      posHalf.className = "shap-track__half shap-track__half--pos";

      const bar = document.createElement("div");
      const widthPct = Math.min(100, (Math.abs(item.shap_value) / maxAbs) * 100);
      bar.style.width = `${widthPct.toFixed(1)}%`;

      if (item.shap_value >= 0) {
        bar.className = "shap-bar shap-bar--pos";
        posHalf.appendChild(bar);
      } else {
        bar.className = "shap-bar shap-bar--neg";
        negHalf.appendChild(bar);
      }

      track.appendChild(negHalf);
      track.appendChild(posHalf);

      const impact = document.createElement("span");
      impact.className = `shap-row__impact ${
        item.shap_value > 0 ? "pos" : item.shap_value < 0 ? "neg" : ""
      }`;
      const sign = item.shap_value > 0 ? "+" : "";
      impact.textContent = `${sign}${item.shap_value.toFixed(2)}`;

      row.appendChild(meta);
      row.appendChild(track);
      row.appendChild(impact);
      shapList.appendChild(row);
    });
  }

  function renderVerdict(data) {
    const probabilityPct = data.default_probability * 100;
    const thresholdPct = data.threshold * 100;
    const isHighRisk = data.default_prediction === 1;

    verdict.hidden = false;
    verdict.scrollIntoView({ behavior: "smooth", block: "nearest" });

    // Gauge fill
    const offset = GAUGE_CIRCUMFERENCE * (1 - probabilityPct / 100);
    gaugeFill.style.stroke = isHighRisk ? "var(--risk-red)" : "var(--brass)";
    requestAnimationFrame(() => {
      gaugeFill.style.strokeDashoffset = offset;
    });

    // Threshold tick
    gaugeThreshold.style.transform = `rotate(${thresholdPct * 3.6}deg)`;

    // Number readout
    animateNumber(probNumber, 0, probabilityPct, 1000);

    // Stamp
    stampBadge.classList.remove("stamp--in", "risk-high");
    void stampBadge.offsetWidth; // restart animation
    if (isHighRisk) {
      stampBadge.classList.add("risk-high");
      stampText.textContent = "HIGH RISK";
    } else {
      stampText.textContent = "LOW RISK";
    }
    requestAnimationFrame(() => stampBadge.classList.add("stamp--in"));

    // Ledger facts
    factProb.textContent = `${probabilityPct.toFixed(1)}%`;
    factThreshold.textContent = `${thresholdPct.toFixed(1)}%`;
    factResult.textContent = data.Result;

    // SHAP drivers
    renderShap(data.shap_explanations);
  }

  // ---------- Submit ----------
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    if (!form.reportValidity()) {
      showError("Please fill in all fields with valid values before assessing risk.");
      return;
    }

    const payload = {
      person_age: parseInt(document.getElementById("person_age").value, 10),
      person_income: parseFloat(incomeInput.value),
      person_home_ownership: document.getElementById("person_home_ownership").value,
      person_emp_length: parseFloat(document.getElementById("person_emp_length").value),
      loan_intent: document.getElementById("loan_intent").value,
      loan_grade: document.getElementById("loan_grade").value,
      loan_amnt: parseFloat(amountInput.value),
      loan_int_rate: parseFloat(document.getElementById("loan_int_rate").value),
      loan_percent_income: parseFloat(percentInput.value),
      cb_person_default_on_file: document.getElementById("cb_person_default_on_file").value,
      cb_person_cred_hist_length: parseInt(document.getElementById("cb_person_cred_hist_length").value, 10),
    };

    if (payload.person_emp_length > payload.person_age) {
      showError("Employment length cannot exceed applicant age.");
      return;
    }

    setLoading(true);

    try {
      const res = await fetch(`${API_BASE}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => null);
        const detail = body && body.detail
          ? formatApiError(body.detail, res.status)
          : `HTTP ${res.status}`;
        throw new Error(detail);
      }

      const data = await res.json();
      renderVerdict(data);
    } catch (err) {
      showError(`Could not process file. ${err.message || "Check the service is running."}`);
    } finally {
      setLoading(false);
    }
  });
})();
