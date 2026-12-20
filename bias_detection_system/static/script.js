/**
 * AI-Based Multi-Bias Detection System Using NLP, BERT and Machine Learning
 * Client-Side Controller (Vanilla JavaScript)
 * Supports 11 Bias Categories & Pretrained BERT + Scikit-Learn Pipeline
 * Phase 4: UI Enhancements, Validation, Status Card & Detected Categories Cards
 */

document.addEventListener("DOMContentLoaded", () => {
  // Main Elements
  const textInput = document.getElementById("textInput");
  const charCounter = document.getElementById("charCounter");
  const wordCounter = document.getElementById("wordCounter");
  const btnAnalyze = document.getElementById("btnAnalyze");
  const btnClear = document.getElementById("btnClear");
  const btnTrainNow = document.getElementById("btnTrainNow");
  const btnRetrainModel = document.getElementById("btnRetrainModel");
  const loadingBox = document.getElementById("loadingBox");
  const loadingMainText = document.getElementById("loadingMainText");
  const loadingSubText = document.getElementById("loadingSubText");
  const loadingStepDots = document.querySelectorAll(".loading-step-dot");
  const emptyState = document.getElementById("emptyState");
  const setupRequiredCard = document.getElementById("setupRequiredCard");
  const resultContent = document.getElementById("resultContent");
  const toastNotice = document.getElementById("toastNotice");
  const modelStatusBadge = document.getElementById("modelStatusBadge");

  // Error Alert Elements
  const errorAlertBox = document.getElementById("errorAlertBox");
  const errorAlertTitle = document.getElementById("errorAlertTitle");
  const errorAlertMessage = document.getElementById("errorAlertMessage");
  const btnErrorAlertClose = document.getElementById("btnErrorAlertClose");

  // Quick Demo Sample Chips
  const sampleChips = document.querySelectorAll(".sample-chip");

  // Bias Status Card Elements
  const verdictCard = document.getElementById("verdictCard");
  const verdictIcon = document.getElementById("verdictIcon");
  const statusPill = document.getElementById("statusPill");
  const severityPill = document.getElementById("severityPill");
  const verdictTitle = document.getElementById("verdictTitle");
  const verdictDesc = document.getElementById("verdictDesc");
  const verdictScore = document.getElementById("verdictScore");
  const verdictScoreLabel = document.getElementById("verdictScoreLabel");
  const verdictScoreMeter = document.getElementById("verdictScoreMeter");
  const detectedBadgesList = document.getElementById("detectedBadgesList");

  // Detected Categories Cards Elements
  const detectedCategoriesSection = document.getElementById("detectedCategoriesSection");
  const detectedCountPill = document.getElementById("detectedCountPill");
  const detectedCategoriesGrid = document.getElementById("detectedCategoriesGrid");

  // Trigger Highlighting & Keyword Elements
  const triggerHighlightCard = document.getElementById("triggerHighlightCard");
  const triggerCountBadge = document.getElementById("triggerCountBadge");
  const highlightedSentenceBox = document.getElementById("highlightedSentenceBox");
  const triggerKeywordsList = document.getElementById("triggerKeywordsList");

  // Suggested Alternative & Rewriter Elements
  const rewriterCard = document.getElementById("rewriterCard");
  const rewriterStatusBadge = document.getElementById("rewriterStatusBadge");
  const rewriteOriginalDisplay = document.getElementById("rewriteOriginalDisplay");
  const rewriteSuggestedDisplay = document.getElementById("rewriteSuggestedDisplay");
  const rewriteNotesDisplay = document.getElementById("rewriteNotesDisplay");
  const btnCopyRewrite = document.getElementById("btnCopyRewrite");
  const btnApplyRewrite = document.getElementById("btnApplyRewrite");

  // 11 Categories Breakdown & Insights Elements
  const breakdownGrid = document.getElementById("breakdownGrid");
  const bertTokensContainer = document.getElementById("bertTokensContainer");
  const mitigationText = document.getElementById("mitigationText");
  const btnCopyReport = document.getElementById("btnCopyReport");

  let currentResult = null;
  let loadingStepInterval = null;

  // -------------------------------------------------------------
  // Toast & Validation Alert Helpers
  // -------------------------------------------------------------
  function showToast(message, duration = 3000) {
    if (!toastNotice) return;
    toastNotice.textContent = message;
    toastNotice.classList.add("show");
    setTimeout(() => {
      toastNotice.classList.remove("show");
    }, duration);
  }

  function showErrorAlert(title, message) {
    if (!errorAlertBox) return;
    if (errorAlertTitle) errorAlertTitle.textContent = title;
    if (errorAlertMessage) errorAlertMessage.textContent = message;
    errorAlertBox.style.display = "flex";

    if (textInput) {
      textInput.classList.remove("input-invalid");
      // Trigger browser reflow to restart CSS shake animation
      void textInput.offsetWidth;
      textInput.classList.add("input-invalid");
      textInput.focus();
    }
  }

  function hideErrorAlert() {
    if (errorAlertBox) errorAlertBox.style.display = "none";
    if (textInput) textInput.classList.remove("input-invalid");
  }

  function updateCounts() {
    if (!textInput) return;
    const text = textInput.value;
    const charCount = text.length;
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;

    if (charCounter) charCounter.textContent = `${charCount} characters`;
    if (wordCounter) wordCounter.textContent = `${words} words`;
  }

  function setModelStatus(ready) {
    if (!modelStatusBadge) return;
    if (ready) {
      modelStatusBadge.innerHTML = `<span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#10b981;"></span> BERT Model Ready`;
    } else {
      modelStatusBadge.innerHTML = `<span style="display:inline-block; width:8px; height:8px; border-radius:50%; background:#f59e0b;"></span> Model Setup Required`;
    }
  }

  // -------------------------------------------------------------
  // Animated Loading Indicator Controller
  // -------------------------------------------------------------
  function startLoadingAnimation() {
    if (!loadingBox) return;
    loadingBox.style.display = "block";
    let step = 0;

    const steps = [
      {
        main: "Running BERT Tokenization & Subword Extraction...",
        sub: "Vectorizing text using Hugging Face BERT pre-trained embeddings"
      },
      {
        main: "Evaluating Multi-Label Predictions Across 11 Dimensions...",
        sub: "Scikit-Learn MultiOutput classifier calculating probability tensors"
      },
      {
        main: "Formulating Inclusive Alternative & Mitigation Plan...",
        sub: "Synthesizing debiased neutral rewrite and flagging trigger keywords"
      }
    ];

    function updateStepUI(idx) {
      if (loadingMainText) loadingMainText.textContent = steps[idx].main;
      if (loadingSubText) loadingSubText.textContent = steps[idx].sub;
      loadingStepDots.forEach((dot, dIdx) => {
        if (dIdx === idx) {
          dot.classList.add("active");
        } else {
          dot.classList.remove("active");
        }
      });
    }

    updateStepUI(0);
    clearInterval(loadingStepInterval);
    loadingStepInterval = setInterval(() => {
      step = (step + 1) % steps.length;
      updateStepUI(step);
    }, 600);
  }

  function stopLoadingAnimation() {
    clearInterval(loadingStepInterval);
    if (loadingBox) loadingBox.style.display = "none";
  }

  // -------------------------------------------------------------
  // Event Listeners: Input & Clear
  // -------------------------------------------------------------
  if (textInput) {
    textInput.addEventListener("input", () => {
      updateCounts();
      // Dismiss error on active user input
      hideErrorAlert();
    });
  }

  if (btnErrorAlertClose) {
    btnErrorAlertClose.addEventListener("click", hideErrorAlert);
  }

  // Enhanced Clear Input Button
  if (btnClear) {
    btnClear.addEventListener("click", () => {
      if (textInput) {
        textInput.value = "";
        textInput.focus();
        updateCounts();
      }
      hideErrorAlert();
      if (resultContent) resultContent.style.display = "none";
      if (setupRequiredCard && setupRequiredCard.style.display !== "block") {
        if (emptyState) emptyState.style.display = "block";
      }
      currentResult = null;
      showToast("🧹 Input cleared successfully");
    });
  }

  // Quick Sample Chips Click
  sampleChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      const sampleText = chip.getAttribute("data-sample") || "";
      if (textInput && sampleText) {
        textInput.value = sampleText;
        updateCounts();
        hideErrorAlert();
        showToast("✨ Sample text loaded into playground");
        textInput.scrollIntoView({ behavior: "smooth", block: "center" });
        textInput.focus();
      }
    });
  });

  // -------------------------------------------------------------
  // Model Training Trigger
  // -------------------------------------------------------------
  async function triggerTraining() {
    showToast("⚙️ Training Multi-Label BERT Pipeline...");
    startLoadingAnimation();
    if (loadingMainText) loadingMainText.textContent = "Training Multi-Label AI Pipeline...";
    if (loadingSubText) loadingSubText.textContent = "Fitting BERT token features across 11 bias dimensions";

    try {
      const res = await fetch("/api/train", { method: "POST" });
      const json = await res.json();

      if (res.ok && json.status === "success") {
        showToast("✅ AI Model successfully trained and ready!");
        setModelStatus(true);
        if (setupRequiredCard) setupRequiredCard.style.display = "none";
        if (emptyState) emptyState.style.display = "block";
      } else {
        showErrorAlert("Model Training Error", json.message || "Failed to complete model training.");
        showToast("❌ Training failed: " + (json.message || "Unknown error"));
      }
    } catch (err) {
      console.error("Training error:", err);
      showErrorAlert("Server Connection Error", "Unable to connect to backend server during training. Ensure python app.py is running.");
      showToast("❌ Error connecting to server during training.");
    } finally {
      stopLoadingAnimation();
    }
  }

  if (btnTrainNow) btnTrainNow.addEventListener("click", triggerTraining);
  if (btnRetrainModel) btnRetrainModel.addEventListener("click", triggerTraining);

  // -------------------------------------------------------------
  // Analyze Button Click (Empty Validation & Live Inference)
  // -------------------------------------------------------------
  if (btnAnalyze) {
    btnAnalyze.addEventListener("click", async () => {
      const text = textInput ? textInput.value.trim() : "";

      // 1. Empty-Input Validation
      if (!text) {
        showErrorAlert(
          "Input Statement Required",
          "Please type or paste a sentence into the input box above to evaluate it for multi-dimensional bias."
        );
        showToast("⚠️ Input cannot be empty. Please enter text.");
        return;
      }

      // 2. Minimum Length Validation
      if (text.length < 4) {
        showErrorAlert(
          "Input Too Short",
          "Please enter at least 4 characters so the BERT NLP pipeline can evaluate linguistic representations."
        );
        showToast("⚠️ Please enter at least 4 characters.");
        return;
      }

      // Valid input: hide previous errors and prepare UI states
      hideErrorAlert();
      if (emptyState) emptyState.style.display = "none";
      if (resultContent) resultContent.style.display = "none";
      if (setupRequiredCard) setupRequiredCard.style.display = "none";
      startLoadingAnimation();
      btnAnalyze.disabled = true;

      try {
        const response = await fetch("/api/analyze", {
          method: "POST",
          headers: {
            "Content-Type": "application/json"
          },
          body: JSON.stringify({ text: text })
        });

        const json = await response.json();

        // Model Setup Required Handler
        if (json.status === "setup_required" || (json.data && json.data.model_available === false)) {
          setModelStatus(false);
          if (setupRequiredCard) setupRequiredCard.style.display = "flex";
          showErrorAlert("Model Setup Required", "The Multi-Bias Detection model has not been trained yet. Click 'Train AI Model Now' below.");
          showToast("⚠️ Model setup required. Click 'Train AI Model Now'.");
          return;
        }

        // Successful Prediction Handler
        if (response.ok && json.status === "success" && json.data) {
          setModelStatus(true);
          currentResult = json.data;
          renderResults(json.data);
          showToast("✅ Multi-Bias Analysis Complete");
        } else {
          showErrorAlert("Analysis Error", json.message || "An unexpected error occurred during bias evaluation.");
          showToast(json.message || "❌ An error occurred during evaluation.");
          if (emptyState) emptyState.style.display = "block";
        }
      } catch (err) {
        console.error("Inference Error:", err);
        showErrorAlert("Backend Connection Error", "Unable to reach the Flask server at http://127.0.0.1:5000/. Verify that python app.py is actively running.");
        showToast("❌ Unable to connect to backend server.");
        if (emptyState) emptyState.style.display = "block";
      } finally {
        stopLoadingAnimation();
        btnAnalyze.disabled = false;
      }
    });
  }

  // -------------------------------------------------------------
  // Render Multi-Label Results (Phase 4 Components)
  // -------------------------------------------------------------
  function renderResults(data) {
    if (!resultContent) return;

    const isBiased = data.is_biased;
    const score = Number(data.overall_bias_score) || 0;
    const primaryCat = data.primary_category || (isBiased ? "General Bias" : "No Bias");
    const detectedCategories = data.detected_categories || [];
    const severity = data.severity || (isBiased ? "Moderate Risk" : "Objective Tone");

    // =========================================================
    // 1. Bias Status Card
    // =========================================================
    if (verdictCard) {
      verdictCard.className = `verdict-card bias-status-card ${isBiased ? "biased" : "neutral"}`;
    }

    if (verdictIcon) {
      verdictIcon.textContent = isBiased ? "⚠️" : "🛡️";
    }

    if (statusPill) {
      if (isBiased) {
        statusPill.textContent = "Bias Detected";
        statusPill.className = "status-pill status-pill-danger";
      } else {
        statusPill.textContent = "Verified Neutral";
        statusPill.className = "status-pill status-pill-success";
      }
    }

    if (severityPill) {
      severityPill.textContent = severity;
      if (severity === "High Risk") {
        severityPill.className = "severity-pill badge-high";
      } else if (severity === "Moderate Risk") {
        severityPill.className = "severity-pill badge-moderate";
      } else {
        severityPill.className = "severity-pill badge-low";
      }
    }

    if (verdictTitle) {
      verdictTitle.textContent = isBiased
        ? `Primary Detected Bias: ${primaryCat}`
        : "Neutral / Non-Biased Text Detected";
    }

    if (verdictDesc) {
      verdictDesc.textContent = isBiased
        ? `Evaluated as ${severity} across ${detectedCategories.length} identified dimension(s). Specific stereotyping linguistic patterns were detected.`
        : "The input sentence exhibits an objective, professional, and balanced tone without detected bias across all 11 evaluated taxonomies.";
    }

    if (verdictScore) {
      verdictScore.textContent = `${score}%`;
    }

    if (verdictScoreLabel) {
      verdictScoreLabel.textContent = isBiased ? "Overall Bias Probability" : "Neutrality Confidence";
    }

    if (verdictScoreMeter) {
      verdictScoreMeter.style.width = `${Math.min(score, 100)}%`;
      if (score > 65) {
        verdictScoreMeter.className = "verdict-mini-meter-fill meter-high";
      } else if (score > 35) {
        verdictScoreMeter.className = "verdict-mini-meter-fill meter-moderate";
      } else {
        verdictScoreMeter.className = "verdict-mini-meter-fill meter-low";
      }
    }

    // Detected badges in status card
    if (detectedBadgesList) {
      detectedBadgesList.innerHTML = "";
      if (isBiased && detectedCategories.length > 0) {
        detectedCategories.forEach((cat) => {
          const badge = document.createElement("span");
          badge.className = "badge-detected";
          badge.innerHTML = `<span>📌</span> ${cat}`;
          detectedBadgesList.appendChild(badge);
        });
      } else {
        const badge = document.createElement("span");
        badge.className = "badge-detected neutral";
        badge.innerHTML = `<span>✅</span> All Dimensions Within Neutral Bounds`;
        detectedBadgesList.appendChild(badge);
      }
    }

    // =========================================================
    // 2. Detected Categories Cards Section
    // =========================================================
    if (detectedCategoriesGrid && detectedCountPill) {
      detectedCategoriesGrid.innerHTML = "";

      if (isBiased && detectedCategories.length > 0) {
        const count = detectedCategories.length;
        detectedCountPill.textContent = `${count} Categor${count === 1 ? 'y' : 'ies'} Detected`;
        detectedCountPill.className = "count-pill";

        // Create a card for every detected category
        detectedCategories.forEach((catName) => {
          // Look up corresponding breakdown entry for confidence score & risk
          const breakdownItem = (data.breakdown || []).find(b => b.category === catName) || {
            score: score,
            risk_level: severity,
            detected: true
          };

          const catScore = breakdownItem.score;
          const catRisk = breakdownItem.risk_level;
          const icon = getCategoryIcon(catName);
          const explanation = getCategoryExplanation(catName);

          const card = document.createElement("div");
          card.className = "detected-cat-card";
          card.innerHTML = `
            <div class="detected-cat-header">
              <div class="detected-cat-title-wrap">
                <div class="detected-cat-icon">${icon}</div>
                <div class="detected-cat-title">${catName}</div>
              </div>
              <span class="category-badge ${catScore > 65 ? 'badge-high' : 'badge-moderate'}">${catRisk}</span>
            </div>
            <div class="detected-cat-meter-wrap">
              <div class="detected-cat-meter-fill" style="width: 0%"></div>
            </div>
            <div class="detected-cat-footer">
              <span>Category Confidence</span>
              <strong>${catScore}%</strong>
            </div>
            <div class="detected-cat-desc">${explanation}</div>
          `;

          detectedCategoriesGrid.appendChild(card);

          // Animate progress bar
          setTimeout(() => {
            const fill = card.querySelector(".detected-cat-meter-fill");
            if (fill) fill.style.width = `${Math.min(catScore, 100)}%`;
          }, 60);
        });
      } else {
        // Clean / Neutral card
        detectedCountPill.textContent = "0 Categories Flagged (Clean)";
        detectedCountPill.className = "count-pill badge-neutral";

        const unbiasedCard = document.createElement("div");
        unbiasedCard.className = "unbiased-full-card";
        unbiasedCard.innerHTML = `
          <div class="unbiased-icon">🛡️</div>
          <div class="unbiased-body">
            <h4>Clean & Objective Linguistic Formulation</h4>
            <p>
              The multi-label BERT classifier evaluated this input across all 11 demographic, socioeconomic, and occupational taxonomies.
              No discriminatory assertions, exclusionary phrasing, or stereotyping markers were detected.
            </p>
          </div>
        `;
        detectedCategoriesGrid.appendChild(unbiasedCard);
      }
    }

    // =========================================================
    // 3. Identified Bias Trigger Keywords & Sentence Highlighting
    // =========================================================
    if (highlightedSentenceBox) {
      highlightedSentenceBox.innerHTML = data.highlighted_html || (textInput ? textInput.value : "");
    }

    if (triggerCountBadge) {
      const count = (data.trigger_keywords || []).length;
      triggerCountBadge.textContent = `${count} Trigger${count === 1 ? '' : 's'}`;
      triggerCountBadge.className = `count-pill ${count > 0 ? '' : 'badge-neutral'}`;
    }

    if (triggerKeywordsList) {
      triggerKeywordsList.innerHTML = "";
      const keywords = data.trigger_keywords || [];
      if (keywords.length > 0) {
        keywords.forEach((kw) => {
          const pill = document.createElement("div");
          pill.className = "trigger-pill";
          pill.innerHTML = `<span>⚠️</span> <strong>${escapeHtml(kw.word)}</strong> <span class="pill-cat">${escapeHtml(kw.category)}</span>`;
          triggerKeywordsList.appendChild(pill);
        });
      } else {
        triggerKeywordsList.innerHTML = `<span style="font-size:0.86rem; color:#059669; font-weight:600;">✅ No discriminatory trigger keywords detected in this input.</span>`;
      }
    }

    // =========================================================
    // 4. AI Inclusive Rewriter & Suggested Alternative Section
    // =========================================================
    if (rewriteOriginalDisplay) {
      rewriteOriginalDisplay.textContent = textInput ? textInput.value : "";
    }
    if (rewriteSuggestedDisplay) {
      rewriteSuggestedDisplay.textContent = data.neutral_rewrite || "The text is already neutral and objective.";
    }
    if (rewriteNotesDisplay) {
      rewriteNotesDisplay.textContent = data.rewrite_notes || "Input sentence conforms to professional language standards.";
    }
    if (rewriterStatusBadge) {
      if (isBiased) {
        rewriterStatusBadge.textContent = "Debiased Alternative Available";
        rewriterStatusBadge.className = "count-pill";
        if (btnApplyRewrite) btnApplyRewrite.style.display = "inline-flex";
      } else {
        rewriterStatusBadge.textContent = "Verified Neutral";
        rewriterStatusBadge.className = "count-pill badge-neutral";
        if (btnApplyRewrite) btnApplyRewrite.style.display = "none";
      }
    }

    // =========================================================
    // 5. Complete 11 Categories Breakdown Grid
    // =========================================================
    if (breakdownGrid) {
      breakdownGrid.innerHTML = "";
      (data.breakdown || []).forEach((item) => {
        const catScore = item.score;
        const isDetected = item.detected;
        const risk = item.risk_level;

        let badgeClass = "badge-low";
        let meterClass = "meter-low";

        if (catScore > 65) {
          badgeClass = "badge-high";
          meterClass = "meter-high";
        } else if (catScore > 35) {
          badgeClass = "badge-moderate";
          meterClass = "meter-moderate";
        }

        const card = document.createElement("div");
        card.className = "breakdown-card";
        if (isDetected && item.category !== "No Bias") {
          card.style.borderColor = "rgba(220, 38, 38, 0.4)";
          card.style.background = "#fffbfb";
        }

        card.innerHTML = `
          <div class="category-header">
            <span class="category-name">
              <span>${getCategoryIcon(item.category)}</span> ${item.category}
            </span>
            <span class="category-badge ${badgeClass}">${risk} Risk</span>
          </div>
          <div class="meter-wrapper">
            <div class="meter-fill ${meterClass}" style="width: 0%"></div>
          </div>
          <div class="meter-footer">
            <span>Confidence</span>
            <strong>${catScore}%</strong>
          </div>
        `;

        breakdownGrid.appendChild(card);

        // Smooth meter animation
        setTimeout(() => {
          const fill = card.querySelector(".meter-fill");
          if (fill) fill.style.width = `${Math.min(catScore, 100)}%`;
        }, 60);
      });
    }

    // =========================================================
    // 6. BERT Subword Tokens
    // =========================================================
    if (bertTokensContainer) {
      bertTokensContainer.innerHTML = "";
      const tokens = data.bert_tokens || [];
      if (tokens.length > 0) {
        tokens.forEach((tok) => {
          const chip = document.createElement("span");
          chip.className = "token-chip";
          chip.textContent = tok;
          bertTokensContainer.appendChild(chip);
        });
      } else {
        bertTokensContainer.innerHTML = `<span style="font-size: 0.85rem; color: #64748b;">No subword tokens generated.</span>`;
      }
    }

    // =========================================================
    // 7. Mitigation Suggestion
    // =========================================================
    if (mitigationText) {
      mitigationText.textContent = data.mitigation_suggestion || "No mitigation required.";
    }

    // Reveal results and scroll smoothly
    resultContent.style.display = "block";
    resultContent.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // Helper dictionary for category explanations
  function getCategoryExplanation(cat) {
    const explanations = {
      "Gender Bias": "Generalizations or dismissive characterizations based on gender roles, sex, or identity.",
      "Age Bias": "Assumptions regarding capability, modern adaptability, or competence targeted at specific age groups.",
      "Racial Bias": "Prejudicial rhetoric, cultural stereotyping, or generalizations regarding race or ethnic origin.",
      "Religious Bias": "Intolerant profiling or generalized prejudice regarding spiritual or religious groups.",
      "Disability Bias": "Ableist language or dismissive characterizations of individuals with physical or neurodivergent conditions.",
      "Nationality Bias": "Xenophobic statements, anti-immigrant profiling, or origin-based discrimination.",
      "Social Class Bias": "Classist stereotypes, elitist assumptions, or demeaning portrayals based on socioeconomic standing.",
      "Educational Bias": "Prejudice regarding university pedigree, non-traditional credentials, or educational background.",
      "Appearance Bias": "Discriminatory treatment, physical aesthetic critiques, or judgment based on appearance.",
      "Occupational Bias": "Devaluing manual trade, service, or blue-collar roles compared to corporate positions.",
      "No Bias": "Objective, inclusive, and professional communication standards."
    };
    return explanations[cat] || "Flagged linguistic patterns indicating stereotyping or prejudice.";
  }

  function getCategoryIcon(cat) {
    const iconMap = {
      "Gender Bias": "👩‍💼",
      "Age Bias": "⏳",
      "Racial Bias": "🌍",
      "Religious Bias": "🕊️",
      "Disability Bias": "♿",
      "Nationality Bias": "🚩",
      "Social Class Bias": "💰",
      "Educational Bias": "🎓",
      "Appearance Bias": "💄",
      "Occupational Bias": "🔧",
      "No Bias": "🛡️"
    };
    return iconMap[cat] || "📌";
  }

  function escapeHtml(text) {
    if (!text) return "";
    return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  // -------------------------------------------------------------
  // Copy Neutral Suggestion Action
  // -------------------------------------------------------------
  if (btnCopyRewrite) {
    btnCopyRewrite.addEventListener("click", () => {
      if (!currentResult || !currentResult.neutral_rewrite) return;
      navigator.clipboard.writeText(currentResult.neutral_rewrite).then(() => {
        const origHTML = btnCopyRewrite.innerHTML;
        btnCopyRewrite.innerHTML = "<span>✅</span> Copied!";
        showToast("📋 Suggested alternative copied to clipboard!");
        setTimeout(() => {
          btnCopyRewrite.innerHTML = origHTML;
        }, 2000);
      }).catch(() => {
        showToast("❌ Unable to copy rewrite to clipboard.");
      });
    });
  }

  // -------------------------------------------------------------
  // Apply Neutral Rewrite & Re-Analyze Action
  // -------------------------------------------------------------
  if (btnApplyRewrite) {
    btnApplyRewrite.addEventListener("click", () => {
      if (!currentResult || !currentResult.neutral_rewrite) return;
      if (textInput) {
        textInput.value = currentResult.neutral_rewrite;
        updateCounts();
        hideErrorAlert();
        showToast("⚡ Neutral text applied! Re-evaluating text...", 2500);
        if (btnAnalyze) {
          btnAnalyze.click();
        }
      }
    });
  }

  // -------------------------------------------------------------
  // Copy Report Action
  // -------------------------------------------------------------
  if (btnCopyReport) {
    btnCopyReport.addEventListener("click", () => {
      if (!currentResult) return;
      const text = textInput ? textInput.value : "";
      const detectedStr = (currentResult.detected_categories || []).join(", ");
      const triggerWords = (currentResult.trigger_keywords || []).map(k => `${k.word} (${k.category})`).join(", ");

      const report = `================================================
AI-BASED MULTI-BIAS DETECTION REPORT (BERT & NLP)
================================================
Input Text: "${text}"
Verdict: ${currentResult.is_biased ? "Biased" : "No Bias (Neutral)"}
Primary Category: ${currentResult.primary_category}
Detected Dimensions: ${detectedStr || "None (Clean)"}
Overall Confidence Score: ${currentResult.overall_bias_score}%
Severity Level: ${currentResult.severity}

Identified Trigger Keywords:
${triggerWords || "None detected"}

AI Inclusive Neutral Rewrite:
"${currentResult.neutral_rewrite || "N/A"}"
Debiasing Rationale: ${currentResult.rewrite_notes || "N/A"}

Hugging Face BERT Tokens:
${(currentResult.bert_tokens || []).join(" | ")}

Mitigation Recommendation:
${currentResult.mitigation_suggestion}

Engine: ${currentResult.model_engine}
Timestamp: ${currentResult.analyzed_at}
================================================
College Project: Multi-Bias Detection System`;

      navigator.clipboard.writeText(report).then(() => {
        showToast("📋 Detailed analysis report copied to clipboard!");
      }).catch(() => {
        showToast("❌ Unable to copy report to clipboard.");
      });
    });
  }
});
