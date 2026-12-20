# AI-Based Multi-Bias Detection System Using NLP, BERT and Machine Learning

An academic and beginner-friendly college project developed to identify, categorize, and quantify multifaceted human biases in natural language text using **Natural Language Processing (NLP)**, **Pre-trained BERT (Transformers)**, and **Machine Learning**.

---

## 📌 Project Overview

Digital communication and media often reflect implicit and explicit societal biases. This system provides a comprehensive multi-dimensional bias detection framework evaluating text across five key bias taxonomies:
1. **Gender Bias**: Stereotypes, unequal role attributions, occupational bias.
2. **Racial / Ethnic Bias**: Ethnocentric language, demographic prejudice, xenophobic rhetoric.
3. **Religious Bias**: Sectarian generalizations, faith discrimination.
4. **Ageism Bias**: Preconceptions concerning older professionals or youth cohorts.
5. **Political Bias**: Partisan extremism, polarizing rhetoric.

---

## 🛠️ Technology Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Frontend** | HTML5, Vanilla CSS3, JavaScript (ES6+) | Custom glassmorphism design with responsive UI (Blue, Purple, White palette) |
| **Backend** | Python Flask | RESTful API server handling prediction queries and DB orchestration |
| **AI / NLP** | Pretrained BERT (`transformers`), Scikit-learn, PyTorch | Transformer-based semantic contextual analysis and classification pipeline |
| **Database** | MongoDB | Document-oriented NoSQL storage for analysis history logs |

> **Note:** Strictly built without React, Node.js, Express.js, or MySQL as per project requirements.

---

## 📁 Project Directory Structure

```text
bias_detection_system/
├── app.py                     # Main Flask web application and API controller
├── requirements.txt           # Project dependencies
├── .env.example               # Environment variables template
├── README.md                  # Detailed documentation and setup guide
├── templates/
│   ├── index.html             # Main dashboard (Text box, controls, live results)
│   └── history.html           # Historical scan records and logs
├── static/
│   ├── style.css              # Custom styling (Blue, purple, white modern UI)
│   └── script.js              # Client-side reactivity, counters, API fetch
├── model/
│   ├── train_model.py         # Training pipeline skeleton for BERT / Scikit-Learn
│   └── predict.py             # Multi-bias inference engine and score calculator
└── data/
    └── bias_dataset.csv       # Multi-bias labeled dataset for model training
```

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system.

### 2. Install Dependencies
Open your terminal in the project directory and install the requirements:

```bash
pip install -r requirements.txt
```

### 3. Configure Environment (Optional)
Copy `.env.example` to `.env` if you wish to customize port or MongoDB URI:

```bash
copy .env.example .env
```

*Note: If MongoDB is not running locally, the application automatically uses a resilient local fallback storage so it will never crash.*

### 4. Run the Application

Run the application with:

```bash
python app.py
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 🎯 Key Frontend Features

- **Project Title & Academic Description**: Clear presentation of the system's objectives.
- **Large Text Box**: Resizable multi-line text input with live character and word counters.
- **Quick Sample Buttons**: 1-click test buttons for Gender Bias, Age Bias, Racial Bias, and Neutral texts.
- **Analyze Button**: Interactive button with gradient hover and scanning animations.
- **Clear Button**: Instant reset of input and results display with smooth feedback.
- **Multi-Bias Results Section**:
  - Overall status verdict (Biased vs Neutral) with confidence percentage.
  - Multi-dimensional progress meters for each bias category.
  - Highlighted trigger keywords.
  - Inclusive mitigation recommendations.
  - 1-click "Copy Analysis Report" to clipboard.
- **Analysis History Page**: Table view of previous scans stored in MongoDB.

---

## 📡 REST API Endpoints

- `GET /` — Renders main detection playground.
- `GET /history` — Renders past analysis history.
- `POST /api/analyze` — Receives `{"text": "..."}` and returns structured multi-bias evaluation.
- `GET /api/history` — Returns JSON list of logged evaluations.
- `POST /api/clear-history` — Clears stored evaluations.
- `GET /api/samples` — Returns sample test texts.
- `GET /health` — Returns system and database operational status.

---

## 🎓 Academic Presentation Tips

When presenting this project:
1. **Explain the Motivation**: Highlight why AI systems and text corpora need bias audits before deployment.
2. **Demonstrate Both Biased and Neutral Examples**: Use the quick sample chips to show contrast.
3. **Walk Through the Architecture**: Explain the pipeline from user input $\rightarrow$ Flask Backend $\rightarrow$ Tokenization $\rightarrow$ BERT representation $\rightarrow$ Multi-label classification $\rightarrow$ MongoDB logging.
