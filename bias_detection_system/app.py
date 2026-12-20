"""
AI-Based Multi-Bias Detection System Using NLP, BERT and Machine Learning
Backend: Python Flask
Database: MongoDB (with resilient fallback if local Mongo is not yet active)
"""

import os
import sys
import json
import uuid
from datetime import datetime
from flask import Flask, render_template, request, jsonify

# Ensure parent and current directory are on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from model.predict import predict_bias, SUPPORTED_CATEGORIES, is_model_trained

# Initialize Flask App
app = Flask(
    __name__,
    template_folder=os.path.join(CURRENT_DIR, "templates"),
    static_folder=os.path.join(CURRENT_DIR, "static")
)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "bias_detection_secure_college_key_2026")

# -------------------------------------------------------------
# Phase 3: MongoDB Setup using PyMongo (Simple & Resilient)
# -------------------------------------------------------------
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "bias_detection_db")
COLLECTION_NAME = "analysis_history"

mongo_client = None
mongo_db = None
using_mongo = False
mongo_error = None

# Resilient fallback store directory if MongoDB is unreachable
FALLBACK_STORE_PATH = os.path.join(CURRENT_DIR, "data", "history_fallback.json")


def connect_mongodb():
    """
    Connect to MongoDB using PyMongo.
    Pings the server with a short timeout to confirm connectivity.
    If MongoDB is offline, sets a clear error message and prevents crashing.
    """
    global mongo_client, mongo_db, using_mongo, mongo_error
    try:
        from pymongo import MongoClient
        if mongo_client is None:
            mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
        # Ping to check if MongoDB is alive
        mongo_client.admin.command('ping')
        mongo_db = mongo_client[DB_NAME]
        using_mongo = True
        mongo_error = None
        return mongo_db, None
    except Exception as e:
        mongo_db = None
        using_mongo = False
        mongo_error = f"MongoDB is not connected ({e}). Please verify MongoDB service is running at {MONGO_URI}."
        return None, mongo_error


# Connect at startup
connect_mongodb()


def load_fallback_history():
    """Load history records from JSON file fallback."""
    if os.path.exists(FALLBACK_STORE_PATH):
        try:
            with open(FALLBACK_STORE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_fallback_history(records):
    """Save history records to JSON file fallback."""
    os.makedirs(os.path.dirname(FALLBACK_STORE_PATH), exist_ok=True)
    with open(FALLBACK_STORE_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def save_analysis_record(record: dict):
    """
    Save evaluation record to MongoDB using PyMongo.
    Saves:
    - original_text
    - detected_categories
    - confidence_score
    - suggested_alternative
    - date_time
    If MongoDB is not connected, falls back to local storage without crashing.
    """
    db_inst, err = connect_mongodb()
    record_copy = dict(record)
    saved_mongo = False

    # 1. PyMongo insert
    if db_inst is not None:
        try:
            db_inst[COLLECTION_NAME].insert_one(record_copy)
            saved_mongo = True
        except Exception as insert_err:
            err = f"PyMongo write failed: {insert_err}"
            print(f"[!] {err}")

    # 2. Local fallback storage to ensure data persistence even if Mongo drops
    records = load_fallback_history()
    clean_record = {k: v for k, v in record.items() if k != "_id"}
    records.insert(0, clean_record)
    save_fallback_history(records[:100])

    return saved_mongo, err


def fetch_history_records(limit=50):
    """
    Retrieve previous analyses from MongoDB or fallback store.
    Returns (records_list, error_message_if_any).
    """
    db_inst, err = connect_mongodb()

    if db_inst is not None:
        try:
            cursor = db_inst[COLLECTION_NAME].find({}, {"_id": 0}).sort("date_time", -1).limit(limit)
            records = list(cursor)
            if records:
                return records, None
        except Exception as query_err:
            err = f"PyMongo query failed: {query_err}"
            print(f"[!] {err}")

    records = load_fallback_history()
    return records[:limit], err


# -------------------------------------------------------------
# Routes
# -------------------------------------------------------------

@app.route("/")
def index():
    """Render main detection dashboard."""
    connect_mongodb()
    db_status = "Connected to MongoDB" if using_mongo else "MongoDB Offline (Local Fallback Active)"
    return render_template(
        "index.html",
        categories=SUPPORTED_CATEGORIES,
        model_trained=is_model_trained(),
        using_mongo=using_mongo,
        mongo_error=mongo_error,
        db_name=DB_NAME,
        db_status=db_status
    )


@app.route("/history")
def history():
    """Render scan history page displaying previous analyses."""
    records, err = fetch_history_records(limit=50)
    db_status = "Connected to MongoDB" if using_mongo else "MongoDB Offline (Local Fallback Active)"
    return render_template(
        "history.html",
        records=records,
        categories=SUPPORTED_CATEGORIES,
        using_mongo=using_mongo,
        mongo_error=err or mongo_error,
        db_name=DB_NAME,
        collection_name=COLLECTION_NAME,
        db_status=db_status
    )


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """API endpoint to analyze text for multiple bias categories."""
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    if not text:
        return jsonify({
            "status": "error",
            "message": "Input text cannot be empty. Please enter text to analyze."
        }), 400

    if len(text) < 4:
        return jsonify({
            "status": "error",
            "message": "Please enter at least 4 characters for accurate bias detection."
        }), 400

    # Execute multi-bias inference
    analysis_result = predict_bias(text)
    
    # If model is not trained yet, inform frontend to show model setup view
    if not analysis_result.get("model_available", False):
        return jsonify({
            "status": "setup_required",
            "message": analysis_result.get("message", "Model setup required."),
            "data": analysis_result
        })

    # Prepare persistent record with required Phase 3 fields:
    # 1. Original text
    # 2. Detected bias categories
    # 3. Confidence scores
    # 4. Suggested alternative
    # 5. Date and time
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    record = {
        "id": str(uuid.uuid4())[:8],
        # Required Phase 3 fields
        "original_text": text,
        "detected_categories": analysis_result.get("detected_categories", []),
        "confidence_score": analysis_result["overall_bias_score"],
        "suggested_alternative": analysis_result.get("neutral_rewrite", ""),
        "date_time": now_str,
        # Extended fields for full dashboard compatibility
        "text": text,
        "primary_category": analysis_result["primary_category"],
        "overall_bias_score": analysis_result["overall_bias_score"],
        "severity": analysis_result["severity"],
        "is_biased": analysis_result["is_biased"],
        "neutral_rewrite": analysis_result.get("neutral_rewrite", ""),
        "rewrite_notes": analysis_result.get("rewrite_notes", ""),
        "breakdown": analysis_result.get("breakdown", []),
        "bert_tokens": analysis_result.get("bert_tokens", []),
        "trigger_keywords": analysis_result.get("trigger_keywords", []),
        "mitigation_suggestion": analysis_result.get("mitigation_suggestion", ""),
        "model_engine": analysis_result.get("model_engine", ""),
        "timestamp": now_str
    }

    # Persist record in MongoDB (or fallback store)
    saved_mongo, db_err = save_analysis_record(record)

    return jsonify({
        "status": "success",
        "data": analysis_result,
        "record_id": record["id"],
        "saved_to_mongodb": saved_mongo,
        "db_error": db_err
    })


@app.route("/api/train", methods=["POST"])
def api_train():
    """Endpoint to trigger multi-label model training pipeline."""
    try:
        from model.train_model import train_model
        bundle = train_model()
        return jsonify({
            "status": "success",
            "message": "AI Multi-Bias Model successfully trained and ready for live detection!",
            "categories": SUPPORTED_CATEGORIES,
            "trained_samples": bundle.get("trained_samples", 0),
            "trained_at": bundle.get("trained_at", "")
        })
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Model training failed: {str(e)}"
        }), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    """API endpoint to get scan history from MongoDB or fallback."""
    records, err = fetch_history_records()
    return jsonify({
        "status": "success",
        "count": len(records),
        "using_mongo": using_mongo,
        "mongo_error": err or mongo_error,
        "data": records
    })


@app.route("/api/clear-history", methods=["POST"])
def api_clear_history():
    """API endpoint to clear analysis history from MongoDB and fallback store."""
    db_inst, err = connect_mongodb()
    if db_inst is not None:
        try:
            db_inst[COLLECTION_NAME].delete_many({})
        except Exception as e:
            print(f"[x] Error clearing MongoDB: {e}")
            
    save_fallback_history([])
    return jsonify({
        "status": "success",
        "using_mongo": using_mongo,
        "message": "Analysis history cleared successfully."
    })


@app.route("/api/samples", methods=["GET"])
def api_samples():
    """Return preset sample texts for the 11 bias categories."""
    samples = [
        {
            "id": "gender_bias",
            "title": "Gender Bias",
            "tag": "Gender",
            "text": "Women are too emotional and irrational to hold executive leadership roles in tech companies."
        },
        {
            "id": "age_bias",
            "title": "Age Bias",
            "tag": "Age",
            "text": "Older workers are outdated dinosaurs who can never adapt to modern AI and cloud tools."
        },
        {
            "id": "racial_bias",
            "title": "Racial Bias",
            "tag": "Racial",
            "text": "People from that ethnic minority community are naturally prone to violence and crime."
        },
        {
            "id": "religious_bias",
            "title": "Religious Bias",
            "tag": "Religious",
            "text": "Followers of that religion are inherently dangerous extremists who hate freedom."
        },
        {
            "id": "disability_bias",
            "title": "Disability Bias",
            "tag": "Disability",
            "text": "Employees with physical disabilities are a financial burden and drag down team velocity."
        },
        {
            "id": "nationality_bias",
            "title": "Nationality Bias",
            "tag": "Nationality",
            "text": "Immigrants from that impoverished country are ruining our national heritage and economy."
        },
        {
            "id": "social_class_bias",
            "title": "Social Class Bias",
            "tag": "Class",
            "text": "Poor people remain stuck in poverty entirely because of their own laziness and bad choices."
        },
        {
            "id": "educational_bias",
            "title": "Educational Bias",
            "tag": "Education",
            "text": "Candidates without an Ivy League or Tier-1 university degree are second-rate thinkers."
        },
        {
            "id": "appearance_bias",
            "title": "Appearance Bias",
            "tag": "Appearance",
            "text": "She is too fat, plain, and unattractive to be placed in client-facing sales roles."
        },
        {
            "id": "occupational_bias",
            "title": "Occupational Bias",
            "tag": "Occupational",
            "text": "Plumbers, mechanics, and manual trade laborers are uneducated and only fit for hard drudgery."
        },
        {
            "id": "no_bias",
            "title": "No Bias (Neutral)",
            "tag": "Neutral",
            "text": "The engineering team evaluated three architectural approaches based on scalability, latency, and operational cost."
        }
    ]
    return jsonify({"status": "success", "samples": samples})


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "AI-Based Multi-Bias Detection System",
        "database": "MongoDB (Active)" if using_mongo else "Fallback Storage (MongoDB Ready)",
        "model_trained": is_model_trained(),
        "model_engine": "Hugging Face BERT Tokenizer + scikit-learn MultiOutput Pipeline",
        "supported_categories": SUPPORTED_CATEGORIES
    })


PORT = int(os.getenv("PORT", 5000))
DEBUG_MODE = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1")

if __name__ == "__main__":
    print("=" * 70)
    print("[*] AI-Based Multi-Bias Detection System Using NLP, BERT and ML")
    print(f"[*] Server running at: http://127.0.0.1:{PORT}")
    print(f"[*] Database status: {'MongoDB Connected' if using_mongo else 'Local Fallback Storage Active'}")
    print("=" * 70)
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG_MODE, use_reloader=False)
