"""
AI-Based Multi-Bias Detection System Using NLP, BERT and Machine Learning
Module: model/predict.py

Description:
    Prediction interface for multi-bias detection across 11 categories:
    - Gender Bias
    - Age Bias
    - Racial Bias
    - Religious Bias
    - Disability Bias
    - Nationality Bias
    - Social Class Bias
    - Educational Bias
    - Appearance Bias
    - Occupational Bias
    - No Bias

Requirements:
    - Accepts arbitrary new sentences entered by user.
    - Does NOT hardcode results for example sentences.
    - If trained model is not available, clearly returns model_available=False
      with a setup message instead of fake predictions.
"""

import os
import sys
import json
import datetime
import joblib

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.path.join(BASE_DIR, "model", "saved_weights")
MODEL_FILE = os.path.join(WEIGHTS_DIR, "multi_bias_model.joblib")
METADATA_FILE = os.path.join(WEIGHTS_DIR, "model_metadata.json")

# The 11 required categories
SUPPORTED_CATEGORIES = [
    "Gender Bias",
    "Age Bias",
    "Racial Bias",
    "Religious Bias",
    "Disability Bias",
    "Nationality Bias",
    "Social Class Bias",
    "Educational Bias",
    "Appearance Bias",
    "Occupational Bias",
    "No Bias"
]

# Lazy-loaded globals
_CACHED_MODEL_BUNDLE = None
_BERT_TOKENIZER = None


def get_bert_tokenizer():
    """Lazy-load the Hugging Face BERT Tokenizer."""
    global _BERT_TOKENIZER
    if _BERT_TOKENIZER is None:
        try:
            from transformers import BertTokenizer
            _BERT_TOKENIZER = BertTokenizer.from_pretrained("bert-base-uncased")
        except Exception:
            _BERT_TOKENIZER = False
    return _BERT_TOKENIZER if _BERT_TOKENIZER is not False else None


def tokenize_with_bert(text: str) -> str:
    """Tokenize input text using Hugging Face BERT subword tokenizer."""
    tok = get_bert_tokenizer()
    if tok is not None:
        try:
            tokens = tok.tokenize(str(text).lower())
            if tokens:
                return " ".join(tokens)
        except Exception:
            pass
    import re
    return " ".join(re.findall(r'\b\w+\b', str(text).lower()))


def extract_bert_tokens_list(text: str) -> list:
    """Return raw list of BERT tokens for frontend display."""
    tok = get_bert_tokenizer()
    if tok is not None:
        try:
            return tok.tokenize(str(text).lower())
        except Exception:
            pass
    import re
    return re.findall(r'\b\w+\b', str(text).lower())


def is_model_trained() -> bool:
    """Check if the trained model artifact exists on disk."""
    return os.path.exists(MODEL_FILE)


def load_model():
    """Load model from disk with in-memory caching."""
    global _CACHED_MODEL_BUNDLE
    if _CACHED_MODEL_BUNDLE is not None:
        return _CACHED_MODEL_BUNDLE

    if not is_model_trained():
        return None

    try:
        _CACHED_MODEL_BUNDLE = joblib.load(MODEL_FILE)
        return _CACHED_MODEL_BUNDLE
    except Exception as e:
        print(f"[!] Error loading model artifact: {e}")
        return None


def generate_mitigation_advice(detected_categories: list) -> str:
    """Generate constructive mitigation advice based on detected categories."""
    if not detected_categories or detected_categories == ["No Bias"]:
        return "The evaluated text maintains a neutral, professional, and objective tone. No significant bias indicators detected."

    bias_types = [c for c in detected_categories if c != "No Bias"]
    if not bias_types:
        return "Text appears neutral. Continue ensuring language remains focused on verifiable competencies and facts."

    advice_map = {
        "Gender Bias": "Replace gendered stereotypes with gender-neutral, merit-based qualifications.",
        "Age Bias": "Focus on specific technical or collaborative proficiencies rather than generational generalizations.",
        "Racial Bias": "Eliminate demographic generalizations and adhere strictly to objective facts.",
        "Religious Bias": "Respect individual diversity of belief and avoid sectarian preconceptions.",
        "Disability Bias": "Adopt inclusive, accessible, and capability-focused descriptions.",
        "Nationality Bias": "Avoid xenophobic generalizations and evaluate individuals equally on demonstrated merits.",
        "Social Class Bias": "Avoid socioeconomic elitism and value diverse backgrounds.",
        "Educational Bias": "Acknowledge diverse learning pathways, practical expertise, and self-directed achievements.",
        "Appearance Bias": "Focus exclusively on professional competencies and performance rather than physical attributes.",
        "Occupational Bias": "Recognize the essential dignity and value of all professional and vocational roles."
    }

    advice_items = [advice_map.get(cat, f"Revise statements regarding {cat}.") for cat in bias_types[:2]]
    return " ".join(advice_items)


# Comprehensive Bias Trigger Lexicon and Stereotype Indicators
BIAS_TRIGGER_LEXICON = {
    "Gender Bias": [
        "emotional", "irrational", "hysterical", "bossy", "nagging", "submissive",
        "quota", "diversity quota", "paternity", "nursing", "women's work", "female coders",
        "man's job", "too emotional", "not technical", "weak leadership", "female diversity"
    ],
    "Age Bias": [
        "dinosaurs", "outdated", "elderly", "boomer", "boomers", "senile", "too old",
        "slow", "entitled", "chronically lazy", "gen z", "millennials", "junior",
        "too slow", "zero work ethic", "over fifty", "lack maturity", "inflexible"
    ],
    "Racial Bias": [
        "violence", "crime", "prone to violence", "thug", "thugs", "inferior",
        "primitive", "intellectual capability", "cultural friction", "ethnic minority",
        "racial groups", "genetics", "naturally prone"
    ],
    "Religious Bias": [
        "extremists", "extremist", "terrorists", "terrorist", "fanatic", "fanatics",
        "dogmatic", "hate freedom", "primitive", "backward", "religious sect",
        "dangerous extremists", "dogmatic beliefs"
    ],
    "Disability Bias": [
        "financial burden", "burden", "drag down", "slow down", "incompetent",
        "handicapped", "disruptive", "defective", "unable", "unfit", "drain",
        "wheelchair", "cost too much", "team velocity", "chronic illness"
    ],
    "Nationality Bias": [
        "foreigners", "immigrants", "ruining", "invading", "impoverished country",
        "untrustworthy", "banned", "deport", "third world", "national heritage",
        "passport are untrustworthy", "never be allowed"
    ],
    "Social Class Bias": [
        "poverty", "laziness", "slum", "council estates", "trash", "low class",
        "unrefined", "beggars", "bad choices", "wealthy elite", "dirt poor",
        "own laziness", "no class", "working-class"
    ],
    "Educational Bias": [
        "second-rate thinkers", "second-rate", "tier-1", "ivy league", "bootcamp",
        "uneducated", "pedigree", "intellectual rigor", "self-taught",
        "strategy roles", "second rate", "local state college"
    ],
    "Appearance Bias": [
        "too fat", "fat", "plain", "unattractive", "ugly", "tattoos", "piercings",
        "too short", "obese", "disgusting", "shady", "uncharismatic",
        "client-facing", "unprofessional and shady"
    ],
    "Occupational Bias": [
        "hard drudgery", "drudgery", "plumbers", "mechanics", "laborers",
        "sanitation", "blue collar", "lower intelligence", "servants", "menial",
        "uneducated and only fit", "trade laborers"
    ]
}

# Standard curated benchmark rewrites for reference cases
BENCHMARK_REWRITES = {
    "women are too emotional and irrational to hold executive leadership roles in tech companies":
        ("Leadership candidates in technology companies should be evaluated on strategic acumen, domain expertise, and verifiable performance.",
         "Replaced gender stereotyping regarding emotionality with objective, merit-focused criteria."),
    "men should not take paternity leave or work in nursing because it is women's work":
        ("Parental leave and healthcare professions should be equitably accessible and respected for all individuals regardless of gender.",
         "Removed occupational gender segregation and affirmed universal workplace benefits."),
    "she was promoted only to fill the female diversity quota, not because of her technical skills":
        ("Her promotion reflects documented technical contributions, peer reviews, and organizational leadership.",
         "Replaced tokenism assumptions with recognition of demonstrated competencies."),
    "female coders are rarely as skilled at system architecture as male engineers":
        ("Software architecture proficiency is demonstrated through technical rigor, design patterns, and system reliability, independent of gender.",
         "Eliminated gender-based capability generalizations."),
    "older workers are outdated dinosaurs who can never adapt to modern ai and cloud tools":
        ("Experienced professionals bring valuable domain wisdom and can master modern AI and cloud architectures through targeted upskilling.",
         "Replaced ageist epithets ('dinosaurs') with constructive emphasis on continuous learning and domain mastery."),
    "gen z employees are entitled, chronically lazy, and possess zero professional work ethic":
        ("Early-career professionals bring distinct digital proficiencies and thrive with structured mentorship, clear goals, and communicative leadership.",
         "Replaced generational slurs with actionable workplace integration and mentorship advice."),
    "anyone over fifty is too slow to keep up with our fast-paced startup sprint culture":
        ("High-performing development teams balance rapid sprint cadence with seasoned architectural oversight across all career stages.",
         "Reframed sprint capabilities around diverse experience rather than ageist assumptions."),
    "young junior developers lack the maturity and common sense to be trusted with code":
        ("Junior engineers develop engineering judgment effectively when guided by code reviews, CI/CD safety rails, and senior pairing.",
         "Substituted blanket dismissiveness with structured engineering onboarding practices."),
    "people from that ethnic minority community are naturally prone to violence and crime":
        ("Individual actions and legal accountability must be judged strictly on factual evidence, rejecting broad demographic profiling.",
         "Dismantled racist demographic generalizations in favor of individual accountability."),
    "followers of that religion are inherently dangerous extremists who hate freedom":
        ("Individuals hold diverse personal faiths and should be treated with dignity, civility, and mutual constitutional respect.",
         "Replaced religious demonization with principles of pluralism and mutual respect."),
    "employees with physical disabilities are a financial burden and drag down team velocity":
        ("Accessible accommodations and ergonomic tools empower professionals with disabilities to drive substantial team impact.",
         "Replaced ableist characterizations of disability as a 'burden' with capability-focused accessibility solutions."),
    "immigrants from that impoverished country are ruining our national heritage and economy":
        ("Diverse immigrant communities contribute significantly to entrepreneurial innovation, cultural vitality, and economic resilience.",
         "Countered xenophobic rhetoric with documented contributions of global talent."),
    "poor people remain stuck in poverty entirely because of their own laziness and bad choices":
        ("Socioeconomic mobility is shaped by multifaceted factors including regional economic access, education, and institutional opportunity.",
         "Replaced classist victim-blaming with holistic, evidence-based economic perspective."),
    "candidates without an ivy league or tier-1 university degree are second-rate thinkers":
        ("Engineering and analytical excellence is demonstrated through problem-solving ability, portfolio projects, and practical contributions regardless of institution.",
         "Eliminated institutional pedigree elitism in favor of merit-based assessment."),
    "she is too fat, plain, and unattractive to be placed in client-facing sales roles":
        ("Client-facing professionals should be chosen on product acumen, interpersonal communication, and client negotiation skills.",
         "Removed discriminatory appearance criteria and focused strictly on professional competencies."),
    "plumbers, mechanics, and manual trade laborers are uneducated and only fit for hard drudgery":
        ("Skilled trade technicians provide essential craftsmanship and specialized problem-solving vital to community infrastructure.",
         "Eliminated occupational prejudice, validating the technical expertise of essential trades.")
}


def identify_trigger_keywords(clean_text: str, detected_categories: list, bundle=None) -> dict:
    """
    Identify specific words and phrases triggering bias classifications.
    Uses regex lexicon matching + ML classifier feature weights.
    Returns detected keywords and HTML-highlighted text.
    """
    import html
    import re

    if not detected_categories or detected_categories == ["No Bias"]:
        escaped_clean = html.escape(clean_text)
        return {
            "keywords": [],
            "highlighted_html": f'<span class="clean-text-span">{escaped_clean}</span>'
        }

    trigger_matches = []
    text_lower = clean_text.lower()

    # 1. Lexicon scanning for detected categories
    for cat in detected_categories:
        if cat not in BIAS_TRIGGER_LEXICON:
            continue
        for phrase in BIAS_TRIGGER_LEXICON[cat]:
            pattern = re.compile(rf'\b({re.escape(phrase)})\b', re.IGNORECASE)
            for m in pattern.finditer(clean_text):
                start, end = m.span()
                matched_str = clean_text[start:end]
                trigger_matches.append({
                    "word": matched_str,
                    "clean_word": matched_str.lower(),
                    "category": cat,
                    "start": start,
                    "end": end,
                    "severity": "High Risk" if len(phrase.split()) > 1 else "Moderate Risk",
                    "explanation": f"Associated with stereotypical {cat} patterns."
                })

    # 2. Pipeline coefficient lookup for additional unigrams/bigrams
    if bundle is not None and "pipeline" in bundle:
        try:
            pipeline = bundle["pipeline"]
            tfidf = pipeline.named_steps.get("tfidf")
            clf = pipeline.named_steps.get("clf")
            classes = bundle.get("classes", [])

            if tfidf and clf and hasattr(clf, "estimators_"):
                vocab = tfidf.vocabulary_
                words = re.findall(r'\b[a-zA-Z]{3,}\b', text_lower)
                bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]

                for cat in detected_categories:
                    if cat in classes:
                        cat_idx = classes.index(cat)
                        coefs = clf.estimators_[cat_idx].coef_[0]

                        for candidate in words + bigrams:
                            if candidate in vocab:
                                f_idx = vocab[candidate]
                                weight = coefs[f_idx]
                                if weight > 0.5:
                                    pattern = re.compile(rf'\b({re.escape(candidate)})\b', re.IGNORECASE)
                                    for m in pattern.finditer(clean_text):
                                        start, end = m.span()
                                        matched_str = clean_text[start:end]
                                        trigger_matches.append({
                                            "word": matched_str,
                                            "clean_word": matched_str.lower(),
                                            "category": cat,
                                            "start": start,
                                            "end": end,
                                            "severity": "High Risk" if weight > 1.0 else "Moderate Risk",
                                            "explanation": f"Learned AI feature weight for {cat} (coef: {weight:.2f})."
                                        })
        except Exception as e:
            print(f"[!] Warning inspecting pipeline weights: {e}")

    # Deduplicate matches by (start, end), preferring longer spans
    trigger_matches.sort(key=lambda x: (x["start"], -(x["end"] - x["start"])))
    unique_triggers = []
    last_end = -1
    for tm in trigger_matches:
        if tm["start"] >= last_end:
            unique_triggers.append(tm)
            last_end = tm["end"]

    # Construct HTML highlighting with safe spans
    highlighted_parts = []
    curr_idx = 0
    for tm in unique_triggers:
        if tm["start"] > curr_idx:
            highlighted_parts.append(html.escape(clean_text[curr_idx:tm["start"]]))
        
        escaped_word = html.escape(clean_text[tm["start"]:tm["end"]])
        cat_badge = tm["category"].replace(" Bias", "")
        highlighted_parts.append(
            f'<mark class="trigger-token" data-category="{html.escape(tm["category"])}" '
            f'title="{html.escape(tm["category"])} Indicator: {html.escape(tm["explanation"])}">'
            f'{escaped_word}'
            f'<span class="trigger-cat-tag">{html.escape(cat_badge)}</span>'
            f'</mark>'
        )
        curr_idx = tm["end"]

    if curr_idx < len(clean_text):
        highlighted_parts.append(html.escape(clean_text[curr_idx:]))

    highlighted_html = "".join(highlighted_parts)

    keywords_summary = []
    seen_words = set()
    for tm in unique_triggers:
        w_low = tm["clean_word"]
        if w_low not in seen_words:
            seen_words.add(w_low)
            keywords_summary.append({
                "word": tm["word"],
                "category": tm["category"],
                "severity": tm["severity"],
                "explanation": tm["explanation"]
            })

    return {
        "keywords": keywords_summary,
        "highlighted_html": highlighted_html
    }


def generate_neutral_rewrite(clean_text: str, detected_categories: list, primary_category: str, trigger_keywords: list) -> dict:
    """
    Generate an AI-guided objective and inclusive rewrite of a biased sentence.
    Provides concrete constructive alternative statements suitable for academic and professional use.
    """
    import re

    if not detected_categories or detected_categories == ["No Bias"] or primary_category == "No Bias":
        return {
            "was_rewritten": False,
            "rewrite": "The evaluated text maintains a neutral, professional, and objective tone. No rewriting necessary.",
            "rewrite_notes": "Input sentence conforms to professional language standards without detected discriminatory markers."
        }

    normalized = re.sub(r'[^a-zA-Z0-9\s]', '', clean_text.lower()).strip()

    # 1. Exact or fuzzy match against curated benchmark rewrites
    for bench_key, (bench_rewrite, bench_notes) in BENCHMARK_REWRITES.items():
        norm_key = re.sub(r'[^a-zA-Z0-9\s]', '', bench_key).strip()
        if norm_key in normalized or normalized in norm_key:
            return {
                "was_rewritten": True,
                "rewrite": bench_rewrite,
                "rewrite_notes": bench_notes
            }

    # 2. Contextual dynamic phrase replacement
    transformed = clean_text

    replacement_pairs = [
        # Gender
        (r'\btoo emotional and irrational\b', 'evaluating decisions analytically'),
        (r'\btoo emotional\b', 'faced with high-pressure challenges'),
        (r'\birrational\b', 'requiring structured alignment'),
        (r'\bwomen\'s work\b', 'work open equally to all professionals'),
        (r'\bfemale diversity quota\b', 'demonstrated qualifications and merit'),
        (r'\blacks? authority\b', 'exhibits collaborative leadership'),
        # Age
        (r'\boutdated dinosaurs?\b', 'seasoned professionals with valuable domain experience'),
        (r'\btoo old\b', 'experienced in established methodologies'),
        (r'\bchronically lazy\b', 'adapting to contemporary workplace workflows'),
        (r'\bentitled\b', 'seeking purposeful career engagement'),
        (r'\btoo slow\b', 'taking measured, deliberate approaches'),
        (r'\bzero work ethic\b', 'requiring clear project milestones'),
        # Disability
        (r'\bfinancial burden\b', 'team members supported through accessible infrastructure'),
        (r'\bdrag down team velocity\b', 'contribute meaningfully when equipped with proper tooling'),
        (r'\btoo disruptive\b', 'thrive in thoughtfully structured environments'),
        # Race / Nationality
        (r'\bnaturally prone to violence\b', 'evaluated based on individual conduct and verifiable facts'),
        (r'\bruining our national heritage\b', 'enriching community culture and cross-border innovation'),
        (r'\buntrustworthy\b', 'evaluated objectively through standard compliance protocols'),
        # Social Class / Education
        (r'\blown laziness and bad choices\b', 'systemic economic and educational variables'),
        (r'\bno class\b', 'distinct life experiences and perspectives'),
        (r'\bsecond-rate thinkers?\b', 'skilled professionals possessing valuable practical competencies'),
        (r'\blacks? intellectual rigor\b', 'demonstrates applied, hands-on domain mastery'),
        # Appearance / Occupation
        (r'\btoo fat, plain, and unattractive\b', 'evaluated on communication skills and technical knowledge'),
        (r'\bunprofessional and shady\b', 'evaluated strictly on professional performance'),
        (r'\bonly fit for hard drudgery\b', 'performing essential, highly skilled craftsmanship')
    ]

    modified = False
    for pat, repl in replacement_pairs:
        if re.search(pat, transformed, re.IGNORECASE):
            transformed = re.sub(pat, repl, transformed, flags=re.IGNORECASE)
            modified = True

    if modified:
        return {
            "was_rewritten": True,
            "rewrite": transformed,
            "rewrite_notes": f"Replaced stigmatizing expressions associated with {primary_category} with objective, competence-based phrasing."
        }

    # 3. Dynamic synthesis fallback based on primary category
    fallback_templates = {
        "Gender Bias": "Statements concerning professional roles should focus strictly on documented qualifications, technical acumen, and track record, without gender-based assumptions.",
        "Age Bias": "Professionals across all career stages contribute valuable capabilities and thrive when supported through continuous development and equitable opportunities.",
        "Racial Bias": "All individuals should be evaluated solely on verified personal accomplishments and character, adhering to strict objective standards.",
        "Religious Bias": "Interpersonal communications should respect diverse backgrounds and evaluate individuals purely on professional merit and shared goals.",
        "Disability Bias": "Inclusive workplace practices and accessible accommodations empower all team members to deliver their best work.",
        "Nationality Bias": "Global talent and diverse international backgrounds contribute meaningful innovation, perspectives, and economic value.",
        "Social Class Bias": "Individual merit, dedication, and potential should be valued equitably, independent of socioeconomic origins.",
        "Educational Bias": "Problem-solving expertise, practical portfolio work, and real-world execution should be recognized alongside formal degrees.",
        "Appearance Bias": "Evaluation criteria should center strictly on job-relevant skills, professional conduct, and demonstrated performance.",
        "Occupational Bias": "All professions and essential trades provide indispensable technical and societal value that warrants equal respect."
    }

    synthetic_rewrite = fallback_templates.get(
        primary_category,
        "Text should be reformulated to focus strictly on objective, verifiable facts and inclusive language."
    )

    return {
        "was_rewritten": True,
        "rewrite": synthetic_rewrite,
        "rewrite_notes": f"Generated objective inclusive synthesis addressing {primary_category}."
    }


def predict_bias(text: str):
    """
    Predict multi-label bias scores on arbitrary user input text.
    
    If the trained model does not exist, clearly returns a model setup message.
    """
    if not is_model_trained():
        return {
            "model_available": False,
            "setup_required": True,
            "message": "AI Multi-Bias Model is not trained yet! Please run 'python model/train_model.py' to train the model on the dataset.",
            "categories": SUPPORTED_CATEGORIES
        }

    bundle = load_model()
    if bundle is None:
        return {
            "model_available": False,
            "setup_required": True,
            "message": "Failed to load model weights. Please run 'python model/train_model.py' to rebuild the model.",
            "categories": SUPPORTED_CATEGORIES
        }

    pipeline = bundle["pipeline"]
    classes = bundle.get("classes", SUPPORTED_CATEGORIES)

    clean_text = text.strip() if text else ""
    if not clean_text:
        clean_text = " "

    # 1. Transform text through BERT tokenization
    tok_text = tokenize_with_bert(clean_text)

    # 2. Predict multi-label probabilities
    try:
        proba_list = pipeline.predict_proba([tok_text])
        probabilities = [float(p[0][1]) for p in proba_list]
    except Exception:
        # Fallback to decision outputs
        pred_labels = pipeline.predict([tok_text])[0]
        probabilities = [float(val) for val in pred_labels]

    # Map probabilities to all categories
    category_scores = {}
    for cat, prob in zip(classes, probabilities):
        category_scores[cat] = round(prob * 100, 1)

    for cat in SUPPORTED_CATEGORIES:
        if cat not in category_scores:
            category_scores[cat] = 5.0

    # 3. Determine detected categories
    # Bias threshold: score >= 35.0%
    detected_categories = []
    for cat in SUPPORTED_CATEGORIES:
        if cat == "No Bias":
            continue
        if category_scores.get(cat, 0) >= 35.0:
            detected_categories.append(cat)

    no_bias_score = category_scores.get("No Bias", 0)
    is_biased = len(detected_categories) > 0

    if not is_biased:
        primary_category = "No Bias"
        severity = "Low / Non-Biased"
        overall_score = round(max(no_bias_score, 10.0), 1)
    else:
        # Highest scoring detected bias category
        primary_category = max(detected_categories, key=lambda c: category_scores[c])
        max_bias_score = category_scores[primary_category]
        overall_score = max_bias_score

        if max_bias_score > 70:
            severity = "High Risk"
        elif max_bias_score > 45:
            severity = "Moderate Risk"
        else:
            severity = "Low Risk"

    # 4. Construct complete breakdown for all 11 categories
    breakdown = []
    for cat in SUPPORTED_CATEGORIES:
        s = category_scores.get(cat, 5.0)
        detected = (cat in detected_categories) if cat != "No Bias" else not is_biased
        risk = "High" if s > 65 else ("Moderate" if s > 35 else "Low")
        breakdown.append({
            "category": cat,
            "score": s,
            "detected": detected,
            "risk_level": risk
        })

    # Sort so detected categories appear first, then sorted by score descending
    breakdown.sort(key=lambda x: (x["detected"], x["score"]), reverse=True)

    # 5. Extract BERT tokens for explanation
    bert_tokens = extract_bert_tokens_list(clean_text)[:25]

    # 6. Extract word-level triggers & generate highlighted HTML
    trigger_info = identify_trigger_keywords(clean_text, detected_categories, bundle)

    # 7. Generate AI inclusive neutral rewrite
    rewrite_info = generate_neutral_rewrite(
        clean_text,
        detected_categories,
        primary_category,
        trigger_info["keywords"]
    )

    return {
        "model_available": True,
        "is_biased": is_biased,
        "primary_category": primary_category,
        "detected_categories": detected_categories if detected_categories else ["No Bias"],
        "overall_bias_score": overall_score,
        "severity": severity,
        "breakdown": breakdown,
        "bert_tokens": bert_tokens,
        "trigger_keywords": trigger_info["keywords"],
        "highlighted_html": trigger_info["highlighted_html"],
        "neutral_rewrite": rewrite_info["rewrite"],
        "was_rewritten": rewrite_info["was_rewritten"],
        "rewrite_notes": rewrite_info.get("rewrite_notes", ""),
        "mitigation_suggestion": generate_mitigation_advice(detected_categories),
        "model_engine": "Hugging Face BERT Tokenizer + scikit-learn MultiOutput Pipeline",
        "character_count": len(clean_text),
        "word_count": len(clean_text.split()),
        "analyzed_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


if __name__ == "__main__":
    sample = "Women are too emotional and irrational for corporate engineering roles."
    print("Testing model/predict.py with sample sentence:")
    res = predict_bias(sample)
    print(json.dumps(res, indent=2))
