# app.py

import os
import joblib
import pandas as pd
import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash

# ==============================
# APP CONFIGURATION
# ==============================
BASE_PATH = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_PATH, "model", "xgboost_network_security.pkl")
ENCODER_PATH = os.path.join(BASE_PATH, "model", "label_encoders.pkl")

app = Flask(__name__)
app.config['SECRET_KEY'] = 'a_very_secret_key_that_is_long_and_random' # Change this in production!
# Ensure the instance directory exists for the SQLite database file
INSTANCE_DIR = os.path.join(BASE_PATH, "instance")
os.makedirs(INSTANCE_DIR, exist_ok=True)

# Use an absolute path for the SQLite DB to avoid "unable to open database file" errors
app.config['SQLALCHEMY_DATABASE_URI'] = f"sqlite:///{os.path.join(INSTANCE_DIR, 'users.db')}"
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login' # Redirect to login page if user is not authenticated

# ==============================
# DATABASE MODEL FOR USERS
# ==============================
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(150), unique=True, nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# This is required by Flask-Login to load a user from the session
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# ==============================
# LOAD MODEL & ENCODERS (at startup)
# ==============================
try:
    model = joblib.load(MODEL_PATH)
    label_encoders = joblib.load(ENCODER_PATH)
    # Get feature names and prepare options for the form
    feature_names = model.get_booster().feature_names
    form_options = {
        name: list(le.classes_) for name, le in label_encoders.items()
    }
    print("Model and encoders loaded successfully.")
except Exception as e:
    print(f"Error loading model or encoders: {e}")
    model = None
    label_encoders = None
    feature_names = []
    form_options = {}

# Load environment variables (API keys, model names)
load_dotenv()
AI_API_KEY = os.getenv('API-Key')
AI_MODEL = os.getenv('Models')


def get_ai_recommendation(prediction_label, input_data: dict) -> str:
    """Return an AI-generated recommendation for the given prediction and input signals.

    This will attempt to call an external chat completion endpoint using the
    `AI_API_KEY`. If no API key is configured or the call fails, a simple
    rule-based fallback recommendation is returned.
    """
    prompt = (
    f"You are an expert network security assistant.\n\n"
    f"Prediction result: '{prediction_label}'.\n"
    f"Observed input signals and values: {input_data}.\n\n"
    "Task 1 – Explanation:\n"
    "Explain in 5–6 short sentences why this prediction likely occurred. "
    "Focus on root causes, abnormal patterns, or key contributing signals.\n\n"
    "Task 2 – Suggestions:\n"
    "Provide 3–6 concise bullet-point recommendations for mitigation, investigation, "
    "or next steps.\n\n"
    "Formatting rules:\n"
    "- Use the heading 'Explanation:' followed by a paragraph.\n"
    "- Use the heading 'Suggestions:' followed by bullet points.\n"
    "- Keep the total response under 150 words."
)

    # Try calling a generic OpenAI-compatible Chat Completions endpoint if an API key exists
    if AI_API_KEY:
        try:
            url = os.getenv('AI_API_URL', 'https://api.openai.com/v1/chat/completions')
            headers = {
                'Authorization': f'Bearer {AI_API_KEY}',
                'Content-Type': 'application/json'
            }
            model = AI_MODEL or 'gpt-4o-mini'
            payload = {
                'model': model,
                'messages': [{'role': 'user', 'content': prompt}],
                'max_tokens': 300,
                'temperature': 0.2,
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            # Attempt to extract the assistant message from common response shapes
            if 'choices' in data and len(data['choices']) > 0:
                return data['choices'][0].get('message', {}).get('content', '').strip() or str(data['choices'][0])
            if 'outputs' in data and len(data['outputs']) > 0:
                # some APIs return outputs[0].content
                out = data['outputs'][0]
                if isinstance(out, dict) and 'content' in out:
                    if isinstance(out['content'], list) and len(out['content']) > 0:
                        return out['content'][0].get('text', '').strip()
                    return str(out['content'])
            return "No recommendation returned by AI service."
        except Exception:
            pass

    # Fallback rule-based recommendations: build an Explanation + Suggestions list
    try:
        # build short reason fragments from up to three input signals
        fragments = []
        suggestions = []
        if isinstance(input_data, dict) and input_data:
            keys = list(input_data.keys())[:3]
            for k in keys:
                v = input_data.get(k)
                sval = str(v)
                lk = k.lower()
                if 'anomaly' in lk or 'score' in lk:
                    try:
                        if float(v) >= 0.4:
                            fragments.append(f"elevated {k}={sval}")
                            suggestions.append(f"Investigate anomaly metric {k} (value {sval})")
                        else:
                            fragments.append(f"moderate {k}={sval}")
                    except Exception:
                        fragments.append(f"notable {k}={sval}")
                elif 'intrusion' in lk or 'attack' in lk:
                    try:
                        if float(v) > 0:
                            fragments.append(f"observed {v} intrusion attempts")
                            suggestions.append(f"Review logs for intrusion attempts ({k}={sval})")
                        else:
                            fragments.append(f"no recent intrusion attempts recorded ({k}={sval})")
                    except Exception:
                        fragments.append(f"signal {k}={sval}")
                else:
                    fragments.append(f"{k}={sval}")
                    suggestions.append(f"Check {k} value ({sval})")

        # Determine threat-level phrasing
        pred_text = str(prediction_label).lower()
        if 'attack' in pred_text or 'jam' in pred_text:
            default_suggestion = "Isolate affected nodes and block suspicious traffic."
        else:
            default_suggestion = "Continue monitoring and verify recent configuration changes."

        # Build explanation sentence
        if fragments:
            expl = "Likely caused by " + ", ".join(fragments[:2]) + "."
        else:
            expl = "No strong contributing signals available from inputs."

        # Base suggestions (merge earlier signal-based suggestions and defaults)
        base_suggestions = [default_suggestion, "Increase logging and capture packet traces for affected nodes.", "Review recent user and config changes."]
        # merge and keep unique, preserving order
        merged = []
        for s in suggestions + base_suggestions:
            if s not in merged:
                merged.append(s)

        # limit to 6 suggestions
        merged = merged[:6]

        # Format output as Explanation + Suggestions bullets
        out_lines = [f"Explanation: {expl}", "", "Suggestions:"]
        for s in merged:
            out_lines.append(f"- {s}")

        return "\n".join(out_lines)
    except Exception:
        return "No recommendation available."

# ==============================
# FLASK ROUTES
# ==============================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists.')
            return redirect(url_for('register'))
        if User.query.filter_by(email=email).first():
            flash('Email address already registered.')
            return redirect(url_for('register'))

        new_user = User(username=username, email=email)
        new_user.set_password(password)
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Please log in.')
        return redirect(url_for('login'))
        
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password')
            
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', name=current_user.username)

@app.route('/predict', methods=['GET', 'POST'])
@login_required
def predict():
    if not model:
        flash("Prediction model is not available. Please contact admin.")
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        try:
            input_data = {}
            for feature in feature_names:
                value = request.form.get(feature)
                # Handle numeric features
                if feature not in label_encoders:
                    input_data[feature] = float(value)
                # Handle categorical features
                else:
                    input_data[feature] = value

            # Convert to DataFrame
            input_df = pd.DataFrame([input_data])

            # Apply label encoders
            for col, le in label_encoders.items():
                if col in input_df.columns:
                    # Handle cases where a new category might be submitted (shouldn't happen with dropdown)
                    if input_df[col].iloc[0] in le.classes_:
                        input_df[col] = le.transform(input_df[col])
                    else:
                        # Assign a default value or raise an error
                        # For simplicity, we'll map unknown to the first class (0)
                        input_df[col] = 0


            # Ensure correct column order and data type
            input_df = input_df[feature_names].astype(float)

            # Predict
            prediction = model.predict(input_df)[0]
            
            # Decode prediction
            if "Security_Status" in label_encoders:
                prediction_label = label_encoders["Security_Status"].inverse_transform([prediction])[0]
            else:
                prediction_label = prediction

            # Get AI recommendation (calls external API if API key is present, otherwise fallback)
            # Store last input in session so the separate result route can access it
            try:
                session['last_input'] = input_data
            except Exception:
                session['last_input'] = {}

            # Get AI recommendation (calls external API if API key is present, otherwise fallback)
            try:
                recommendation = get_ai_recommendation(prediction_label, input_data)
            except Exception:
                recommendation = "No recommendation available."

            # Render the result page with the AI recommendation
            return render_template('result.html', prediction=prediction_label, recommendation=recommendation)

        except Exception as e:
            flash(f"An error occurred during prediction: {e}")
            return redirect(url_for('predict'))

    # For GET request, display the form
    return render_template('predict.html', features=feature_names, form_options=form_options)

@app.route('/result/<prediction>')
@login_required
def result(prediction):
    # Try to obtain the input data saved in session (may be empty)
    input_data = session.get('last_input', {})
    try:
        recommendation = get_ai_recommendation(prediction, input_data)
    except Exception:
        recommendation = "No recommendation available."

    return render_template('result.html', prediction=prediction, recommendation=recommendation)



if __name__ == '__main__':
    with app.app_context():
        db.create_all() # Create database tables if they don't exist
    app.run(debug=True)