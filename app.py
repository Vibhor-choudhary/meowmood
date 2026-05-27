import os
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Check and download model files if missing
def check_and_download_models():
    base_dir = Path(__file__).resolve().parent
    model_dir = base_dir / "backend" / "trained_modelimages"
    
    model_files = {
        "image_model/model.pth": model_dir / "image_model" / "model.pth",
        "audio_model/audio_classifier.pkl": model_dir / "audio_model" / "audio_classifier.pkl",
        "audio_model/scaler.pkl": model_dir / "audio_model" / "scaler.pkl",
        "audio_model/label_encoder.pkl": model_dir / "audio_model" / "label_encoder.pkl",
    }
    
    missing = [repo_path for repo_path, local_path in model_files.items() if not local_path.exists()]
    
    if missing:
        print(f"[~] Missing model files locally: {missing}")
        repo_id = os.getenv("HF_REPO_ID")
        if not repo_id:
            print("WARNING: HF_REPO_ID is not configured in the environment variables. Startup model download skipped.")
            return
            
        print(f"[~] Downloading missing models from Hugging Face Repository: {repo_id}")
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        
        try:
            from huggingface_hub import hf_hub_download
            for repo_path in missing:
                local_path = model_files[repo_path]
                print(f" -> Downloading '{repo_path}'...")
                hf_hub_download(
                    repo_id=repo_id,
                    filename=repo_path,
                    token=hf_token,
                    local_dir=str(model_dir),
                    local_dir_use_symlinks=False
                )
                print(f"    [+] Saved '{repo_path}' to {local_path}")
            print("[+] All missing model files downloaded successfully.")
        except Exception as e:
            print(f"[-] Failed to download model files: {e}")

check_and_download_models()

from flask import (
    Flask,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory,
    jsonify,
)
from flask_login import (
    LoginManager,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from flask_bcrypt import Bcrypt
from werkzeug.utils import secure_filename

# Local modules
from database.database_logic import db, init_db, User, Prediction
from backend.inference.predictor import (
    predict_image_from_path,
    predict_audio_from_path,
)
from backend.genai.llm_advisor import generate_emotion_report
from backend.genai.trend_analyzer import analyze_trends
from backend.genai.chat_assistant import chat_with_context


# ==========================================
# APP CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'front_end'),
    static_folder=str(BASE_DIR / 'front_end'),
    static_url_path='/static'
)

FRONT_END_DIR = str(BASE_DIR / 'front_end')

app.config["SECRET_KEY"] = "your_secret_key_here_change_in_production"

# Enable session cookie cross-site embedding for Hugging Face Spaces iframe compatibility
if os.getenv("SPACE_ID"):
    app.config.update(
        SESSION_COOKIE_SAMESITE="None",
        SESSION_COOKIE_SECURE=True
    )

# Database (SQLite)
DB_PATH = BASE_DIR / "database" / "cat_emotion.db"
DB_PATH.parent.mkdir(exist_ok=True)
app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH}"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# File uploads
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "mp3", "wav"}

# ==========================================
# INITIALIZE EXTENSIONS
# ==========================================

init_db(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message_category = "info"


@login_manager.unauthorized_handler
def unauthorized():
    if request.path.startswith('/api/'):
        return jsonify({'error': 'Unauthorized'}), 401
    return redirect(url_for('login'))


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ==========================================
# HELPER: User stats
# ==========================================

def get_user_stats(user_id: int):
    preds = Prediction.query.filter_by(user_id=user_id).all()
    total = len(preds)
    image_count = sum(1 for p in preds if p.file_type == "image")
    audio_count = sum(1 for p in preds if p.file_type == "audio")

    emotion_counts = Counter(p.prediction_result for p in preds)
    unique_emotions = len(emotion_counts)

    recent = (
        Prediction.query.filter_by(user_id=user_id)
        .order_by(Prediction.timestamp.desc())
        .limit(10)
        .all()
    )

    return {
        "total_predictions": total,
        "image_count": image_count,
        "audio_count": audio_count,
        "unique_emotions": unique_emotions,
        "emotion_distribution": dict(emotion_counts),
        "recent_predictions": recent,
    }


# ==========================================
# PUBLIC ROUTES
# ==========================================

@app.route("/")
def home():
    return redirect(url_for("landing"))


@app.route("/landing")
def landing():
    return send_from_directory(FRONT_END_DIR, "index.html")


@app.route("/ppt")
def ppt():
    ppt_dir = BASE_DIR / "ppt_like_work"
    return send_from_directory(str(ppt_dir), "index.html")


@app.route("/about")
def about():
    return redirect(url_for("landing") + "#about")


@app.route("/features")
def features():
    return redirect(url_for("landing") + "#features")


# ==========================================
# AUTH ROUTES
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_pass = request.form.get("confirm_password", "")

        if not email or not password:
            flash("Email and password are required.", "danger")
            return redirect(url_for("login") + "?tab=register")

        if "@" not in email:
            flash("Please enter a valid email address.", "danger")
            return redirect(url_for("login") + "?tab=register")

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return redirect(url_for("login") + "?tab=register")

        if password != confirm_pass:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("login") + "?tab=register")

        if User.query.filter_by(email=email).first():
            flash("Email already registered.", "warning")
            return redirect(url_for("login") + "?tab=register")

        hashed_password = bcrypt.generate_password_hash(password).decode("utf-8")
        user = User(
            name=full_name if full_name else "Cat Lover",
            email=email,
            password_hash=hashed_password,
        )
        db.session.add(user)
        db.session.commit()

        flash("Account created successfully! You can now login. 🎉", "success")
        return redirect(url_for("login"))

    return send_from_directory(FRONT_END_DIR, "login.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please enter email and password.", "danger")
            return redirect(url_for("login"))

        user = User.query.filter_by(email=email).first()

        if user and bcrypt.check_password_hash(user.password_hash, password):
            login_user(user)
            flash("Login successful! Welcome back! 🐾", "success")
            next_page = request.args.get("next")
            return redirect(next_page) if next_page else redirect(url_for("dashboard"))

        flash("Login unsuccessful. Please check email and password.", "danger")

    return send_from_directory(FRONT_END_DIR, "login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out. See you soon! 👋", "info")
    return redirect(url_for("login"))


# ==========================================
# AUTHENTICATED ROUTES
# ==========================================

@app.route("/dashboard", methods=["GET", "POST"])
@login_required
def dashboard():
    prediction_text = None
    confidence_value = None

    if request.method == "POST":
        if "file" not in request.files:
            flash("No file part in request.", "danger")
            return redirect(request.url)

        file = request.files["file"]
        file_type = request.form.get("file_type", "image")  # 'image' or 'audio'

        if file.filename == "":
            flash("No file selected.", "danger")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            try:
                # Default fallbacks
                emotion = None
                confidence = None

                if file_type == "image":
                    result = predict_image_from_path(filepath)
                elif file_type == "audio":
                    result = predict_audio_from_path(filepath)
                else:
                    raise ValueError("Unsupported file_type")

                # Handle both (emotion, conf) and plain string
                if isinstance(result, tuple) and len(result) == 2:
                    emotion, confidence = result
                else:
                    emotion = str(result)
                    confidence = None

                prediction_text = (
                    f"{emotion} ({confidence*100:.1f}%)"
                    if confidence is not None
                    else emotion
                )
                confidence_value = confidence

                ai_report = None
                try:
                    ai_report = generate_emotion_report(emotion, confidence, file_type)
                except Exception as e:
                    app.logger.warning(f"LLM advisor failed to generate report (degrading gracefully): {e}")

                pred_entry = Prediction(
                    user_id=current_user.id,
                    file_type=file_type,
                    filename=filename,
                    prediction_result=emotion,
                    confidence=confidence,
                    ai_report=ai_report,
                )
                db.session.add(pred_entry)
                db.session.commit()

                if confidence is not None:
                    flash(
                        f"File processed successfully! Emotion: {emotion} "
                        f"({confidence*100:.1f}%) 🎉",
                        "success",
                    )
                else:
                    flash(
                        f"File processed successfully! Emotion detected: {emotion} 🎉",
                        "success",
                    )

            except Exception as e:
                flash(f"Error processing file: {e}", "danger")
        else:
            flash("Invalid file type. Allowed: PNG, JPG, JPEG, GIF, MP3, WAV", "warning")

    stats = get_user_stats(current_user.id)

    return send_from_directory(FRONT_END_DIR, "dashboard.html")


@app.route("/profile")
@login_required
def profile():
    return send_from_directory(FRONT_END_DIR, "profile.html")


@app.route("/update_profile", methods=["POST"])
@login_required
def update_profile():
    name = request.form.get("name", "").strip()
    password = request.form.get("password", "").strip()

    if name:
        current_user.name = name

    if password and len(password) >= 6:
        current_user.password_hash = bcrypt.generate_password_hash(
            password
        ).decode("utf-8")

    db.session.commit()
    flash("Profile updated successfully! 🎉", "success")
    return redirect(url_for("profile"))


@app.route("/metrics")
@login_required
def metrics():
    return send_from_directory(FRONT_END_DIR, "metrics.html")


@app.route("/history")
@login_required
def history():
    return send_from_directory(FRONT_END_DIR, "history.html")


# ==========================================
# API ENDPOINTS
# ==========================================

@app.route('/api/user')
def api_user():
    if not current_user.is_authenticated:
        return jsonify({'error': 'not authenticated'}), 401
    return jsonify({
        'name': current_user.display_name,
        'email': current_user.email,
        'id': current_user.id
    })


@app.route('/api/login', methods=['POST'])
def api_login():
    data = request.get_json() or request.form
    email = data.get('email', '').strip()
    password = data.get('password', '')

    if not email or not password:
        return jsonify({
            'error': 'Email and password required'
        }), 400

    user = User.query.filter_by(email=email).first()
    if user and bcrypt.check_password_hash(user.password_hash, password):
        login_user(user)
        return jsonify({
            'success': True,
            'name': user.display_name,
            'redirect': '/dashboard'
        })

    return jsonify({
        'error': 'Invalid email or password'
    }), 401


@app.route('/api/register', methods=['POST'])
def api_register():
    data = request.get_json() or request.form
    full_name = data.get('full_name', '').strip()
    email = data.get('email', '').strip()
    password = data.get('password', '')
    confirm = data.get('confirm_password', '')

    if not email or not password:
        return jsonify({
            'error': 'Email and password are required'
        }), 400

    if '@' not in email or '.' not in email:
        return jsonify({
            'error': 'Please enter a valid email address'
        }), 400

    if len(password) < 6:
        return jsonify({
            'error': 'Password must be at least 6 characters'
        }), 400

    if password != confirm:
        return jsonify({
            'error': 'Passwords do not match'
        }), 400

    if User.query.filter_by(email=email).first():
        return jsonify({
            'error': 'Email already registered'
        }), 409

    hashed = bcrypt.generate_password_hash(password).decode('utf-8')
    user = User(
        name=full_name if full_name else 'Cat Lover',
        email=email,
        password_hash=hashed
    )
    db.session.add(user)
    db.session.commit()

    return jsonify({
        'success': True,
        'message': 'Account created! You can now log in.',
        'redirect': '/login'
    })


@app.route('/api/logout')
@login_required
def api_logout():
    logout_user()
    return jsonify({
        'success': True,
        'redirect': '/login'
    })


@app.route('/api/stats')
@login_required
def api_stats():
    stats = get_user_stats(current_user.id)
    return jsonify({
        'total_predictions': stats['total_predictions'],
        'image_count': stats['image_count'],
        'audio_count': stats['audio_count'],
        'unique_emotions': stats['unique_emotions'],
        'emotion_distribution': stats['emotion_distribution']
    })


@app.route('/api/history')
@login_required
def api_history():
    preds = Prediction.query.filter_by(
        user_id=current_user.id
    ).order_by(Prediction.timestamp.desc()).all()
    return jsonify([{
        'timestamp': p.timestamp.strftime('%d %b, %H:%M'),
        'file_type': p.file_type,
        'filename': p.filename,
        'emotion': p.prediction_result,
        'confidence': round(p.confidence * 100) if p.confidence else None,
        'ai_report': p.ai_report
    } for p in preds])


@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400

    file = request.files['file']
    file_type = request.form.get('file_type', 'image')

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        if file_type == 'image':
            result = predict_image_from_path(filepath)
        else:
            result = predict_audio_from_path(filepath)

        if isinstance(result, tuple) and len(result) == 2:
            emotion, confidence = result
        else:
            emotion = str(result)
            confidence = None

        emotion = emotion.strip().capitalize()

        ai_report = None
        try:
            ai_report = generate_emotion_report(emotion, confidence, file_type)
        except Exception as e:
            app.logger.warning(f"LLM advisor failed to generate report (degrading gracefully): {e}")

        pred = Prediction(
            user_id=current_user.id,
            file_type=file_type,
            filename=filename,
            prediction_result=emotion,
            confidence=confidence,
            ai_report=ai_report
        )
        db.session.add(pred)
        db.session.commit()

        resp_data = {
            'success': True,
            'emotion': emotion,
            'confidence': round(confidence * 100) if confidence else None,
            'filename': filename,
            'file_type': file_type,
            'timestamp': pred.timestamp.strftime('%d %b, %H:%M')
        }
        if ai_report:
            resp_data['ai_report'] = ai_report

        return jsonify(resp_data)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/trends', methods=['GET'])
@login_required
def api_trends():
    try:
        trends = analyze_trends(current_user.id)
        return jsonify(trends)
    except Exception as e:
        app.logger.error(f"Error in api_trends route: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/chat', methods=['POST'])
@login_required
def api_chat():
    try:
        data = request.get_json() or {}
        messages = data.get('messages', [])
        if not messages:
            return jsonify({'reply': "Please send a message to start the conversation."})
        
        reply = chat_with_context(current_user.id, messages)
        return jsonify({'reply': reply})
    except Exception as e:
        app.logger.error(f"Error in api_chat route: {e}")
        return jsonify({'reply': "Assistant unavailable right now."})


@app.route('/api/update_profile', methods=['POST'])
@login_required
def api_update_profile():
    data = request.get_json() or request.form
    name = data.get('name', '').strip()
    password = data.get('password', '').strip()

    if name:
        current_user.name = name
    if password and len(password) >= 6:
        current_user.password_hash = bcrypt.generate_password_hash(password).decode('utf-8')

    db.session.commit()
    return jsonify({
        'success': True,
        'message': 'Profile updated successfully'
    })


@app.route('/api/delete_account', methods=['POST'])
@login_required
def api_delete_account():
    user_id = current_user.id
    logout_user()
    # Delete all predictions for this user
    Prediction.query.filter_by(user_id=user_id).delete()
    # Delete the user itself
    User.query.filter_by(id=user_id).delete()
    db.session.commit()
    return jsonify({'success': True})


# ==========================================
# STATIC ASSET ROUTES
# ==========================================

@app.route("/media/<path:filename>")
def serve_media(filename):
    return send_from_directory(str(BASE_DIR / "front_end"), filename)


FLASK_ROUTES = {
    "login", "register", "logout", "dashboard", 
    "profile", "update_profile", "metrics", "history", "ppt",
    "about", "features"
}

@app.route("/<path:filename>")
def serve_frontend_file(filename):
    # Don't intercept known Flask routes
    top_level = filename.split("/")[0]
    if top_level in FLASK_ROUTES or top_level.startswith("api"):
        from flask import abort
        abort(404)
    file_path = BASE_DIR / "front_end" / filename
    if file_path.exists():
        return send_from_directory(str(BASE_DIR / "front_end"), filename)
    return {"error": "Not found"}, 404


# ==========================================
# RUN
# ==========================================

if __name__ == "__main__":
    port = int(os.getenv("PORT", 7860))
    print("=" * 60)
    print("  🐱 MewConnect - Cat Emotion Recognition System")
    print(f"  🌐 Starting at http://0.0.0.0:{port}")
    print("=" * 60)
    app.run(host='0.0.0.0', port=port)
