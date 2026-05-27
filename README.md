# 🐱 MeowMood
> Because your cat is trying to tell you something.

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-2.x-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-RandomForest-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![Groq Cloud](https://img.shields.io/badge/Groq-Llama_3.1-f3a536?style=for-the-badge)](https://groq.com)
[![Hugging Face Spaces](https://img.shields.io/badge/🤗%20Live%20Demo-MewMood-FF9D00?style=for-the-badge)](https://vibhor-choudhary95-mewmood.hf.space)

An AI-powered cat emotion recognition system that decodes both facial expressions and vocalizations — bridging the communication gap between cats and their humans. Built with a multimodal ML pipeline, a Groq-powered LLM advisory layer, and a premium glassmorphism web interface.

---

## 🌐 Live Demo

> 👉 https://vibhor-choudhary95-mewmood.hf.space
> 
> ⏱️ The Space may take 1–2 minutes to wake up on first visit (free tier cold start). Refresh once if it doesn't load immediately.

---

## 📖 What is MeowMood?

MeowMood is a full-stack, AI-powered web application that analyzes cat emotions through two independent machine learning pipelines — one for **facial expressions** (images) and one for **vocalizations** (audio). 

Upload a photo or sound clip of your cat, and MeowMood returns a data-driven prediction of their emotional state. In addition, the system integrates a Llama-3.1 powered GenAI layer (via Groq Cloud) that generates personalized behavior reports, analyzes historical mood trends to detect anomalies, and provides an interactive chatbot to consult on cat care.

---

## ✨ Features

- 🖼️ **Image Emotion Detection** — ResNet18 (PyTorch) analyzes cat facial expressions across 5 emotion classes: *Angry, Happy, Sad, Scared, Surprised*.
- 🔊 **Audio Emotion Detection** — Random Forest Classifier with Librosa feature extraction for 3 vocal emotion classes: *Angry, Happy, Scared*.
- 🧠 **LLM Emotion Advisor** — Automatically generates behavior insights and care suggestions below each prediction using Groq (`llama3-8b-8192`).
- 📈 **Trend Analysis & Anomalies** — Tracks prediction history over a 30-day window, flags mood spikes (current week count > 2x prior week average), and creates narrative progress summaries.
- 💬 **Interactive Chat Drawer** — Chat with a Cat Behaviorist Assistant powered by `llama-3.1-8b-instant` that references the cat's recent prediction history for hyper-personalized context.
- 🔐 **Secure Authentication** — User registration with email validation, bcrypt password hashing, and session management.
- 💻 **Premium Glassmorphism UI** — A modern, fully responsive dashboard built with clean HTML5/CSS3 containing custom animations, loading skeletons, and interactive charts.
- 🧪 **Automated E2E Integration Suite** — Includes fully automated Python smoke testing checking Flask session states, mock image predictions, audio predictions, stats, trends, and chatbot execution.

---

## 🎭 Emotion Classes

| Modality | Detectable Emotions |
|----------|-------------------|
| 🖼️ **Image (Facial)** | Angry · Happy · Sad · Scared · Surprised |
| 🔊 **Audio (Vocal)** | Angry · Happy · Scared |

---

## 🧠 ML Architecture

### Image Model
- **Architecture**: ResNet18 with transfer learning (ImageNet pre-trained base)
- **Framework**: PyTorch + Torchvision
- **Input**: Cat face images (JPG, PNG, GIF)
- **Model file**: `backend/trained_modelimages/image_model/model.pth`

### Audio Model
- **Architecture**: Random Forest Classifier
- **Feature Extraction**: Librosa — extracts 40 MFCCs, Chroma STFT, Mel-scaled Spectrogram, Spectral Contrast, and Tonnetz (193 features total)
- **Framework**: Scikit-learn + Joblib
- **Input**: Cat audio recordings (MP3, WAV)
- **Model files**: `audio_classifier.pkl`, `scaler.pkl`, `label_encoder.pkl`

---

## 🗂️ Project Structure

```
MeowMood/
│
├── app.py                              # Central Flask application server & API routes
├── setup.py                            # One-click environment setup script
├── requirements.txt                    # Python dependencies
├── README.md                           # Main documentation
├── .env.example                        # Configuration template for secrets
├── .gitignore                          # Exclusions configuration
│
├── backend/                             # Core pipeline & inference engines
│   ├── inference/
│   │   └── predictor.py                # PyTorch & RandomForest inference implementations
│   ├── genai/
│   │   ├── llm_client.py              # API client wrapper for Groq Cloud
│   │   ├── llm_advisor.py             # Feline behavior advisory generator
│   │   ├── trend_analyzer.py          # Weekly count aggregator & anomaly detector
│   │   └── chat_assistant.py          # System prompt constructor for history-aware chat
│   ├── brain/
│   │   └── scratch/
│   │       ├── test_e2e.py            # Complete end-to-end integration & API test script
│   │       ├── test_chat.py           # Chat flow unit tests
│   │       ├── test_trends.py         # Trend and anomaly unit tests
│   │       └── test_llm_flow.py       # DB schema & migration tests
│   ├── models_training/
│   │   ├── image_model.py             # Image model training script
│   │   └── audio_model.py             # Audio model training script
│   └── trained_modelimages/
│       ├── image_model/               # model.pth
│       └── audio_model/               # audio_classifier.pkl, scaler.pkl, label_encoder.pkl
│
├── database/
│   ├── database_logic.py              # SQLAlchemy DB Models (auto-migration on start)
│   └── cat_emotion.db                 # Local SQLite database file
│
├── front_end/                          # Premium glassmorphism UI files
│   ├── index.html                     # Marketing landing page
│   ├── login.html                     # Auth gateway
│   ├── dashboard.html                 # Main workroom with file upload & Chat drawer
│   ├── history.html                   # Prediction logger with collapsible AI reports
│   ├── metrics.html                   # Charting dashboards & trend analysis metrics
│   ├── profile.html                   # Account editor
│   ├── emotions/                      # Icon sets for emotions
│   └── frames/                        # Styled SVG frames
│
├── uploads/                           # Temporary file staging area
└── run_once_upload.py                  # Model weights publisher to Hugging Face Hub
```

---

## 🚀 Local Setup

Follow these steps to run the application locally on your machine.

### Prerequisites
- **Python**: Version 3.12+
- **Git**: Ensure Git is installed
- **Groq API Key**: Get a free API key from [console.groq.com](https://console.groq.com)

### 1. Clone the Repository
```bash
git clone https://github.com/Vibhor-choudhary/Mew-mood.git
cd Mew-mood
```

### 2. Configure Environment Variables
Copy the template `.env.example` file and create a `.env` in the root folder:
```bash
cp .env.example .env
```
Open `.env` and fill in your details:
```env
SECRET_KEY=generate-a-secure-random-string-here
LLM_API_KEY=gsk_your_groq_api_key_here
HF_REPO_ID=your-huggingface-username/your-model-repo
HF_TOKEN=your_huggingface_read_token_if_repo_is_private
```

### 3. Automatic Setup (Option A)
Run the setup script which builds the virtual environment and prepares directories:
```bash
python setup.py
```

### 4. Manual Setup (Option B)
If you prefer building manually:
```bash
# Create virtual environment
python -m venv .venv

# Activate venv
# On macOS/Linux:
source .venv/bin/activate
# On Windows:
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create temporary upload folder
mkdir uploads
```

### 5. Running the Application
Run the Flask server:
```bash
python app.py
```
Open your browser at **`http://localhost:7860`** (or the port indicated in terminal).

---

## 📡 API Reference

All API routes require user authentication via session cookie (except `/api/register` and `/api/login`).

| Method | Endpoint | Description | Payload Schema | Response Schema |
|:---|:---|:---|:---|:---|
| **POST** | `/api/register` | Register a new user | `{ "full_name": "Name", "email": "me@example.com", "password": "...", "confirm_password": "..." }` | `{ "success": true, "message": "...", "redirect": "/login" }` |
| **POST** | `/api/login` | Login and authenticate | `{ "email": "me@example.com", "password": "..." }` | `{ "success": true, "name": "...", "redirect": "/dashboard" }` |
| **GET** | `/api/logout` | Terminate session | None | `{ "success": true, "redirect": "/login" }` |
| **POST** | `/api/predict` | Predict cat emotion | Multipart: `file` (image/audio), `file_type` ("image" or "audio") | `{ "success": true, "emotion": "Happy", "confidence": 92, "filename": "...", "file_type": "...", "timestamp": "...", "ai_report": "..." }` |
| **GET** | `/api/history` | Fetch history logs | None | `[ { "timestamp": "...", "file_type": "...", "filename": "...", "emotion": "...", "confidence": 92, "ai_report": "..." } ]` |
| **GET** | `/api/stats` | Retrieve metrics summary | None | `{ "total_predictions": 12, "image_count": 8, "audio_count": 4, "unique_emotions": 3, "emotion_distribution": { "Happy": 6, ... } }` |
| **GET** | `/api/trends` | Fetch 30-day trend & LLM report | None | `{ "trend_data": [ { "week": "2026-W20", "emotion": "Happy", "count": 2 } ], "anomalies": [ { "emotion": "Scared", "current_week": "W20", "current_count": 4, "prior_average": 1.0 } ], "summary": "..." }` |
| **POST** | `/api/chat` | Send message to Chat Assistant | `{ "messages": [ { "role": "user", "content": "..." } ] }` | `{ "reply": "..." }` |
| **POST** | `/api/update_profile` | Update profile info | `{ "name": "...", "password": "..." }` | `{ "success": true, "message": "..." }` |
| **POST** | `/api/delete_account` | Permanently wipe account data | None | `{ "success": true }` |

---

## 🧪 End-to-End Tests

To confirm that the database, ML models, and LLM routes are behaving exactly as expected, a complete integration test script is provided in the codebase.

The E2E test will:
1. Identify if a local server is running, or spawn its own Flask subprocess.
2. Build mock Pillow image arrays and WAV PCM structures programmatically.
3. Perform registration, login, and predictions on both media files.
4. Execute checks on history, stats, trends, and the chatbot APIs, verifying JSON keys and schemas.
5. Cleanup mock data and delete the temporary user via `/api/delete_account`.

To execute:
```bash
.venv/bin/python backend/brain/scratch/test_e2e.py
```

---

## 💾 Model Weights on Hugging Face Hub

If you train a new model or wish to back up local weights to Hugging Face Hub:

1. Configure `HF_REPO_ID` and `HF_TOKEN` (with write access) in `.env`.
2. Run the deployment upload script:
   ```bash
   python run_once_upload.py
   ```
   This reads files from `backend/trained_modelimages/` and pushes them directly to the specified repository. On subsequent server startups, `app.py` automatically detects if any local weights are missing and pulls them down from the Hugging Face hub.

---

## ☁️ Deployment

### Deploying to Hugging Face Spaces

MeowMood runs natively on Hugging Face Spaces using Docker.

To push updates to the live Space:

```bash
# Add the Space as a git remote (first time only)
git remote add space https://huggingface.co/spaces/vibhor-choudhary95/MewMood

# Push your latest changes
git push space main
```

Set the following Environment Variables in your Space settings:
- `SECRET_KEY` — secure random session key
- `LLM_API_KEY` — Groq API key from console.groq.com
- `HF_REPO_ID` — Hugging Face model repo ID
- `HF_TOKEN` — HF read token (if model repo is private)

The Space will auto-rebuild on every push.

---

## 🐾

> Made for cat lovers, by cat lovers.  
> *MeowMood — because every meow means something.*

---
