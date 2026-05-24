import os
import sys
from pathlib import Path

# Add project root to path (4 levels up from this file)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import unittest
from flask import Flask
from dotenv import load_dotenv

# Load env from root
load_dotenv(dotenv_path=Path(__file__).resolve().parents[3] / ".env")

from database.database_logic import db, init_db, Prediction, User
from backend.genai.llm_client import call_llm
from backend.genai.llm_advisor import generate_emotion_report

class TestLLMFlow(unittest.TestCase):
    def setUp(self):
        # Create a temporary Flask app and in-memory database for testing
        self.app = Flask(__name__)
        self.app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///:memory:"
        self.app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
        self.app.config["SECRET_KEY"] = "testsecret"
        
        # Initialize db
        init_db(self.app)
        self.app_context = self.app.app_context()
        self.app_context.push()
        
    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        
    def test_database_schema(self):
        """Test that Prediction model has the ai_report column and can store reports."""
        pred = Prediction(
            user_id=1,
            file_type="image",
            filename="cat.jpg",
            prediction_result="Happy",
            confidence=0.92,
            ai_report="Your cat is happy because it is getting treats."
        )
        db.session.add(pred)
        db.session.commit()
        
        saved = Prediction.query.first()
        self.assertIsNotNone(saved)
        self.assertEqual(saved.ai_report, "Your cat is happy because it is getting treats.")
        
    def test_migration_logic(self):
        """Test that init_db can handle an existing database schema without the column and add it."""
        # 1. Drop existing database and create a table *without* ai_report to simulate old DB
        db.drop_all()
        
        # Create prediction table manually without ai_report
        with db.engine.connect() as conn:
            conn.execute(db.text(
                "CREATE TABLE prediction ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "user_id INTEGER NOT NULL, "
                "file_type VARCHAR(10) NOT NULL, "
                "filename VARCHAR(255) NOT NULL, "
                "prediction_result VARCHAR(100) NOT NULL, "
                "confidence FLOAT, "
                "timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP"
                ");"
            ))
            conn.commit()
            
            # Check table info to verify ai_report doesn't exist
            result = conn.execute(db.text("PRAGMA table_info(prediction);"))
            columns = [row[1] for row in result.fetchall()]
            self.assertNotIn("ai_report", columns)
            
        # 2. Run init_db which should perform the migration
        init_db(self.app)
        
        # 3. Check table info to verify ai_report column was added
        with db.engine.connect() as conn:
            result = conn.execute(db.text("PRAGMA table_info(prediction);"))
            columns = [row[1] for row in result.fetchall()]
            self.assertIn("ai_report", columns)

    def test_llm_client_and_advisor_graceful_failure(self):
        """Test client and advisor handle missing key gracefully by raising errors."""
        # Temporarily clear key
        old_key = os.environ.get("LLM_API_KEY")
        if "LLM_API_KEY" in os.environ:
            del os.environ["LLM_API_KEY"]
            
        try:
            with self.assertRaises(ValueError):
                call_llm("test prompt")
            with self.assertRaises(RuntimeError):
                generate_emotion_report("Happy", 0.95, "image")
        finally:
            # Restore key
            if old_key:
                os.environ["LLM_API_KEY"] = old_key

    def test_llm_real_call(self):
        """Test calling the real LLM API if key is present."""
        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            print("\nSkipping real LLM API call test because LLM_API_KEY is not set.")
            return
            
        print("\nRunning real LLM API call test with LLM_API_KEY...")
        try:
            report = generate_emotion_report("Happy", 0.92, "image")
            print("Successfully generated report:")
            print("-" * 50)
            print(report)
            print("-" * 50)
            self.assertIsNotNone(report)
            self.assertGreater(len(report), 20)
        except Exception as e:
            self.fail(f"Real LLM API call failed: {e}")

if __name__ == "__main__":
    unittest.main()
