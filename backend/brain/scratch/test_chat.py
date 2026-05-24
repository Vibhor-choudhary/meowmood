import os
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path (4 levels up from this file)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import unittest
from flask import Flask
from dotenv import load_dotenv

# Load env from root
load_dotenv(dotenv_path=Path(__file__).resolve().parents[3] / ".env")

from database.database_logic import db, init_db, Prediction, User
from backend.genai.chat_assistant import chat_with_context

class TestChat(unittest.TestCase):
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
        
        # Create a test user
        self.user = User(
            email="test_chat@meowmood.com",
            password_hash="hashed_pw_placeholder",
            name="Chat Test User"
        )
        db.session.add(self.user)
        db.session.commit()
        
    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        
    def test_chat_without_history(self):
        """Test chat_with_context with no prediction history."""
        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            print("\nSkipping live LLM test because LLM_API_KEY is not set.")
            return
            
        messages = [{"role": "user", "content": "How do I make my cat happy?"}]
        reply = chat_with_context(self.user.id, messages)
        self.assertIsNotNone(reply)
        self.assertGreater(len(reply), 20)
        
    def test_chat_with_history(self):
        """Test chat_with_context with seeded predictions."""
        # Seed predictions
        for i in range(5):
            p = Prediction(
                user_id=self.user.id,
                file_type="image",
                filename=f"cat_{i}.jpg",
                prediction_result="Happy",
                confidence=0.9,
                timestamp=datetime.utcnow()
            )
            db.session.add(p)
        for i in range(2):
            p = Prediction(
                user_id=self.user.id,
                file_type="audio",
                filename=f"cat_sound_{i}.wav",
                prediction_result="Scared",
                confidence=0.85,
                timestamp=datetime.utcnow()
            )
            db.session.add(p)
        db.session.commit()
        
        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            print("\nSkipping live LLM test because LLM_API_KEY is not set.")
            return
            
        messages = [
            {"role": "user", "content": "My cat seems nervous today. Any ideas?"}
        ]
        reply = chat_with_context(self.user.id, messages)
        self.assertIsNotNone(reply)
        self.assertGreater(len(reply), 20)
        print("\nGenerated Chat Reply:")
        print("-" * 50)
        print(reply)
        print("-" * 50)
        
    def test_graceful_failure(self):
        """Verify chat_with_context fails gracefully by raising RuntimeError on bad/missing API key."""
        old_key = os.environ.get("LLM_API_KEY")
        if "LLM_API_KEY" in os.environ:
            del os.environ["LLM_API_KEY"]
            
        try:
            messages = [{"role": "user", "content": "Hello"}]
            with self.assertRaises(RuntimeError):
                chat_with_context(self.user.id, messages)
        finally:
            if old_key:
                os.environ["LLM_API_KEY"] = old_key

if __name__ == "__main__":
    unittest.main()
