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
from backend.genai.trend_analyzer import analyze_trends

class TestTrends(unittest.TestCase):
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
            email="test@meowmood.com",
            password_hash="hashed_pw_placeholder",
            name="Test User"
        )
        db.session.add(self.user)
        db.session.commit()
        
    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.app_context.pop()
        
    def test_empty_predictions(self):
        """Test analyze_trends behavior when there are no predictions."""
        result = analyze_trends(self.user.id)
        self.assertEqual(result["trend_data"], [])
        self.assertEqual(result["anomalies"], [])
        self.assertIn("No prediction history found", result["summary"])
        
    def test_trend_grouping_and_anomaly_detection(self):
        """Test grouping by week and emotion, and anomaly detection logic."""
        # Seed predictions
        # Week 18 (2026-W18): 1 Happy, 1 Scared
        p1 = Prediction(user_id=self.user.id, file_type="image", filename="cat1.jpg", prediction_result="Happy", confidence=0.9, timestamp=datetime(2026, 5, 1, 10, 0))
        p2 = Prediction(user_id=self.user.id, file_type="image", filename="cat2.jpg", prediction_result="Scared", confidence=0.8, timestamp=datetime(2026, 5, 1, 11, 0))
        
        # Week 19 (2026-W19): 1 Happy, 1 Scared
        p3 = Prediction(user_id=self.user.id, file_type="image", filename="cat3.jpg", prediction_result="Happy", confidence=0.9, timestamp=datetime(2026, 5, 8, 10, 0))
        p4 = Prediction(user_id=self.user.id, file_type="image", filename="cat4.jpg", prediction_result="Scared", confidence=0.8, timestamp=datetime(2026, 5, 8, 11, 0))
        
        # Week 20 (2026-W20): 1 Happy, 3 Scared (anomaly for Scared: 3 > 2 * 1.0)
        p5 = Prediction(user_id=self.user.id, file_type="image", filename="cat5.jpg", prediction_result="Happy", confidence=0.9, timestamp=datetime(2026, 5, 15, 10, 0))
        p6 = Prediction(user_id=self.user.id, file_type="image", filename="cat6.jpg", prediction_result="Scared", confidence=0.8, timestamp=datetime(2026, 5, 15, 11, 0))
        p7 = Prediction(user_id=self.user.id, file_type="image", filename="cat7.jpg", prediction_result="Scared", confidence=0.85, timestamp=datetime(2026, 5, 15, 12, 0))
        p8 = Prediction(user_id=self.user.id, file_type="image", filename="cat8.jpg", prediction_result="Scared", confidence=0.75, timestamp=datetime(2026, 5, 15, 13, 0))
        
        db.session.add_all([p1, p2, p3, p4, p5, p6, p7, p8])
        db.session.commit()
        
        result = analyze_trends(self.user.id)
        
        # Verify output structure
        self.assertIn("trend_data", result)
        self.assertIn("anomalies", result)
        self.assertIn("summary", result)
        
        # Verify trend_data counts
        trend_data = result["trend_data"]
        # Expected trend_data shape: [{"week": "2026-W18", "emotion": "Happy", "count": 1}, ...]
        self.assertEqual(len(trend_data), 6) # 3 weeks * 2 emotions each
        
        # Map for assertions
        data_map = {(d["week"], d["emotion"]): d["count"] for d in trend_data}
        self.assertEqual(data_map[("2026-W18", "Happy")], 1)
        self.assertEqual(data_map[("2026-W18", "Scared")], 1)
        self.assertEqual(data_map[("2026-W19", "Happy")], 1)
        self.assertEqual(data_map[("2026-W19", "Scared")], 1)
        self.assertEqual(data_map[("2026-W20", "Happy")], 1)
        self.assertEqual(data_map[("2026-W20", "Scared")], 3)
        
        # Verify anomalies
        anomalies = result["anomalies"]
        self.assertEqual(len(anomalies), 1)
        self.assertEqual(anomalies[0]["emotion"], "Scared")
        self.assertEqual(anomalies[0]["current_week"], "2026-W20")
        self.assertEqual(anomalies[0]["current_count"], 3)
        self.assertEqual(anomalies[0]["prior_average"], 1.0)
        
    def test_llm_integration(self):
        """Test that LLM summary is generated if API key is present."""
        api_key = os.environ.get("LLM_API_KEY")
        if not api_key:
            print("\nSkipping real LLM call in test_llm_integration because LLM_API_KEY is not set.")
            return
            
        # Seed minimal predictions for current week and prior week
        p1 = Prediction(user_id=self.user.id, file_type="image", filename="cat1.jpg", prediction_result="Sad", confidence=0.9, timestamp=datetime(2026, 5, 8, 10, 0))
        p2 = Prediction(user_id=self.user.id, file_type="image", filename="cat2.jpg", prediction_result="Sad", confidence=0.8, timestamp=datetime(2026, 5, 15, 10, 0))
        
        db.session.add_all([p1, p2])
        db.session.commit()
        
        result = analyze_trends(self.user.id)
        self.assertIsNotNone(result["summary"])
        print("\nGenerated AI Trend Narrative:")
        print("-" * 50)
        print(result["summary"])
        print("-" * 50)
        self.assertGreater(len(result["summary"]), 20)

if __name__ == "__main__":
    unittest.main()
