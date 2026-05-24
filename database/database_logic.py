
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=True, default='Cat Lover')
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    # Relationship to predictions
    predictions = db.relationship('Prediction', backref='author', lazy=True)

    @property
    def display_name(self):
        """Return user's name, or derive from email if not set."""
        if self.name and self.name != 'Cat Lover':
            return self.name
        return self.email.split('@')[0].capitalize()

    def __repr__(self):
        return f"User('{self.name}', '{self.email}')"

class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    file_type = db.Column(db.String(10), nullable=False) # 'image' or 'audio'
    filename = db.Column(db.String(255), nullable=False)
    prediction_result = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.Float, nullable=True) # Optional
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    ai_report = db.Column(db.Text, nullable=True) # Phase 2 - LLM explanation

    def __repr__(self):
        return f"Prediction('{self.filename}', '{self.prediction_result}')"

def init_db(app):
    if not hasattr(app, "extensions") or "sqlalchemy" not in app.extensions:
        db.init_app(app)
    with app.app_context():
        db.create_all()
        # Handle SQLite migration dynamically by checking if ai_report column exists
        try:
            with db.engine.connect() as conn:
                # Query table info using pragma_table_info
                result = conn.execute(db.text("PRAGMA table_info(prediction);"))
                columns = [row[1] for row in result.fetchall()]
                if 'ai_report' not in columns:
                    conn.execute(db.text("ALTER TABLE prediction ADD COLUMN ai_report TEXT;"))
                    conn.commit()
                    app.logger.info("Successfully added ai_report column to prediction table via migration.")
        except Exception as e:
            app.logger.warning(f"Could not perform SQLite migration for prediction table: {e}")

