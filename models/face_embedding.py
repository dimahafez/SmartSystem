from datetime import datetime
from extensions import db

class FaceEmbedding(db.Model):
    __tablename__ = 'face_embeddings'
    embedding_id = db.Column(db.Integer, primary_key=True)
    employee_id = db.Column(db.Integer, db.ForeignKey('employees.employee_id'), nullable=False)
    embedding = db.Column(db.LargeBinary, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    employee = db.relationship('Employee', backref='face_embeddings')