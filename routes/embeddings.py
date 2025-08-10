from flask import Blueprint, request, jsonify, abort
from models.face_embedding import FaceEmbedding
from extensions import db
from datetime import datetime

emb_bp = Blueprint('embeddings', __name__)

@emb_bp.route('/', methods=['GET', 'POST'])
def handle_embeddings():
    if request.method == 'GET':
        embs = FaceEmbedding.query.all()
        return jsonify([{
            'id': e.embedding_id,
            'employee_id': e.employee_id,
            'created_at': e.created_at.isoformat()
        } for e in embs])
    data = request.get_json() or {}
    required = ['employee_id', 'embedding']  # embedding: base64 or binary handled client-side
    if not all(k in data for k in required):
        abort(400, 'Missing fields')
    # Assume embedding is sent as base64 string, decode to bytes
    import base64
    emb_bytes = base64.b64decode(data['embedding'])
    emb = FaceEmbedding(
        employee_id=data['employee_id'],
        embedding=emb_bytes
    )
    db.session.add(emb)
    db.session.commit()
    return jsonify({'id': emb.embedding_id}), 201

@emb_bp.route('/<int:id>', methods=['GET', 'PUT', 'DELETE'])
def handle_embedding(id):
    emb = FaceEmbedding.query.get_or_404(id)
    if request.method == 'GET':
        return jsonify({
            'id': emb.embedding_id,
            'employee_id': emb.employee_id,
            'created_at': emb.created_at.isoformat()
        })
    data = request.get_json() or {}
    if 'employee_id' in data:
        emb.employee_id = data['employee_id']
    if 'embedding' in data:
        import base64
        emb.embedding = base64.b64decode(data['embedding'])
    db.session.commit()
    return jsonify({'message': 'Updated'})

    db.session.delete(emb)
    db.session.commit()
    return jsonify({'message': 'Deleted'})