from flask import Blueprint, request, jsonify, abort
from werkzeug.security import generate_password_hash
from models.admin import Admin
from extensions import db

admin_bp = Blueprint('admins', __name__, url_prefix='/admins')


@admin_bp.route('/', methods=['GET', 'POST'])
def handle_admins():
    if request.method == 'GET':
        admins = Admin.query.all()
        return jsonify([
            {
                'id': a.admin_id,
                'username': a.username,
                'role': a.role,
                'is_active': a.is_active
            } for a in admins
        ])

    data = request.get_json() or {}
    required = ['username', 'password']
    if not all(k in data for k in required):
        abort(400, 'Missing required fields: username and password')

    # Check if username already exists
    if Admin.query.filter_by(username=data['username']).first():
        abort(409, 'Username already exists')

    adm = Admin(
        username=data['username'],
        password_hash=generate_password_hash(data['password']),
        full_name=data.get('full_name'),
        role=data.get('role', 'support')  # default role: support
    )
    db.session.add(adm)
    db.session.commit()
    return jsonify({'message': 'Admin created successfully', 'id': adm.admin_id}), 201


@admin_bp.route('/<int:id>', methods=['GET', 'PUT', 'DELETE'])
def handle_admin(id):
    adm = Admin.query.get_or_404(id)

    if request.method == 'GET':
        return jsonify({
            'id': adm.admin_id,
            'username': adm.username,
            'role': adm.role,
            'is_active': adm.is_active,
            'full_name': adm.full_name
        })

    elif request.method == 'PUT':
        data = request.get_json() or {}

        if 'password' in data:
            adm.password_hash = generate_password_hash(data['password'])
        if 'role' in data:
            adm.role = data['role']
        if 'is_active' in data:
            adm.is_active = data['is_active']
        if 'full_name' in data:
            adm.full_name = data['full_name']

        db.session.commit()
        return jsonify({'message': 'Admin updated successfully'})

    elif request.method == 'DELETE':
        db.session.delete(adm)
        db.session.commit()
        return jsonify({'message': 'Admin deleted successfully'})
