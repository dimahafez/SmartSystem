from flask import Blueprint, request, jsonify, abort
from models.department import Department
from extensions import db

dept_bp = Blueprint('departments', __name__)

@dept_bp.route('/', methods=['GET', 'POST'])
def handle_departments():
    if request.method == 'GET':
        depts = Department.query.all()
        return jsonify([{'id': d.department_id, 'name': d.name, 'description': d.description} for d in depts])
    data = request.get_json() or {}
    if 'name' not in data:
        abort(400, 'Name is required')
    dept = Department(name=data['name'], description=data.get('description'))
    db.session.add(dept)
    db.session.commit()
    return jsonify({'id': dept.department_id}), 201

@dept_bp.route('/<int:id>', methods=['GET', 'PUT', 'DELETE'])
def handle_department(id):
    dept = Department.query.get_or_404(id)
    if request.method == 'GET':
        return jsonify({'id': dept.department_id, 'name': dept.name, 'description': dept.description})
    if request.method == 'PUT':
        data = request.get_json() or {}
        dept.name = data.get('name', dept.name)
        dept.description = data.get('description', dept.description)
        db.session.commit()
        return jsonify({'message': 'Updated'})
    db.session.delete(dept)
    db.session.commit()
    return jsonify({'message': 'Deleted'})