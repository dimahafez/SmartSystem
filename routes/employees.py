from flask import Blueprint, request, jsonify, abort
from werkzeug.security import generate_password_hash
from models.employee import Employee
from extensions import db

emp_bp = Blueprint('employees', __name__)


@emp_bp.route('/', methods=['GET', 'POST'])
def handle_employees():
    if request.method == 'GET':
        emps = Employee.query.all()
        return jsonify([{
            'id': e.employee_id, 'username': e.username,
            'full_name': e.full_name, 'email': e.email,
            'department_id': e.department_id, 'is_active': e.is_active
        } for e in emps])
    data = request.get_json() or {}
    required = ['username', 'full_name', 'email', 'department_id', 'pin']
    if not all(k in data for k in required):
        abort(400, 'Missing fields')
    emp = Employee(
        username=data['username'],
        full_name=data['full_name'],
        email=data['email'],
        department_id=data['department_id'],
        pin_hash=generate_password_hash(data['pin'])
    )
    db.session.add(emp)
    db.session.commit()
    return jsonify({'id': emp.employee_id}), 201


@emp_bp.route('/<int:id>', methods=['GET', 'PUT', 'DELETE'])
def handle_employee(id):
    emp = Employee.query.get_or_404(id)
    if request.method == 'GET':
        return jsonify({
            'id': emp.employee_id, 'username': emp.username,
            'full_name': emp.full_name, 'email': emp.email,
            'department_id': emp.department_id, 'is_active': emp.is_active
        })
    data = request.get_json() or {}
    if 'full_name' in data: emp.full_name = data['full_name']
    if 'email' in data: emp.email = data['email']
    if 'department_id' in data: emp.department_id = data['department_id']
    if 'pin' in data: emp.pin_hash = generate_password_hash(data['pin'])
    if 'is_active' in data: emp.is_active = data['is_active']
    db.session.commit()
    return jsonify({'message': 'Updated'})

    db.session.delete(emp)
    db.session.commit()
    return jsonify({'message': 'Deleted'})