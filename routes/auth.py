# routes/auth.py
from flask import Blueprint, request, jsonify
from werkzeug.security import check_password_hash
from models.employee import Employee
from models.admin import Admin

auth_bp = Blueprint('auth', __name__)

@auth_bp.route('/login', methods=['POST'])
def login():
    data = request.get_json() or {}
    username = data.get('username')
    password = data.get('password')
    if not username or not password:
        return jsonify({'msg': 'Username and password required'}), 400

    # 1) حاول في جدول الموظفين
    emp = Employee.query.filter_by(username=username).first()
    if emp and check_password_hash(emp.pin_hash, password):
        return jsonify({'username': username, 'role': 'employee'})

    # 2) حاول في جدول الأدمن
    adm = Admin.query.filter_by(username=username).first()
    if adm and check_password_hash(adm.password_hash, password):
        return jsonify({'username': username, 'role': 'admin'})

    return jsonify({'msg': 'Invalid credentials'}), 401
