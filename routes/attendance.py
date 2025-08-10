from flask import Blueprint, request, jsonify, abort
from models.attendance_record import AttendanceRecord
from extensions import db
from datetime import datetime

attn_bp = Blueprint('attendance', __name__)

@attn_bp.route('/', methods=['GET', 'POST'])
def handle_records():
    if request.method == 'GET':
        records = AttendanceRecord.query.all()
        return jsonify([{
            'id': r.attendance_id, 'employee_id': r.employee_id,
            'date': r.date.isoformat(),
            'check_in': r.check_in_time and r.check_in_time.isoformat(),
            'check_out': r.check_out_time and r.check_out_time.isoformat(),
            'status': r.status }
        for r in records])
    data = request.get_json() or {}
    required = ['employee_id', 'date']
    if not all(k in data for k in required): abort(400, 'Missing fields')
    rec = AttendanceRecord(
        employee_id=data['employee_id'],
        date=datetime.fromisoformat(data['date']).date(),
        check_in_time=datetime.fromisoformat(data['check_in']) if data.get('check_in') else None,
        check_out_time=datetime.fromisoformat(data['check_out']) if data.get('check_out') else None,
        status=data.get('status', 'present'),
        notes=data.get('notes')
    )
    db.session.add(rec)
    db.session.commit()
    return jsonify({'id': rec.attendance_id}), 201

@attn_bp.route('/<int:id>', methods=['GET', 'PUT', 'DELETE'])
def handle_record(id):
    rec = AttendanceRecord.query.get_or_404(id)
    if request.method == 'GET':
        return jsonify({
            'id': rec.attendance_id, 'employee_id': rec.employee_id,
            'date': rec.date.isoformat(), 'status': rec.status
        })
    data = request.get_json() or {}
    if 'check_in' in data: rec.check_in_time = datetime.fromisoformat(data['check_in'])
    if 'check_out' in data: rec.check_out_time = datetime.fromisoformat(data['check_out'])
    if 'status' in data: rec.status = data['status']
    if 'notes' in data: rec.notes = data['notes']
    db.session.commit()
    return jsonify({'message': 'Updated'})

    db.session.delete(rec)
    db.session.commit()
    return jsonify({'message': 'Deleted'})