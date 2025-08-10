from datetime import datetime
from extensions import db

class AttendanceRecord(db.Model):
    __tablename__ = 'attendance_records'
    attendance_id = db.Column(db.BigInteger, primary_key=True)
    employee_id = db.Column(db.Integer, db.ForeignKey('employees.employee_id'), nullable=False)
    date = db.Column(db.Date, nullable=False)
    check_in_time = db.Column(db.DateTime)
    check_out_time = db.Column(db.DateTime)
    status = db.Column(
        db.Enum('present','absent','late'),
        default='present'
    )
    notes = db.Column(db.String(255))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )

    __table_args__ = (
        db.UniqueConstraint('employee_id', 'date', name='uk_emp_date'),
    )

    employee = db.relationship('Employee', backref='attendance_records')