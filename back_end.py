import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from datetime import datetime, date, timedelta, time as dt_time, timezone
from flask import (
    Flask, request, jsonify, send_file,
    render_template, make_response
)
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import Enum as SQLAEnum, func
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime, date, timedelta
import enum, io, csv, json, base64, pickle
from flask import make_response

import torch
import numpy as np
from PIL import Image
from torchvision import transforms
import faiss
from facenet_pytorch import InceptionResnetV1


from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas as pdf_canvas


from flask_jwt_extended import (
    JWTManager, create_access_token, decode_token,
    jwt_required, get_jwt, get_jwt_identity, set_access_cookies
)
from functools import wraps

app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.getenv('SECRET_KEY', 'supersecret')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URI', 'mysql+pymysql://root@localhost/attendance_system')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

app.config['JWT_SECRET_KEY'] = os.getenv('JWT_SECRET_KEY', 'super_jwt_secret')
app.config['JWT_ACCESS_TOKEN_EXPIRES'] = timedelta(hours=8)

app.config['JWT_TOKEN_LOCATION'] = ['cookies']
app.config['JWT_COOKIE_SECURE'] = False
app.config['JWT_ACCESS_COOKIE_NAME'] = 'access_token_cookie'
app.config['JWT_COOKIE_CSRF_PROTECT'] = False
jwt = JWTManager(app)


db = SQLAlchemy(app)

INDEX_PATH = 'face_index.faiss'
IDS_PATH = 'face_ids.pkl'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


if os.path.exists(INDEX_PATH) and os.path.exists(IDS_PATH):
    index = faiss.read_index(INDEX_PATH)
    with open(IDS_PATH, 'rb') as f:
        face_ids = pickle.load(f)
else:
    index = None
    face_ids = []

class RoleEnum(enum.Enum):
    superadmin = 'superadmin'
    manager    = 'manager'
    support    = 'support'

class Admin(db.Model):
    __tablename__ = 'admins'
    admin_id      = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    role          = db.Column(SQLAEnum(RoleEnum), nullable=False, default=RoleEnum.support)
    is_active     = db.Column(db.Boolean, default=True)

class Department(db.Model):
    __tablename__ = 'departments'
    department_id = db.Column(db.Integer, primary_key=True)
    name          = db.Column(db.String(100), unique=True, nullable=False)
    description   = db.Column(db.Text)

class Employee(db.Model):
    __tablename__ = 'employees'
    employee_id   = db.Column(db.Integer, primary_key=True)
    username      = db.Column(db.String(50), unique=True, nullable=False)
    full_name     = db.Column(db.String(150), nullable=False)
    email         = db.Column(db.String(150), unique=True, nullable=False)
    department_id = db.Column(db.Integer, db.ForeignKey('departments.department_id'), nullable=False)
    pin_hash      = db.Column(db.String(128), nullable=False)
    is_active     = db.Column(db.Boolean, default=True)
    department    = db.relationship('Department')

class AttendanceRecord(db.Model):
    __tablename__ = 'attendance_records'
    attendance_id  = db.Column(db.BigInteger, primary_key=True)
    employee_id    = db.Column(db.Integer, db.ForeignKey('employees.employee_id'), nullable=False)
    date           = db.Column(db.Date, nullable=False)
    check_in_time  = db.Column(db.DateTime)
    check_out_time = db.Column(db.DateTime)
    status         = db.Column(SQLAEnum('present','absent','late', name='status_enum'), default='present')
    notes          = db.Column(db.String(255))
    employee       = db.relationship('Employee')

class FaceEmbedding(db.Model):
    __tablename__ = 'face_embeddings'
    embedding_id = db.Column(db.Integer, primary_key=True)
    employee_id  = db.Column(db.Integer, db.ForeignKey('employees.employee_id'), nullable=False)
    embedding    = db.Column(db.LargeBinary, nullable=False)
    created_at   = db.Column(db.DateTime, default=datetime.utcnow)
    employee     = db.relationship('Employee')


with app.app_context():
    db.create_all()



def save_faiss():
    faiss.write_index(index, INDEX_PATH)
    with open(IDS_PATH, 'wb') as f:
        pickle.dump(face_ids, f)


def add_face_embeddings(emp_id, file_list):
    global index, face_ids
    embs = []
    for file in file_list:
        img = Image.open(file.stream).convert('RGB')
        t   = transform(img).to(device).unsqueeze(0)
        with torch.no_grad():
            emb = model(t).squeeze().cpu().numpy().astype('float32')
        emb /= np.linalg.norm(emb)
        embs.append(emb)
    avg = np.mean(embs, axis=0).astype('float32')
    if index is None:
        index = faiss.IndexFlatL2(avg.shape[0])
    index.add(avg.reshape(1, -1))
    face_ids.append(emp_id)
    fe = FaceEmbedding(employee_id=emp_id, embedding=avg.tobytes())
    db.session.add(fe)
    db.session.commit()
    save_faiss()


def record_attendance(emp_id, check_in=True):
    today = date.today()
    rec = AttendanceRecord.query.filter_by(employee_id=emp_id, date=today).first()
    print(f"date time = {datetime.now().time()}")
    if not rec:
        print(f"date time = {datetime.now().time()}")
        if datetime.now().time() > dt_time(8, 5, 0) :
            print(f"date time datetime = {datetime.now().time()}")
            rec = AttendanceRecord(employee_id=emp_id, date=today,status = 'late')
        else:
            rec = AttendanceRecord(employee_id=emp_id, date=today)
        print(f"rec = {rec.status}")
        db.session.add(rec)
    if check_in:
        if rec.check_in_time is None:
            rec.check_in_time = datetime.utcnow()
            if datetime.now().time() > dt_time(8, 5, 0):
                rec.status = 'late'

    else:
        if rec.check_out_time is None:
            rec.check_out_time = datetime.utcnow()
    db.session.commit()
    return rec


def get_current_admin():

    auth = request.headers.get('Authorization')
    if not auth:
        return None
    if auth.startswith('Bearer '):
        token = auth.split(' ',1)[1].strip()
        try:
            decoded = decode_token(token)
            role = decoded.get('role')

            if role in [r.value for r in RoleEnum]:
                admin_id = decoded.get('sub') or decoded.get('identity')
                if not admin_id:
                    return None
                admin = Admin.query.get(int(admin_id))
                if not admin or not admin.is_active:
                    return None
                return admin
            return None
        except Exception:
            return None
    if not auth or not auth.startswith('Basic '):
        return None
    token = auth.split(' ',1)[1]
    try:
        user, pwd = base64.b64decode(token).decode().split(':',1)
    except:
        return None
    admin = Admin.query.filter_by(username=user).first()
    if not admin or not admin.is_active:
        return None
    if check_password_hash(admin.password_hash, pwd):
        return admin
    return None


def role_required(*roles):
    def wrapper(fn):
        @wraps(fn)
        @jwt_required()
        def decorated(*args, **kwargs):
            claims = get_jwt()
            role = claims.get('role')
            if role not in roles:
                return jsonify(error='Forbidden - insufficient role'), 403
            return fn(*args, **kwargs)
        return decorated
    return wrapper


@app.route('/login')
def login_page():
    return render_template('login.html')

@app.route('/')
def home_page():
    return render_template('login.html')


@app.route('/auth/login', methods=['POST'])
def auth_login():
    data = request.get_json(force=True) or {}
    username = data.get('username')
    password = data.get('password')
    pin = data.get('pin')
    if not username:
        return jsonify(error='Missing username'), 400


    admin = Admin.query.filter_by(username=username).first()
    if admin and admin.is_active:
        if not password or not check_password_hash(admin.password_hash, password):
            return jsonify(error='Invalid credentials'), 401
        role = admin.role.value
        access_token = create_access_token(identity=str(admin.admin_id), additional_claims={'role': role})
        resp = make_response(jsonify({
            'message': 'Login successful',
            'role': 'admin',
            'admin_id': admin.admin_id
        }))
        set_access_cookies(resp, access_token)
        return resp


    print(username)
    emp = Employee.query.filter_by(username=username).first()
    print(f"emp : {emp}")
    if emp and emp.is_active:
        if not pin or not check_password_hash(emp.pin_hash, str(pin)):
            return jsonify(error='Invalid credentials'), 401
        role = 'employee'
        access_token = create_access_token(identity=str(emp.employee_id), additional_claims={'role': role})
        resp = make_response(jsonify({
            'message': 'Login successful',
            'role': 'employee',
            'employee_id': emp.employee_id
        }))
        set_access_cookies(resp, access_token)
        return resp
    print("no emp!")
    return jsonify(error='Invalid credentials'), 401


@app.route('/admin/admins', methods=['POST'])
@role_required('superadmin')
def create_admin():
    data = request.get_json(force=True) or {}
    for k in ('username','password','role'):
        if not data.get(k):
            return jsonify(error=f"Missing {k}"), 400
    if data['role'] not in [r.value for r in RoleEnum]:
        return jsonify(error='Invalid role'), 400
    if Admin.query.filter_by(username=data['username']).first():
        return jsonify(error='Username exists'), 409
    hash_pw = generate_password_hash(data['password'])
    adm = Admin(username=data['username'], password_hash=hash_pw, role=RoleEnum(data['role']))
    db.session.add(adm)
    db.session.commit()
    return jsonify(message='Admin created', admin_id=adm.admin_id)


@app.route('/admin/employees', methods=['GET','POST'])
@role_required('superadmin','manager','support')
def manage_employees():
    if request.method == 'POST':
        data = request.form.to_dict() or request.json or {}
        for f in ('username','full_name','email','department_id','pin'):
            if not data.get(f):
                return jsonify(error=f"Missing {f}"), 400
        if not Department.query.get(int(data['department_id'])):
            return jsonify(error='Dept not found'), 404
        if Employee.query.filter_by(username=data['username']).first():
            return jsonify(error='Username exists'), 409
        if Employee.query.filter_by(email=data['email']).first():
            return jsonify(error='Email exists'), 409
        emp = Employee(
            username=data['username'], full_name=data['full_name'],
            email=data['email'], department_id=int(data['department_id']),
            pin_hash=generate_password_hash(data['pin'])
        )
        db.session.add(emp)
        db.session.commit()
        files = request.files.getlist('face_image')
        if files:
            add_face_embeddings(emp.employee_id, files)
        return jsonify(message='Employee added', employee_id=emp.employee_id)

    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    q = Employee.query
    if request.args.get('status') == 'active':
        q = q.filter_by(is_active=True)
    if request.args.get('status') == 'inactive':
        q = q.filter_by(is_active=False)
    if request.args.get('department_id'):
        q = q.filter_by(department_id=int(request.args['department_id']))
    if request.args.get('name'):
        q = q.filter(Employee.full_name.contains(request.args['name']))
    pag = q.paginate(page=page, per_page=per_page, error_out=False)
    return jsonify(
        employees=[{
            'employee_id': e.employee_id,
            'full_name': e.full_name,
            'email': e.email,
            'department': e.department.name
        } for e in pag.items], total=pag.total, pages=pag.pages
    )


@app.route('/admin/departments', methods=['GET','POST'])
@role_required('superadmin','manager','support')
def manage_departments():
    if request.method == 'POST':
        data = request.get_json(force=True) or {}
        if not data.get('name'):
            return jsonify(error='Missing name'), 400
        if Department.query.filter_by(name=data['name']).first():
            return jsonify(error='Exists'), 409
        d = Department(name=data['name'], description=data.get('description'))
        db.session.add(d)
        db.session.commit()
        return jsonify(message='Department added', department_id=d.department_id)
    return jsonify([{'department_id': d.department_id, 'name': d.name} for d in Department.query.all()])


@app.route('/admin/attendance-report', methods=['GET'])
@role_required('superadmin','manager','support')
def attendance_report():
    start = request.args.get('start')
    end = request.args.get('end')
    dept = request.args.get('department_id', type=int)
    status = request.args.get('status')
    fmt = request.args.get('format')
    q = AttendanceRecord.query.join(Employee)
    if start: q = q.filter(AttendanceRecord.date >= start)
    if end:   q = q.filter(AttendanceRecord.date <= end)
    if dept:  q = q.filter(Employee.department_id == dept)
    if status in ('present','absent','late'): q = q.filter(AttendanceRecord.status == status)
    recs = q.all()
    if fmt == 'csv':
        sio = io.StringIO(); cw = csv.writer(sio)
        cw.writerow(['Name','Date','In','Out','Status'])
        for r in recs: cw.writerow([r.employee.full_name, r.date, r.check_in_time, r.check_out_time, r.status])
        buf = io.BytesIO(sio.getvalue().encode())
        return send_file(buf, mimetype='text/csv', as_attachment=True, attachment_filename='report.csv')
    if fmt == 'pdf':
        buf = io.BytesIO(); c = pdf_canvas.Canvas(buf, pagesize=letter); y=750
        c.drawString(50,800,'Attendance Report')
        for r in recs:
            c.drawString(50,y,f"{r.employee.full_name} | {r.date} | {r.check_in_time} | {r.check_out_time} | {r.status}")
            y -=15
            if y<50: c.showPage(); y=750
        c.save(); buf.seek(0)
        return send_file(buf, mimetype='application/pdf', as_attachment=True, download_name='report.pdf')
    return jsonify([{
        'employee': r.employee.full_name,
        'date': str(r.date),
        'check_in': str(r.check_in_time),
        'check_out': str(r.check_out_time),
        'status': r.status
    } for r in recs])


@app.route('/admin/alerts', methods=['GET'])
@role_required('superadmin','manager','support')
def admin_alerts():

    return jsonify([
        {'type':'unrecognized_face','time':datetime.utcnow().isoformat()},
        {'type':'late_checkin','employee_id':2,'time':datetime.utcnow().isoformat()}
    ])

@app.route('/login/pin', methods=['POST'])
def login_pin():
    data = request.get_json(force=True) or {}
    user = data.get('username','').strip(); pin = str(data.get('pin','')).strip()
    if not user or not pin: return jsonify(error='Missing'), 400
    emp = Employee.query.filter_by(username=user).first()
    if not emp or not emp.is_active or not check_password_hash(emp.pin_hash, pin):
        return jsonify(error='Invalid'), 401
    co = request.args.get('checkout','').lower() == 'true'
    rec = record_attendance(emp.employee_id, check_in=not co)
    key = 'check_out_time' if co else 'check_in_time'

    access_token = create_access_token(identity=str(emp.employee_id), additional_claims={'role': 'employee'})
    resp = make_response(jsonify({
        'message': 'Login successful',
        'role': 'employee',
        'employee_id': emp.employee_id
    }))

    set_access_cookies(resp, access_token)
    return resp


@app.route('/login/face', methods=['POST'])
def login_face():
    file = request.files.get('image')
    if not file: return jsonify(error='No image'), 400
    img = Image.open(file.stream).convert('RGB')
    t = transform(img).to(device).unsqueeze(0)
    with torch.no_grad(): emb = model(t).squeeze().cpu().numpy().astype('float32')
    emb /= np.linalg.norm(emb)
    if not face_ids: return jsonify(error='DB empty'), 500
    d,i = index.search(emb.reshape(1,-1), 3)
    c = [face_ids[x] for x in i[0]]
    emp_id = max(set(c), key=c.count); dist = d[0][c.index(emp_id)]
    print(f"emp_id {emp_id}")
    if dist>0.8: return jsonify(error='No match'),404
    print(f"emp_id2 {emp_id}")

    print(f"emp_id3 {emp_id}")
    emp = Employee.query.get(emp_id)
    print(f"emp {emp}")
    if not emp : return jsonify(error='Unauthorized'),403
    co = request.args.get('checkout','').lower() == 'true'
    rec = record_attendance(emp_id, check_in=not co)
    key = 'check_out_time' if co else 'check_in_time'
    access_token = create_access_token(identity=str(emp.employee_id), additional_claims={'role': 'employee'})
    resp = make_response(jsonify({
        'message': 'Login successful',
        'role': 'employee',
        'employee_id': emp_id
    }))
    set_access_cookies(resp, access_token)
    return resp

@app.route('/employee/<int:emp_id>/add_face', methods=['POST'])
@jwt_required()
def add_face(emp_id):
    file = request.files.get('image')
    if not file:
        return jsonify(error='No image uploaded'), 400

    emp = Employee.query.get(emp_id)
    if not emp:
        return jsonify(error='Employee not found'), 404

    img = Image.open(file.stream).convert('RGB')
    t = transform(img).to(device).unsqueeze(0)
    with torch.no_grad():
        emb = model(t).squeeze().cpu().numpy().astype('float32')
    emb /= np.linalg.norm(emb)

    index.add(emb.reshape(1, -1))
    face_ids.append(emp_id)



    return jsonify({
        'message': 'Face image added successfully',
        'employee_id': emp_id
    }), 201


@app.route("/auth/change-password", methods=["POST"])
@jwt_required()
def change_password():
    user_id = get_jwt_identity()
    data = request.get_json()
    print(f"data{data}")
    current_password = data.get("old_password")
    new_password = data.get("new_password")
    print(f"current_password {current_password}")
    print(f"new_password {new_password}")

    if not current_password or not new_password :
        return jsonify({"error": "All fields are required"}), 400


    user = Employee.query.get(user_id)
    if not user:
        return jsonify({"error": "User not found"}), 404

    if not check_password_hash(user.pin_hash, current_password):
        return jsonify({"error": "Current password is incorrect"}), 400

    user.password = generate_password_hash(new_password)
    db.session.commit()

    return jsonify({"message": "Password changed successfully"}), 200

@app.route("/profile/update", methods=["POST"])
@jwt_required()
def update_profile():
    user_id = get_jwt_identity()
    data = request.get_json()

    full_name = data.get("full_name")
    email = data.get("email")

    if not full_name or not email:
        return jsonify({"error": "Full name and email are required"}), 400

    user = Employee.query.get(user_id)
    if not user:
        return jsonify({"error": "User not found"}), 404


    existing_user = Employee.query.filter(Employee.email == email, Employee.employee_id != user_id).first()
    if existing_user:
        return jsonify({"error": "Email is already in use"}), 400


    user.full_name = full_name
    user.email = email
    db.session.commit()

    return jsonify({
        "message": "Profile updated successfully",
        "user": {
            "id": user.employee_id,
            "full_name": user.full_name,
            "email": user.email
        }
    }), 200

@app.route('/me', methods=['GET'])
@jwt_required()
def get_profile():
    identity = get_jwt_identity()
    claims = get_jwt()
    role = claims.get('role')
    if role == 'employee':
        emp = Employee.query.get(int(identity))
        if not emp: return jsonify(error='Not found'),404
        return jsonify(employee_id=emp.employee_id, username=emp.username, full_name=emp.full_name, email=emp.email, department=emp.department.name)
    if role in [r.value for r in RoleEnum]:
        admin = Admin.query.get(int(identity))
        if not admin: return jsonify(error='Not found'),404
        return jsonify(admin_id=admin.admin_id, username=admin.username, role=admin.role.value)
    return jsonify(error='Invalid token'),401

from datetime import datetime, timedelta, date, time

def employee_stats(emp_id):
    today = date.today()

    record_today = (
        db.session.query(AttendanceRecord)
        .filter(AttendanceRecord.employee_id == emp_id)
        .filter(func.date(AttendanceRecord.date) == today)
        .first()
    )

    # عدد ساعات اليوم
    hours_today = 0
    if record_today:
        ci_raw = record_today.check_in_time
        co_raw = record_today.check_out_time

        # قائمة القيم غير الصالحة
        invalid_times = [None, '', '0000-00-00 00:00:00']

        if ci_raw not in invalid_times and co_raw not in invalid_times:
            # تحويل النصوص إلى datetime
            if isinstance(ci_raw, str):
                try:
                    ci = datetime.strptime(ci_raw, "%H:%M:%S")
                except ValueError:
                    ci = None
            else:
                ci = ci_raw

            if isinstance(co_raw, str):
                try:
                    co = datetime.strptime(co_raw, "%H:%M:%S")
                except ValueError:
                    co = None
            else:
                co = co_raw

            if ci and co:
                delta = co - ci
                hours_today = round(delta.total_seconds() / 3600, 2)

    # العد للمتأخرين
    late_count = (
        db.session.query(func.count())
        .filter(AttendanceRecord.employee_id == emp_id)
        .filter(AttendanceRecord.status == 'late')
        .scalar()
    )

    # العد للغياب
    absence_count = (
        db.session.query(func.count())
        .filter(AttendanceRecord.employee_id == emp_id)
        .filter(AttendanceRecord.status == 'absent')
        .scalar()
    )
    persent_count = (
        db.session.query(func.count())
        .filter(AttendanceRecord.employee_id == emp_id)
        .filter(AttendanceRecord.status == 'persent')
        .scalar()
    )

    result = {
        "hours_today": hours_today,
        "late_count": late_count,
        "absence_count": absence_count,
        "persent_count":persent_count
    }

    return json.dumps(result)

@app.route('/dashboard/employee', methods=['GET'])
@role_required('employee','superadmin','manager','support')
def page_employee():

    print("inside /dashboard/employee")
    identity = get_jwt_identity()
    claims = get_jwt()
    emp_id = request.args.get('employee_id', type=int) or int(identity)
    emp = Employee.query.get(emp_id)
    if not emp: return 'Employee not found', 404
    stats = json.loads(employee_stats(emp_id))
    print(stats['hours_today'], stats['late_count'], stats['absence_count'],stats['persent_count'])
    today = date.today()
    rec = AttendanceRecord.query.filter_by(employee_id=emp_id, date=today).order_by(AttendanceRecord.attendance_id.desc()).first()
    if not rec or rec.check_out_time is not None:
        action='Check In'
    else:
        action='Check Out'
    current_date = today.isoformat()
    current_time = datetime.now().strftime('%H:%M')
    recent_time = ''
    if rec:
        last_ts = rec.check_out_time or rec.check_in_time
        print(last_ts)
        recent_time = last_ts.strftime('%H:%M')


    q = AttendanceRecord.query.filter_by(employee_id=emp_id).order_by(AttendanceRecord.date.desc(),
                                                                      AttendanceRecord.attendance_id.desc()).limit(14)
    raw_recs = q.all()

    attendance_records = []
    for r in raw_recs:

        date_str = r.date.isoformat() if isinstance(r.date, date) else str(r.date)
        print(f"date_str {date_str}")
        print(f"check_in_time {r.check_in_time}")
        print(f"check_out_time {r.check_out_time}")

        if r.check_in_time == "0000-00-00 00:00:00":
            r.check_in_time=None
        if r.check_out_time == "0000-00-00 00:00:00":
            r.check_out_time=None
        ci = r.check_in_time.strftime('%Y-%m-%d %H:%M') if r.check_in_time else None
        print(ci)

        co = r.check_out_time.strftime('%Y-%m-%d %H:%M') if r.check_out_time else None
        print(co)
        attendance_records.append({
            'date': date_str,
            'check_in_time': ci,
            'check_out_time': co,
            'status': r.status
        })
    print('found attendance records:', len(attendance_records))


    rendered = render_template('employee_dashboard.html',
                               employee_id=emp.employee_id,
                               username=emp.username,
                               full_name=emp.full_name,
                               current_date=current_date,
                               current_time=current_time,
                               status='On Time' if stats['late_count'] == 0 else 'Late',
                               check_action=action,
                               hours_today=stats['hours_today'],
                               late_count=stats['late_count'],
                               absence_count=stats['absence_count'],
                               recent_time=recent_time,
                               attendance_records=attendance_records
                               )
    resp = make_response(rendered)
    resp.headers['Cache-Control'] = 'no-store,no-cache,must-revalidate,max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    return resp

@app.route('/dashboard/admin')
@role_required('superadmin','manager','support')
def page_admin():
    total = Employee.query.count()
    today = date.today()
    present = AttendanceRecord.query.filter_by(date=today).count()
    pct = round(present/total*100,1) if total else 0
    pending = AttendanceRecord.query.filter_by(date=today,status='late').count()
    return render_template('admin_dashboard.html', total_employees=total, attendance_pct=pct, pending_approvals=pending)

@app.route('/attendance/check', methods=['POST'])
@jwt_required()
def attendance_check():
    """Toggle check in / check out for the current employee (uses JWT identity stored in cookie)."""
    try:
        identity = get_jwt_identity()
        if identity is None:
            return jsonify(error='Unauthorized'), 401
        emp_id = int(identity)
    except Exception:
        return jsonify(error='Invalid identity'), 400

    today = date.today()
    rec = AttendanceRecord.query.filter_by(employee_id=emp_id, date=today).order_by(AttendanceRecord.attendance_id.desc()).first()


    if not rec or rec.check_in_time is None:
        rec = record_attendance(emp_id, check_in=True)
        action = 'check_in'

    elif rec.check_out_time is None:
        rec = record_attendance(emp_id, check_in=False)
        action = 'check_out'
    else:

        return jsonify(error='Already checked out for today', action='none'), 400


    ci = rec.check_in_time.isoformat() if rec.check_in_time else None
    co = rec.check_out_time.isoformat() if rec.check_out_time else None


    stats = json.loads(employee_stats(emp_id))

    return jsonify({
        'message': 'ok',
        'action': action,
        'check_in_time': ci,
        'check_out_time': co,
        'hours_today': stats.get('hours_today', 0),
        'late_count': stats.get('late_count', 0),
        'absence_count': stats.get('absence_count', 0)
    }), 200

@app.route('/report')
@role_required('superadmin','manager','support')
def page_report():
    return render_template('attendance_report.html')

if __name__=='__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
