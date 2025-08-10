import os
import io
import requests
import base64
from PIL import Image


REPORT_DIR = 'report'
os.makedirs(REPORT_DIR, exist_ok=True)

BASE_URL = 'http://127.0.0.1:5000'
# Basic Auth for SuperAdmin
ADMIN_CRED = 'admin1:pass1'
ADMIN_TOKEN = base64.b64encode(ADMIN_CRED.encode()).decode()
HEADERS = {'Authorization': f'Basic {ADMIN_TOKEN}'}


def write(name, content):
    path = os.path.join(REPORT_DIR, name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(str(content))


def perform_test(name, func, url, **kwargs):
    try:
        resp = func(url, headers=HEADERS, **kwargs) if url.startswith(f"{BASE_URL}/admin") else func(url, **kwargs)
        try:
            body = resp.json()
        except ValueError:
            body = resp.text
        write(f"{name}.txt", {'code': resp.status_code, 'body': body})
        print(f"[{name}] => status: {resp.status_code}")
        return resp
    except Exception as e:
        write(f"{name}_error.txt", str(e))
        print(f"[{name}] => exception: {e}")
        return None


for dept in [{'name':'HR'},{'name':'IT'}]:
    perform_test(f"department_{dept['name']}", requests.post,
                 f"{BASE_URL}/admin/departments", json=dept)
# duplicate
perform_test("department_dup", requests.post,
             f"{BASE_URL}/admin/departments", json={'name':'HR'})


employees = [
    {'username':'user1','full_name':'User One','email':'u1@example.com','department_id':1,'pin':'1111'},
    {'username':'user2','full_name':'User Two','email':'u2@example.com','department_id':2,'pin':'2222'}
]
for emp in employees:
    perform_test(f"employee_{emp['username']}", requests.post,
                 f"{BASE_URL}/admin/employees", json=emp)

dup = employees[0].copy(); dup['email'] = 'new@example.com'
perform_test("employee_dup_username", requests.post,
             f"{BASE_URL}/admin/employees", json=dup)


perform_test("employees_list", requests.get, f"{BASE_URL}/admin/employees")


for emp in employees:
    perform_test(f"login_pin_ok_{emp['username']}", requests.post,
                 f"{BASE_URL}/login/pin", json={'username':emp['username'],'pin':emp['pin']})
    perform_test(f"login_pin_fail_{emp['username']}", requests.post,
                 f"{BASE_URL}/login/pin", json={'username':emp['username'],'pin':'wrong'})


files = {'image': ('invalid.jpg', io.BytesIO(b'invalid_data'), 'image/jpeg')}
perform_test("login_face_invalid", requests.post,
             f"{BASE_URL}/login/face", files=files)

# 5. Profile /me endpoint
perform_test("profile_1", requests.get,
             f"{BASE_URL}/me", params={'employee_id':1})
perform_test("profile_999", requests.get,
             f"{BASE_URL}/me", params={'employee_id':999})

# 6. Employee stats
perform_test("stats_1", requests.get,
             f"{BASE_URL}/dashboard/employee-stats", params={'employee_id':1})

# 7. Alerts
perform_test("alerts", requests.get, f"{BASE_URL}/admin/alerts")
