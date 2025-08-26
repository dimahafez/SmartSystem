import random
import mysql.connector
from datetime import datetime, timedelta, time

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="attendance_system"
)
cursor = conn.cursor()

NUM_RECORDS = 1000
EMPLOYEES = 100

used_pairs = set()
start_date = datetime(2025, 1, 1)
end_date = datetime(2025, 7, 25)
date_range = [(start_date + timedelta(days=i)).date() for i in range((end_date - start_date).days + 1)]

num_present = 600
status_list = ['present'] * num_present + ['late', 'absent'] * ((NUM_RECORDS - num_present) // 2)

for status in random.sample(status_list, len(status_list)):
    while True:
        emp_id = random.randint(1, EMPLOYEES)
        record_date = random.choice(date_range)
        if (emp_id, record_date) not in used_pairs:
            used_pairs.add((emp_id, record_date))
            break

    check_in_dt = None
    check_out_dt = None

    if status == 'present':

        check_in_time = time(hour=8, minute=random.randint(0,5), second=random.randint(0,59))
        check_in_dt = datetime.combine(record_date, check_in_time)
        check_out_dt = check_in_dt + timedelta(hours=8)

    elif status == 'late':

        seconds_after_8 = random.randint(5*60 + 1, 2*3600)
        check_in_time = (datetime.combine(record_date, time(8,0,0)) + timedelta(seconds=seconds_after_8)).time()
        check_in_dt = datetime.combine(record_date, check_in_time)
        check_out_dt = check_in_dt + timedelta(hours=8)


    cursor.execute("""
        INSERT INTO attendance_records 
        (employee_id, date, check_in_time, check_out_time, status, notes, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, NOW(), NOW())
    """, (emp_id, record_date, check_in_dt, check_out_dt, status, None))

conn.commit()
cursor.close()
conn.close()
print("done!")
