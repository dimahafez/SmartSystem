document.addEventListener('DOMContentLoaded', () => {
  // Elements
  const nowP     = document.getElementById('now');
  const statusP  = document.getElementById('status');
  const hrsP     = document.getElementById('hours');
  const lateP    = document.getElementById('late');
  const absP     = document.getElementById('abs');
  const recentP  = document.getElementById('recent');
  const btnStats = document.getElementById('btn-stats');
  const btnProf  = document.getElementById('btn-profile');
  const errP     = document.getElementById('checkout-result');

  // Fetch fresh stats
  btnStats && btnStats.addEventListener('click', async e => {
    e.preventDefault();
    const res = await fetch(`/dashboard/employee-stats?employee_id=${window.employeeId}`);
    if (res.ok) {
      const d = await res.json();
      hrsP.textContent    = `Total hours today: ${d.hours_today}`;
      lateP.textContent   = `Late count: ${d.late_count}`;
      absP.textContent    = `Absence count: ${d.absence_count}`;
      statusP.textContent = d.late_count===0 ? 'On Time' : 'Late';
    }
  });

  // Fetch profile popup
  btnProf && btnProf.addEventListener('click', async e => {
    e.preventDefault();
    const res = await fetch(`/me?employee_id=${window.employeeId}`);
    if (res.ok) {
      const p = await res.json();
      alert(`Username: ${p.username}\nName: ${p.full_name}\nEmail: ${p.email}`);
    } else alert('Profile not found');
  });

  // Delegate to login.js logic if present
  if (window.startCameraLogic) window.startCameraLogic();
});
