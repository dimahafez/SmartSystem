document.addEventListener('DOMContentLoaded', () => {
  const video    = document.getElementById('video');
  const canvas   = document.getElementById('canvas');
  const startBtn = document.getElementById('start-camera');
  const capBtn   = document.getElementById('capture');
  const uploadBtn= document.getElementById('upload-button');
  const uploadIn = document.getElementById('upload-image');
  const pinForm  = document.getElementById('pin-form');
  const errP     = document.getElementById('login-error');
  let stream;

  function showError(msg) {
    errP.textContent = msg;
    errP.style.display = 'block';
  }

  startBtn.addEventListener('click', async () => {
    errP.style.display = 'none';
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true });
      video.srcObject = stream;
      video.style.display     = 'block';
      startBtn.style.display  = 'none';
      capBtn.style.display    = 'inline-block';
    } catch (e) {
      showError('Camera unavailable, use PIN or upload photo');
      pinForm.style.display = 'block';
      uploadBtn.style.display = 'inline-block';
    }
  });

  capBtn.addEventListener('click', () => {
    const ctx = canvas.getContext('2d');
    canvas.width  = video.videoWidth;
    canvas.height = video.videoHeight;
    ctx.drawImage(video, 0, 0);
    stream.getTracks().forEach(t => t.stop());
    video.style.display    = 'none';
    capBtn.style.display   = 'none';
    canvas.style.display   = 'block';
    canvas.toBlob(blob => postFace(blob), 'image/png');
  });

  uploadBtn.addEventListener('click', () => uploadIn.click());
  uploadIn.addEventListener('change', () => {
    const file = uploadIn.files[0];
    if (file) postFace(file);
  });

  async function postFace(file) {
    errP.style.display = 'none';
    const form = new FormData();
    form.append('image', file);
    try {
      const res = await fetch('/login/face', { method: 'POST', body: form });
      const data = await res.json();
      if (res.ok) {
        window.location.href = `/dashboard/employee?employee_id=${data.employee_id}`;
      } else {
        showError(data.error);
        pinForm.style.display = 'block';
      }
    } catch (e) {
      showError('Server error, try PIN');
      pinForm.style.display = 'block';
    }
  }

  pinForm.addEventListener('submit', async e => {
    e.preventDefault();
    errP.style.display = 'none';
    const username = document.getElementById('pin-username').value.trim();
    const pin      = document.getElementById('pin-code').value.trim();
    if (!username||!pin) return;

    try {
      const res = await fetch('/login/pin', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ username, pin })
      });
      const data = await res.json();
      if (res.ok) {
        window.location.href = `/dashboard/employee?employee_id=${data.employee_id}`;
      } else {
        showError(data.error);
      }
    } catch (e) {
      showError('Server error, please retry');
    }
  });
});
