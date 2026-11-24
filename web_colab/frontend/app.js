let currentJobId = null;
async function guiVideoRequest() {
  const f = document.getElementById('video-file').files[0];
  if (!f) { alert('Hãy chọn một tệp video trước!'); return; }
  document.getElementById('btn-run').disabled = true;
  document.getElementById('result-card').style.display = 'none';
  document.getElementById('status-text').innerText = 'Đang tải video lên Colab...';

  const fd = new FormData();
  fd.append('video', f);
  const res = await fetch('/api/video', { method: 'POST', body: fd });
  const data = await res.json();
  if (!res.ok) {
    document.getElementById('status-text').innerText = 'Lỗi: ' + (data.detail || 'Không gửi được video');
    document.getElementById('btn-run').disabled = false;
    return;
  }
  currentJobId = data.ma;
  theoDoi();
}

async function theoDoiRequest() {
  if (!currentJobId) return;
  const res = await fetch('/api/video/' + currentJobId);
  const job = await res.json();
  if (job.trang_thai === 'hoan_thanh') {
    hienKetQua(job.ket_qua);
    document.getElementById('btn-run').disabled = false;
    document.getElementById('status-text').innerText = 'Hoàn thành!';
    return;
  }
  if (job.trang_thai === 'loi') {
    document.getElementById('status-text').innerText = 'Lỗi xử lý: ' + job.loi;
    document.getElementById('btn-run').disabled = false;
    return;
  }
  document.getElementById('status-text').innerText = 'Đang chạy: ' + job.buoc;
  setTimeout(theoDoi, 1200);
}

function hienKetQua(kq) {
  document.getElementById('result-card').style.display = 'block';
  document.getElementById('res-topic').innerText = kq.phan_loai?.chu_de || 'chung';
  document.getElementById('res-time').innerText = 'Thời gian: ' + (kq.thoi_gian?.xu_ly || 0) + ' giây';
  document.getElementById('res-caption').innerText = kq.caption || kq.mo_ta || '';
  const htDiv = document.getElementById('res-hashtags');
  htDiv.innerHTML = '';
  (kq.hashtag || []).forEach(h => {
    const sp = document.createElement('span');
    sp.className = 'tag';
    sp.innerText = h;
    htDiv.appendChild(sp);
  });
  const ol = document.getElementById('res-subs');
  ol.innerHTML = '';
  (kq.phu_de || []).forEach(s => {
    const li = document.createElement('li');
    li.textContent = `${s.bat_dau.toFixed(2)}s - ${s.ket_thuc.toFixed(2)}s: ${s.noi_dung}`;
    ol.appendChild(li);
  });
  document.getElementById('dl-srt').href = '/api/video/' + currentJobId + '/tep/srt';
  document.getElementById('dl-json').href = '/api/video/' + currentJobId + '/tep/json';
}

function saoChepCaption() {
  const cap = document.getElementById('res-caption').innerText;
  const tags = Array.from(document.querySelectorAll('#res-hashtags .tag')).map(e => e.innerText).join(' ');
  navigator.clipboard.writeText(cap + '\n' + tags);
  alert('Đã sao chép tiêu đề và hashtag!');
}

// Lỗi mạng/tunnel phải hiện trên giao diện và cho phép thử lại.
function baoLoiMang(error) {
  document.getElementById('status-text').textContent = 'Mất kết nối Colab: ' + error.message;
  document.getElementById('btn-run').disabled = false;
}
async function guiVideo() {
  try { await guiVideoRequest(); } catch (error) { baoLoiMang(error); }
}
async function theoDoi() {
  try { await theoDoiRequest(); } catch (error) { baoLoiMang(error); }
}
