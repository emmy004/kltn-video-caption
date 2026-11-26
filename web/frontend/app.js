let maCongViec = null; // Mã do backend cấp cho video hiện tại.
let maKetQua = null; // Mã job đã hoàn thành gần nhất để tạo lại tiêu đề nếu muốn.
let diaChiXemTruoc = null; // URL tạm của video trên máy người dùng.
let boDemCho = null; // Bộ đếm thời gian chờ trên trình duyệt.
let batDauCho = 0; // Mốc bắt đầu gửi tệp, khác thời gian xử lý của server.
let giayTaiLen = null; // Thời gian gửi tệp + khởi tạo job trước khi bắt đầu thăm dò kết quả.
let giayKhoiTao = null; // Thời gian gọi API /api/video/khoi-tao.
let giayGuiTep = null; // Thời gian trình duyệt gửi video và server kiểm tra tệp xong.
let boHuyTaiLen = null; // Hủy kết nối upload khi backend đã nhận yêu cầu hủy.
let boTheoDoi = null; // Mỗi lúc chỉ giữ một lịch hỏi trạng thái.
let dangYeuCauHuy = false; // Phân biệt upload bị hủy với lỗi tải tệp.

function phanTu(id) { // Lấy phần tử giao diện theo mã cố định.
  return document.getElementById(id); // Trả phần tử để đọc hoặc hiển thị dữ liệu.
} // Kết thúc hàm lấy phần tử.

function baoLoi(error) { // Hiển thị lỗi HTTP, mạng hoặc xử lý video.
  clearInterval(boDemCho); // Dừng bộ đếm vì lượt theo dõi đã kết thúc.
  phanTu('status-text').textContent = 'Không xử lý được: ' + error.message; // Giữ nguyên thông báo để người dùng biết nguyên nhân.
  phanTu('status-text').classList.add('error'); // Dùng màu riêng cho trạng thái lỗi.
  phanTu('btn-run').disabled = false; // Cho phép thử lại sau khi kiểm tra lỗi.
} // Kết thúc xử lý lỗi.

async function docPhanHoi(response) { // Đọc API và kiểm tra HTTP trước khi dùng dữ liệu.
  const data = await response.json(); // Giải mã JSON do backend trả về.
  if (!response.ok) throw new Error(data.detail || 'Server trả lỗi ' + response.status); // Không coi phản hồi lỗi là kết quả hợp lệ.
  return data; // Trả dữ liệu đã qua kiểm tra HTTP.
} // Kết thúc đọc phản hồi.

async function kiemTraKetNoi() { // Kiểm tra backend và trạng thái model khi mở trang.
  try { // Lỗi kết nối được hiển thị riêng với lỗi xử lý video.
    const data = await docPhanHoi(await fetch('/api/tinh-trang')); // Hỏi đúng backend đang phục vụ trang này.
    if (!data.san_sang) phanTu('status-text').textContent = 'Model chưa sẵn sàng.'; // Chỉ báo khi người dùng chưa thể xử lý.
    phanTu('btn-run').disabled = !data.san_sang; // Không gửi video khi model chưa sẵn sàng.
  } catch (error) { // Trường hợp tunnel hoặc runtime đã ngắt.
    phanTu('status-text').textContent = 'Kiểm tra phiên chạy và tải lại trang.'; // Gợi ý thao tác khôi phục kết nối.
    phanTu('btn-run').disabled = true; // Chặn yêu cầu khi chưa có backend.
  } // Kết thúc kiểm tra kết nối.
} // Kết thúc hàm trạng thái.

phanTu('video-file').addEventListener('change', () => { // Cập nhật tên và xem trước sau khi chọn tệp.
  const video = phanTu('video-file').files[0]; // Đọc một tệp đang được chọn.
  if (diaChiXemTruoc) URL.revokeObjectURL(diaChiXemTruoc); // Giải phóng URL của tệp chọn trước đó.
  phanTu('video-preview').hidden = !video; // Chỉ hiện trình phát khi có video.
  phanTu('file-name').textContent = video ? video.name : 'MP4, MOV hoặc WebM'; // Hiển thị tên thật bằng textContent.
  if (video) { // Tạo URL cục bộ, chưa upload video lên server.
    diaChiXemTruoc = URL.createObjectURL(video); // Tạo địa chỉ tạm để trình duyệt phát video.
    phanTu('video-preview').src = diaChiXemTruoc; // Gán video vào trình phát.
  } // Kết thúc cập nhật xem trước.
}); // Đăng ký xong sự kiện chọn tệp.

async function guiVideo() { // Tải tệp lên và bắt đầu theo dõi công việc.
  const video = phanTu('video-file').files[0]; // Lấy video được chọn.
  if (!video) { phanTu('status-text').textContent = 'Hãy chọn một video.'; return; } // Yêu cầu tệp trước khi gửi.
  if (video.size > 150 * 1024 * 1024) { baoLoi(new Error('Video vượt 150 MB.')); return; } // Kiểm tra kích thước trước upload.
  phanTu('btn-run').disabled = true; // Tránh gửi trùng trong lúc đang xử lý.
  phanTu('btn-cancel').hidden = false; // Một nút Hủy dùng cho cả upload và suy luận.
  phanTu('btn-cancel').disabled = true; // Chờ cấp mã công việc trước khi cho phép hủy.
  phanTu('video-file').disabled = true; // Tránh đổi tệp trong khi job cũ chưa kết thúc.
  clearTimeout(boTheoDoi); // Bỏ lịch hỏi tiến độ của lượt trước.
  maCongViec = null; // Chưa có mã của lượt mới.
  dangYeuCauHuy = false; // Lượt mới chưa có yêu cầu hủy.
  phanTu('status-text').classList.remove('error'); // Xóa màu lỗi của lượt trước.
  phanTu('status-text').textContent = 'Đang tải video lên…'; // Không báo GPU đang chạy khi chỉ mới upload.
  phanTu('result-card').hidden = true; // Ẩn kết quả cũ để tránh nhầm với video mới.
  phanTu('empty-state').hidden = false; // Giữ vùng kết quả trong trạng thái chờ.
  phanTu('wait-breakdown').hidden = true;
  phanTu('wait-breakdown').textContent = '';
  phanTu('wait-latency-list').hidden = true;
  phanTu('wait-latency-list').replaceChildren();
  batDauCho = performance.now(); // Ghi mốc chờ trên trình duyệt.
  giayTaiLen = null;
  giayKhoiTao = null;
  giayGuiTep = null;
  clearInterval(boDemCho); // Dọn bộ đếm cũ nếu lượt trước bị ngắt.
  boDemCho = setInterval(() => { // Cập nhật thời gian chờ, không giả lập phần trăm hoàn thành.
    phanTu('elapsed-time').textContent = 'Đã chờ ' + ((performance.now() - batDauCho) / 1000).toFixed(0) + ' giây, gồm tải lên và xếp hàng.'; // Phân biệt thời gian chờ với thời gian suy luận.
  }, 1000); // Cập nhật mỗi giây.
  try { // Gửi tệp và xử lý lỗi mạng tại một chỗ.
    const mocKhoiTao = performance.now();
    const moi = await docPhanHoi(await fetch('/api/video/khoi-tao', { method: 'POST' })); // Có mã trước khi gửi dữ liệu video.
    giayKhoiTao = (performance.now() - mocKhoiTao) / 1000;
    maCongViec = moi.ma; // Dùng mã này cho cả upload, hủy và đọc kết quả.
    phanTu('btn-cancel').disabled = false; // Đã có thể yêu cầu backend hủy.
    boHuyTaiLen = new AbortController(); // Có thể ngắt truyền tệp sau khi gửi tín hiệu hủy cho server.
    const form = new FormData(); // Tạo payload multipart cho FastAPI UploadFile.
    form.append('video', video); // Tên trường khớp API backend.
    const mocGuiTep = performance.now();
    await docPhanHoi(await fetch('/api/video?ma=' + encodeURIComponent(maCongViec), { method: 'POST', body: form, signal: boHuyTaiLen.signal })); // Upload gắn với mã đã cấp.
    giayGuiTep = (performance.now() - mocGuiTep) / 1000;
    giayTaiLen = (performance.now() - batDauCho) / 1000;
    boHuyTaiLen = null; // Upload đã xong, hủy tiếp theo tác động vào pipeline.
    await theoDoi(maCongViec); // Bắt đầu hỏi tiến độ theo mã vừa nhận.
  } catch (error) { // Phân biệt ngắt upload có chủ đích với lỗi mạng.
    boHuyTaiLen = null; // Không giữ controller của kết nối đã kết thúc.
    if (error.name === 'AbortError' || dangYeuCauHuy) return; // Hàm Hủy đã theo dõi xác nhận từ backend.
    if (maCongViec) await fetch('/api/video/' + maCongViec + '/huy', { method: 'POST' }).catch(() => {}); // Không để upload lỗi trở thành job chạy ngầm.
    ketThucLuot(); // Mở lại thao tác chọn video.
    baoLoi(error); // Hiển thị nguyên nhân tải lên thất bại.
  } // Kết thúc xử lý upload.
} // Kết thúc gửi video.

function ketThucLuot() { // Chỉ mở lượt mới sau khi backend có trạng thái cuối.
  clearInterval(boDemCho); // Không đếm tiếp thời gian đã kết thúc.
  clearTimeout(boTheoDoi); // Bỏ lịch hỏi trạng thái cũ.
  phanTu('btn-run').disabled = false; // Cho phép gửi video tiếp theo.
  phanTu('btn-cancel').hidden = true; // Không hủy một công việc đã kết thúc.
  phanTu('video-file').disabled = false; // Cho phép chọn tệp mới.
} // Kết thúc dọn giao diện của lượt xử lý.

async function huyVideo() { // Hủy có xác nhận từ backend, giữ model trong phiên.
  if (!maCongViec) return; // Mã được cấp trước khi nút Hủy hoạt động.
  phanTu('btn-cancel').disabled = true; // Không gửi lặp yêu cầu hủy.
  dangYeuCauHuy = true; // Không hiển thị lỗi upload nếu server từ chối job vừa hủy.
  phanTu('status-text').textContent = 'Đang hủy…'; // Chưa báo đã hủy khi GPU còn đang xử lý.
  try { // Giữ nguyên job nếu gửi yêu cầu hủy bị lỗi mạng.
    await docPhanHoi(await fetch('/api/video/' + maCongViec + '/huy', { method: 'POST' })); // Đặt tín hiệu hủy ở server trước khi ngắt upload.
    if (boHuyTaiLen) boHuyTaiLen.abort(); // Ngắt upload, không chỉ ngừng bộ đếm trên trang.
    clearTimeout(boTheoDoi); // Thay lịch cũ bằng lượt kiểm tra xác nhận.
    await theoDoi(maCongViec); // Chờ trạng thái Đã hủy hoặc hoàn thành nếu lượt vừa xong.
  } catch (error) { // Người dùng vẫn có thể thử gửi lại yêu cầu hủy.
    dangYeuCauHuy = false; // Chưa xác nhận được server nhận tín hiệu hủy.
    phanTu('status-text').textContent = 'Chưa gửi được yêu cầu hủy: ' + error.message; // Không giả báo thành công.
    phanTu('btn-cancel').disabled = false; // Cho phép thử lại khi mạng ổn định.
  } // Kết thúc gửi yêu cầu hủy.
} // Kết thúc hàm Hủy.

async function theoDoi(ma) { // Theo dõi đúng một job cho đến khi xong hoặc lỗi.
  try { // Lỗi tunnel trong lúc chờ cũng phải được báo cho người dùng.
    const job = await docPhanHoi(await fetch('/api/video/' + ma)); // Lấy trạng thái từ backend.
    if (ma !== maCongViec) return; // Bỏ phản hồi cũ nếu người dùng đã chuyển lượt.
    if (job.trang_thai === 'loi') { ketThucLuot(); baoLoi(new Error(job.loi)); return; } // Giữ nguyên lỗi xử lý của backend.
    if (job.trang_thai === 'da_huy') { // Chỉ xác nhận hủy sau khi server kết thúc lượt xử lý.
      ketThucLuot(); // Mở lại chọn video và nút tạo nội dung.
      phanTu('status-text').textContent = 'Đã hủy.'; // Dùng cùng một từ Hủy trên toàn giao diện.
      phanTu('elapsed-time').textContent = ''; // Không giữ thông báo chờ của job đã hủy.
      return; // Không hỏi trạng thái nữa.
    } // Kết thúc nhánh hủy.
    if (job.trang_thai === 'hoan_thanh') { // Chỉ hiện kết quả khi server đã ghi file xong.
      clearInterval(boDemCho); // Dừng đếm thời gian chờ.
      const tongCho = (performance.now() - batDauCho) / 1000;
      const xuLy = job.ket_qua?.thoi_gian?.xu_ly;
      if (Number.isFinite(xuLy)) {
        const chenhLech = Math.max(0, tongCho - xuLy);
        phanTu('elapsed-time').textContent = 'Tổng thời gian chờ: ' + tongCho.toFixed(1) + ' giây (xử lý ' + xuLy.toFixed(2) + ' giây, ngoài xử lý ' + chenhLech.toFixed(2) + ' giây).';
        const chiTietServer = job.ket_qua?.thoi_gian?.ngoai_xu_ly_chi_tiet || {};
        const coSoLieuServer = Number.isFinite(chiTietServer.luu_tep_tam);
        const giayLuuTep = Number(chiTietServer.luu_tep_tam) || 0;
        const giayKiemTraCv = Number(chiTietServer.kiem_tra_video_cv2) || 0;
        const giayKhoiDongLuong = Number(chiTietServer.khoi_dong_luong) || 0;
        const giayHangDoi = Number.isFinite(chiTietServer.hang_doi) ? chiTietServer.hang_doi : (Number(job.ket_qua?.thoi_gian?.hang_doi) || 0);
        const giayLuuJson = Number(chiTietServer.luu_ket_qua_json) || 0;
        const giayMangLen = (Number.isFinite(giayGuiTep) && coSoLieuServer)
          ? Math.max(0, giayGuiTep - giayLuuTep - giayKiemTraCv)
          : null;
        const tongTruocSau = (Number(giayKhoiTao) || 0) + (Number(giayGuiTep) || 0) + giayKhoiDongLuong + giayHangDoi + giayLuuJson;
        const giayChoThamDoVaNhan = Math.max(0, chenhLech - tongTruocSau);
        const chiTietCho = coSoLieuServer && Number.isFinite(giayGuiTep)
          ? 'Khoảng lệch ' + chenhLech.toFixed(2) + ' giây đã được tách chi tiết từng chặng bên dưới.'
          : 'Khoảng lệch ' + chenhLech.toFixed(2) + ' giây gồm: tải video lên, kiểm tra tệp, thăm dò trạng thái (1,2 giây/lần) và độ trễ mạng.';
        phanTu('wait-breakdown').textContent = chiTietCho;
        phanTu('wait-breakdown').hidden = false;
        const listTre = phanTu('wait-latency-list');
        listTre.replaceChildren();
        const mucDoTre = [];
        if (Number.isFinite(giayKhoiTao)) mucDoTre.push(['Khởi tạo phiên (/khoi-tao)', giayKhoiTao.toFixed(3) + ' giây']);
        if (Number.isFinite(giayMangLen)) mucDoTre.push(['Truyền video qua mạng / tunnel (lên server)', giayMangLen.toFixed(3) + ' giây']);
        else if (Number.isFinite(giayGuiTep)) mucDoTre.push(['Gửi video & nhận kiểm tra', giayGuiTep.toFixed(3) + ' giây']);
        if (coSoLieuServer) {
          mucDoTre.push(['Server ghi tệp tạm', giayLuuTep.toFixed(3) + ' giây']);
          mucDoTre.push(['Kiểm tra video (OpenCV)', giayKiemTraCv.toFixed(3) + ' giây']);
          mucDoTre.push(['Khởi động luồng & xếp hàng GPU', (giayKhoiDongLuong + giayHangDoi).toFixed(3) + ' giây']);
          mucDoTre.push(['Ghi ket_qua.json trên server', giayLuuJson.toFixed(3) + ' giây']);
        }
        if (Number.isFinite(job.do_tre_tham_do_giay)) {
          const mangVe = Math.max(0, giayChoThamDoVaNhan - job.do_tre_tham_do_giay);
          mucDoTre.push(['Chờ nhịp thăm dò (1,2s/lần) + trả JSON', job.do_tre_tham_do_giay.toFixed(3) + 's server + ' + mangVe.toFixed(3) + 's mạng về']);
        } else {
          mucDoTre.push(['Thăm dò trạng thái (1,2s/lần) & nhận kết quả', giayChoThamDoVaNhan.toFixed(3) + ' giây']);
        }
        for (const [nhan, giaTri] of mucDoTre) {
          const muc = document.createElement('div');
          const ten = document.createElement('dt');
          const soDo = document.createElement('dd');
          ten.textContent = nhan;
          soDo.textContent = giaTri;
          muc.append(ten, soDo);
          listTre.appendChild(muc);
        }
        listTre.hidden = mucDoTre.length === 0;
      } else {
        phanTu('elapsed-time').textContent = 'Tổng thời gian chờ: ' + tongCho.toFixed(1) + ' giây.'; // Số đo phía trình duyệt.
        phanTu('wait-breakdown').hidden = true;
        phanTu('wait-latency-list').hidden = true;
      }
      hienKetQua(job.ket_qua, ma); // Hiện nội dung, thời gian và đường tải file.
      phanTu('status-text').textContent = 'Đã xử lý xong.'; // Thông báo hoàn tất.
      ketThucLuot(); // Cho phép gửi video tiếp theo.
      return; // Không tiếp tục polling sau khi hoàn thành.
    } // Kết thúc nhánh hoàn thành.
    phanTu('status-text').textContent = job.buoc || 'Đang chờ xử lý…'; // Hiện giai đoạn thật, không ước lượng tiến độ giả.
    clearTimeout(boTheoDoi); // Không tạo hai lịch hỏi khi người dùng vừa bấm Hủy.
    boTheoDoi = setTimeout(() => theoDoi(ma), 1200); // Hỏi tiếp sau 1,2 giây.
  } catch (error) { // Mất kết nối không đồng nghĩa backend đã hủy.
    phanTu('status-text').textContent = 'Chưa đọc được trạng thái; đang thử lại…'; // Giữ nút Hủy và trạng thái đang xử lý.
    clearTimeout(boTheoDoi); // Chỉ có một lần thử lại.
    boTheoDoi = setTimeout(() => theoDoi(ma), 2000); // Đọc lại trạng thái khi mạng ổn định.
  } // Kết thúc đọc trạng thái.
} // Kết thúc theo dõi job.

function hienKetQua(ketQua, ma) { // Hiển thị dữ liệu model bằng nút văn bản an toàn.
  maKetQua = ma;
  phanTu('empty-state').hidden = true; // Bỏ phần chờ khi đã có kết quả.
  phanTu('result-card').hidden = false; // Mở vùng nội dung và số đo.
  phanTu('btn-regen').hidden = false;
  phanTu('btn-regen').disabled = false;
  phanTu('btn-regen').textContent = 'Tạo lại tiêu đề';
  phanTu('btn-regen-tags').hidden = false;
  phanTu('btn-regen-tags').disabled = false;
  phanTu('btn-regen-tags').textContent = 'Tạo lại hashtag';
  phanTu('res-caption').textContent = ketQua.caption || ketQua.mo_ta || ''; // Không đưa caption vào innerHTML.
  phanTu('res-hashtags').replaceChildren(); // Xóa hashtag của lượt trước.
  for (const hashtag of ketQua.hashtag || []) { // Hiện từng hashtag theo thứ tự backend trả về.
    const the = document.createElement('span'); // Tạo nhãn hashtag.
    the.className = 'tag'; // Áp kiểu hiển thị chung.
    the.textContent = hashtag; // Model chỉ được tạo nội dung chữ.
    phanTu('res-hashtags').appendChild(the); // Đưa nhãn vào danh sách.
  } // Kết thúc danh sách hashtag.
  const thoiGian = ketQua.thoi_gian || {}; // Đọc số đo theo giây từ pipeline.
  phanTu('res-time').textContent = Number.isFinite(thoiGian.xu_ly) ? thoiGian.xu_ly.toFixed(2) + ' giây' : 'Chưa có số đo'; // Không thay số đo thiếu bằng 0.
  phanTu('stage-times').replaceChildren(); // Xóa số đo cũ.
  const cacBuoc = [['vad_scene', 'Phân đoạn'], ['whisper', 'Nhận dạng lời nói'], ['internvideo', 'Mô tả hình ảnh'], ['vistral', 'Tổng hợp nội dung'], ['hang_doi', 'Chờ trong hàng đợi']]; // Nhãn tương ứng khóa JSON.
  for (const [khoa, nhan] of cacBuoc) { // Chỉ hiển thị số đo thực sự có trong kết quả.
    if (!Number.isFinite(thoiGian[khoa])) continue; // Bỏ giai đoạn không được đo.
    const muc = document.createElement('div'); // Nhóm tên giai đoạn với số giây.
    const ten = document.createElement('dt'); // Tạo nhãn giai đoạn.
    const giaTri = document.createElement('dd'); // Tạo ô giá trị.
    ten.textContent = nhan; // Gán nhãn dễ đọc.
    giaTri.textContent = thoiGian[khoa].toFixed(2) + ' giây'; // Làm tròn hiển thị, giữ nguyên dữ liệu gốc.
    muc.append(ten, giaTri); // Ghép tên và giá trị.
    phanTu('stage-times').appendChild(muc); // Thêm giai đoạn vào bảng số đo.
  } // Kết thúc hiển thị thời gian.
  hienHieuNang(ketQua.hieu_nang, ketQua); // Hiện số đo và chi tiết InternVideo2/Vistral nếu pipeline có hỗ trợ.
  phanTu('res-subs').replaceChildren(); // Xóa phụ đề cũ.
  for (const phuDe of ketQua.phu_de || []) { // Duyệt các đoạn phụ đề của video mới.
    const dong = document.createElement('li'); // Mỗi đoạn là một dòng danh sách.
    const moc = document.createElement('time'); // Mốc thời gian hiển thị riêng.
    moc.textContent = Number(phuDe.bat_dau).toFixed(2) + ' – ' + Number(phuDe.ket_thuc).toFixed(2) + ' giây'; // Hiện khoảng thời gian của đoạn.
    dong.append(moc, document.createTextNode(phuDe.noi_dung || '')); // Hiện chữ, không thực thi HTML do model sinh.
    phanTu('res-subs').appendChild(dong); // Thêm vào phần xem phụ đề.
  } // Kết thúc danh sách phụ đề.
  phanTu('dl-srt').href = '/api/video/' + ma + '/tep/srt'; // Tải đúng SRT của job này.
  phanTu('dl-json').href = '/api/video/' + ma + '/tep/json'; // Tải đúng JSON của job này.
} // Kết thúc hiển thị kết quả.

function dinhDangSo(giaTri, donVi = '') { // Giữ trường thiếu khác với giá trị bằng không.
  return Number.isFinite(giaTri) ? giaTri.toFixed(2) + donVi : 'Chưa có số đo'; // Chỉ làm tròn khi hiển thị.
} // Kết thúc định dạng số đo.

function hienHieuNang(baoCao, ketQua = null) { // Đọc báo cáo đo riêng của video vừa xử lý.
  phanTu('performance-panel').hidden = !baoCao; // Tương thích với notebook Colab cũ chưa đo chi tiết.
  phanTu('performance-summary').replaceChildren(); // Bỏ số đo của video trước.
  phanTu('internvideo-calls').replaceChildren(); // Bỏ các lượt InternVideo2 của video trước.
  phanTu('vistral-calls').replaceChildren(); // Bỏ các lượt gọi trước.
  if (!baoCao) return; // Không tạo số đo khi backend chưa có báo cáo.
  const vistral = baoCao.vistral || {}; // Các lượt gọi và tốc độ gộp của Vistral.
  const nhomInternVideo = Array.isArray(baoCao.internvideo) ? baoCao.internvideo : [];
  const thongTinMoHinh = (ketQua && ketQua.thong_tin_mo_hinh) || {};
  const taiNguyen = baoCao.tai_nguyen || {}; // Số đo RAM và từng GPU.
  const ram = taiNguyen.ram_quan_sat || {}; // Đỉnh RAM quan sát trong lượt này.
  const tongDoanIV = nhomInternVideo.reduce((tong, nhom) => tong + (Array.isArray(nhom.cac_doan) ? nhom.cac_doan.length : Number(nhom.so_doan_yeu_cau) || 0), 0);
  const tongFrameDoc = nhomInternVideo.reduce((tong, nhom) => tong + (Number(nhom.so_frame_doc) || 0), 0);
  const tongFrameDungLai = nhomInternVideo.reduce((tong, nhom) => tong + (Number(nhom.so_frame_dung_lai) || 0), 0);
  const tongGiayDocIV = nhomInternVideo.reduce((tong, nhom) => tong + (Number(nhom.giay_doc_khung_hinh) || 0), 0);
  const tongGiayGpuIV = nhomInternVideo.reduce((tong, nhom) => tong + (Array.isArray(nhom.cac_luot) ? nhom.cac_luot.reduce((t, l) => t + (Number(l.giay_suy_luan) || Number(l.giay_thu) || 0), 0) : 0), 0);
  const cacSoDo = [['Vistral · tốc độ sinh gộp', dinhDangSo(vistral.token_giay_sinh, ' token/s')], ['Vistral · số lượt gọi', Number.isFinite(vistral.so_luot) ? String(vistral.so_luot) : 'Chưa có số đo']]; // Tách tốc độ sinh khỏi tổng thời gian HTTP.
  if (nhomInternVideo.length > 0) {
    const beamIV = Number.isFinite(thongTinMoHinh.internvideo_num_beams) ? ' · beam ' + thongTinMoHinh.internvideo_num_beams : '';
    cacSoDo.push(['InternVideo2 · đoạn / lô', tongDoanIV + ' đoạn / ' + nhomInternVideo.length + ' lô' + beamIV]);
    cacSoDo.push(['InternVideo2 · đọc & mờ mặt / GPU', dinhDangSo(tongGiayDocIV, 's') + ' / ' + dinhDangSo(tongGiayGpuIV, 's')]);
    cacSoDo.push(['InternVideo2 · khung hình', tongFrameDoc + ' đọc mới / ' + tongFrameDungLai + ' tái dùng']);
  }
  for (const gpu of taiNguyen.gpu_quan_sat || []) { // Hiện từng GPU vật lý do NVML nhận diện, kèm phần VRAM trống còn lại.
    const daDung = dinhDangSo(gpu.peak_da_dung_mib, ' MiB');
    const tongVram = Number.isFinite(gpu.tong_mib) ? ' / ' + gpu.tong_mib.toFixed(0) + ' MiB' : '';
    const conTrong = Number.isFinite(gpu.trong_it_nhat_mib) ? ' (còn trống ≥ ' + gpu.trong_it_nhat_mib.toFixed(0) + ' MiB)' : '';
    cacSoDo.push(['GPU ' + gpu.chi_so_nvml + ' · VRAM đỉnh / trống', daDung + tongVram + conTrong]);
    if (Number.isFinite(gpu.peak_vistral_mib)) cacSoDo.push(['GPU ' + gpu.chi_so_nvml + ' · riêng Vistral', dinhDangSo(gpu.peak_vistral_mib, ' MiB')]); // Không nhầm VRAM Python với llama-server.
  } // Kết thúc các GPU.
  const vramMoHinh = taiNguyen.vram_mo_hinh || {};
  if (vramMoHinh.internvideo) {
    const iv = vramMoHinh.internvideo;
    cacSoDo.push(['InternVideo2 · VRAM (GPU ' + iv.gpu + ')', 'Nền ' + dinhDangSo(iv.nap_mib, ' MiB') + ' · Đỉnh ' + dinhDangSo(iv.dinh_suy_luan_mib, ' MiB')]);
  }
  if (vramMoHinh.whisper) {
    const wh = vramMoHinh.whisper;
    cacSoDo.push(['Whisper · VRAM (GPU ' + wh.gpu + ')', 'Nền ' + dinhDangSo(wh.nap_mib, ' MiB') + ' · Đỉnh bước ' + dinhDangSo(wh.dinh_buoc_mib, ' MiB')]);
  }
  if (vramMoHinh.vistral) {
    const vi = vramMoHinh.vistral;
    cacSoDo.push(['Vistral · VRAM (GPU ' + vi.gpu + ')', 'Tiến trình ' + dinhDangSo(vi.rieng_dinh_mib, ' MiB') + ' · Đỉnh GPU ' + dinhDangSo(vi.dinh_gpu_mib, ' MiB')]);
  }
  cacSoDo.push(['RAM hệ thống · cao nhất', dinhDangSo(ram.peak_da_dung_mib, ' MiB')], ['RAM Python · RSS cao nhất', dinhDangSo(ram.peak_rss_python_mib, ' MiB')], ['RAM Vistral · RSS cao nhất', dinhDangSo(ram.peak_rss_vistral_mib, ' MiB')]); // RSS có thể chứa bộ nhớ chia sẻ.
  for (const [nhan, giaTri] of cacSoDo) { // Dùng cùng bố cục với số giây từng bước.
    const muc = document.createElement('div'); // Nhóm nhãn và giá trị.
    const ten = document.createElement('dt'); // Nhãn số đo.
    const soDo = document.createElement('dd'); // Giá trị được định dạng.
    ten.textContent = nhan; // Chỉ hiển thị chữ.
    soDo.textContent = giaTri; // Không đưa dữ liệu model vào HTML.
    muc.append(ten, soDo); // Ghép hai phần của số đo.
    phanTu('performance-summary').appendChild(muc); // Đưa vào khối hiệu năng.
  } // Kết thúc bảng tổng hợp.
  const tenTacVu = { sua_asr: 'Sửa phụ đề', dich_canh: 'Dịch cảnh', dich_canh_srt: 'Dịch cảnh phụ đề', dich_lai: 'Dịch lại', loc_canh_lang: 'Lọc khoảng lặng', tieu_de_hashtag: 'Tiêu đề và hashtag', tao_lai_tieu_de: 'Tạo lại tiêu đề', tao_lai_hashtag: 'Tạo lại hashtag', kiem_dinh_tieu_de: 'Kiểm định tiêu đề', sua_tieu_de: 'Sửa tiêu đề', tong_hop: 'Tổng hợp' }; // Nhãn của từng lần gọi model.
  for (const luot of vistral.cac_luot || []) { // Mỗi phản hồi HTTP có một dòng đo riêng.
    const dong = document.createElement('tr'); // Tạo dòng trong bảng Vistral.
    const cacCot = [tenTacVu[luot.tac_vu] || luot.tac_vu, dinhDangSo(luot.so_token_prompt) + ' / ' + dinhDangSo(luot.so_token_sinh), dinhDangSo(luot.giay_doc_prompt_server), dinhDangSo(luot.giay_sinh_server), dinhDangSo(luot.token_giay_sinh), dinhDangSo(luot.giay_den_chu_dau), dinhDangSo(luot.giay_http), luot.loi ? 'Lỗi: ' + luot.loi : luot.ly_do_ket_thuc || 'Chưa có']; // Phân biệt đo server và đo phía client.
    for (const giaTri of cacCot) { // Ghi từng ô bằng textContent.
      const cot = document.createElement('td'); // Tạo ô dữ liệu.
      cot.textContent = giaTri; // Giữ nội dung dưới dạng văn bản.
      dong.appendChild(cot); // Thêm ô vào dòng.
    } // Kết thúc các cột.
    phanTu('vistral-calls').appendChild(dong); // Hiện lượt gọi đã đo.
  } // Kết thúc danh sách lượt gọi.
  const hinhAnhEn = Array.isArray(ketQua?.hinh_anh_en) ? ketQua.hinh_anh_en : [];
  const quanSatIV = Array.isArray(thongTinMoHinh.khoang_thi_giac_da_quan_sat) ? thongTinMoHinh.khoang_thi_giac_da_quan_sat : [];
  const timeline = Array.isArray(ketQua?.phan_doan?.timeline) ? ketQua.phan_doan.timeline : [];
  const quyetDinh = Array.isArray(ketQua?.quyet_dinh_canh) ? ketQua.quyet_dinh_canh : [];
  let chiSoDoan = 0;
  for (let viTriNhom = 0; viTriNhom < nhomInternVideo.length; viTriNhom++) {
    const nhom = nhomInternVideo[viTriNhom];
    const cacDoan = Array.isArray(nhom.cac_doan) && nhom.cac_doan.length
      ? nhom.cac_doan
      : [{ bat_dau: nhom.bat_dau, ket_thuc: nhom.ket_thuc }];
    const cacLuotIV = Array.isArray(nhom.cac_luot) ? nhom.cac_luot : [];
    const giayChuyen = cacLuotIV.reduce((t, l) => t + (Number(l.giay_chuyen_tensor) || 0), 0);
    const giaySuyLuan = cacLuotIV.reduce((t, l) => t + (Number(l.giay_suy_luan) || Number(l.giay_thu) || 0), 0);
    const tokenTheoDoan = [];
    for (const luot of cacLuotIV) {
      if (Array.isArray(luot.so_token_van_ban_tra_ve)) {
        tokenTheoDoan.push(...luot.so_token_van_ban_tra_ve);
      }
    }
    const coOom = cacLuotIV.some((l) => l.trang_thai === 'het_vram');
    const trangThaiCuoi = cacLuotIV.filter((l) => l.trang_thai && l.trang_thai !== 'het_vram').map((l) => l.trang_thai).join(', ') || (coOom ? 'het_vram' : 'Chưa có');
    const trangThaiHien = coOom ? trangThaiCuoi + ' (tự chia nhỏ batch khi hết VRAM)' : trangThaiCuoi;
    const frameLuu = (Number.isFinite(nhom.so_frame_doc) ? nhom.so_frame_doc : 0) + ' đọc / ' + (Number.isFinite(nhom.so_frame_dung_lai) ? nhom.so_frame_dung_lai : 0) + ' tái dùng';
    for (let i = 0; i < cacDoan.length; i++) {
      const d = cacDoan[i];
      chiSoDoan += 1;
      const idxTL = timeline.findIndex((seg) => Math.abs(Number(seg.bat_dau) - Number(d.bat_dau)) < 0.05 && Math.abs(Number(seg.ket_thuc) - Number(d.ket_thuc)) < 0.05);
      const segTL = idxTL >= 0 ? timeline[idxTL] : null;
      let nhanLoai = 'Không rõ';
      if (segTL) {
        if (segTL.loai === 'speech') nhanLoai = 'Có lời (speech)';
        else if (segTL.khoang_lang_giua_loi) {
          const qd = quyetDinh.find((q) => q.segment_idx === idxTL);
          nhanLoai = qd ? (qd.keep ? 'Khoảng lặng (giữ SRT)' : 'Khoảng lặng (bỏ SRT: ' + (qd.reason || 'trùng/ngắn') + ')') : 'Khoảng lặng giữa lời';
        } else {
          nhanLoai = 'Không lời (giữ SRT)';
        }
      }
      const thoiLuongDoan = (Number.isFinite(Number(d.bat_dau)) && Number.isFinite(Number(d.ket_thuc)))
        ? (Number(d.ket_thuc) - Number(d.bat_dau)).toFixed(2) + 's'
        : '';
      const nhanDoan = '#' + chiSoDoan + ' · ' + dinhDangSo(Number(d.bat_dau)) + '–' + dinhDangSo(Number(d.ket_thuc), 's') + (thoiLuongDoan ? ' (' + thoiLuongDoan + ')' : '') + ' · ' + nhanLoai;
      const khopQuanSat = quanSatIV.find((x) => Math.abs(Number(x.bat_dau) - Number(d.bat_dau)) < 0.05 && Math.abs(Number(x.ket_thuc) - Number(d.ket_thuc)) < 0.05);
      const moTaDoan = (Array.isArray(nhom.mo_ta_en) && nhom.mo_ta_en[i])
        || (khopQuanSat && khopQuanSat.en)
        || (typeof hinhAnhEn[chiSoDoan - 1] === 'string' ? hinhAnhEn[chiSoDoan - 1] : '')
        || 'Chưa có mô tả';
      const tokenDoan = Number.isFinite(Number(tokenTheoDoan[i])) ? tokenTheoDoan[i] + ' token' : 'Chưa rõ';
      const dong = document.createElement('tr');
      const cacCotIV = [
        { text: nhanDoan, cls: 'iv-meta' },
        { text: 'Lô ' + (viTriNhom + 1) + ' (' + cacDoan.length + ' đoạn · 8 frame/đoạn | ' + frameLuu + ')\nĐọc ' + dinhDangSo(nhom.giay_doc_khung_hinh, 's') + ' · Chuyển ' + giayChuyen.toFixed(3) + 's · GPU ' + giaySuyLuan.toFixed(2) + 's (lô ' + dinhDangSo(nhom.giay, 's') + ')', cls: 'iv-meta' },
        { text: tokenDoan + ' · ' + trangThaiHien, cls: 'iv-meta' },
        { text: moTaDoan, cls: 'iv-desc' },
      ];
      for (const mucCot of cacCotIV) {
        const cot = document.createElement('td');
        cot.textContent = mucCot.text;
        if (mucCot.cls) cot.className = mucCot.cls;
        dong.appendChild(cot);
      }
      phanTu('internvideo-calls').appendChild(dong);
    }
  }
  phanTu('performance-warnings').textContent = (taiNguyen.canh_bao || []).join(' '); // Báo trường hợp không đọc được bộ nhớ hoặc timing.
} // Kết thúc hiển thị hiệu năng.
async function chayTaoLai(idNut, duongDan, nhanMacDinh, thongBaoCho, loiNhan, thongBaoXong) {
  if (!maKetQua) return;
  const nut = phanTu(idNut);
  const nutTitle = phanTu('btn-regen');
  const nutTags = phanTu('btn-regen-tags');
  nutTitle.disabled = true;
  nutTags.disabled = true;
  phanTu('btn-run').disabled = true;
  nut.textContent = 'Đang tạo lại…';
  phanTu('status-text').classList.remove('error');
  phanTu('status-text').textContent = thongBaoCho;
  try {
    const duLieu = await docPhanHoi(await fetch('/api/video/' + encodeURIComponent(maKetQua) + duongDan, { method: 'POST' }));
    hienKetQua(duLieu.ket_qua, maKetQua);
    phanTu('status-text').textContent = thongBaoXong(duLieu.ket_qua);
  } catch (error) {
    phanTu('status-text').classList.add('error');
    phanTu('status-text').textContent = loiNhan + error.message;
  } finally {
    nutTitle.disabled = false;
    nutTags.disabled = false;
    nut.textContent = nhanMacDinh;
    phanTu('btn-run').disabled = false;
  }
}

phanTu('btn-regen').addEventListener('click', () => chayTaoLai(
  'btn-regen',
  '/tao-lai-tieu-de',
  'Tạo lại tiêu đề',
  'Đang tạo tiêu đề khác (giữ nguyên hashtag)…',
  'Không tạo lại được tiêu đề: ',
  (kq) => {
    const soLan = Array.isArray(kq?.lich_su_tieu_de) ? kq.lich_su_tieu_de.length : 2;
    return 'Đã tạo tiêu đề mới (phương án ' + soLan + ').';
  },
));
phanTu('btn-regen-tags').addEventListener('click', () => chayTaoLai(
  'btn-regen-tags',
  '/tao-lai-hashtag',
  'Tạo lại hashtag',
  'Đang tạo bộ hashtag khác (giữ nguyên tiêu đề)…',
  'Không tạo lại được hashtag: ',
  (kq) => {
    const soLan = Array.isArray(kq?.lich_su_hashtag) ? kq.lich_su_hashtag.length : 2;
    return 'Đã tạo bộ hashtag mới (lần ' + soLan + ').';
  },
));
phanTu('btn-run').addEventListener('click', guiVideo); // Nút chính gửi video lên API.
phanTu('btn-cancel').addEventListener('click', huyVideo); // Hủy upload hoặc công việc đang chạy.
kiemTraKetNoi(); // Kiểm tra kết nối một lần khi trang đã tải xong.
