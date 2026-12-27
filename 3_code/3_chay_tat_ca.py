"""Chạy lại toàn bộ kết quả từ file Excel gốc bằng một lệnh:  python 3_chay_tat_ca.py
Thứ tự bắt buộc: 0_do_cung_gia, rồi 1_phan_bien, rồi 3_phan_bien_3 (file 89) trước 8_phan_bien_8. Các notebook còn lại không phụ thuộc nhau.
Mặc định chạy lần lượt. Thêm --song_song N để chạy N tiến trình cùng lúc ở những bước cho phép (mỗi tiến trình cần khoảng 3 GB bộ nhớ).
Biến môi trường, đều không bắt buộc: RPW (file Excel), OUT (nơi lưu bảng), HINH (nơi lưu hình), TAM (nơi lưu file tạm)."""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
O_DAY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '2_python'); N = int(sys.argv[sys.argv.index('--song_song')+1]) if '--song_song' in sys.argv else 1
BUOC = [['0_do_cung_gia'], ['1_phan_bien'], ['2_phan_bien_2','3_phan_bien_3','4_phan_bien_4','5_phan_bien_5','6_phan_bien_6','7_phan_bien_7'], ['8_phan_bien_8']]
def chay(ten):
    t = time.time(); r = subprocess.run([sys.executable, ten+'.py'], cwd=O_DAY, env={**os.environ, 'MPLBACKEND':'Agg'}, capture_output=True, text=True, encoding='utf-8', errors='replace')
    print(f'{ten}: {"xong" if r.returncode == 0 else "LỖI"} sau {time.time()-t:.0f} giây', flush=True)
    if r.returncode: print(r.stderr[-3000:])
    return r.returncode
for b in BUOC:
    with ThreadPoolExecutor(N) as ex: ma = list(ex.map(chay, b))
    if any(ma): sys.exit('Dừng vì có notebook báo lỗi.')
