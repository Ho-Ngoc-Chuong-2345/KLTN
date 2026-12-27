# %% [markdown]
# # Phần 10. Quầy gồm hai loại: đại lý và chi nhánh ngân hàng (bảng 91)
# Kết quả RQ2 phụ thuộc ngày khảo sát (bảng 89). Phép thử này tách nhóm quầy: *đại lý* của công ty chuyển tiền và *chi nhánh ngân hàng*. Mỗi loại được so với kênh số của cùng hãng, hành lang và quý.
# Phép thử được thêm ở lượt tự phản biện ngày 25/12/2026, sau khi đã biết bảng 89. Chạy sau 0_do_cung_gia.ipynb.
# %%
import os, numpy as np, pandas as pd
from scipy.stats import t as T
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
V = pd.read_parquet(TAM + 'V.parquet'); V['y'] = 100.*V.doi; T1 = 2021*4+1
O = ['hang','corridor','t']; ON = O + ['ngay','tr_ngay']; LON = ['westernunion','moneygram','ria']
def hai_ben(x, g):                                   # chỉ giữ nhóm có cả kênh số và quầy
    m = x.groupby(g).so.transform('mean'); return (m > 0) & (m < 1)
def uoc_luong(x, g, B=9999):
    """Kênh số trừ quầy trong từng nhóm g; sai số gộp cụm theo hãng; p từ wild cluster bootstrap áp giả thuyết bằng 0."""
    x = x[hai_ben(x, g)].copy(); x['g'] = x.groupby(g).ngroup()
    a = x.y - x.groupby('g').y.transform('mean'); b = x.so - x.groupby('g').so.transform('mean')
    A = (a*b).groupby(x.hang).sum().to_numpy(); D = (b**2).groupby(x.hang).sum().to_numpy(); S = D.sum(); n = len(A); b0 = A.sum()/S
    se = lambda e: np.sqrt((e**2).sum(-1)*n/(n-1))/S
    s0 = se(A - b0*D); W = np.random.default_rng(1).choice([-1., 1.], (B, n))*A; bs = W.sum(1)/S; p = np.mean(np.abs(bs/se(W - bs[:,None]*D)) >= abs(b0/s0)); q = T.ppf(.975, n-1)
    return x.groupby(O).ngroups, n, 1/((D/S)**2).sum(), x.y[x.so==1].mean(), x.y[x.so==0].mean(), b0, b0-q*s0, b0+q*s0, p
r = []
for ma, ten in (('bank branch','Chi nhánh ngân hàng'), ('agent','Đại lý')):
    x = V[(V.kenh=='so') | (V.kenh_goc==ma)].copy(); x['so'] = (x.kenh=='so').astype(float); x = x[hai_ben(x, O)]
    x['cung'] = hai_ben(x, ON); x['o_cung'] = x.groupby(O).cung.transform('max')
    M = [('Mọi ô', x, O), ('Cùng ngày', x[x.cung], ON), ('Khác ngày', x[~x.o_cung], O), ('Cùng ngày, từ Q2/2021', x[x.cung & (x.t >= T1)], ON)]
    if ma == 'agent': M += [('Cùng ngày, bỏ ba hãng lớn', x[x.cung & ~x.hang.isin(LON)], ON), ('Khác ngày, bỏ ba hãng lớn', x[~x.o_cung & ~x.hang.isin(LON)], O)]
    r += [(ten, n, *uoc_luong(z, g)) for n, z, g in M]
R = pd.DataFrame(r, columns=['Loại quầy','Mẫu','Số ô','Số hãng','Số hãng hiệu dụng','% đổi, kênh số','% đổi, quầy','Kênh số trừ quầy','CI dưới','CI trên','p, wild bootstrap'])
R.to_csv(OUT + '91_loai_quay.csv', index=False, encoding='utf-8-sig'); print(R.round(2).to_string())
