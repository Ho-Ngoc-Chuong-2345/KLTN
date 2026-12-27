# %% [markdown]
# # Phần 11. Suy luận cho RQ2: hiệu giữa các nhóm, jackknife theo hãng, và mất mẫu (bảng 92, 93)
# Phép thử được thêm ở lượt tự phản biện thứ hai (góc nhìn kinh tế lượng). Chạy sau 0_do_cung_gia.ipynb.
# Bảng 89 và 91 cho thấy một nhóm có ý nghĩa thống kê và nhóm kia thì không. Điều đó chưa đủ để nói hai nhóm khác nhau: phải kiểm định *hiệu* của chúng.
# %%
import os, numpy as np, pandas as pd
from scipy.stats import t as T
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
V = pd.read_parquet(TAM + 'V.parquet'); V['y'] = 100.*V.doi; O = ['hang','corridor','t']; ON = O + ['ngay','tr_ngay']; O0 = O + ['tr_ngay']; LON = ['westernunion','moneygram','ria']
V = V[V.kenh.isin(['so','quay'])].copy(); V['so'] = (V.kenh=='so').astype(float); HANG = np.sort(V.hang.unique())
def hai_ben(x, g): m = x.groupby(g).so.transform('mean'); return (m > 0) & (m < 1)
def dong_gop(x, g):
    """Tử số và mẫu số của ước lượng trong nhóm, cộng theo hãng."""
    x = x[hai_ben(x, g)]; q = x.groupby(g); a = x.y - q.y.transform('mean'); b = x.so - q.so.transform('mean')
    z = pd.DataFrame({'h': x.hang, 'A': a*b, 'D': b*b}).groupby('h').sum().reindex(HANG).fillna(0); return z.A.to_numpy(), z.D.to_numpy()
def nhom(x):
    x = x[hai_ben(x, O)].copy(); x['c'] = hai_ben(x, ON); x['oc'] = x.groupby(O).c.transform('max'); x['c0'] = hai_ben(x, O0); x['oc0'] = x.groupby(O).c0.transform('max')
    return {'gộp': dong_gop(x, O), 'cùng': dong_gop(x[x.c], ON), 'khác': dong_gop(x[~x.oc], O), 'cùng0': dong_gop(x[x.c0], O0), 'khác0': dong_gop(x[~x.oc0], O)}
def to_hop(P):
    """Tổ hợp tuyến tính các ước lượng dùng chung cụm hãng. CV1: gộp cụm thông thường; CV3: jackknife bỏ từng hãng, thận trọng hơn khi ít cụm hiệu dụng."""
    b = sum(c*A.sum()/D.sum() for c, A, D in P); co = np.where(sum(D for _, A, D in P) > 0)[0]; n = len(co); q = T.ppf(.975, n-1)
    e = sum(c*(A - A.sum()/D.sum()*D)/D.sum() for c, A, D in P); s1 = np.sqrt((e**2).sum()*n/(n-1))
    J = np.array([sum(c*(A.sum()-A[i])/(D.sum()-D[i]) for c, A, D in P) for i in co]); s3 = np.sqrt((n-1)/n*((J-b)**2).sum())
    return n, b, b-q*s1, b+q*s1, b-q*s3, b+q*s3
S = {'Mọi hãng': nhom(V), 'Ngoài ba hãng lớn': nhom(V[~V.hang.isin(LON)]), 'Đại lý': nhom(V[(V.so==1)|(V.kenh_goc=='agent')]), 'Đại lý, ngoài ba hãng lớn': nhom(V[((V.so==1)|(V.kenh_goc=='agent')) & ~V.hang.isin(LON)]), 'Chi nhánh ngân hàng': nhom(V[(V.so==1)|(V.kenh_goc=='bank branch')])}
r = []
for k, g in (('gộp','mọi ô'),('cùng','cùng ngày'),('khác','khác ngày'),('cùng0','cùng ngày ở quý trước'),('khác0','khác ngày ở quý trước')):
    for a in ('Mọi hãng','Ngoài ba hãng lớn'): r.append(('Mức', f'{a}, {g}', *to_hop([(1, *S[a][k])])))
for z, g in (('',''),('0',', theo ngày quý trước')):
    H = lambda a, c=1: [(c, *S[a]['khác'+z]), (-c, *S[a]['cùng'+z])]
    for a in S: r.append(('Khác ngày trừ cùng ngày', a+g, *to_hop(H(a))))
    r.append(('Hiệu của hai hiệu', 'Đại lý trừ ngân hàng'+g, *to_hop(H('Đại lý') + H('Chi nhánh ngân hàng', -1))))
    r.append(('Hiệu của hai hiệu', 'Đại lý trừ ngân hàng, ngoài ba hãng lớn'+g, *to_hop(H('Đại lý, ngoài ba hãng lớn') + H('Chi nhánh ngân hàng', -1))))
R = pd.DataFrame(r, columns=['Loại','So sánh','Số hãng','Ước lượng','CI dưới','CI trên','CI dưới, jackknife','CI trên, jackknife']); R.to_csv(OUT + '92_hieu_giua_nhom.csv', index=False, encoding='utf-8-sig'); print(R.round(1).to_string())
# %% [markdown]
# ## 93. Báo giá không còn ở quý sau có làm lệch RQ2 không
# Mỗi báo giá có thu phí ở quý trước, trong ô có cả hai kênh. Báo giá biến mất được gán kết quả theo các giả định từ vừa đến cực đoan.
# %%

d = pd.read_parquet(TAM + 'd.parquet'); d = d[d.sheet=='moi']; Q = set(V.t.unique())
s = d[['dv','t','F']].rename(columns={'F':'F1'}); s['t'] -= 1; z = d[(d.F > 0) & d.kenh.isin(['so','quay']) & (d.t+1).isin(Q)].merge(s, on=['dv','t'], how='left')
z['so'] = (z.kenh=='so').astype(float); z['con'] = z.F1.notna(); z['y'] = np.where(z.con, 100.*((z.F1-z.F).abs() > .005), np.nan); z = z[hai_ben(z, O)].copy()
def fe(w): x = z.assign(y=w); x = x[x.y.notna()]; n, b, a, c, _, _ = to_hop([(1, *dong_gop(x, O))]); return len(x), b, a, c
gan = lambda a, b: np.where(z.con, z.y, np.where(z.so==1, a, b)); q = z[z.con].groupby('so').y.mean(); r = [('Tỷ lệ còn quan sát được ở quý sau (%)', *fe(100.*z.con)), ('Chỉ báo giá còn quan sát được', *fe(z.y))]
for k in (2, 3): r.append((f'Báo giá mất đổi phí gấp {k} lần báo giá còn lại', *fe(gan(k*q[1], k*q[0]))))
r += [('Mọi báo giá mất đều đổi phí', *fe(gan(100., 100.))), ('Mọi báo giá mất đều giữ phí', *fe(gan(0., 0.))), ('Cực đoan: chỉ báo giá số bị mất là đổi phí', *fe(gan(100., 0.))), ('Cực đoan: chỉ báo giá quầy bị mất là đổi phí', *fe(gan(0., 100.)))]
print(z.groupby('so').con.mean()); R = pd.DataFrame(r, columns=['Giả định','Số báo giá','Kênh số trừ quầy','CI dưới','CI trên']); R.to_csv(OUT + '93_mat_mau.csv', index=False, encoding='utf-8-sig'); print(R.round(2).to_string())
# %% [markdown]
# ## 94. Chênh lệch tỷ giá: kênh số trừ quầy, theo ngày khảo sát
# Chênh lệch tỷ giá so giá của hãng với thị trường ở *ngày khảo sát*. Hai kênh khảo sát khác ngày thì đo với hai mức thị trường khác nhau, nên phải kiểm riêng.
# %%
W = V[(V.X > 0) & ~np.isclose(V.X, 1, atol=1e-6)].copy(); W['dm'] = (V.M - V.tr_M).abs(); r = []
for c in (.1, .5, 1):
    W['y'] = 100.*(W.dm > c)
    for a, x in (('Mọi hãng', W), ('Ngoài ba hãng lớn', W[~W.hang.isin(LON)]), ('Chi nhánh ngân hàng', W[(W.so==1)|(W.kenh_goc=='bank branch')])):
        g = nhom(x); r += [(c, a, t, *to_hop([(1, *g[k])])) for k, t in (('gộp','Mọi ô'),('cùng','Cùng ngày'),('khác','Khác ngày'))]
R = pd.DataFrame(r, columns=['Ngưỡng (điểm %)','Hãng','Ô','Số hãng','Kênh số trừ quầy','CI dưới','CI trên','CI dưới, jackknife','CI trên, jackknife']); R.to_csv(OUT + '94_chenh_lech_theo_ngay.csv', index=False, encoding='utf-8-sig'); print(R.round(2).to_string())
