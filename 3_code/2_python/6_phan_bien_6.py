# %% [markdown]
# # Notebook phản biện 6
# Chạy SAU `0_do_cung_gia.ipynb`. Lượt tự phản biện 4 (26/12/2026). Mục 5.7 trước đây chỉ thử các quy tắc đơn giản trong mô phỏng nhiều kỳ, nhưng lại kết luận về "mô hình dự báo". Ở đây mô hình được đưa vào chính vòng lặp đó, và thử thêm cách khảo sát hai bước. Mã mô phỏng viết lại từ đầu, không dùng lại hàm cũ.
# %%
import os, numpy as np, pandas as pd, lightgbm as lgb
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten): d.to_csv(OUT+ten+'.csv', index=False, encoding='utf-8-sig'); print('\n', ten); print(d.round(3).to_string()); return d
P = pd.read_parquet(TAM+'P.parquet'); P = P[P.sheet=='moi'].sort_values(['t','dv']).reset_index(drop=True)
ma = lambda s: pd.factorize(s)[0]
DV, HG, NG = ma(P.dv), ma(P.hang), ma(P.hang+'|'+P.source_code); N, H, G = DV.max()+1, HG.max()+1, NG.max()+1
F, F0, A, M, M0, T, SO = (P[c].to_numpy(float) for c in ('F','tr_F','A','M','tr_M','t','tr_t')); SO = (P.kenh=='so').to_numpy(float); RW = (P.source_code=='RWA').to_numpy()
IX = P.groupby('t').indices; TS = sorted(IX)
BIEN = ['số quý chờ','tần suất dịch vụ','tần suất hãng × nước gửi','tần suất hãng','lần trước có đổi','lần trước nhóm đổi bao nhiêu','mức phí','số quý đã biết','kênh số','mùa']
# %% [markdown]
# ## Trạng thái của cơ quan khảo sát: chỉ những gì đã xem
# %%
class Kho:
    def __init__(s): s.doi = np.zeros(N); s.quy = np.zeros(N); s.vua = np.zeros(N); s.phi = np.full(N,np.nan); s.cl = np.full(N,np.nan); s.lan = np.full(N,-1.); s.gd = np.zeros(G); s.gq = np.zeros(G); s.gv = np.zeros(G); s.hd = np.zeros(H); s.hq = np.zeros(H)
    def moi(s, ix, t): m = ix[s.lan[DV[ix]] < 0]; j = DV[m]; s.phi[j] = F0[m]; s.cl[j] = M0[m]; s.lan[j] = t-1     # dịch vụ mới: biết phí quý trước, như mô phỏng cũ
    def bien(s, ix, t):
        j, g, h = DV[ix], NG[ix], HG[ix]; pg = (s.gd[g]+1.5)/(s.gq[g]+10); ph = (s.hd[h]+1.5)/(s.hq[h]+10)
        return np.c_[t-s.lan[j], (s.doi[j]+5*pg)/(s.quy[j]+5), pg, ph, s.vua[j], s.gv[g], 100*s.phi[j]/A[ix], s.quy[j], SO[ix], np.full(len(ix), t%4)]
    def lech(s, ix): return np.abs(F[ix]-s.phi[DV[ix]])
    def xem(s, ix, t):
        j, g, h = DV[ix], NG[ix], HG[ix]; k = t-s.lan[j]; d = (s.lech(ix) > .005).astype(float); s.doi[j] += d; s.quy[j] += k; s.vua[j] = d; s.phi[j] = F[ix]; s.cl[j] = M[ix]; s.lan[j] = t
        n, a = np.bincount(g, minlength=G), np.bincount(g, d, G); s.gd += a; s.gq += np.bincount(g, k, G); s.gv[n>0] = (a/np.maximum(n,1))[n>0]; s.hd += np.bincount(h, d, H); s.hq += np.bincount(h, k, H)
# %% [markdown]
# ## Dữ liệu học trước khi mô phỏng bắt đầu
# Trước mốc bắt đầu, cơ quan có dữ liệu đầy đủ. Để mô hình biết chuyện gì xảy ra khi một dịch vụ bị bỏ qua nhiều quý, che ngẫu nhiên một phần các lần xem từ năm 2017. Đích thứ nhất: phí có khác mức đã ghi không. Đích thứ hai: lệch bao nhiêu điểm %, chặn ở 10.
# %%
def hoc_truoc(T0):
    X, Y, Z = [], [], []; r = np.random.default_rng(0)
    for q in (.2,.4,.7,1):
        s = Kho()
        for t in [t for t in TS if t < T0]:
            ix = IX[t]; s.moi(ix, t)
            if t >= 2017*4: X.append(s.bien(ix,t)); e = s.lech(ix); Y.append(e > .005); Z.append(np.minimum(100*e/A[ix],10)); s.xem(ix[r.random(len(ix)) < q], t)
            else: s.xem(ix, t)
    return X, Y, Z
def hoc(X, y, seed, muc): return lgb.train(dict(objective=muc, learning_rate=.05, num_leaves=15, min_data_in_leaf=200, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, verbose=-1, num_threads=4, seed=seed), lgb.Dataset(np.vstack(X), np.concatenate(y).astype(float)), 200)
KHO_HOC = {}
def chay(cs, q=.2, seed=0, T0=2019*4, bo=(), tr_buoc1=.5, giu=None, moi_ton=False):
    """cs: ngau, xoay, tan, xs (mô hình xác suất đổi), ss (mô hình sai số), hai (hai bước), hai_phi (hai bước nhân mức phí), cho (tần suất × thời gian chờ), cho_phi (nhân thêm mức phí).
    bo: các biến che khỏi mô hình. moi_ton: dịch vụ mới xuất hiện phải được khảo sát trước và tính vào ngân sách, thay vì được cho biết phí."""
    r = np.random.default_rng(seed); s = Kho(); o = []; ml = cs in ('xs','ss'); cot = [i for i, b in enumerate(BIEN) if b not in bo]
    if ml:
        if T0 not in KHO_HOC: KHO_HOC[T0] = hoc_truoc(T0)
        X, Y, Z = (list(a) for a in KHO_HOC[T0]); mh = None
    for t in TS:
        ix = IX[t] if giu is None else IX[t][giu[IX[t]]]; mo_ = s.lan[DV[ix]] < 0; s.moi(ix, t)
        if t < T0: s.xem(ix, t); continue
        n = int(round(q*len(ix))); nh = 1e-6*r.random(len(ix)) + (1e6*mo_ if moi_ton else 0); D = s.bien(ix, t); k = D[:,0]; f = np.clip(D[:,1],.001,.95); p = 1-(1-f)**k
        if ml:
            if mh is None or t%4 == 0: mh = hoc([x[:,cot] for x in X], Y if cs=='xs' else Z, seed, 'binary' if cs=='xs' else 'regression')     # học lại mỗi đầu năm, chỉ từ nơi đã xem
            ch = np.argsort(-(mh.predict(D[:,cot])+nh))[:n]; x = ix[ch]; e = s.lech(x); X.append(D[ch]); Y.append(e > .005); Z.append(np.minimum(100*e/A[x],10))
        elif cs in ('hai','hai_phi'):
            n1 = int(tr_buoc1*n); th = np.argsort(-(k+nh)); a, con = ix[th[:n1]], th[n1:]; d = (s.lech(a) > .005).astype(float); na, da = np.bincount(NG[a], minlength=G), np.bincount(NG[a], d, G)
            g = NG[ix[con]]; z = (da[g]+2*p[con])/(na[g]+2)*(D[con,6] if cs=='hai_phi' else 1)+nh[con]; ch = np.r_[th[:n1], con[np.argsort(-z)[:n-n1]]]
        else: ch = np.argsort(-({'ngau':0*k,'xoay':k,'tan':f,'cho':p,'cho_phi':p*D[:,6]}[cs]+nh))[:n]
        s.xem(ix[ch], t); e = 100*s.lech(ix)/A[ix]; o.append(pd.DataFrame(dict(t=t, h=HG[ix], e=e, chan=np.minimum(e,5), sai=100.*(e > 1e-9)*(s.lech(ix) > .005), tong=np.abs(100*F[ix]/A[ix]+M[ix]-100*s.phi[DV[ix]]/A[ix]-s.cl[DV[ix]]))))
    return pd.concat(o)
tb = lambda x: x.groupby('t')[['e','chan','sai','tong']].mean().mean()
CS = (('Ngẫu nhiên','ngau'),('Ưu tiên nơi tần suất cao','tan'),('Xoay vòng','xoay'),('Hai bước','hai'),('Hai bước, nhân mức phí','hai_phi'),('LightGBM: xác suất phí đã đổi','xs'),('LightGBM: sai số dự kiến','ss'))
# %% [markdown]
# ## Bảng 95. So bảy cách chọn, năm lượt mỗi cách
# %%
o = []; KQ = {}
for q in (.1,.2,.3,.5):
    for ten, c in CS:
        R = [chay(c,q,s) for s in range(5)]; v = pd.DataFrame([tb(x) for x in R])
        if q == .2: KQ[c] = pd.concat(R).groupby(['t','h'])[['e','chan','sai']].agg(['sum','size']).reset_index()
        o.append((ten, q, v.e.mean(), v.e.min(), v.e.max(), v.chan.mean(), v.sai.mean(), v.tong.mean()))
S = luu(pd.DataFrame(o, columns=['Cách chọn','Tỷ lệ','Sai số phí','Lượt thấp nhất','Lượt cao nhất','Sai số chặn 5 điểm','% phí ghi sai','Sai số tổng chi phí']), '95_mo_phong_mo_hinh')
# %% [markdown]
# ## Bảng 95b. Khoảng tin cậy của mức chênh với xoay vòng, khảo sát 20%, lấy mẫu lại theo hãng
# %%
ts = sorted(KQ['xoay'].t.unique()); r = np.random.default_rng(1); W = [np.bincount(r.integers(0,H,H), minlength=H).astype(float) for _ in range(2000)]; o = []
def ma_tran(c, m): z = KQ[c]; a, b = np.zeros((len(ts),H)), np.zeros((len(ts),H)); i = np.searchsorted(ts, z.t); a[i,z.h] = z[(m,'sum')]; b[i,z.h] = z[(m,'size')]; return a, b
for m, tm in (('e','Sai số phí'),('chan','Sai số chặn 5 điểm'),('sai','% phí ghi sai')):
    a0, b0 = ma_tran('xoay', m); gt = lambda a, b, w: (a@w/(b@w)).mean()
    for ten, c in CS[3:]: a, b = ma_tran(c, m); v = [gt(a,b,w)-gt(a0,b0,w) for w in W]; u = np.ones(H); o.append((tm, ten, gt(a,b,u)-gt(a0,b0,u), *np.percentile(v,[2.5,97.5])))
luu(pd.DataFrame(o, columns=['Thước đo','Cách chọn trừ xoay vòng','Chênh lệch','CI dưới','CI trên']), '95b_mo_phong_mo_hinh_ci')
# %% [markdown]
# ## Bảng 95c. Đổi mốc bắt đầu, bỏ Rwanda, bỏ bớt biến
# %%
o = []
for tm, kw in (('Bắt đầu 2018',dict(T0=2018*4)),('Bắt đầu quý 3/2021',dict(T0=2021*4+2)),('Bắt đầu 2023',dict(T0=2023*4)),('Bỏ Rwanda',dict(giu=~RW))): o.append((tm, *[np.mean([tb(chay(c,.2,s,**kw)).e for s in range(3)]) for c in ('xoay','hai_phi','ss')]))
luu(pd.DataFrame(o, columns=['Phép thử','Xoay vòng','Hai bước, nhân mức phí','LightGBM: sai số dự kiến']), '95c_mo_phong_mo_hinh_vung')
o = [(t, np.mean([tb(chay('ss',.2,s,bo=b)).e for s in range(3)])) for t, b in (('Đủ biến',()),('Không biết số quý chờ',('số quý chờ',)),('Không biết mức phí',('mức phí',)),('Không biết lịch sử của hãng',tuple(BIEN[2:4]+BIEN[5:6])),('Không biết lịch sử của dịch vụ',('tần suất dịch vụ','lần trước có đổi','số quý đã biết')))]
o += [(f'Hai bước, nhân mức phí; bước đầu {int(100*b)}%', np.mean([tb(chay('hai_phi',.2,s,tr_buoc1=b)).e for s in range(3)])) for b in (.25,.5,.75)]
luu(pd.DataFrame(o, columns=['Cách làm','Sai số phí']), '95d_mo_phong_bo_bien')
# %% [markdown]
# ## Bảng 95e. Đối thủ công bằng hơn, và khi dịch vụ mới cũng tốn ngân sách
# "Ưu tiên nơi tần suất cao" không tính thời gian chờ nên là đối thủ yếu. Đối thủ chính là tần suất × thời gian chờ. Các bảng trên cho cơ quan biết sẵn phí của dịch vụ vừa xuất hiện. Ở nửa sau của bảng này, dịch vụ mới phải được khảo sát trước và chiếm chỗ trong 20%.
# %%
o = []; CS2 = (('Ngẫu nhiên','ngau'),('Ưu tiên nơi tần suất cao','tan'),('Tần suất × thời gian chờ','cho'),('Tần suất × thời gian chờ × mức phí','cho_phi'),('Xoay vòng','xoay'),('Hai bước, nhân mức phí','hai_phi'),('LightGBM: sai số dự kiến','ss'))
for tn, ton in (('Biết sẵn phí của dịch vụ mới',False),('Dịch vụ mới tốn ngân sách',True)):
    KQ = {c: pd.concat([chay(c,.2,s,moi_ton=ton) for s in range(5)]).groupby(['t','h'])[['e','chan','sai']].agg(['sum','size']).reset_index() for _, c in CS2}; u = np.ones(H)
    for ten, c in CS2:
        z = []
        for m in ('e','sai'): a0, b0 = ma_tran('xoay', m); a, b = ma_tran(c, m); v = [gt(a,b,w)-gt(a0,b0,w) for w in W]; z += [gt(a,b,u), gt(a,b,u)-gt(a0,b0,u), *np.percentile(v,[2.5,97.5])]
        o.append((tn, ten, *z))
luu(pd.DataFrame(o, columns=['Giả định','Cách chọn','Sai số phí','Trừ xoay vòng','CI dưới','CI trên','% phí ghi sai','% ghi sai, trừ xoay vòng','CI dưới, % ghi sai','CI trên, % ghi sai']), '95e_doi_thu_cong_bang')
L_ = np.full(N,False); q = []
for t in TS:
    j = DV[IX[t]]
    if t >= 2019*4: q.append((t, 100*(~L_[j]).mean()))
    L_[j] = True
q = pd.DataFrame(q, columns=['t','moi']); luu(pd.DataFrame([('Trung bình', q.moi.mean()), ('Trung vị', q.moi.median()), ('Cao nhất', q.moi.max()), ('Số quý mà dịch vụ mới vượt 20%', (q.moi>20).sum()), ('Số quý mô phỏng', len(q))], columns=['Tỷ lệ dịch vụ mới mỗi quý (%)','Giá trị']), '95f_dich_vu_moi');
