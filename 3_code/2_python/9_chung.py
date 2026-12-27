"""Các hàm dùng chung cho mọi notebook: làm sạch và ghép dịch vụ, dựng biến dự báo, hai mô hình, mô phỏng khảo sát, suy luận cho phép so kênh số với quầy.
Mỗi định nghĩa chỉ được viết một lần ở đây. Notebook nào cần thì import, không chép lại."""
import re, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------- 1. Làm sạch và ghép dịch vụ ----------
# Bảy đặc điểm nhận diện dịch vụ. Sáu đặc điểm đầu có sẵn trong file. Đặc điểm thứ bảy là đồng tiền người nhận lấy: file không ghi, nên suy từ tỷ giá liên ngân hàng X.
KHOA = ['sheet','corridor','hang','tra','kenh_goc','nhan']
NGUONG_TIEN = 2.                                             # hai báo giá có X lệch nhau quá 2 lần được coi là hai đồng tiền
def dong_tien(x, nguong=np.log(NGUONG_TIEN)):
    """Theo từng mã, nối báo giá quý này với dòng tiền có X gần nhất ở lần thấy trước. Lệch quá ngưỡng thì mở dòng mới."""
    ra = np.empty(len(x), int); dong = []; lx_ = x.lx.to_numpy()          # dong: log X gần nhất của từng dòng tiền
    for _, ix in x.groupby('t', sort=True).indices.items():
        lx = lx_[ix]; nhom = np.r_[0, np.cumsum(np.diff(lx) > nguong)]; tam = [lx[nhom == j].mean() for j in range(nhom[-1]+1)]
        cap = sorted((abs(m-s), j, i) for j, m in enumerate(tam) for i, s in enumerate(dong) if abs(m-s) <= nguong); gan, da = {}, set()
        for _, j, i in cap:
            if j not in gan and i not in da: gan[j] = i; da.add(i)
        for j, m in enumerate(tam):
            if j not in gan: gan[j] = len(dong); dong.append(m)
            dong[gan[j]] = m
        ra[ix] = [gan[j] for j in nhom]
    return pd.Series(ra, index=x.index)
def kenh(s):
    if not isinstance(s, str): return 'khac'
    p = set(re.split(r'\s*,\s*', s)); so_ = {'internet','mobile phone','on-line','on mobile phone'}; q = {'agent','bank branch','post office branch','post office','at branch'}
    return 'so' if p <= so_ else 'quay' if p <= q else 'khac'
def dang_phi(r1, r2, tl):
    return np.select([(r1 == 0) & (r2 == 0), np.isclose(r1, r2, atol=.005), (r1 > 0) & (np.abs(r2/np.where(r1 > 0, r1, 1)/tl - 1) < .03)], ['khong_phi','co_dinh','ty_le'], 'hon_hop')
def ngay(s):
    a = pd.to_datetime(s.str.slice(0, 10), format='%Y-%m-%d', errors='coerce'); return a.fillna(pd.to_datetime(s, format='%d/%b/%Y', errors='coerce'))
def lam_sach(R, khoa=KHOA, tach_tien=True, trung='bo'):
    """R: báo giá gốc. Trả về D0 (trước khi bỏ mã có nhiều báo giá), d (báo giá sạch), P (mọi cặp quý liền nhau), V (mẫu chính), dem (số dòng sau từng bước).
    Bài dùng giá trị mặc định. Các tham số chỉ để thử định nghĩa dịch vụ khác."""
    R = R.copy(); R.columns = [{'cc1 lcu amount':'A','cc1 lcu fee':'F','cc1 lcu fx rate':'ty_gia_khach','cc1 fx margin':'M','cc1 total cost %':'C','cc1 lcu code':'tien','cc2 lcu amount':'A2','cc2 lcu fee':'F2','inter lcu bank fx':'X','payment instrument':'tra','access point':'kenh_goc','pickup method':'nhan','speed actual':'toc_do'}.get(c, c) for c in R.columns]
    dem = [('Báo giá trong file gốc', len(R))]
    for k in ('tra','kenh_goc','nhan','toc_do','firm_type','transparent'): R[k] = R[k].str.lower().str.strip()
    R['hang'] = R.firm.str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
    R['hang'] = R.hang.replace({'transferwise': 'wise',            # TransferWise đổi tên thành Wise năm 2021
        'dahabshil': 'dahabshiil', 'santanderenvos': 'santanderenvios', 'akbarmoneychange': 'akbarmoneychanger', 'uniquexchange': 'uniqueexchange', 'punjabinationalbank': 'punjabnationalbank', 'expressmoney': 'xpressmoney', 'lyca': 'lycaremit', 'lebaramoney': 'lebara'})   # cùng hãng, file gốc viết khác nhau
    R['t'] = R.period.str[:4].astype(int)*4 + R.period.str[5].astype(int) - 1; R['nam'] = R.period.str[:4].astype(int)
    d = R[R.transparent == 'yes'].copy(); dem.append(('Bỏ dịch vụ không công bố tỷ giá', len(d)))
    d = d[(d.A > 0) & d.F.notna() & d.M.notna() & (d.F >= 0)]; dem.append(('Bỏ dòng thiếu số tiền gửi, phí, chênh lệch tỷ giá, hoặc phí âm', len(d)))
    d['dv0'] = ''
    for k in khoa: d['dv0'] = d.dv0 + d[k].fillna('').astype(str) + '|'
    d['lx'] = np.log(d.X.where(d.X > 0)).fillna(0); d = d.sort_values(['dv0','t','lx'], kind='stable').reset_index(drop=True)
    nhieu = d.groupby('dv0').lx.transform(lambda s: s.max()-s.min()) > np.log(NGUONG_TIEN)
    d['dong_tien'] = 0; d.loc[nhieu, 'dong_tien'] = pd.concat([dong_tien(x) for _, x in d[nhieu].groupby('dv0')])
    d['dv'] = d.dv0 + d.dong_tien.astype(str) if tach_tien else d.dv0
    d['tra_noi_te'] = d.X / d.groupby(['sheet','corridor','period']).X.transform('max') > .5   # chỉ dùng để chọn báo giá nội tệ khi vẽ hình và khi so với tỷ giá ECB, không dùng để ghép
    d = d.drop_duplicates(['dv','t','A','F','M','C','ty_gia_khach']); dem.append(('Bỏ dòng trùng dịch vụ, quý và giá', len(d)))
    D0 = d.copy()
    if trung == 'bo': d = d[~d.duplicated(['dv','t'], keep=False)]            # cách dùng trong bài
    else: d = d.sort_values(['dv','t','F' if trung == 'thap' else 'id'], kind='stable').drop_duplicates(['dv','t'])   # chỉ để thử: giữ báo giá có phí thấp nhất, hoặc báo giá có số thứ tự nhỏ nhất
    dem.append(('Bỏ dịch vụ có nhiều báo giá khác nhau trong cùng quý (không ghép chắc chắn được)', len(d)))
    d['kenh'] = d.kenh_goc.map({s: kenh(s) for s in d.kenh_goc.unique()})
    d['dang'] = np.where(d.F2.isna() | ~(d.A2 > 0), 'thieu', dang_phi(d.F, d.F2.fillna(-1), d.A2/d.A))
    d['ngay'] = ngay(d.date)
    d = d.sort_values(['dv','t']).reset_index(drop=True); g = d.groupby('dv')
    for k in ('t','A','F','M','C','X','ty_gia_khach','ngay','dang','toc_do'): d['tr_'+k] = g[k].shift()
    P = d[(d.t - d.tr_t == 1)].copy(); dem.append(('Cặp quý liền nhau của cùng dịch vụ', len(P)))
    P = P[np.isclose(P.A, P.tr_A)]; dem.append(('Trong đó số tiền gửi không đổi', len(P)))
    P['doi'] = (P.F - P.tr_F).abs() > .005                       # phí nội tệ đổi hơn nửa xu
    P['co_phi'] = P.tr_F > 0                                   # chọn mẫu theo phí quý TRƯỚC; nếu dùng cả phí quý sau thì mọi dịch vụ đang miễn phí chỉ lọt vào mẫu khi có đổi phí
    P['dm'] = P.M - P.tr_M; P['dx'] = 100*np.log(P.X/P.tr_X); P['dr'] = 100*np.log(P.ty_gia_khach/P.tr_ty_gia_khach); P['ngay_cach'] = (P.ngay - P.tr_ngay).dt.days
    P['chep_lai'] = (P.dx.abs() > .5) & (P.dr == 0)               # tỷ giá thị trường đã đổi mà tỷ giá báo khách y nguyên
    P['gd2'] = np.where(P.t >= 2021*4+1, 'sau', 'truoc')           # từ Q2/2021 cách thu thập đổi: khảo sát trải ra nhiều tuần thay vì vài ngày
    V = P[(P.sheet == 'moi') & P.co_phi].copy(); dem.append(('Mẫu chính: từ Q2/2016, dịch vụ có thu phí ở quý trước', len(V)))
    return D0, d, P, V, dem

# ---------- 2. Biến và mô hình của RQ4 ----------
MU = .15                     # tần suất đổi phí giả định khi chưa có lịch sử; chọn trước, không ước lượng từ dữ liệu kiểm tra (độ nhạy ở file 98)
SO = [c for t in ('h','hl','hhl','dvu','ng','hng','hk') for c in (t, t+'_ky_truoc')] + ['tuoi','tuoi_thieu','so_ky','phi_pct','tr_M','tr_C','so_voi_hl','ab_dx_truoc']
NH = ['kenh','tra','nhan','firm_type','tr_dang','duoi','quy']
def qua_khu(V, k, ten, mu, m=10):
    """Tần suất đổi phí của nhóm k, chỉ tính các quý TRƯỚC quý đang đoán, kéo về mức mu với sức nặng m quan sát."""
    a = V.groupby(k+['t']).y.agg(['sum','size']).reset_index(); g = a.groupby(k)
    a['s'] = g['sum'].cumsum()-a['sum']; a['n'] = g['size'].cumsum()-a['size']; a['tl'] = g['sum'].shift()/g['size'].shift(); a['cach'] = a.t-g.t.shift()
    a[ten] = (a.s+m*mu)/(a.n+m); a[ten+'_ky_truoc'] = a.tl.where(a.cach == 1)
    return V.merge(a[k+['t',ten,ten+'_ky_truoc']], on=k+['t'], how='left', validate='m:1')
def dac_trung(V, d, mu=MU):
    """Thêm các biến chỉ dùng thông tin có trước quý đang đoán."""
    V = V.sort_values(['dv','t']).reset_index(drop=True); V['y'] = V.doi.astype(int)
    for k, t in ((['hang'],'h'),(['corridor'],'hl'),(['hang','corridor'],'hhl'),(['dv'],'dvu'),(['source_code'],'ng'),(['hang','source_code'],'hng'),(['hang','kenh'],'hk')): V = qua_khu(V, k, t, mu, 3 if t=='dvu' else 10)
    g = V.groupby('dv'); V['so_ky'] = g.cumcount(); last = V.t.where(V.y==1).groupby(V.dv).ffill().groupby(V.dv).shift(); V['tuoi'] = V.t-last; V['tuoi_thieu'] = V.tuoi.isna().astype(int); V['tuoi'] = V.tuoi.fillna(V.so_ky+1).clip(upper=20)
    V['phi_pct'] = 100*V.tr_F/V.A; V['duoi'] = np.select([(V.tr_F*100).round()%100 == 0, (V.tr_F*100).round()%100 == 99], ['chan','99'], 'khac')
    d0 = d[d.sheet=='moi']; md = d0.groupby(['corridor','t']).C.median().rename('md').reset_index(); md['t'] += 1
    V = V.merge(md, on=['corridor','t'], how='left'); V['so_voi_hl'] = V.tr_C-V.md; V['ab_dx'] = V.dx.abs().clip(upper=30); V['ab_dx_truoc'] = V.groupby('dv').ab_dx.shift(); V['quy'] = V.t%4
    for c in NH: V[c] = V[c].fillna('thieu').astype(str).astype('category')
    return V
def quy_tac_vua_doi(x, mu=MU):
    """Dịch vụ vừa đổi phí quý trước xếp trên. Trong mỗi nhóm xếp theo tần suất. dvu*(so_ky+3)-3*mu là số lần đổi thật của dịch vụ (gỡ phần đã kéo về mu)."""
    return x.dvu_ky_truoc.fillna(0) + .01*((x.dvu*(x.so_ky+3)-3*mu)+5*x.hng)/(x.so_ky+5)
def cay(tr, te, c, seed=0, **kw):
    p = dict(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=300, subsample=.8, subsample_freq=1, colsample_bytree=.6, verbose=-1, n_jobs=4, random_state=seed); p.update(kw); return lgb.LGBMClassifier(**p).fit(tr[c], tr.y).predict_proba(te[c])[:,1]
def logit(tr, te):
    med = tr[SO].median(); f = make_pipeline(make_column_transformer((StandardScaler(), SO), (OneHotEncoder(handle_unknown='ignore', min_frequency=200), NH)), LogisticRegression(C=.1, max_iter=400)); return f.fit(tr[SO+NH].fillna(med), tr.y).predict_proba(te[SO+NH].fillna(med))[:,1]

# ---------- 3. Mô phỏng khảo sát luân phiên ----------
def mo_phong(P, cs, q, seed=0, T0=2019*4, gia_so=1., ngan=False):
    """Mỗi quý từ T0 chỉ khảo sát lại phần q của số dịch vụ, chọn theo cách cs. Trả về sai số của phí đang ghi, theo hãng và quý."""
    r = np.random.default_rng(seed); ds = pd.Index(P.dv.unique()); N = len(ds); P = P.assign(i=ds.get_indexer(P.dv)); hs = pd.factorize(P.drop_duplicates('i').set_index('i').hang.sort_index())[0]; H = hs.max()+1; b, bm, ev, ex, vua = (np.zeros(N) for _ in range(5)); lan = np.full(N,-1); kq = []
    for t, g in P.groupby('t'):
        i, F, A, M, so = g.i.to_numpy(), g.F.to_numpy(), g.A.to_numpy(), g.M.to_numpy(), (g.kenh=='so').to_numpy(); moi = lan[i]<0; b[i[moi]] = g.tr_F.to_numpy()[moi]; bm[i[moi]] = g.tr_M.to_numpy()[moi]; lan[i[moi]] = t-1; w = np.where(so, gia_so, 1.)
        if t<T0: s = np.ones(len(i), bool)
        else:
            k = t-lan[i]; ph = (np.bincount(hs,ev,minlength=H)+1.5)/(np.bincount(hs,ex,minlength=H)+10); p = np.clip((ev[i]+3*ph[hs[i]])/(ex[i]+3),.001,.95); n = 1e-6*r.random(len(i)); z = {'ngau':n,'xoay':k+n,'tan':p+n,'cho':1-(1-p)**k+n,'phi':(1-(1-p)**k)*b[i]/A+1e-3*n,'lai':k+1e3*so+n}.get(cs)
            if cs=='tyle': z = np.log(np.maximum(r.random(len(i)),1e-12))/p     # chỉ rút số ngẫu nhiên khi cần, để không làm đổi kết quả của các cách khác
            od = np.argsort(-z); s = np.zeros(len(i), bool)
            if ngan: s[od[np.cumsum(w[od])<=q*w.sum()]] = True
            else: s[od[:int(round(q*len(i)))]] = True
        j = i[s]; ch = np.abs(F-b[i])>.005; ev[j] += ch[s]; ex[j] += t-lan[j]; b[j] = F[s]; bm[j] = M[s]; lan[j] = t
        if t>=T0: e1 = 100*(F-b[i])/A; kq.append(pd.DataFrame({'h':hs[i],'t':t,'phi':np.abs(e1),'tong':np.abs(e1+M-bm[i])}))
    return pd.concat(kq)

# ---------- 4. Phép so kênh số với quầy trong cùng nhóm (RQ2) ----------
def hai_ben(x, g):
    """Đánh dấu các dòng thuộc nhóm g có cả kênh số (so = 1) và quầy (so = 0)."""
    m = x.groupby(g).so.transform('mean'); return (m > 0) & (m < 1)
def dong_gop(x, g, c='y'):
    """Phần đóng góp của từng hãng vào ước lượng trong nhóm: A là tử số, D là mẫu số. Ước lượng = tổng A / tổng D."""
    x = x[hai_ben(x, g)]; q = x.groupby(g); a = x[c]-q[c].transform('mean'); b = x.so-q.so.transform('mean')
    z = pd.DataFrame({'h': x.hang, 'A': a*b, 'D': b*b}).groupby('h').sum(); return z.A, z.D
def hang_hieu_dung(D): D = np.asarray(D); return 1/((D/D.sum())**2).sum()
def p_wild(A, D, B=9999, h=0.):
    """p của wild cluster bootstrap áp giả thuyết ước lượng bằng h: nhân phần đóng góp của mỗi hãng với +1 hoặc -1 (dấu Rademacher)."""
    A, D = np.asarray(A), np.asarray(D); S = D.sum(); a = A-h*D; se = lambda e: np.sqrt((e**2).sum(-1))/S; W = np.random.default_rng(1).choice([-1.,1.], (B,len(A)))
    w = W*a; bs = w.sum(1)/S; b0 = a.sum()/S; return np.mean(np.abs(bs/se(w-bs[:,None]*D)) >= abs(b0/se(a-b0*D)))
