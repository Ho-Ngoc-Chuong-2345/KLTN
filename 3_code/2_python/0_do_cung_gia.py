# %% [markdown]
# # Phần 1. Dựng bộ dữ liệu ghép dịch vụ qua các quý
# Đầu vào duy nhất là file Excel gốc của World Bank. Đơn vị quan sát: một dịch vụ ở một quý. Đơn vị phân tích: một **cặp quý liền nhau** của cùng dịch vụ.
# %%
import os, re, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
XLSX = os.environ.get('RPW', '../../2_du_lieu/rpw_dataset_2011_2025_q3.xlsx')   # đường dẫn tính từ thư mục chứa file này
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
os.makedirs(OUT, exist_ok=True); os.makedirs(TAM, exist_ok=True); CACHE = TAM + 'rpw.parquet'   # đọc Excel mất khoảng 1 phút, nên lưu tạm
def luu(d, ten, index=False): d.to_csv(OUT + ten + '.csv', index=index, encoding='utf-8-sig'); return d
CHUNG = ['id','period','source_code','source_income','destination_code','firm','firm_type','cc1 lcu amount','cc1 lcu fee','cc1 lcu fx rate','cc1 fx margin','cc1 total cost %','cc1 lcu code','cc2 lcu amount','cc2 lcu fee','inter lcu bank fx','transparent','date','corridor']
if not os.path.exists(CACHE):
    b = pd.ExcelFile(XLSX); a = b.parse('Dataset (from Q2 2016)'); c = b.parse('Dataset (up to Q1 2016)')
    a = a[CHUNG + ['payment instrument','access point','pickup method','speed actual']].assign(sheet='moi')
    c = c[CHUNG + ['product','sending location','pick-up method','speed actual']].rename(columns={'product':'payment instrument','sending location':'access point','pick-up method':'pickup method'}).assign(sheet='cu')
    d = pd.concat([a, c], ignore_index=True)
    for k in d.columns[d.dtypes.astype(str).isin(['object','str','string'])]: d[k] = d[k].astype(str)
    d.to_parquet(CACHE)
R = pd.read_parquet(CACHE)
R.columns = [{'cc1 lcu amount':'A','cc1 lcu fee':'F','cc1 lcu fx rate':'ty_gia_khach','cc1 fx margin':'M','cc1 total cost %':'C','cc1 lcu code':'tien','cc2 lcu amount':'A2','cc2 lcu fee':'F2','inter lcu bank fx':'X','payment instrument':'tra','access point':'kenh_goc','pickup method':'nhan','speed actual':'toc_do'}.get(c, c) for c in R.columns]
dem = [('Báo giá trong file gốc', len(R))]
for k in ('tra','kenh_goc','nhan','toc_do','firm_type','transparent'): R[k] = R[k].str.lower().str.strip()
R['hang'] = R.firm.str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
R['hang'] = R.hang.replace({'transferwise': 'wise',            # TransferWise đổi tên thành Wise năm 2021
    'dahabshil': 'dahabshiil', 'santanderenvos': 'santanderenvios', 'akbarmoneychange': 'akbarmoneychanger', 'uniquexchange': 'uniqueexchange', 'punjabinationalbank': 'punjabnationalbank', 'expressmoney': 'xpressmoney', 'lyca': 'lycaremit', 'lebaramoney': 'lebara'})   # cùng hãng, file gốc viết khác nhau
R['t'] = R.period.str[:4].astype(int)*4 + R.period.str[5].astype(int) - 1; R['nam'] = R.period.str[:4].astype(int)
d = R[R.transparent == 'yes'].copy(); dem.append(('Bỏ dịch vụ không công bố tỷ giá', len(d)))
d = d[(d.A > 0) & d.F.notna() & d.M.notna() & (d.F >= 0)]; dem.append(('Bỏ dòng thiếu số tiền gửi, phí, chênh lệch tỷ giá, hoặc phí âm', len(d)))
# Bảy đặc điểm nhận diện dịch vụ. Sáu đặc điểm đầu có sẵn trong file. Đặc điểm thứ bảy là đồng tiền người nhận lấy: file không ghi, nên suy từ tỷ giá liên ngân hàng X.
KHOA = ['sheet','corridor','hang','tra','kenh_goc','nhan']; d['dv0'] = ''
for k in KHOA: d['dv0'] = d.dv0 + d[k].fillna('').astype(str) + '|'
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
d['lx'] = np.log(d.X.where(d.X > 0)).fillna(0); d = d.sort_values(['dv0','t','lx'], kind='stable').reset_index(drop=True)
nhieu = d.groupby('dv0').lx.transform(lambda s: s.max()-s.min()) > np.log(NGUONG_TIEN)
d['dong_tien'] = 0; d.loc[nhieu, 'dong_tien'] = pd.concat([dong_tien(x) for _, x in d[nhieu].groupby('dv0')])
d['dv'] = d.dv0 + d.dong_tien.astype(str)
d['tra_noi_te'] = d.X / d.groupby(['sheet','corridor','period']).X.transform('max') > .5   # chỉ dùng để chọn báo giá nội tệ khi vẽ hình và khi so với tỷ giá ECB, không dùng để ghép
d = d.drop_duplicates(['dv','t','A','F','M','C','ty_gia_khach']); dem.append(('Bỏ dòng trùng dịch vụ, quý và giá', len(d)))
trung = d.duplicated(['dv','t'], keep=False); d = d[~trung]; dem.append(('Bỏ dịch vụ có nhiều báo giá khác nhau trong cùng quý (không ghép chắc chắn được)', len(d)))
def kenh(s):
    if not isinstance(s, str): return 'khac'
    p = set(re.split(r'\s*,\s*', s)); so_ = {'internet','mobile phone','on-line','on mobile phone'}; q = {'agent','bank branch','post office branch','post office','at branch'}
    return 'so' if p <= so_ else 'quay' if p <= q else 'khac'
d['kenh'] = d.kenh_goc.map({s: kenh(s) for s in d.kenh_goc.unique()})
def dang_phi(r1, r2, tl):
    return np.select([(r1 == 0) & (r2 == 0), np.isclose(r1, r2, atol=.005), (r1 > 0) & (np.abs(r2/np.where(r1 > 0, r1, 1)/tl - 1) < .03)], ['khong_phi','co_dinh','ty_le'], 'hon_hop')
d['dang'] = np.where(d.F2.isna() | ~(d.A2 > 0), 'thieu', dang_phi(d.F, d.F2.fillna(-1), d.A2/d.A))
def ngay(s):
    a = pd.to_datetime(s.str.slice(0, 10), format='%Y-%m-%d', errors='coerce'); return a.fillna(pd.to_datetime(s, format='%d/%b/%Y', errors='coerce'))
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
S = luu(pd.DataFrame(dem, columns=['Bước','Số dòng']), '01_so_dong')
d.to_parquet(TAM + 'd.parquet'); P.to_parquet(TAM + 'P.parquet'); V.to_parquet(TAM + 'V.parquet')
tq = luu(pd.DataFrame([('Số cặp quý', len(V)), ('Số dịch vụ', V.dv.nunique()), ('Số hãng', V.hang.nunique()), ('Số hành lang', V.corridor.nunique()), ('Nước gửi', V.source_code.nunique()), ('Nước nhận', V.destination_code.nunique()), ('Số lần đổi phí', int(V.doi.sum())), ('Khoảng cách trung vị giữa hai lần khảo sát (ngày)', V.ngay_cach.median())], columns=['Chỉ số','Giá trị']), '02_tong_quan')
print(S.to_string()); print(tq.to_string())

# %% [markdown]
# # Phần 2. Giá cứng đến mức nào (RQ1)
# %%
import numpy as np, pandas as pd, os, warnings; warnings.filterwarnings('ignore')
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten, index=False): d.to_csv(OUT + ten + '.csv', index=index, encoding='utf-8-sig'); return d
d, P, V = (pd.read_parquet(f'{TAM}{k}.parquet') for k in ('d','P','V'))
B = 2000
def boot(df, f_so, f_mau, cum, B=B, seed=0):
    """CI 95% của một tỷ số tổng/tổng, lấy mẫu lại theo cụm."""
    a = pd.DataFrame({'s': np.asarray(f_so, float), 'm': np.asarray(f_mau, float), 'c': np.asarray(df[cum])}).groupby('c').sum().to_numpy()
    r = np.random.default_rng(seed); n = len(a); w = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(B)])
    t = w @ a; return np.percentile(t[:,0]/t[:,1], [2.5, 97.5])
quy = lambda p: -1/np.log(1-p)                              # thời gian giữ giá ngầm định (số quý), giả định xác suất đổi không đổi
def dong(ten, x):
    p = x.doi.mean(); a, b = boot(x, x.doi, np.ones(len(x)), 'hang'); return (ten, len(x), x.hang.nunique(), 100*p, 100*a, 100*b, quy(p))
r = [dong('Mẫu chính', V), dong('Trước Q2/2021', V[V.gd2=='truoc']), dong('Từ Q2/2021', V[V.gd2=='sau'])]
r += [dong('Tính cả dịch vụ không thu phí', P[P.sheet=='moi']), dong('Giai đoạn 2013–Q1/2016 (bảng hỏi cũ)', P[(P.sheet=='cu') & P.co_phi]),
      dong('Bỏ báo giá có dấu hiệu chép lại', V[~V.chep_lai]), dong('Bỏ Q2–Q4/2021', V[~V.period.isin(['2021_2Q','2021_3Q','2021_4Q'])]),
      dong('Chỉ cặp cách nhau 77–105 ngày', V[V.ngay_cach.between(77,105)]), dong('Cùng tốc độ chuyển ở cả hai quý', V[V.toc_do==V.tr_toc_do])]
x = V.copy(); rel = np.where(x.tr_F > 0, (x.F/x.tr_F.where(x.tr_F > 0) - 1).abs(), np.inf); x['doi'] = x.doi & (rel >= .01); r.append(dong('Chỉ tính thay đổi từ 1% trở lên', x))
x = V.copy(); x['doi'] = x.doi & (rel >= .05); r.append(dong('Chỉ tính thay đổi từ 5% trở lên', x))
T = pd.DataFrame(r, columns=['Mẫu','Số cặp','Số hãng','% đổi phí mỗi quý','CI dưới','CI trên','Số quý giữ phí ngầm định'])
for ten, k in (('Mỗi hãng một phiếu','hang'), ('Mỗi hành lang một phiếu','corridor')):
    g = V.groupby(k).doi.mean(); rg = np.random.default_rng(0); b = np.percentile([g.sample(frac=1, replace=True, random_state=rg.integers(1e9)).mean() for _ in range(B)], [2.5,97.5])
    T.loc[len(T)] = (ten, len(V), V.hang.nunique(), 100*g.mean(), 100*b[0], 100*b[1], quy(g.mean()))
luu(T, '10_tan_suat')
print(T.round(2).to_string())
# %% [markdown]
# ## Phí và chênh lệch tỷ giá: thành phần nào cứng hơn
# Chênh lệch tỷ giá luôn nhúc nhích vì tỷ giá thị trường thay đổi từng giờ, nên không so tần suất trực tiếp với phí. Hai cách đo: (a) dùng nhiều ngưỡng, (b) chỉ xét hành lang có tỷ giá gần như cố định (tỷ giá liên ngân hàng đổi dưới 0,1% giữa hai kỳ, có chuyển đổi tiền).
# %%
V['cung_tien'] = np.isclose(V.X, 1, atol=1e-6)
Kx = V[~V.cung_tien]; neo = Kx[Kx.dx.abs() < .1]
r = []
for ten, x in (('Mọi dịch vụ có đổi tiền', Kx), ('Tỷ giá gần như cố định', neo)):
    r.append((ten, len(x), 100*x.doi.mean(), *[100*(x.dm.abs() > h).mean() for h in (.1,.25,.5,1)], x.dm.abs().median()))
Tm = luu(pd.DataFrame(r, columns=['Mẫu','Số cặp','% đổi phí','% chênh lệch tỷ giá đổi trên 0,1 điểm','trên 0,25 điểm','trên 0,5 điểm','trên 1 điểm','Mức đổi trung vị (điểm %)']), '11_phi_va_ty_gia'); print(Tm.round(2).to_string())
ph = pd.crosstab(Kx.doi, Kx.dm.abs() > .5, normalize='all')*100; luu(ph.reset_index(), '11b_doi_cung_luc'); print(ph.round(1))
# %% [markdown]
# ## Độ lớn và hướng của thay đổi
# %%
Z = V[V.doi].copy(); Z['pct'] = 100*(Z.F/Z.tr_F.where(Z.tr_F > 0) - 1); Z['log'] = 100*np.log(Z.F.where(Z.F > 0)/Z.tr_F.where(Z.tr_F > 0)).abs(); Z['diem'] = 100*(Z.F-Z.tr_F)/Z.A
c = Z.dropna(subset=['log'])
Td = pd.DataFrame([('Số lần đổi phí', len(Z)), ('% là tăng phí', 100*(Z.F > Z.tr_F).mean()), ('% từ có phí về 0', 100*(Z.F == 0).mean()),
   ('Độ lớn trung vị (điểm log × 100)', c.log.median()), ('Độ lớn trung bình', c.log.mean()), ('% thay đổi dưới 1%', 100*(c.pct.abs() < 1).mean()), ('% thay đổi dưới 5%', 100*(c.pct.abs() < 5).mean()), ('% thay đổi trên 25%', 100*(c.pct.abs() > 25).mean()),
   ('Tăng: trung vị (%)', c.pct[c.pct > 0].median()), ('Giảm: trung vị (%)', c.pct[c.pct < 0].median()), ('Đổi trung vị, tính theo điểm % của số tiền gửi', Z.diem.abs().median())], columns=['Chỉ số','Giá trị']); luu(Td, '12_do_lon'); print(Td.round(2).to_string())
# Đảo chiều: đổi ở quý này rồi quay lại đúng phí cũ ở quý sau
n = P[P.sheet=='moi'].set_index(['dv','t']).F; Z['sau'] = n.reindex(pd.MultiIndex.from_arrays([Z.dv, Z.t+1])).to_numpy(); e = Z[Z.sau.notna()]
dao = pd.DataFrame([(k, len(x), 100*((x.sau-x.tr_F).abs() <= .005).mean()) for k, x in (('Mẫu chính', e), ('Trước Q2/2021', e[e.gd2=='truoc']), ('Từ Q2/2021', e[e.gd2=='sau']))], columns=['Mẫu','Số lần đổi có quý sau','% quay lại đúng phí cũ']); luu(dao, '13_dao_chieu'); print(dao.round(1).to_string())
V['dao'] = False; V.loc[e.index[(e.sau-e.tr_F).abs() <= .005], 'dao'] = True
V['tro_lai'] = (V.doi) & V.set_index(['dv','t']).index.isin([(a, b+1) for a, b in zip(V.dv[V.dao], V.t[V.dao])])
print('tần suất không tính đảo chiều', 100*(V.doi & ~V.dao & ~V.tro_lai).mean())
T.loc[len(T)] = ('Không tính các lần đổi tạm (quay lại phí cũ ngay quý sau)', len(V), V.hang.nunique(), *(100*(V.doi & ~V.dao & ~V.tro_lai).mean(), *[100*z for z in boot(V, V.doi & ~V.dao & ~V.tro_lai, np.ones(len(V)), 'hang')]), quy((V.doi & ~V.dao & ~V.tro_lai).mean())); luu(T, '10_tan_suat')
# %% [markdown]
# ## Xác suất đổi theo tuổi của mức phí
# Chỉ dùng các đợt giữ giá có thời điểm bắt đầu quan sát được (bắt đầu bằng một lần đổi phí), để tránh cắt trái.
# %%
W = V.sort_values(['dv','t']); W['noi'] = (W.groupby('dv').t.diff() == 1); W['dot0'] = (~W.noi).groupby(W.dv).cumsum()
def tuoi(x):
    a = np.full(len(x), np.nan); k = np.nan
    for i, v in enumerate(x): a[i] = k; k = 1 if v else k+1
    return a
W['tuoi'] = W.groupby(['dv','dot0']).doi.transform(lambda s: tuoi(s.to_numpy()))
H = W[W.tuoi.notna()].groupby('tuoi').doi.agg(['size','mean']); H = H[H['size'] >= 200].reset_index(); H['con_giu'] = 100*(1-H['mean']).cumprod(); H['mean'] *= 100; H.columns = ['Tuổi (quý)','Số cặp','% đổi phí ở tuổi này','% đợt giữ giá còn nguyên']
W['goc'] = W.groupby('hang').doi.transform('mean')
Hg = W[W.tuoi.between(1,12)].copy(); Hg['chuan'] = Hg.doi/Hg.goc                                   # loại một phần khác biệt giữa hãng
H['Tỷ số so với mức trung bình của chính hãng'] = Hg.groupby('tuoi').apply(lambda x: x.doi.sum()/x.goc.sum()).reindex(H['Tuổi (quý)']).to_numpy()
luu(H, '14_tuoi_gia'); print(H.round(2).head(16).to_string()); W[['tuoi']].to_parquet(TAM + 'tuoi.parquet')
# %% [markdown]
# ## Theo dạng biểu phí và điểm giá
# %%
r = []
for k, ten in (('co_dinh','Phí bằng nhau ở hai mức gửi'),('hon_hop','Phí khác nhau, không theo tỷ lệ'),('ty_le','Phí theo tỷ lệ số tiền')): r.append(dong(ten, V[V.tr_dang==k]))
w = V[V.hang=='wise']; r.append(dong('Theo tỷ lệ, bỏ Wise', V[(V.tr_dang=='ty_le') & (V.hang!='wise')])); r.append(dong('Không theo tỷ lệ, bỏ Wise', V[(V.tr_dang=='hon_hop') & (V.hang!='wise')]))
f = V.tr_F.round(2); xu = ((f*100).round().astype(int) % 100)
r += [dong('Phí cũ là số chẵn', V[(f > 0) & (xu == 0)]), dong('Phí cũ kết thúc bằng ,99', V[xu == 99]), dong('Phí cũ có đuôi khác', V[(f > 0) & ~xu.isin([0,99])])]
luu(pd.DataFrame(r, columns=T.columns.str.replace('Mẫu','Nhóm')), '15_dang_bieu_phi'); print(pd.DataFrame(r).round(2).to_string())
q = V.groupby(['period','kenh']).doi.mean().unstack()*100; q['tat_ca'] = V.groupby('period').doi.mean()*100; q['so_cap'] = V.groupby('period').size(); luu(q.reset_index(), '16_theo_quy')
# %% [markdown]
# ## Theo nhóm, theo năm, và phí đứng yên bao lâu nhìn từ một dịch vụ bất kỳ
# %%
VN = {'so':'Kênh số','quay':'Quầy','khac':'Nhiều kênh hoặc tổng đài'}; r = []
def them(nhom, k, x): r.append((nhom, *dong(k, x)))
for k, x in V.groupby('kenh'): them('Kênh', VN[k], x)
for k, ten in (('money transfer operator','Công ty chuyển tiền (MTO)'),('bank','Ngân hàng'),('post office','Bưu điện'),('mobile operator','Nhà mạng di động')): them('Loại hãng', ten, V[V.firm_type==k])
for k, ten in (('cash','Tiền mặt'),('bank account transfer','Chuyển khoản'),('debit card','Thẻ ghi nợ'),('credit card','Thẻ tín dụng'),('mobile money','Tiền di động')): them('Cách trả tiền', ten, V[V.tra==k])
for k, ten in (('cash','Tiền mặt'),('bank account','Tài khoản ngân hàng'),('mobile wallet','Ví di động')): them('Cách nhận tiền', ten, V[V.nhan==k])
G = luu(pd.DataFrame(r, columns=['Chia theo','Nhóm','Số cặp','Số hãng','% đổi phí mỗi quý','CI dưới','CI trên','Số quý giữ phí ngầm định']), '17_theo_nhom'); print(G.round(1).to_string())
y = V.groupby('nam').agg(so_cap=('doi','size'), doi=('doi','mean')); y['tang'] = V[V.F > V.tr_F+.005].groupby('nam').size()/y.so_cap; y['giam'] = y.doi-y.tang; y[['doi','tang','giam']] *= 100; luu(y.reset_index(), '18_theo_nam'); print(y.round(1).to_string())
W = V.sort_values(['dv','t']); o = []
for n_ in (1,2,4,8):
    s = W.groupby('dv'); w = s.doi.transform(lambda q: q.rolling(n_).sum()); lien = (W.t - s.t.shift(n_-1)) == n_-1; x = w[lien & w.notna()]; o.append((n_, len(x), 100*(x==0).mean()))
Y = luu(pd.DataFrame(o, columns=['Số quý liên tiếp','Số cửa sổ quan sát','% phí đứng yên suốt cửa sổ']), '19_dung_yen'); print(Y.round(1).to_string())

# %% [markdown]
# # Phần 3. Kênh số có đổi giá nhanh hơn quầy không (RQ2)
# %%
import numpy as np, pandas as pd, os, warnings, pyfixest as pf; warnings.filterwarnings('ignore')
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten, index=False): d.to_csv(OUT + ten + '.csv', index=index, encoding='utf-8-sig'); return d
V, P = (pd.read_parquet(f'{TAM}{k}.parquet') for k in ('V','P'))
V['y'] = 100.*V.doi; V['ym'] = 100.*(V.dm.abs() > .5); V['nuoc_quy'] = V.source_code+'_'+V.period; V['hl_quy'] = V.corridor+'_'+V.period; V['hang_hl'] = V.hang+'_'+V.corridor; V['hhq'] = V.hang_hl+'_'+V.period
K = V[V.kenh.isin(['so','quay'])].copy(); K['so'] = (K.kenh=='so').astype(int)
K['tra2'] = np.where(K.tra=='cash','tien_mat', np.where(K.tra.str.contains('cash'),'hon_hop', np.where(K.tra.str.contains('card') & ~K.tra.str.contains('bank'),'the', np.where(K.tra.str.contains('bank') & ~K.tra.str.contains('card'),'ngan_hang','khac'))))
r = []
def chay(ten, fml, x, y='y'):
    m = pf.feols(f'{y} ~ {fml}', x, vcov={'CRV1':'hang'}); t = m.tidy().loc['so']; ci = m.confint().loc['so']
    r.append((ten, y, m._N, x.hang.nunique(), t['Estimate'], t['Std. Error'], ci.iloc[0], ci.iloc[1], t['Pr(>|t|)']))
for y in ('y','ym'):
    chay('(1) So thô, theo quý', 'so | period', K, y)
    chay('(2) Cùng hành lang và quý', 'so | hl_quy', K, y)
    chay('(3) Cùng hãng và quý', 'so | hang^period', K, y)
    chay('(4) Cùng hãng, hành lang và quý', 'so | hhq', K, y)
    chay('(5) Như (4), chỉ trả từ tài khoản hoặc tiền mặt, nhận tiền mặt', 'so | hhq', K[K.tra2.isin(['tien_mat','ngan_hang']) & (K.nhan=='cash')], y)
    chay('(6) Như (4), bỏ Western Union', 'so | hhq', K[K.hang!='westernunion'], y)
    chay('(7) Như (4), trước Q2/2021', 'so | hhq', K[K.gd2=='truoc'], y)
    chay('(8) Như (4), từ Q2/2021', 'so | hhq', K[K.gd2=='sau'], y)
    chay('(9) Như (4), không tính đổi dưới 5% và báo giá chép lại' if y=='y' else '(9) Như (4), bỏ báo giá chép lại', 'so | hhq', K[~K.chep_lai].assign(y=lambda x: 100.*(x.doi & ~((x.F/x.tr_F.where(x.tr_F>0)-1).abs() < .05))), y)
T = luu(pd.DataFrame(r, columns=['Cách so','Biến','Số cặp','Số hãng','Kênh số trừ quầy','Sai số chuẩn','CI dưới','CI trên','p']), '20_kenh_so_quay'); print(T.round(3).to_string())
# %% [markdown]
# Kiểm tra bằng cách thứ hai: chỉ lấy ô (hãng, hành lang, quý) có cả hai kênh, trung bình trong ô, bootstrap theo hãng.
# %%
m = K.groupby(['hang','corridor','period','kenh']).y.mean().unstack().dropna(); a = m.reset_index(); a['h'] = a.so-a.quay; g = a.groupby('hang').h.agg(['sum','size']).to_numpy(); rg = np.random.default_rng(0)
b = [(lambda z: z[:,0].sum()/z[:,1].sum())(g[rg.integers(0,len(g),len(g))]) for _ in range(5000)]
cung = pd.DataFrame([('Số ô có cả hai kênh', len(m)), ('Số hãng', len(g)), ('Quầy, % đổi phí', m.quay.mean()), ('Kênh số, % đổi phí', m.so.mean()), ('Chênh lệch', a.h.mean()), ('CI dưới', np.percentile(b,2.5)), ('CI trên', np.percentile(b,97.5)), ('% ô mà hai kênh cùng đổi hoặc cùng giữ', 100*((m.so>0)==(m.quay>0)).mean()),
   ('% ô có quầy đổi khi kênh số đổi', 100*(m.quay[m.so>0]>0).mean()), ('% ô có quầy đổi khi kênh số giữ', 100*(m.quay[m.so==0]>0).mean()), ('Chênh lệch, mỗi hãng một phiếu', a.groupby('hang').h.mean().mean())], columns=['Chỉ số','Giá trị']); luu(cung, '21_so_trong_o'); print(cung.round(2).to_string())
# %% [markdown]
# ## Hãng thuần số so với hãng có quầy; và khác biệt giữa các hãng
# Hãng thuần số: trên 95% báo giá là kênh số. Hãng có quầy: dưới 50% kênh số. Còn lại là hãng hai kênh.
# %%
w = K.groupby('hang').agg(n=('y','size'), so=('so','mean'), tan=('y','mean'), hl=('corridor','nunique')); w['loai'] = np.select([w.so > .95, w.so < .5], ['Thuần số','Chủ yếu quầy'], 'Hai kênh')
def bh(x, B=3000):
    z = x[['y']].assign(h=x.hang).groupby('h').y.agg(['sum','size']).to_numpy(); r = np.random.default_rng(1); s = [(lambda q: q[:,0].sum()/q[:,1].sum())(z[r.integers(0,len(z),len(z))]) for _ in range(B)]; return np.percentile(s,[2.5,97.5])
K['loai'] = K.hang.map(w.loai); o = []
for l, x in list(K.groupby('loai')) + [('Thuần số, bỏ Wise', K[(K.loai=='Thuần số') & (K.hang!='wise')])]:
    o.append((l, x.hang.nunique(), len(x), x.y.mean(), *bh(x), x.groupby('hang').y.mean().mean()))
L = luu(pd.DataFrame(o, columns=['Loại hãng','Số hãng','Số cặp','% đổi phí','CI dưới','CI trên','Trung bình mỗi hãng một phiếu']), '22_loai_hang'); print(L.round(2).to_string())
hg = V.groupby('hang').agg(so_cap=('y','size'), so_hanh_lang=('corridor','nunique'), doi=('y','mean'), doi_ty_gia=('ym','mean'), ty_le_so=('kenh', lambda s: 100*(s=='so').mean())).reset_index().sort_values('so_cap', ascending=False)
TEN = V.groupby('hang').firm.agg(lambda s: s.mode()[0]); hg.insert(1, 'ten', hg.hang.map(TEN)); luu(hg, '23_theo_hang'); print(hg.head(16).round(1).to_string()); h3 = hg[hg.so_cap >= 300]; print(len(h3), h3.doi.describe().round(1).to_dict())
luu(pd.DataFrame([('Số hãng có từ 300 cặp', len(h3)), *[(f'Phân vị {q}', h3.doi.quantile(q/100)) for q in (10,25,50,75,90)]], columns=['Chỉ số','Giá trị']), '23b_phan_bo_hang')
# %% [markdown]
# ## Bao nhiêu phần khác biệt nằm ở hãng, ở kênh, ở hành lang
# Dự đoán ngoài mẫu: tần suất học từ một nửa số quý (chẵn/lẻ), chấm trên nửa còn lại, để nhóm nhiều hạng mục không được lợi vì khớp quá mức.
# %%
def r2(x, k):
    s = 0; tss = 0
    for q in (0,1):
        a, b_ = x[x.t%2==q], x[x.t%2!=q]; mu = a.y.mean(); g = a.groupby(k).y.agg(['sum','size']); e = (g['sum']+20*mu)/(g['size']+20)
        ph = b_[k].merge(e.rename('e').reset_index(), on=k, how='left').e.fillna(mu).to_numpy(); s += ((b_.y-ph)**2).sum(); tss += ((b_.y-mu)**2).sum()
    return 100*(1-s/tss)
o = [(n, V.groupby(k).ngroups, r2(V, k), r2(V[V.hang!='wise'], k)) for n, k in (('Kênh số hay quầy',['kenh']),('Cách trả tiền',['tra']),('Loại hãng (ngân hàng, MTO…)',['firm_type']),('Dạng biểu phí',['tr_dang']),('Nước gửi',['source_code']),('Hành lang',['corridor']),('Hãng',['hang']),('Hãng × kênh',['hang','kenh']),('Hãng × nước gửi',['hang','source_code']),('Hãng × hành lang',['hang','corridor']))]
R2 = luu(pd.DataFrame(o, columns=['Nhóm','Số hạng mục','R² ngoài mẫu (%)','R² ngoài mẫu, bỏ Wise (%)']), '24_nguon_khac_biet'); print(R2.round(2).to_string())
# %% [markdown]
# ## Đồng bộ: hãng đổi phí hàng loạt hay từng nơi; đối thủ có đổi cùng lúc không
# Với mỗi cặp dịch vụ trong cùng nhóm, tính xác suất dịch vụ kia cũng đổi khi dịch vụ này đổi: (A−1)/(B−1), theo Gorodnichenko và cộng sự. So với mức kỳ vọng nếu các dịch vụ đổi độc lập với tần suất riêng của từng hãng trong quý.
# %%
hc = V.groupby(['hang','source_code','corridor','period']).doi.max().reset_index().rename(columns={'doi':'z'}); hc['z'] = hc.z.astype(float)
def dongbo(x, k, nen):
    g = x.groupby(k).z; A, Bn = g.transform('sum'), g.transform('size'); s = x[(x.z==1) & (Bn > 1)]; v = ((A-1)/(Bn-1))[s.index].mean()
    y0 = x.groupby(nen).z.transform('mean')                      # kỳ vọng của các dịch vụ còn lại nếu độc lập
    e = ((y0.groupby([x[c] for c in k]).transform('sum') - y0)/(Bn-1))[s.index].mean(); return len(s), 100*v, 100*e
o = [('Cùng hãng, cùng nước gửi, khác nước nhận', *dongbo(hc, ['hang','source_code','period'], ['hang','source_code'])), ('Cùng hãng, mọi hành lang', *dongbo(hc, ['hang','period'], ['hang','source_code'])), ('Khác hãng, cùng hành lang', *dongbo(hc, ['corridor','period'], ['hang','source_code'])), ('Khác hãng, cùng hành lang, so với mức của quý', *dongbo(hc.assign(p2=hc.period), ['corridor','period'], ['period']))]
D = luu(pd.DataFrame(o, columns=['Nhóm','Số lần đổi','% bên còn lại cũng đổi','% kỳ vọng nếu độc lập']), '25_dong_bo'); print(D.round(1).to_string())

# %% [markdown]
# # Phần 4. Hãng chuyển biến động tỷ giá vào giá thế nào (RQ3)
# Tỷ giá tính bằng số tiền nước nhận trên một đơn vị tiền gửi. `dx` là thay đổi (log × 100) của tỷ giá liên ngân hàng giữa hai kỳ, `dr` là thay đổi của tỷ giá hãng báo cho khách. Chuyển hết thì `dr = dx`.
# %%
import numpy as np, pandas as pd, os, warnings, pyfixest as pf; warnings.filterwarnings('ignore')
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten, index=False): d.to_csv(OUT + ten + '.csv', index=index, encoding='utf-8-sig'); return d
P = pd.read_parquet(TAM + 'P.parquet'); X = P[(P.sheet=='moi') & (P.X>0) & (P.ty_gia_khach>0) & (P.tr_ty_gia_khach>0) & ~np.isclose(P.X,1,atol=1e-6)].copy()
n0 = len(X); X['khop'] = (100*(1-X.ty_gia_khach/X.X) - X.M).abs() < .1; X['tr_khop'] = (100*(1-X.tr_ty_gia_khach/X.tr_X) - X.tr_M).abs() < .1; print('khớp định nghĩa', X.khop.mean())
X = X[X.khop & X.tr_khop & (X.dx.abs() < 30) & (X.dm.abs() < 20)]
from scipy.stats import t as student
# Tỷ giá là cú sốc chung cho nhiều hành lang trong cùng quý, nên sai số gộp cụm hai chiều: hành lang và quý; tới hạn t theo số quý
X['len'] = X.dx.clip(lower=0); X['xuong'] = -X.dx.clip(upper=0)          # hai vế đều dương: mức tăng và mức giảm của giá trị tiền gửi
X['hl'] = X.corridor; X['y'] = 100.*X.doi; X['ab'] = X.dx.abs(); X['so'] = (X.kenh=='so').astype(int)
print(n0, len(X), X.dx.describe().round(2).to_dict())
r = []; r1c = []
def ps(ten, x, y='dm', fe=''):
    m = pf.feols(f'{y} ~ len + xuong'+fe, x, vcov={'CRV1':'corridor+t'}); q975 = student.ppf(.975, x.t.nunique()-1); b = m.coef(); V_ = pd.DataFrame(m._vcov, index=m._coefnames, columns=m._coefnames); s = b['len']+b['xuong']; se = np.sqrt(V_.loc['len','len']+V_.loc['xuong','xuong']+2*V_.loc['len','xuong'])
    m1 = pf.feols(f'{y} ~ len + xuong'+fe, x, vcov={'CRV1':'corridor'}); V1 = pd.DataFrame(m1._vcov, index=m1._coefnames, columns=m1._coefnames); se1 = np.sqrt(V1.loc[['len','xuong'],['len','xuong']].to_numpy().sum()); q1 = student.ppf(.975, x.corridor.nunique()-1); r1c.append((ten, s, s-q1*se1, s+q1*se1, abs(s) > q1*se1))
    q = m.tidy(); r.append((ten, m._N, x.corridor.nunique(), b['len'], q['Std. Error']['len'], b['xuong'], q['Std. Error']['xuong'], s, se, s-q975*se, s+q975*se))
ps('Mọi quan sát', X); ps('Hiệu ứng cố định dịch vụ', X, fe=' | dv'); ps('Hiệu ứng cố định hãng × quý', X, fe=' | hang^period')
ps('Biến động từ 2% trở lên', X[X.ab >= 2]); lech = X.groupby('corridor').M.agg(lambda s: s.quantile(.1)); ps('Bỏ hành lang nghi có tỷ giá song song', X[~X.corridor.isin(lech[lech < -2].index)]); ps('Kênh số', X[X.so==1]); ps('Quầy', X[X.kenh=='quay']); ps('Trước Q2/2021', X[X.gd2=='truoc']); ps('Từ Q2/2021', X[X.gd2=='sau']); ps('Bỏ báo giá chép lại', X[~X.chep_lai])
T = luu(pd.DataFrame(r, columns=['Mẫu','Số cặp','Số hành lang','Chênh lệch tăng khi tiền gửi lên giá 1%','SE lên','Chênh lệch đổi khi tiền gửi xuống giá 1%','SE xuống','Tổng hai hệ số','SE tổng','CI dưới','CI trên']), '30_chuyen_ty_gia'); print(T.round(3).to_string())
luu(pd.DataFrame(r1c, columns=['Mẫu','Tổng hai hệ số','CI dưới, chỉ gộp cụm theo hành lang','CI trên, chỉ gộp cụm theo hành lang','CI không chứa 0']), '30b_gop_cum_mot_chieu')
# %% [markdown]
# Cách đọc: khi tiền gửi lên giá 1%, chênh lệch tỷ giá tăng thêm bao nhiêu điểm % (hãng giữ lại phần lợi). Khi tiền gửi xuống giá 1%, chênh lệch đổi bao nhiêu; số âm nghĩa là hãng hấp thụ một phần thiệt. Đối xứng khi tổng hai hệ số bằng 0.
# %%
o = []
for a, b in ((-30,-5),(-5,-2),(-2,-.5),(-.5,.5),(.5,2),(2,5),(5,30)):
    x = X[(X.dx > a) & (X.dx <= b)]; o.append((f'{a} đến {b}', len(x), x.corridor.nunique(), x.dx.mean(), x.dr.mean(), x.dm.mean(), x.dm.median(), x.y.mean()))
G = luu(pd.DataFrame(o, columns=['Thay đổi tỷ giá thị trường (%)','Số cặp','Số hành lang','TB thay đổi thị trường','TB thay đổi tỷ giá cho khách','TB thay đổi chênh lệch','Trung vị','% đổi phí']), '31_theo_nhom_bien_dong'); print(G.round(2).to_string())
# %% [markdown]
# ## Tỷ giá biến động có làm hãng đổi phí nhiều hơn không
# %%
Y = X[X.co_phi].copy(); Y['ab5'] = Y.ab.clip(upper=10); o = []
for t, f in (('Không hiệu ứng cố định','ab5'), ('Cùng dịch vụ, cùng quý','ab5 | dv + period'), ('Cùng hãng × quý, cùng hành lang','ab5 | hang^period + corridor')):
    m = pf.feols('y ~ '+f, Y, vcov={'CRV1':'corridor+t'}); c = m.confint().loc['ab5']; o.append((t, m._N, m.coef()['ab5'], m.tidy()['Std. Error']['ab5'], c.iloc[0], c.iloc[1]))
F = luu(pd.DataFrame(o, columns=['Cách ước lượng','Số cặp','Điểm % thay đổi xác suất đổi phí khi tỷ giá biến động thêm 1%','Sai số chuẩn','CI dưới','CI trên']), '32_ty_gia_va_doi_phi'); print(F.round(3).to_string())
# Khi đổi phí, hãng có bù bằng chênh lệch tỷ giá không? Mọi dịch vụ có đổi tiền
Y['dfp'] = 100*(Y.F-Y.tr_F)/Y.A; Z = Y[Y.doi & (Y.dfp.abs() < 10)]; o = []
for t, x in (('Mọi lần đổi phí', Z), ('Giảm phí', Z[Z.dfp < 0]), ('Tăng phí', Z[Z.dfp > 0]), ('Giảm phí từ 1 điểm % trở lên', Z[Z.dfp <= -1]), ('Tăng phí từ 1 điểm % trở lên', Z[Z.dfp >= 1])):
    m = pf.feols('dm ~ dfp', x, vcov={'CRV1':'hang+t'}); c = m.confint().loc['dfp']; o.append((t, len(x), m.coef()['dfp'], c.iloc[0], c.iloc[1], x.dfp.mean(), x.dm.mean()))
Q = luu(pd.DataFrame(o, columns=['Mẫu','Số cặp','Chênh lệch đổi khi phí tăng 1 điểm %','CI dưới','CI trên','TB đổi phí (điểm %)','TB đổi chênh lệch (điểm %)']), '33_bu_tru'); print(Q.round(3).to_string())

# %% [markdown]
# # Phần 5. Đoán dịch vụ nào sắp đổi phí (RQ4)
# Bài toán: đứng ở cuối quý t−1, đoán dịch vụ nào sẽ đổi phí ở quý t. Biến giải thích chỉ dùng thông tin có trước quý t. Riêng biến động tỷ giá thị trường trong quý được thử ở một phương án tách riêng, vì người giám sát xem được mà không cần khảo sát hãng.
# Đánh giá cuốn chiếu theo năm: đoán năm Y bằng mô hình học từ mọi năm trước Y. Tham số mô hình chọn trên năm 2018, trước mọi năm được chấm.
# %%
import numpy as np, pandas as pd, os, warnings, lightgbm as lgb; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler, OneHotEncoder; from sklearn.compose import make_column_transformer; from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten, index=False): d.to_csv(OUT + ten + '.csv', index=index, encoding='utf-8-sig'); return d
V = pd.read_parquet(TAM + 'V.parquet').sort_values(['dv','t']).reset_index(drop=True); V['y'] = V.doi.astype(int); mu = .15
def qua_khu(k, ten, m=10):
    a = V.groupby(k+['t']).y.agg(['sum','size']).reset_index(); g = a.groupby(k)
    a['s'] = g['sum'].cumsum()-a['sum']; a['n'] = g['size'].cumsum()-a['size']; a['tl'] = g['sum'].shift()/g['size'].shift(); a['cach'] = a.t-g.t.shift()
    a[ten] = (a.s+m*mu)/(a.n+m); a[ten+'_ky_truoc'] = a.tl.where(a.cach == 1)
    return V.merge(a[k+['t',ten,ten+'_ky_truoc']], on=k+['t'], how='left', validate='m:1')
for k, t in ((['hang'],'h'),(['corridor'],'hl'),(['hang','corridor'],'hhl'),(['dv'],'dvu'),(['source_code'],'ng'),(['hang','source_code'],'hng'),(['hang','kenh'],'hk')): V = qua_khu(k, t, 3 if t=='dvu' else 10)
g = V.groupby('dv'); V['so_ky'] = g.cumcount(); last = V.t.where(V.y==1).groupby(V.dv).ffill().groupby(V.dv).shift(); V['tuoi'] = V.t-last; V['tuoi_thieu'] = V.tuoi.isna().astype(int); V['tuoi'] = V.tuoi.fillna(V.so_ky+1).clip(upper=20)
V['phi_pct'] = 100*V.tr_F/V.A; V['duoi'] = np.select([(V.tr_F*100).round()%100 == 0, (V.tr_F*100).round()%100 == 99], ['chan','99'], 'khac')
gc = d0 = pd.read_parquet(TAM + 'd.parquet'); d0 = d0[d0.sheet=='moi']; md = d0.groupby(['corridor','t']).C.median().rename('md').reset_index(); md['t'] += 1
V = V.merge(md, on=['corridor','t'], how='left'); V['so_voi_hl'] = V.tr_C-V.md; V['ab_dx'] = V.dx.abs().clip(upper=30); V['ab_dx_truoc'] = V.groupby('dv').ab_dx.shift(); V['quy'] = V.t%4
SO = [c for t in ('h','hl','hhl','dvu','ng','hng','hk') for c in (t, t+'_ky_truoc')] + ['tuoi','tuoi_thieu','so_ky','phi_pct','tr_M','tr_C','so_voi_hl','ab_dx_truoc']
NH = ['kenh','tra','nhan','firm_type','tr_dang','duoi','quy']
for c in NH: V[c] = V[c].fillna('thieu').astype(str).astype('category')
def cay(tr, te, c, seed=0, **kw):
    p = dict(n_estimators=300, learning_rate=.03, num_leaves=15, min_child_samples=300, subsample=.8, subsample_freq=1, colsample_bytree=.6, verbose=-1, n_jobs=4, random_state=seed); p.update(kw); return lgb.LGBMClassifier(**p).fit(tr[c], tr.y).predict_proba(te[c])[:,1]
def logit(tr, te):
    med = tr[SO].median(); f = make_pipeline(make_column_transformer((StandardScaler(), SO), (OneHotEncoder(handle_unknown='ignore', min_frequency=200), NH)), LogisticRegression(C=.1, max_iter=400)); return f.fit(tr[SO+NH].fillna(med), tr.y).predict_proba(te[SO+NH].fillna(med))[:,1]
# chọn tham số trên 2018
tr, va = V[V.nam < 2018], V[V.nam == 2018]; o = []
for nl in (7,15,31):
    for ne in (150,300,600): p = cay(tr, va, SO+NH, num_leaves=nl, n_estimators=ne); o.append((nl, ne, roc_auc_score(va.y, p), brier_score_loss(va.y, p)))
CH = luu(pd.DataFrame(o, columns=['num_leaves','n_estimators','AUC 2018','Brier 2018']), '40_chon_tham_so'); b = CH.sort_values('Brier 2018').iloc[0]; TS = dict(num_leaves=int(b.num_leaves), n_estimators=int(b.n_estimators)); print(CH.round(4).to_string(), TS)
D = []
for y in range(2019, 2026):
    tr, te = V[V.nam < y], V[V.nam == y].copy(); te['Luôn đoán giữ phí'] = 0.; te['Tần suất chung'] = tr.y.mean()
    te['Tần suất của hãng'] = te.h; te['Tần suất của hãng × hành lang'] = te.hhl; te['Tần suất của dịch vụ'] = te.dvu; te['Vừa đổi, rồi đến tần suất'] = (te.dvu_ky_truoc.fillna(0) + .01*((te.dvu*(te.so_ky+3)-3*mu)+5*te.hng)/(te.so_ky+5))/1.01; te['Kỳ trước hãng đổi bao nhiêu'] = te.h_ky_truoc.fillna(te.h)
    te['Hồi quy logistic'] = logit(tr, te); te['LightGBM'] = np.mean([cay(tr, te, SO+NH, s, **TS) for s in range(3)], axis=0); te['LightGBM + tỷ giá trong quý'] = np.mean([cay(tr, te, SO+NH+['ab_dx'], s, **TS) for s in range(3)], axis=0); D.append(te)
D = pd.concat(D, ignore_index=True); MH = list(D.columns[D.columns.get_loc('Luôn đoán giữ phí'):]); D.to_parquet(TAM + 'D.parquet')
rgx = np.random.default_rng(0); D['nn'] = rgx.random(len(D))      # phá hòa ngẫu nhiên, cố định seed
def bat(x, m, q=.2):                                              # % lần đổi phí bắt được nếu chỉ khảo sát lại q dịch vụ mỗi quý
    k = x.sort_values([m,'nn'], ascending=[False,True]).groupby('t').head(10**9); r = k.groupby('t').cumcount()/k.groupby('t').y.transform('size'); return 100*k.y[r < q].sum()/k.y.sum()
def cham(x): return [(m, np.nan if x[m].nunique()==1 else roc_auc_score(x.y, x[m]), average_precision_score(x.y, x[m]), np.nan if m.startswith('Vừa đổi') else brier_score_loss(x.y, x[m]), *[bat(x, m, q) for q in (.1,.2,.3)]) for m in MH]
C = ['Cách đoán','AUC','AP','Brier','% lần đổi bắt được, khảo sát 10%','khảo sát 20%','khảo sát 30%']; o = []
for ten, x in (('2019–Q1/2021', D[D.gd2=='truoc']), ('Q2/2021–Q1/2025', D[D.gd2=='sau']), ('2023–Q1/2025', D[D.nam >= 2023]), ('Tất cả 2019–Q1/2025', D)): o.append(pd.DataFrame(cham(x), columns=C).assign(Mẫu=ten, n=len(x), ty_le_doi=100*x.y.mean()))
K = luu(pd.concat(o), '41_du_bao'); print(K.round(3).to_string())
# %% [markdown]
# ## Mô hình hơn quy tắc đơn giản có chắc không: bootstrap theo hãng
# %%
def auc_nhanh(y, s, w):                                            # AUC có trọng số, xử lý hòa
    i = np.argsort(s, kind='stable'); s, y, w = s[i], y[i], w[i]; _, k = np.unique(s, return_inverse=True); wp = np.bincount(k, w*y); wn = np.bincount(k, w*(1-y)); return ((np.cumsum(wn)-wn)*wp + .5*wn*wp).sum()/(wp.sum()*wn.sum())
def bs(x, B=400, seed=0):
    cu, ix = np.unique(x.hang, return_inverse=True); r = np.random.default_rng(seed); y = x.y.to_numpy(float); S = {m: x[m].to_numpy() for m in MH[2:]}; o = []
    for _ in range(B): w = np.bincount(r.integers(0, len(cu), len(cu)), minlength=len(cu))[ix].astype(float); o.append([auc_nhanh(y, S[m], w) for m in MH[2:]])
    return pd.DataFrame(o, columns=MH[2:])
o = []
for ten, x in (('Tất cả 2019–Q1/2025', D), ('2023–Q1/2025', D[D.nam >= 2023]), ('Tất cả, bỏ Wise', D[D.hang != 'wise'])):
    q = bs(x); goc = {m: roc_auc_score(x.y, x[m]) for m in MH[2:]}
    for m in ('Hồi quy logistic','LightGBM','LightGBM + tỷ giá trong quý'):
        for b_ in ('Tần suất của hãng','Tần suất của hãng × hành lang','Tần suất của dịch vụ','Vừa đổi, rồi đến tần suất'): z = q[m]-q[b_]; o.append((ten, m, b_, goc[m], goc[b_], goc[m]-goc[b_], *np.percentile(z,[2.5,97.5])))
BS = luu(pd.DataFrame(o, columns=['Mẫu','Mô hình','So với','AUC mô hình','AUC quy tắc','Chênh lệch','CI dưới','CI trên']), '42_so_voi_quy_tac'); print(BS.round(3).to_string())
# theo quý, và biến quan trọng
q = D.groupby('period').apply(lambda x: pd.Series({m: roc_auc_score(x.y, x[m]) for m in MH[2:]})); luu(q.reset_index(), '43_theo_quy'); print('số quý LightGBM hơn mọi quy tắc:', (q['LightGBM'] > q[MH[2:7]].max(axis=1)).sum(), '/', len(q))
tr, te = V[V.nam < 2023], V[V.nam >= 2023]; m = lgb.LGBMClassifier(learning_rate=.03, min_child_samples=300, subsample=.8, subsample_freq=1, colsample_bytree=.6, verbose=-1, n_jobs=4, random_state=0, **TS).fit(tr[SO+NH], tr.y); goc = roc_auc_score(te.y, m.predict_proba(te[SO+NH])[:,1]); r = np.random.default_rng(0)
nhom = {'Lịch sử đổi phí của hãng':['h','h_ky_truoc','hng','hng_ky_truoc','hk','hk_ky_truoc'],'Lịch sử của hãng trong hành lang':['hhl','hhl_ky_truoc'],'Lịch sử của dịch vụ và tuổi mức phí':['dvu','dvu_ky_truoc','tuoi','tuoi_thieu','so_ky'],'Lịch sử của hành lang, nước gửi':['hl','hl_ky_truoc','ng','ng_ky_truoc'],'Mức giá hiện tại':['phi_pct','tr_M','tr_C','so_voi_hl'],'Biến động tỷ giá kỳ trước':['ab_dx_truoc'],'Dạng biểu phí và đuôi giá':['tr_dang','duoi'],'Kênh số hay quầy':['kenh'],'Cách trả và nhận tiền':['tra','nhan'],'Loại hãng':['firm_type'],'Mùa trong năm':['quy']}
o = []
for n, c in nhom.items():
    z = []
    for _ in range(3): x = te[SO+NH].copy(); x[c] = x[c].iloc[r.permutation(len(x))].set_axis(x.index); z.append(goc-roc_auc_score(te.y, m.predict_proba(x)[:,1]))
    o.append((n, np.mean(z)))
Q = luu(pd.DataFrame(o, columns=['Nhóm biến','AUC giảm khi xáo trộn']).sort_values('AUC giảm khi xáo trộn', ascending=False), '44_bien_quan_trong'); print(goc, Q.round(4).to_string())
# %% [markdown]
# ## Khảo sát lại 20% dịch vụ mỗi quý thì phí còn lệch bao nhiêu
# Dịch vụ được chọn có phí mới; dịch vụ không được chọn giữ phí quý trước. Sai số là trung bình trị tuyệt đối của phần lệch, tính theo điểm % của số tiền gửi. Đây là mô phỏng một kỳ: kỳ sau lại bắt đầu từ phí đúng.
# %%
D['sai'] = (100*(D.F-D.tr_F)/D.A).abs(); o = []
def con_lai(x, m, q):
    k = x.sort_values([m,'nn'], ascending=[False,True]); r = k.groupby('t').cumcount()/k.groupby('t').y.transform('size'); return (k.sai*(r >= q)).mean()
for m in ['Chọn ngẫu nhiên'] + MH[2:9] + ['Biết trước (cận lý tưởng)']:
    D['Chọn ngẫu nhiên'] = 0.; D['Biết trước (cận lý tưởng)'] = D.sai; o.append((m, *[con_lai(D, m, q) for q in (0,.1,.2,.3,.5)]))
KS = luu(pd.DataFrame(o, columns=['Cách chọn','Không khảo sát','10%','20%','30%','50%']), '45_khao_sat_lai'); print(KS.round(4).to_string())

# %% [markdown]
# # Phần 6. Hình cho bài viết
# %%
import numpy as np, pandas as pd, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib.patches import FancyBboxPatch
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'; rd = lambda n: pd.read_csv(OUT+n+'.csv', encoding='utf-8-sig')
B, O, INK, MU = '#2a78d6', '#eb6834', '#1f2328', '#6b6a66'
f0 = [x for x in ('Liberation Serif','Times New Roman','DejaVu Serif') if x in {f.name for f in matplotlib.font_manager.fontManager.ttflist}][0]
plt.rcParams.update({'font.family':f0,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.grid':True,'axes.axisbelow':True,'grid.color':'#ecebe7','text.color':INK,'legend.frameon':False,'figure.facecolor':'white','savefig.dpi':220})
vn = mt.FuncFormatter(lambda v,_: f'{v:g}'.replace('.',',').replace('-','−')); s1 = lambda v, d=1: f'{v:.{d}f}'.replace('.',',').replace('-','−')
HINH = os.environ.get('HINH', '../../4_ket_qua/2_hinh') + '/'; os.makedirs(HINH, exist_ok=True)
def sv(f, n): f.savefig(HINH+n+'.png', bbox_inches='tight'); plt.show(); plt.close(f)
V = pd.read_parquet(TAM + 'V.parquet')
# Hình 1.1: phí của ba dịch vụ có thật
z = pd.read_parquet(TAM + 'd.parquet'); z = z[(z.sheet=='moi') & (z.corridor=='USAPHL') & (z.tra_noi_te)]
f, ax = plt.subplots(1, 2, figsize=(6.8,3.1)); k = z[(z.hang=='remitly') & (z.tra=='debit card') & (z.nhan=='cash')].sort_values('t'); w = z[(z.hang=='wise') & (z.tra=='bank account transfer') & (z.nhan=='bank account')].sort_values('t')
hi = []
for a, x, t in ((ax[0], k, 'Remitly, thẻ ghi nợ, nhận tiền mặt'), (ax[1], w, 'Wise, chuyển khoản')): a.step(x.t/4, x.F, where='mid', color=B, lw=2); a.plot(x.t/4, x.F, 'o', color=B, ms=4); a.set_title(t, loc='left', fontsize=10.5, fontweight='bold'); a.set_ylim(0, max(x.F.max()*1.25, 1)); a.yaxis.set_major_formatter(vn); a.set_xlim(2021.3,2025.9); a.set_xticks(range(2022,2026)); hi.append((t, len(x), x.F.nunique()))
ax[0].set_ylabel('Phí khi gửi 200 USD (USD)'); f.tight_layout(); sv(f,'1.1_phi_hai_dich_vu'); print(hi)
# Hình 4.1: theo quý
q = rd('16_theo_quy'); x = q.period.str[:4].astype(int)+(q.period.str[5].astype(int)-1)/4; f, a = plt.subplots(figsize=(6.6,3.3)); a.axvspan(2021.12,2021.88,color='#f1f0ec',lw=0); a.plot(x,q.quay,color=O,lw=2,label='Quầy'); a.plot(x,q.so,color=B,lw=2,label='Kênh số'); a.legend(loc='upper left'); a.text(2021.98,47,'World Bank đổi cách thu thập',ha='left',va='top',fontsize=9.5,color=MU); a.set(ylim=(0,48),ylabel='% dịch vụ đổi phí so với quý trước'); a.set_xticks(range(2016,2026)); sv(f,'4.1_doi_phi_theo_quy')
# Hình 4.2: độ lớn
c = V[V.doi & (V.F>0) & (V.tr_F>0)]; l = 100*(c.F/c.tr_F-1); f, a = plt.subplots(figsize=(6.6,3.1)); a.hist(l.clip(-100,150), bins=np.arange(-100,155,5), color=B, edgecolor='white', lw=1, weights=np.full(len(l),100/len(l))); a.axvline(0,color=INK,lw=1); a.set(xlabel='Phí mới so với phí cũ (%); mức tăng trên 150% gộp vào cột cuối',ylabel='% số lần đổi phí'); a.xaxis.set_major_formatter(vn); sv(f,'4.3_do_lon_thay_doi')
# Hình 4.3: tuổi
h = rd('14_tuoi_gia'); h = h[h['Tuổi (quý)'] <= 12]; f, a = plt.subplots(figsize=(6.6,3.1)); a.bar(h['Tuổi (quý)'], h['% đổi phí ở tuổi này'], width=.62, color=B); [a.text(i, v+.8, s1(v,0), ha='center', fontsize=10) for i, v in zip(h['Tuổi (quý)'], h['% đổi phí ở tuổi này'])]; a.set(xlabel='Số quý kể từ lần đổi phí gần nhất',ylabel='% đổi phí ở quý đó'); a.set_xticks(range(1,13)); a.grid(axis='x',visible=False); sv(f,'4.2_doi_phi_theo_tuoi')
# Hình 4.4: hãng
g = rd('23_theo_hang'); g = g[g.so_cap >= 1500].sort_values('doi'); yy = np.arange(len(g)); f, a = plt.subplots(figsize=(6.6,3.7)); a.barh(yy, g.doi, height=.62, color=[B if s > 95 else O for s in g.ty_le_so]); [a.text(v+.8, i, s1(v), va='center', fontsize=10) for i, v in zip(yy, g.doi)]; a.set_yticks(yy, g.ten); a.set(xlabel='% dịch vụ đổi phí mỗi quý',xlim=(0,75)); a.grid(axis='y',visible=False)
from matplotlib.patches import Patch; a.legend(handles=[Patch(color=B,label='Chỉ bán qua kênh số'),Patch(color=O,label='Có quầy')],loc='lower right'); sv(f,'4.5_doi_phi_theo_hang')
# Hình 4.5: các cách so
T = rd('20_kenh_so_quay'); T = T[T['Biến']=='y'].iloc[::-1]; yy = np.arange(len(T)); f, a = plt.subplots(figsize=(6.8,3.6)); a.hlines(yy,T['CI dưới'],T['CI trên'],color='#b9cfea',lw=4); a.plot(T['Kênh số trừ quầy'],yy,'o',color=B,ms=8); a.axvline(0,color=INK,lw=1); a.set_yticks(yy,[t.replace(', chỉ trả từ tài khoản hoặc tiền mặt, nhận tiền mặt',', trả tài khoản/tiền mặt').replace(', không tính đổi dưới 5% và báo giá chép lại',', chỉ đổi từ 5%') for t in T['Cách so']]); a.xaxis.set_major_formatter(vn); a.set_xlabel('Kênh số trừ quầy: chênh lệch % đổi phí mỗi quý (điểm %)'); a.grid(axis='y',visible=False); sv(f,'4.4_kenh_so_tru_quay')
# Hình 4.6: tỷ giá
G = rd('31_theo_nhom_bien_dong'); f, ax = plt.subplots(1,2,figsize=(6.9,3.2)); a=ax[0]; m=G['TB thay đổi thị trường']; a.plot([-9,10],[-9,10],color=MU,lw=1,ls='--'); a.plot(m,G['TB thay đổi tỷ giá cho khách'],'o-',color=B,lw=2,ms=6); a.text(5.6,8.8,'chuyển hết',fontsize=9.5,color=MU,ha='right'); a.set(xlabel='Tỷ giá thị trường đổi (%)',ylabel='Tỷ giá cho khách đổi (%)'); a=ax[1]; a.plot(m,G['TB thay đổi chênh lệch'],'o-',color=B,lw=2,ms=6); a.axhline(0,color=INK,lw=1); a.set(xlabel='Tỷ giá thị trường đổi (%)',ylabel='Chênh lệch tỷ giá đổi (điểm %)',ylim=(-.6,.6))
for a in ax: a.xaxis.set_major_formatter(vn); a.yaxis.set_major_formatter(vn)
f.tight_layout(); sv(f,'4.6_chuyen_ty_gia')
# Hình 4.7: đường bắt được
D = pd.read_parquet(TAM + 'D.parquet'); D['nn'] = np.random.default_rng(0).random(len(D)); f, a = plt.subplots(figsize=(6.6,3.6)); qs = np.linspace(0,1,51)
for m, cl, ls, lb in (('LightGBM',B,'-','LightGBM'),('Vừa đổi, rồi đến tần suất',O,'-','Quy tắc vừa đổi: đổi quý trước, rồi đến tần suất')):
    k = D.sort_values([m,'nn'],ascending=[False,True]); r = k.groupby('t').cumcount()/k.groupby('t').doi.transform('size'); a.plot(100*qs,[100*k.doi[r<v].sum()/k.doi.sum() for v in qs],color=cl,lw=2,ls=ls,label=lb)
a.plot([0,100],[0,100],color=MU,lw=1,ls='--',label='Chọn ngẫu nhiên'); a.axvline(20,color='#d9d8d4',lw=1.2,zorder=0); a.legend(loc='lower right'); a.set(xlabel='% dịch vụ được khảo sát lại mỗi quý',ylabel='% lần đổi phí bắt được',xlim=(0,100),ylim=(0,101)); sv(f,'4.7_khao_sat_lai')
# Hình 3.1: quy trình
f, a = plt.subplots(figsize=(6.8,2.7)); a.axis('off'); a.set(xlim=(0,100),ylim=(0,40)); H = [(1,'File Excel gốc\nWorld Bank\n253.960 báo giá'),(26.5,'Làm sạch, tạo mã\ndịch vụ, bỏ mã\ntrùng'),(52,f'Ghép hai quý\nliền nhau\n{len(V):,} cặp'.replace(',','.')),(77.5,'Đo đổi phí và\nđổi chênh lệch\ntỷ giá')]
for x0,t in H: a.add_patch(FancyBboxPatch((x0,24),21.5,14,boxstyle='round,pad=0,rounding_size=1.5',fc='#eaf2fc',ec=B)); a.text(x0+10.75,31,t,ha='center',va='center',fontsize=9.5)
for x0 in (22.5,48,73.5): a.annotate('',(x0+4,31),(x0,31),arrowprops=dict(arrowstyle='->',color=INK))
R = [(1,'RQ1\nTần suất, độ lớn,\ntuổi giá'),(26.5,'RQ2\nKênh số và quầy\ntrong cùng hãng'),(52,'RQ3\nPhản ứng với\ntỷ giá'),(77.5,'RQ4\nDự báo và chọn\nkhảo sát lại')]
for x0,t in R: a.add_patch(FancyBboxPatch((x0,1),21.5,14,boxstyle='round,pad=0,rounding_size=1.5',fc='#fdeee7',ec=O)); a.text(x0+10.75,8,t,ha='center',va='center',fontsize=9.5); a.annotate('',(x0+10.75,15.3),(x0+10.75,19.5),arrowprops=dict(arrowstyle='->',color=INK))
a.plot([11.75,88.25],[19.5,19.5],color=INK,lw=1); a.plot([88.25,88.25],[19.5,24],color=INK,lw=1); sv(f,'3.1_quy_trinh')

# %% [markdown]
# # Phần 7. Các số dẫn xuất dùng trong phần chữ
# %%
import pandas as pd, numpy as np, os
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
r = lambda k: pd.read_csv(OUT+k+'.csv', encoding='utf-8-sig')
V = pd.read_parquet(TAM + 'V.parquet'); d = pd.read_parquet(TAM + 'd.parquet'); f = V.doi.mean(); t, b, k, u, n = r('31_theo_nhom_bien_dong'), r('41_du_bao'), r('45_khao_sat_lai').set_index('Cách chọn')['20%'], r('32_ty_gia_va_doi_phi'), r('01_so_dong')['Số dòng']
b = b[b.Mẫu == 'Tất cả 2019–Q1/2025'].set_index('Cách đoán')['khảo sát 20%']; x = V.F.mul(100).round() % 100
o = [('Tần suất đổi phí quy về tháng (%)', 100*(1-(1-f)**(1/3))), ('Thời gian giữ phí ngầm định (tháng)', -3/np.log(1-f)), ('% đứng yên 8 quý nếu mọi dịch vụ cùng xác suất', 100*(1-f)**8), ('% dịch vụ không đổi phí mỗi quý', 100*(1-f)),
     ('Tỷ lệ chuyển tỷ giá, tiền gửi lên giá trên 5% (%)', 100*t.iloc[-1,4]/t.iloc[-1,3]), ('Tỷ lệ chuyển tỷ giá, tiền gửi mất giá trên 5% (%)', 100*t.iloc[0,4]/t.iloc[0,3]),
     ('Biến động 5% nâng xác suất đổi phí (điểm %)', 5*u.iloc[1,2]), ('Tiền gửi lên giá 5%: hãng giữ thêm (điểm %)', 5*r('30_chuyen_ty_gia').iloc[0,3]), ('Quy ra USD khi gửi 200', 10*r('30_chuyen_ty_gia').iloc[0,3]),
     ('LightGBM giảm sai số so với quy tắc vừa đổi, khảo sát 20% (%)', 100*(1-k['LightGBM']/k['Vừa đổi, rồi đến tần suất'])), ('Phần hơn của quy tắc vừa đổi so với phần hơn của mô hình (%)', 100*(b['Vừa đổi, rồi đến tần suất']-b['Tần suất chung'])/(b['LightGBM']-b['Tần suất chung'])),
     ('% dòng mất do mã có nhiều báo giá', 100*(1-n[4]/n[3])), ('Wise so với Remitly (lần)', V[V.hang=='wise'].doi.mean()/V[V.hang=='remitly'].doi.mean()),
     ('% phí của Remitly là số chẵn hoặc đuôi ,99', 100*x[V.hang=='remitly'].isin([0,99]).mean()), ('% phí của Wise là số chẵn hoặc đuôi ,99', 100*x[V.hang=='wise'].isin([0,99]).mean())]
D = pd.DataFrame(o, columns=['Chỉ số','Giá trị']); D.to_csv(OUT+'90_so_dan_xuat.csv', index=False, encoding='utf-8-sig'); print(D.round(2).to_string())
g = d[(d.sheet=='moi')].dropna(subset=['ngay']).groupby('period').ngay.agg(['min','max']); g['so_ngay'] = (g['max']-g['min']).dt.days; g.reset_index().to_csv(OUT+'03_ngay_khao_sat.csv', index=False, encoding='utf-8-sig'); print(g.so_ngay.to_dict())
# %% [markdown]
# ## Ví dụ ghép cặp, bảng theo hãng lớn và AUC theo năm
# %%
from sklearn.metrics import roc_auc_score
z = d[(d.sheet=='moi') & (d.corridor=='USAPHL') & d.tra_noi_te]; w = z[(z.hang=='remitly') & (z.tra=='debit card') & (z.nhan=='cash')].sort_values('t'); w = w[w.period.between('2022_1Q','2023_1Q')]
w[['period','F','tr_F','M','tr_M']].to_csv(OUT+'04_vi_du_ghep.csv', index=False, encoding='utf-8-sig'); print(w[['period','F','tr_F','M','tr_M','dv']].to_string())
D = pd.read_parquet(TAM + 'D.parquet'); m = ['Tần suất của hãng','Tần suất của hãng × hành lang','Tần suất của dịch vụ','Vừa đổi, rồi đến tần suất','Hồi quy logistic','LightGBM']
q = D.groupby('nam').apply(lambda x: pd.Series({'so_cap': len(x), 'doi': 100*x.y.mean(), **{k: roc_auc_score(x.y, x[k]) for k in m}})).reset_index(); q.to_csv(OUT+'46_auc_theo_nam.csv', index=False, encoding='utf-8-sig'); print(q.round(3).to_string())
