# %% [markdown]
# # Notebook phản biện
# Chạy SAU `0_do_cung_gia.ipynb`. Mỗi phần trả lời một câu hỏi mà người phản biện có thể đặt ra. Kết quả lưu ở file 50 đến 69 trong `4_ket_qua/1_bang`.
# %%
import os, re, numpy as np, pandas as pd, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score as auc
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten): d.to_csv(OUT+ten+'.csv', index=False, encoding='utf-8-sig'); print('\n', ten); print(d.round(3).to_string()); return d
d, P0, V = (pd.read_parquet(f'{TAM}{k}.parquet') for k in ('d','P','V')); P = P0[P0.sheet=='moi'].copy()
for x in (P, V): x['y'] = 100.*x.doi; x['hhq'] = x.hang + '|' + x.corridor + '|' + x.period
V = V.sort_values(['dv','t']).reset_index(drop=True); V['log'] = 100*np.log(V.F.where(V.F>0)/V.tr_F)
# %% [markdown]
# ## 50. Định nghĩa mẫu: lỗi chọn mẫu theo kết quả ở bản nháp đầu
# Bản nháp đầu giữ các cặp có phí ở **ít nhất một** trong hai quý. Dịch vụ đang miễn phí khi đó chỉ lọt vào mẫu nếu quý sau bắt đầu thu phí, nên luôn bị tính là có đổi phí.
# %%
cu = P[(P.F>0)|(P.tr_F>0)]; mp = P[P.tr_F==0]
luu(pd.DataFrame([(t, len(x), x.y.mean()) for t, x in (('Phí quý trước lớn hơn 0 (dùng trong bài)', V), ('Phí ở ít nhất một quý lớn hơn 0 (bản nháp đầu, sai)', cu), ('Phần bị thêm nhầm: đang miễn phí rồi bắt đầu thu', cu[cu.tr_F==0]), ('Mọi dịch vụ, kể cả đang miễn phí', P), ('Riêng dịch vụ đang miễn phí', mp))], columns=['Mẫu','Số cặp','% đổi phí']), '50_dinh_nghia_mau')
# %% [markdown]
# ## 51. Các mã có nhiều báo giá đã bị bỏ: kết quả có thể lệch bao nhiêu
# Với mã có nhiều báo giá trong một quý, so **tập** các mức phí. Cận dưới: chỉ tính là đổi nếu không mức phí nào còn lại. Cận trên: tính là đổi nếu tập phí khác đi.
# %%
R = pd.read_parquet(TAM+'rpw.parquet'); src = open('../2_python/0_do_cung_gia.py', encoding='utf-8').read()     # dùng lại đúng đoạn làm sạch của notebook chính
doan = src[src.index('R.columns = [{'):src.index('trung = d.duplicated')]; ns = dict(pd=pd, np=np, re=re, R=R); exec(doan, ns); D0 = ns['d']; D0 = D0[D0.sheet=='moi']
g = D0.groupby(['dv','t']).agg(tap=('F', lambda s: tuple(sorted(set(s.round(2))))), n=('F','size'), A=('A','first')).reset_index().sort_values(['dv','t'])
for k in ('tap','t','n','A'): g['tr_'+k] = g.groupby('dv')[k].shift()
g = g[(g.t-g.tr_t==1) & np.isclose(g.A, g.tr_A)]; g = g[g.tr_tap.map(max)>0]; nhieu = (g.n>1)|(g.tr_n>1); khac = g.tap!=g.tr_tap; het = np.array([not set(a)&set(b) for a, b in zip(g.tap, g.tr_tap)])
luu(pd.DataFrame([('Mã chỉ có một báo giá (mẫu chính)', (~nhieu).sum(), 100*khac[~nhieu].mean(), 100*khac[~nhieu].mean()), ('Mã có nhiều báo giá', nhieu.sum(), 100*het[nhieu].mean(), 100*khac[nhieu].mean()), ('Gộp cả hai', len(g), 100*np.where(nhieu, het, khac).mean(), 100*khac.mean())], columns=['Nhóm','Số cặp','% đổi, cận dưới','% đổi, cận trên']), '51_ma_nhieu_bao_gia')
# %% [markdown]
# ## 52. Khoảng cách quan sát dài hơn: đổi rồi đổi lại chiếm bao nhiêu, và dịch vụ vắng mặt có khác không
# %%
s = d[d.sheet=='moi'][['dv','t','F','A']]; o = []; f1 = None; co = set(zip(s.dv, s.t))
for k in (1,2,3,4,8):
    m = s.assign(t2=s.t+k).merge(s, left_on=['dv','t2'], right_on=['dv','t'], suffixes=('','_s')); m = m[(m.F>0) & np.isclose(m.A, m.A_s)]; y = (m.F_s-m.F).abs()>.005; f1 = f1 or y.mean()
    o.append((k, len(m), 100*y.mean(), 100*(1-(1-f1)**k)))
    if k==2: giua = np.array([(a, b+1) in co for a, b in zip(m.dv, m.t)]); vang = (100*y[giua].mean(), giua.sum(), 100*y[~giua & (m.t<2025*4-1)].mean(), (~giua & (m.t<2025*4-1)).sum())
luu(pd.DataFrame(o, columns=['Cách nhau (quý)','Số cặp','% phí khác nhau','% nếu mỗi quý đổi độc lập và không quay lại']), '52_khoang_cach')
luu(pd.DataFrame([('Có mặt ở quý giữa', vang[1], vang[0]), ('Vắng mặt ở quý giữa', vang[3], vang[2])], columns=['Dịch vụ cách nhau 2 quý','Số cặp','% phí khác nhau']), '52b_vang_mat')
# tỷ lệ còn quan sát được ở quý sau, theo kênh và theo việc vừa đổi phí
z = d[(d.sheet=='moi') & (d.F>0) & (d.t < 2025*4) ].copy(); z['con'] = [(a, b+1) in co for a, b in zip(z.dv, z.t)]
luu(z.groupby('kenh').con.agg(['size', lambda x: 100*x.mean()]).reset_index().set_axis(['Kênh','Số báo giá','% còn thấy ở quý sau'], axis=1).replace({'so':'Kênh số','quay':'Quầy','khac':'Nhiều kênh hoặc tổng đài'}), '52c_con_quan_sat')
# %% [markdown]
# ## 53. Xác suất đổi phí giảm theo tuổi: thật hay do gộp nhiều loại dịch vụ
# Hoán vị thứ tự thời gian bên trong từng dịch vụ. Hoán vị giữ nguyên khác biệt giữa các dịch vụ nhưng xóa mọi quan hệ với tuổi giá.
# %%
V['dot'] = (V.groupby('dv').t.diff()!=1).groupby(V.dv).cumsum()
def tuoi(a):
    o, k = np.full(len(a), np.nan), np.nan
    for i, v in enumerate(a): o[i] = k; k = 1 if v else k+1
    return o
n = V.groupby('dv').doi.transform('size'); L = V[n>=8].copy(); hz = lambda q: q[q.tu.between(1,8)].groupby('tu').doi.mean()
that = hz(L.assign(tu=L.groupby(['dv','dot']).doi.transform(lambda s: tuoi(s.to_numpy())))); r = np.random.default_rng(0); hv = []
for b in range(20):
    q = L[['dv','dot']].copy(); q['doi'] = L.assign(r=r.random(len(L))).sort_values(['dv','dot','r']).doi.to_numpy(); q['tu'] = q.groupby(['dv','dot']).doi.transform(lambda s: tuoi(s.to_numpy())); hv.append(hz(q))
hv = pd.concat(hv, axis=1); luu(pd.DataFrame({'Tuổi (quý)': that.index.astype(int), '% đổi phí, thật': 100*that.values, '% đổi phí, hoán vị': 100*hv.mean(axis=1).values, 'Nhỏ nhất trong 20 lần': 100*hv.min(axis=1).values, 'Lớn nhất trong 20 lần': 100*hv.max(axis=1).values}), '53_tuoi_hoan_vi')
# %% [markdown]
# ## 54. Thuế tiêu dùng đổi: phép thử tự nhiên cho khả năng đổi phí
# Mức đổi phí đúng bằng hệ số thuế, sai số 0,12 điểm log (làm tròn đến xu).
# %%
sk = [('Các Tiểu vương quốc Ả Rập Thống nhất','ARE','2018_1Q',1.05,'0% lên 5%'),('Ả Rập Xê Út','SAU','2018_1Q',1.05,'0% lên 5%'),('Malaysia','MYS','2018_3Q',1/1.06,'6% xuống 0%'),('Bahrain','BHR','2019_1Q',1.05,'0% lên 5%'),('Ả Rập Xê Út','SAU','2020_3Q',1.15/1.05,'5% lên 15%'),('Oman','OMN','2021_2Q',1.05,'0% lên 5%'),('Bahrain','BHR','2022_1Q',1.10/1.05,'5% lên 10%')]; o = []
for ten, c, q, k, mo in sk:
    x = V[V.source_code==c]; T = int(q[:4])*4+int(q[5])-1; a, tr, sau = x[x.t==T], x[x.t.between(T-4,T-1)], x[x.t.between(T+1,T+4)]
    o.append((ten, f'{q[5]}/{q[:4]}', mo, len(a), 100*tr.doi.mean(), 100*a.doi.mean(), 100*((a.log-100*np.log(k)).abs()<.12).mean(), 100*sau.doi.mean()))
luu(pd.DataFrame(o, columns=['Nước gửi','Quý','Thuế suất','Số cặp','% đổi phí, TB 4 quý trước','% đổi phí ở quý đổi thuế','% đổi đúng bằng hệ số thuế','% đổi phí, TB 4 quý sau']), '54_thue')
V['kieu_thue'] = V.doi & V.source_code.isin([s[1] for s in sk]) & np.any([(V.log.abs()-100*np.log(k)).abs()<.12 for k in (1.05,1.06,1.10/1.05,1.15/1.05)], axis=0)
z = V[V.source_code=='OMN']; z = z.assign(len=(z.log-100*np.log(1.05)).abs()<.12, xuong=(z.log+100*np.log(1.05)).abs()<.12).groupby('period').agg(n=('doi','size'), len=('len','sum'), xuong=('xuong','sum')).reset_index(); luu(z[z.period>='2021_1Q'].set_axis(['Quý','Số cặp','Số phí tăng đúng 5%','Số phí giảm đúng 5%'], axis=1), '54b_oman')
luu(pd.DataFrame([('Số lần đổi đúng bằng hệ số thuế, ở năm nước', V.kieu_thue.sum()), ('Phần trong tổng số lần đổi (%)', 100*V.kieu_thue.sum()/V.doi.sum()), ('Tần suất nếu coi các lần này là không đổi (%)', 100*(V.doi & ~V.kieu_thue).mean()), ('Tần suất mẫu chính (%)', 100*V.doi.mean())], columns=['Chỉ số','Giá trị']), '54c_thue_tong')
# %% [markdown]
# ## 55. Tổng chi phí có cứng không, và thay đổi của tổng chi phí đến từ đâu
# %%
V['dC'] = V.C-V.tr_C; V['dFp'] = 100*(V.F-V.tr_F)/V.A; h = (.1,.25,.5,1)
luu(pd.DataFrame([(t, *[100*(x.abs()>k).mean() for k in h]) for t, x in (('Phí, tính bằng điểm % của tiền gửi', V.dFp), ('Chênh lệch tỷ giá', V.dm), ('Tổng chi phí', V.dC))], columns=['Thành phần']+[f'trên {str(k).replace(".",",")} điểm' for k in h]), '55_tong_chi_phi')
q = V[(V.dC.abs()<20)&(V.dm.abs()<20)&(V.dFp.abs()<20)]; w = [np.cov(q[k], q.dC)[0,1]/q.dC.var()*100 for k in ('dFp','dm')]; luu(pd.DataFrame([('Phí', w[0]), ('Chênh lệch tỷ giá', w[1]), ('Tương quan giữa hai thay đổi', q.dFp.corr(q.dm))], columns=['Phần','% phương sai của thay đổi tổng chi phí']), '55b_phan_ra')
# %% [markdown]
# ## 56. Đuôi giá và dạng biểu phí: so trong cùng hãng
# %%
xu = (V.tr_F*100).round()%100; V['le'] = (~xu.isin([0,99]))*1.; V['c99'] = (xu==99)*1.; V['tl'] = (V.tr_dang=='ty_le')*1.; V['hh'] = (V.tr_dang=='hon_hop')*1.; o = []
for t, f in (('Không giữ gì, chỉ theo quý','period'),('Cùng hãng và quý','hang^period'),('Cùng hãng và quý, thêm hành lang','hang^period+corridor')):
    q = pf.feols('y ~ le+c99+tl+hh | '+f, V, vcov={'CRV1':'hang'}).tidy()
    for k, l in (('le','Phí có đuôi lẻ, so với phí chẵn'),('c99','Phí đuôi ,99, so với phí chẵn'),('tl','Phí theo tỷ lệ, so với phí cố định'),('hh','Phí hỗn hợp, so với phí cố định')): o.append((t, l, q.loc[k,'Estimate'], q.loc[k,'2.5%'], q.loc[k,'97.5%'], q.loc[k,'Pr(>|t|)']))
luu(pd.DataFrame(o, columns=['Cách so','Đặc điểm','Chênh lệch (điểm %)','CI dưới','CI trên','p']), '56_dang_phi_cung_hang')
# %% [markdown]
# ## 57. RQ2: khác biệt giữa kênh số và quầy nằm ở đâu
# %%
K = V[V.kenh.isin(['so','quay'])].copy(); K['so'] = (K.kenh=='so')*1.; Kall = P[P.kenh.isin(['so','quay'])].copy(); Kall['so'] = (Kall.kenh=='so')*1.
K['F2doi'] = 100.*((K.F2-K.groupby('dv').F2.shift()).abs()>.005); K['co2'] = K.F2.notna() & (K.groupby('dv').t.diff()==1); o = []
def r(nhom, t, x, f='y~so|hhq', c='hang'):
    m = pf.feols(f, x, vcov={'CRV1':c}); q = m.tidy().loc['so']; o.append((nhom, t, m._N, q['Estimate'], q['Std. Error'], q['2.5%'], q['97.5%'], q['Pr(>|t|)']))
r('Cách chính','Cùng hãng, hành lang và quý',K)
r('Mẫu','Gồm cả dịch vụ đang miễn phí',Kall); r('Mẫu','Bỏ lần đổi bằng hệ số thuế',K[~K.kieu_thue]); r('Mẫu','Phí ở mức gửi 500 USD',K[K.co2],'F2doi~so|hhq'); r('Mẫu','Thêm số ngày giữa hai lần khảo sát',K[K.ngay_cach.notna()],'y~so+ngay_cach|hhq')
r('Điều kiện','Thêm cách trả tiền',K,'y~so|hhq+tra'); r('Điều kiện','Thêm cách nhận tiền',K,'y~so|hhq+nhan'); r('Điều kiện','Cùng cách nhận và dạng biểu phí',K,'y~so|hhq^nhan^tr_dang')
r('Sai số','Gộp cụm theo nước gửi',K,c='source_code'); r('Sai số','Gộp cụm theo hãng và nước gửi',K,c='hang+source_code')
for t, l in (('cash','tiền mặt'),('bank account transfer','chuyển khoản'),('debit card','thẻ ghi nợ'),('credit card','thẻ tín dụng')): r('Cách trả của dịch vụ số', 'Số trả bằng '+l, K[(K.kenh=='quay')|(K.tra==t)])
for h_, l in (('westernunion','Western Union'),('moneygram','MoneyGram'),('ria','Ria')): r('Từng hãng', 'Chỉ '+l, K[K.hang==h_], c='corridor')
r('Từng hãng','Bỏ cả ba hãng trên',K[~K.hang.isin(['westernunion','moneygram','ria'])])
for a in range(2016,2026): r('Từng năm', str(a), K[K.nam==a])
q = pf.fepois('y ~ so | hhq', K.assign(y=K.doi*1.), vcov={'CRV1':'hang'}).tidy().loc['so']; poi = (np.exp(q['Estimate']), np.exp(q['2.5%']), np.exp(q['97.5%']), q['Pr(>|t|)'])
luu(pd.DataFrame(o, columns=['Nhóm','Cách so','Số cặp','Kênh số trừ quầy','Sai số chuẩn','CI dưới','CI trên','p']), '57_kenh_chi_tiet')
print('các cách trả', K[K.so==1].tra.value_counts().head(8).to_dict())
# %% [markdown]
# ## 58. RQ2: có bao nhiêu hãng thật sự quyết định con số, và suy luận khi số cụm hiệu dụng nhỏ
# %%
m = K.groupby('hhq').so.transform('mean'); L = K[(m>0)&(m<1)].copy(); L['yd'] = L.y-L.groupby('hhq').y.transform('mean'); L['xd'] = L.so-L.groupby('hhq').so.transform('mean')
A = (L.xd*L.yd).groupby(L.hang).sum(); B = (L.xd**2).groupby(L.hang).sum(); hs = A.index; A, B = A.to_numpy(), B.to_numpy(); S = B.sum(); b = A.sum()/S; se = lambda a, bb: np.sqrt(((a-np.asarray(bb)[...,None]*B)**2).sum(-1))/S
W = np.random.default_rng(1).choice([-1.,1.], (9999,len(A)))
def pw(h): a = A-h*B; w = W*a; bs = w.sum(1)/S; return np.mean(np.abs(bs/se(w,bs)) >= abs((b-h)/se(A,b)))
luoi = np.arange(-20,8,.1); ok = [h for h in luoi if pw(h)>.05]; tr = pd.Series(B/S, hs).sort_values(ascending=False); bo = pd.Series((A.sum()-A)/(S-B), hs)
gh = V.hang.value_counts(normalize=True)
luu(pd.DataFrame([('Ước lượng chính (điểm %)', b), ('p, wild cluster bootstrap', pw(0.)), ('CI dưới, wild cluster bootstrap', min(ok)), ('CI trên, wild cluster bootstrap', max(ok)), ('Số hãng có cả hai kênh', len(A)), ('Số hãng hiệu dụng trong RQ2', 1/((B/S)**2).sum()), ('Số hãng hiệu dụng trong RQ1', 1/(gh**2).sum()), ('Trọng số của Western Union (%)', 100*tr['westernunion']), ('Trọng số của MoneyGram (%)', 100*tr['moneygram']), ('Trọng số của Ria (%)', 100*tr['ria']), ('Bỏ từng hãng: ước lượng thấp nhất', bo.min()), ('Bỏ từng hãng: ước lượng cao nhất', bo.max()), ('Poisson: tỷ số tần suất số/quầy', poi[0]), ('Poisson: CI dưới', poi[1]), ('Poisson: CI trên', poi[2]), ('Mức nhỏ nhất phát hiện được với lực 80% (điểm %)', 2.8*se(A,b))], columns=['Chỉ số','Giá trị']), '58_suy_luan_rq2'); print(bo.sort_values().iloc[[0,1,-2,-1]])
# %%
g = L.groupby(['hang','hhq','so']).y.mean().unstack(); g = (g[1.]-g[0.]).groupby('hang').agg(['mean','size']); se_h = (L.groupby(['hang','hhq','so']).y.mean().unstack().pipe(lambda x: x[1.]-x[0.])).groupby('hang').sem(); g['se'] = se_h; g = g[g['size']>=30].sort_values('mean').reset_index(); g['ten'] = g.hang.map(V.groupby('hang').firm.agg(lambda s: s.mode()[0])); g.to_csv(OUT+'59_rq2_tung_hang.csv', index=False, encoding='utf-8-sig')
luu(pd.DataFrame([('Số hãng có từ 30 ô', len(g)), ('Kênh số thấp hơn', (g['mean']<0).sum()), ('Bằng nhau', (g['mean']==0).sum()), ('Kênh số cao hơn', (g['mean']>0).sum()), ('Chênh lệch trung vị giữa các hãng (điểm %)', g['mean'].median()), ('Trung bình, mỗi hãng một phiếu (điểm %)', g['mean'].mean())], columns=['Chỉ số','Giá trị']), '59b_dem_hang')
# %% [markdown]
# ## 60. RQ3: tỷ giá liên ngân hàng của RPW có sai số đo không
# Dùng tỷ giá tham chiếu của Ngân hàng Trung ương châu Âu (ECB) đúng ngày khảo sát, lấy từ gói `currencyconverter`.
# %%
import currency_converter as cc
X = P[(P.X>0)&(P.ty_gia_khach>0)&(P.tr_ty_gia_khach>0)&~np.isclose(P.X,1,atol=1e-6)].copy(); X = X[((100*(1-X.ty_gia_khach/X.X)-X.M).abs()<.1)&((100*(1-X.tr_ty_gia_khach/X.tr_X)-X.tr_M).abs()<.1)&(X.dx.abs()<30)&(X.dm.abs()<20)]
C = cc.CurrencyConverter(fallback_on_missing_rate=True, fallback_on_wrong_date=True); nhan = {'IND':'INR','PHL':'PHP','MEX':'MXN','THA':'THB','IDN':'IDR','CHN':'CNY','MYS':'MYR','BRA':'BRL','ZAF':'ZAR','TUR':'TRY','ROU':'RON','BGR':'BGN'}
gui = R.dropna(subset=['cc1 lcu code' if 'cc1 lcu code' in R else 'tien']).groupby('source_code')['cc1 lcu code' if 'cc1 lcu code' in R else 'tien'].agg(lambda s: s.mode()[0]).to_dict(); X['s'] = X.source_code.map(gui); X['e'] = X.destination_code.map(nhan); X = X[X.e.notna()&X.s.isin(C.currencies)&X.tra_noi_te&X.ngay.notna()&X.tr_ngay.notna()]
def ty(a):
    try: return C.convert(1, a.s, a.e, date=a.ngay.date())
    except Exception: return np.nan
u = pd.concat([X[['s','e','ngay']], X[['s','e','tr_ngay']].rename(columns={'tr_ngay':'ngay'})]).drop_duplicates(); u['ecb'] = u.apply(ty, axis=1)
X = X.merge(u, on=['s','e','ngay'], how='left').merge(u.rename(columns={'ngay':'tr_ngay','ecb':'tr_ecb'}), on=['s','e','tr_ngay'], how='left').dropna(subset=['ecb','tr_ecb']); X0 = X.copy()
# Mẫu trong bài bỏ các cặp có hai nguồn lệch nhau từ 3% ở một trong hai quý. Chạy cả hai mẫu để thấy bộ lọc có làm đổi kết quả không.
gan = ((100*np.log(X0.X/X0.ecb)).abs()<3)&((100*np.log(X0.tr_X/X0.tr_ecb)).abs()<3)
for duoi, X in (('', X0[gan].copy()), ('_khong_loc', X0.copy())):
    X['dz'] = 100*np.log(X.ecb/X.tr_ecb); X['sai'] = X.dx-X.dz; X['len'] = X.dx.clip(lower=0); X['xuong'] = -X.dx.clip(upper=0); X['zl'] = X.dz.clip(lower=0); X['zx'] = -X.dz.clip(upper=0); o = []
    for t, f in (('Tỷ giá của RPW','dm ~ len+xuong'),('Tỷ giá của ECB','dm ~ zl+zx')): m = pf.feols(f, X, vcov={'CRV1':'corridor+t'}); c, v = m.coef(), m._vcov; e = np.sqrt(v[1:,1:].sum())*__import__('scipy.stats',fromlist=['t']).t.ppf(.975, X.t.nunique()-1)/1.96; o.append((t, m._N, c.iloc[1], c.iloc[2], c.iloc[1]+c.iloc[2], c.iloc[1]+c.iloc[2]-1.96*e, c.iloc[1]+c.iloc[2]+1.96*e))
    luu(pd.DataFrame(o, columns=['Nguồn tỷ giá thị trường','Số cặp','Tiền gửi lên giá 1%','Tiền gửi mất giá 1%','Tổng','CI dưới','CI trên']), '60_ecb'+duoi)
    q = [pf.feols(f, X, vcov={'CRV1':'corridor'}).tidy() for f in ('dm ~ dx','dm ~ 1 | dx ~ dz','dm ~ dz + sai')]
    luu(pd.DataFrame([('Phần không được chuyển, RPW (%)', 100*q[0].loc['dx','Estimate']), ('Phần không được chuyển, dùng ECB làm biến công cụ (%)', 100*q[1].loc['dx','Estimate']), ('Phản ứng của chênh lệch với sai lệch giữa hai nguồn, mỗi 1%', q[2].loc['sai','Estimate']), ('Số hành lang', X.corridor.nunique()), ('Độ lệch tuyệt đối trung vị giữa hai nguồn (%)', (100*np.log(X.X/X.ecb)).abs().median())], columns=['Chỉ số','Giá trị']), '60b_ecb_chuyen'+duoi)
# %% [markdown]
# ## 61. RQ4: mốc đơn giản mạnh hơn, và độ khớp của xác suất
# %%
D = pd.read_parquet(TAM+'D.parquet'); D['nn'] = np.random.default_rng(0).random(len(D)); so = D.dvu*(D.so_ky+3)-3*.15; D['Tần suất của dịch vụ, kéo về tần suất của hãng'] = (so+5*D.hng)/(D.so_ky+5)
def bat(x, m, q=.2): k = x.sort_values([m,'nn'], ascending=[False,True]); r = k.groupby('t').cumcount()/k.groupby('t').y.transform('size'); return 100*k.y[r<q].sum()/k.y.sum()
MD = ['Tần suất của hãng','Tần suất của dịch vụ','Tần suất của dịch vụ, kéo về tần suất của hãng','Vừa đổi, rồi đến tần suất','Hồi quy logistic','LightGBM']
luu(pd.DataFrame([(m, auc(D.y, D[m]), bat(D,m,.1), bat(D,m,.2), bat(D,m,.3)) for m in MD], columns=['Cách đoán','AUC','% bắt được, xem 10%','xem 20%','xem 30%']), '61_moc_manh')
luu(D.groupby(pd.qcut(D.LightGBM, 10, labels=range(1,11)), observed=True).agg(a=('LightGBM', lambda x: 100*x.mean()), b=('y', lambda x: 100*x.mean()), n=('y','size')).reset_index().set_axis(['Nhóm mười phần','% dự báo','% thật','Số cặp'], axis=1), '61b_do_khop')
gi = D.groupby('hang').indices; hs = list(gi); r = np.random.default_rng(1); o = []
for b_ in range(200): z = D.iloc[np.concatenate([gi[hs[i]] for i in r.integers(0,len(hs),len(hs))])]; o.append((auc(z.y,z.LightGBM)-auc(z.y,z[MD[3]]), bat(z,'LightGBM')-bat(z,MD[3])))
o = np.percentile(o,[2.5,97.5],axis=0); luu(pd.DataFrame([('AUC', auc(D.y,D.LightGBM)-auc(D.y,D[MD[3]]), o[0,0], o[1,0]), ('% bắt được khi xem 20%', bat(D,'LightGBM')-bat(D,MD[3]), o[0,1], o[1,1])], columns=['Thước đo','LightGBM trừ quy tắc vừa đổi','CI dưới','CI trên']), '61c_hon_moc_manh')
# %% [markdown]
# ## 62. RQ4: chấm trên quý 3/2025, quý chưa hề dùng khi xây mô hình
# File không có quý 2/2025, nên đây là khoảng cách hai quý (từ quý 1 đến quý 3/2025).
# %%
a = d[(d.sheet=='moi')&(d.t==2025*4+2)].copy(); a = a[(a.t-a.tr_t==2)&np.isclose(a.A,a.tr_A)&(a.tr_F>0)]; a['doi'] = (a.F-a.tr_F).abs()>.005; a['dx'] = 100*np.log(a.X/a.tr_X); a['t'] = 2025*4+1; a['nam'] = 2026
V1 = pd.concat([pd.read_parquet(TAM+'V.parquet'), a[[c for c in a.columns if c in pd.read_parquet(TAM+'V.parquet').columns]]], ignore_index=True)
s5 = open('../2_python/0_do_cung_gia.py', encoding='utf-8').read(); s5 = s5[s5.index('import numpy as np, pandas as pd, os, warnings, lightgbm as lgb'):s5.index('# chọn tham số trên 2018')].replace("pd.read_parquet(TAM + 'V.parquet')",'V1'); ns = {'V1':V1}; exec(s5, ns); T = ns['V']; tr, te = T[T.nam<2026], T[T.nam==2026].copy(); ch = pd.read_csv(OUT+'40_chon_tham_so.csv').sort_values('Brier 2018').iloc[0]
te['LightGBM'] = np.mean([ns['cay'](tr, te, ns['SO']+ns['NH'], s_, num_leaves=int(ch.num_leaves), n_estimators=int(ch.n_estimators)) for s_ in range(3)], axis=0); te['Hồi quy logistic'] = ns['logit'](tr, te); te['Tần suất của hãng'] = te.h; te['Tần suất của dịch vụ'] = te.dvu; te[MD[3]] = te.dvu_ky_truoc.fillna(0)+.01*((te.dvu*(te.so_ky+3)-3*.15)+5*te.hng)/(te.so_ky+5); te['nn'] = np.random.default_rng(0).random(len(te)); M2 = [MD[0],MD[1],MD[3],MD[4],MD[5]]
gi = te.groupby('hang').indices; hs = list(gi); r = np.random.default_rng(1); o = np.array([[auc(z.y,z[m]) for m in M2] for z in (te.iloc[np.concatenate([gi[hs[i]] for i in r.integers(0,len(hs),len(hs))])] for _ in range(400))]); c = np.percentile(o[:,[4]]-o, [2.5,97.5], axis=0)
luu(pd.DataFrame([(m, auc(te.y,te[m]), bat(te,m), auc(te.y,te.LightGBM)-auc(te.y,te[m]), c[0,i], c[1,i]) for i, m in enumerate(M2)], columns=['Cách đoán','AUC','% bắt được, xem 20%','LightGBM hơn (AUC)','CI dưới','CI trên']), '62_quy_3_2025'); luu(pd.DataFrame([('Số cặp', len(te)), ('Số hãng', te.hang.nunique()), ('% đổi phí', 100*te.y.mean())], columns=['Chỉ số','Giá trị']), '62b_mau_quy_3_2025')
# %% [markdown]
# ## 63. RQ4: dùng quy tắc chọn trong nhiều kỳ liên tiếp
# Từ 2019, mỗi quý chỉ khảo sát lại một phần dịch vụ. Lịch sử chỉ được cập nhật ở nơi đã khảo sát. Phí ở nơi không khảo sát giữ theo lần khảo sát gần nhất.
# %%
Q = P.sort_values(['t','dv']).copy(); T0 = 2019*4; ds = pd.Index(Q.dv.unique()); Q['i'] = ds.get_indexer(Q.dv); hi = pd.factorize(Q.drop_duplicates('i').set_index('i').hang.sort_index())[0]; N = len(ds); QQ = {t: (g.i.to_numpy(), g.F.to_numpy(), g.A.to_numpy(), g.tr_F.to_numpy()) for t, g in Q.groupby('t')}; H = hi.max()+1
def chay(cs, q, seed, ngau=0., T0=T0):
    r = np.random.default_rng(seed); ev, ex, vua = np.zeros(N), np.zeros(N), np.zeros(N); biet = np.full(N, np.nan); lan = np.full(N, -1); e = []
    for t in sorted(QQ):
        i, F, A, cu = QQ[t]; moi = lan[i]<0; biet[i[moi]] = cu[moi]; lan[i[moi]] = t-1
        if t < T0: s = np.ones(len(i), bool)
        else:
            k = t-lan[i]; ph = (np.bincount(hi,ev,minlength=H)+1.5)/(np.bincount(hi,ex,minlength=H)+10); p = np.clip((ev[i]+3*ph[hi[i]])/(ex[i]+3), .001, .95); n_ = 1e-6*r.random(len(i))
            z = {'ngau': n_, 'xoay': k+n_, 'tan': p+n_, 'vua': vua[i]+.01*p+n_, 'cho': 1-(1-p)**k+n_, 'phi': (1-(1-p)**k)*biet[i]/A+1e-3*n_}[cs]; m = int(round(q*len(i))); na = int(round(ngau*m)); s = np.zeros(len(i), bool); s[np.argsort(-z)[:m-na]] = True
            if na: s[r.choice(np.flatnonzero(~s), na, replace=False)] = True
        j = i[s]; dd = np.abs(F-biet[i])>.005; ev[j] += dd[s]; ex[j] += t-lan[j]; vua[j] = dd[s]; biet[j] = F[s]; lan[j] = t
        if t >= T0: x = 100*np.abs(F-biet[i])/A; e.append((t, x.mean(), 100*np.mean(np.abs(F-biet[i])>.005), np.minimum(x,5).mean()))
    return np.array(e)
CS = (('Ngẫu nhiên','ngau',0),('Xoay vòng: nơi lâu chưa xem trước','xoay',0),('Tần suất trong lịch sử','tan',0),('Vừa đổi ở lần xem trước','vua',0),('Tần suất × thời gian chờ','cho',0),('Tần suất × thời gian chờ, 20% ngẫu nhiên','cho',.2),('Tần suất × thời gian chờ × mức phí','phi',0)); o = []; dg = []
for q in (.1,.2,.3,.5):
    for t, c, n_ in CS: e = np.mean([chay(c,q,s_,n_) for s_ in range(3)], axis=0); o.append((t, q, e[:,1].mean(), e[-8:,1].mean(), e[-8:,2].mean(), e[:,3].mean())); dg += [(t, q, *x) for x in e]
S = pd.DataFrame(o, columns=['Cách chọn','Tỷ lệ','Sai số TB 2019–2025','Sai số TB 8 quý cuối','% phí ghi sai, 8 quý cuối','Sai số TB, chặn mỗi dịch vụ ở 5 điểm']); luu(S, '63_mo_phong'); luu(S.pivot(index='Cách chọn', columns='Tỷ lệ', values='Sai số TB 2019–2025').reindex([c[0] for c in CS]).reset_index().rename(columns=lambda c: f'{int(100*c)}%' if not isinstance(c,str) else c), '63b_mo_phong_bang'); luu(S[S['Tỷ lệ']==.2].drop(columns='Tỷ lệ'), '63e_mo_phong_20'); pd.DataFrame(dg, columns=['Cách chọn','Tỷ lệ','t','Sai số','% sai','Sai số chặn 5']).to_csv(OUT+'63c_mo_phong_theo_quy.csv', index=False, encoding='utf-8-sig')
o = [(t, *[np.mean([chay(c,.2,s_,n_,T0=x)[:,1].mean() for s_ in range(3)]) for x in (2018*4, 2021*4+2, 2023*4)]) for t, c, n_ in CS]; luu(pd.DataFrame(o, columns=['Cách chọn','Bắt đầu 2018','Bắt đầu quý 3/2021','Bắt đầu 2023']), '63d_mo_phong_moc_bat_dau')
# %% [markdown]
# ## 64. Các hành lang đến Việt Nam
# %%
z = V[V.destination_code=='VNM']; o = [('Mọi dịch vụ đến Việt Nam', z)] + [('Kênh: '+t, z[z.kenh==k]) for k, t in (('so','kênh số'),('quay','quầy'))] + [('Từ '+t, z[z.source_code==c]) for c, t in (('USA','Hoa Kỳ'),('AUS','Úc'),('CAN','Canada'),('JPN','Nhật Bản'),('KOR','Hàn Quốc'),('NZL','New Zealand'),('THA','Thái Lan'),('DEU','Đức'),('FRA','Pháp'),('GBR','Vương quốc Anh'),('CZE','Séc'),('MYS','Malaysia')) if (z.source_code==c).sum()>=300]
luu(pd.DataFrame([(t, len(x), x.hang.nunique(), 100*x.doi.mean(), 100*((x.F-x.tr_F)/x.tr_F).abs()[x.doi].median(), 100*(x.dm.abs()>.5).mean(), x.C.mean()) for t, x in o], columns=['Nhóm','Số cặp','Số hãng','% đổi phí','Mức đổi trung vị (%)','% đổi chênh lệch trên 0,5 điểm','Tổng chi phí TB (%)']), '64_viet_nam'); print(z.source_code.value_counts().to_dict())

# %% [markdown]
# ## Hình cho chương phản biện
# %%
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker as mt
B_, O_, G_, INK, MU = '#2a78d6', '#eb6834', '#1baf7a', '#1f2328', '#6b6a66'
f0 = [x for x in ('Liberation Serif','Times New Roman','DejaVu Serif') if x in {f.name for f in matplotlib.font_manager.fontManager.ttflist}][0]
plt.rcParams.update({'font.family':f0,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.grid':True,'axes.axisbelow':True,'grid.color':'#ecebe7','text.color':INK,'legend.frameon':False,'figure.facecolor':'white','savefig.dpi':220}); vn = mt.FuncFormatter(lambda v,_: f'{v:g}'.replace('.',',').replace('-','−')); rd = lambda n: pd.read_csv(OUT+n+'.csv', encoding='utf-8-sig')
HINH = os.environ.get('HINH', '../../4_ket_qua/2_hinh') + '/'; os.makedirs(HINH, exist_ok=True)
def sv(f, n): f.savefig(HINH+n+'.png', bbox_inches='tight'); plt.show(); plt.close(f)
# thuế
f, ax = plt.subplots(1, 3, figsize=(6.9,2.9), sharey=True)
for a, c, ten, q0 in zip(ax, ('ARE','SAU','MYS'), ('UAE, thuế 5% từ 1/2018','Ả Rập Xê Út, 5% từ 1/2018','Malaysia, bỏ thuế 6/2018'), (2018*4,2018*4,2018*4+2)):
    z = V[(V.source_code==c)&V.t.between(2017*4,2019*4+3)].groupby('t').y.mean(); a.bar(z.index, z.values, width=.62, color=[O_ if t==q0 else B_ for t in z.index]); a.set_title(ten, loc='left', fontsize=9.5, fontweight='bold'); a.set_xticks([2017*4,2018*4,2019*4],['2017','2018','2019']); a.grid(axis='x', visible=False); a.set_ylim(0,105)
ax[0].set_ylabel('% dịch vụ đổi phí trong quý'); f.tight_layout(); sv(f,'5.2_doi_thue_2018')
# hoán vị tuổi giá
z = rd('53_tuoi_hoan_vi'); f, a = plt.subplots(figsize=(6.6,3.1)); a.plot(z.iloc[:,0], z.iloc[:,1], 'o-', color=B_, lw=2, ms=7, label='Dữ liệu thật'); a.plot(z.iloc[:,0], z.iloc[:,2], 's--', color=O_, lw=2, ms=6, label='Xáo trộn thứ tự trong từng dịch vụ'); a.set(xlabel='Số quý kể từ lần đổi phí gần nhất', ylabel='% đổi phí ở quý đó', ylim=(0,50)); a.legend(); sv(f,'5.1_tuoi_xao_tron')
# từng hãng
z = rd('59_rq2_tung_hang'); f, a = plt.subplots(figsize=(6.6,3.6)); a.bar(range(len(z)), z['mean'], width=.72, color=[B_ if v<0 else O_ for v in z['mean']]); a.axhline(0,color=INK,lw=1)
for h_, dy in (('ria',-4),('moneygram',-4),('westernunion',-4)):
    i = z.index[z.hang==h_][0]; a.annotate(z.ten[i], (i, min(z['mean'][i],0)), xytext=(i+3, z['mean'][i]-9), fontsize=9.5, arrowprops=dict(arrowstyle='-',color=MU))
a.set(xlabel='54 hãng có từ 30 ô so sánh, xếp từ thấp đến cao', ylabel='Kênh số trừ quầy (điểm %)'); a.set_xticks([]); a.yaxis.set_major_formatter(vn); a.grid(axis='x',visible=False); sv(f,'5.3_hai_kenh_tung_hang')
# mô phỏng
z = rd('63c_mo_phong_theo_quy'); z = z[z['Tỷ lệ']==.2]; f, a = plt.subplots(figsize=(6.6,3.5))
for t, c, ls, l in (('Tần suất trong lịch sử',O_,'-','Ưu tiên nơi hay đổi phí'),('Ngẫu nhiên',MU,'--','Chọn ngẫu nhiên'),('Xoay vòng: nơi lâu chưa xem trước',B_,'-','Xoay vòng')): q = z[z['Cách chọn']==t]; a.plot(q.t/4, q['Sai số'], color=c, ls=ls, lw=2, label=l)
a.set(ylabel='Sai số trung bình của phí (điểm %)', ylim=(0,None)); a.set_xticks(range(2019,2026)); a.yaxis.set_major_formatter(vn); a.legend(loc='upper left'); sv(f,'5.5_mo_phong_20')
# %% [markdown]
# ## 54d. Ba đợt đổi thuế năm 2018, tách theo kênh
# %%
o = [(t, l, len(x), 100*x.doi.mean()) for t, c, q in (('Các Tiểu vương quốc Ả Rập Thống nhất','ARE','2018_1Q'),('Ả Rập Xê Út','SAU','2018_1Q'),('Malaysia','MYS','2018_3Q')) for k, l in (('so','Kênh số'),('quay','Quầy')) for x in [V[(V.source_code==c)&(V.period==q)&(V.kenh==k)]] if len(x)]
luu(pd.DataFrame(o, columns=['Nước gửi','Kênh','Số cặp','% đổi phí']), '54d_thue_kenh')

# %% [markdown]
# ## 65, 66. Mô tả dữ liệu theo năm và theo nước gửi
# %%
z = d[d.sheet=='moi']; q = z.groupby('nam'); luu(pd.DataFrame({'Năm': list(q.groups), 'Số báo giá': q.size().values, 'Số hãng': q.hang.nunique().values, 'Số hành lang': q.corridor.nunique().values, '% kênh số': 100*q.kenh.apply(lambda s: (s=='so').mean()).values, '% miễn phí': 100*q.F.apply(lambda s: (s==0).mean()).values, 'Phí TB (%)': (100*z.F/z.A).groupby(z.nam).mean().values, 'Chênh lệch tỷ giá TB (%)': q.M.mean().values, 'Tổng chi phí TB (%)': q.C.mean().values}), '65_theo_nam_du_lieu')
g = V.groupby('source_code'); x = pd.DataFrame({'n': g.size(), 'hang': g.hang.nunique(), 'hl': g.corridor.nunique(), 'doi': 100*g.doi.mean(), 'truoc': 100*V[V.gd2=='truoc'].groupby('source_code').doi.mean(), 'sau': 100*V[V.gd2=='sau'].groupby('source_code').doi.mean(), 'gan': 100*V.assign(g=V.dm.abs()>.5).groupby('source_code').g.mean()}).sort_values('n', ascending=False).reset_index(); luu(x.head(20), '66_theo_nuoc_gui')
x = x[x.n>=1000]; luu(pd.DataFrame([('Số nước gửi có từ 1.000 cặp', len(x)), ('Thấp nhất (%)', x.doi.min()), ('Trung vị (%)', x.doi.median()), ('Cao nhất (%)', x.doi.max())], columns=['Chỉ số','Giá trị']), '66b_phan_bo_nuoc'); print(x.sort_values('doi')[['source_code','doi']].iloc[[0,1,-2,-1]])
