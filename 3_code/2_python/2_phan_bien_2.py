# %% [markdown]
# # Notebook phản biện 2
# Chạy SAU `0_do_cung_gia.ipynb`. Các phép thử được thêm sau hai bản phản biện độc lập ngày 25/12/2026. Kết quả lưu ở file 70 đến 79c.
# %%
import os, re, numpy as np, pandas as pd, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score as auc
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten): d.to_csv(OUT+ten+'.csv', index=False, encoding='utf-8-sig'); print('\n', ten); print(d.round(3).to_string()); return d
d, P, V = (pd.read_parquet(f'{TAM}{k}.parquet') for k in ('d','P','V')); d = d[d.sheet=='moi'].copy(); P = P[P.sheet=='moi'].copy()
T1, T2 = 2021*4+1, 2022*4+3   # quý 2/2021 và quý 4/2022: hai lần RPW đổi cách phân loại dịch vụ
ky = lambda t: np.where(t<T1, 'Trước Q2/2021', np.where(t<T2, 'Q2/2021 đến Q3/2022', 'Từ Q4/2022')); KY = ['Trước Q2/2021','Q2/2021 đến Q3/2022','Từ Q4/2022']
V['y'] = 100.*V.doi; V['ky'] = ky(V.t); V['cung'] = V.toc_do==V.tr_toc_do; V['hhq'] = V.hang+'|'+V.corridor+'|'+V.period; V = V.sort_values(['dv','t']).reset_index(drop=True); ten = lambda t: f'{t%4+1}/{t//4}'
def ci_hang(x, B=2000, cot='y'):
    z = x.groupby('hang')[cot].agg(['sum','size']).to_numpy(float); r = np.random.default_rng(0); w = r.multinomial(len(z), np.ones(len(z))/len(z), B) @ z; return np.percentile(w[:,0]/w[:,1], [2.5,97.5])
# %% [markdown]
# ## 70. Hai lần RPW đổi cách phân loại dịch vụ
# %%
S = {t: set(x) for t, x in d.groupby('t').dv}; gop = d.kenh_goc.astype(str).str.contains(',') | d.tra.astype(str).str.contains(','); g = 100*gop.groupby(d.t).mean(); s_ = 100*(1-V.groupby('t').cung.mean())
q = pd.DataFrame([(ten(t), t, len(S[t]), 100*len(S[t]&S[t-1])/len(S[t-1]) if t-1 in S else np.nan, g[t], s_.get(t, np.nan)) for t in sorted(S)], columns=['Quý','t','Số dịch vụ','% dịch vụ quý trước còn thấy','% báo giá có nhãn gộp','% cặp có tốc độ chuyển đổi']); luu(q, '70_doi_phan_loai')
z = q.dropna(subset=['% dịch vụ quý trước còn thấy']); o = [('Các quý trước quý 2/2021', z[z.t<T1])] + [('Quý '+ten(t), z[z.t==t]) for t in (T1,T1+1,T1+2)] + [('Quý 1 đến quý 3/2022', z[z.t.between(T1+3,T2-1)]), ('Quý 4/2022', z[z.t==T2]), ('Từ quý 1/2023 đến quý 1/2025', z[z.t.between(T2+1,2025*4)])]
luu(pd.DataFrame([(n, *(x[c].mean() for c in q.columns[2:]), x.iloc[:,3].min(), x.iloc[:,3].max()) for n, x in o], columns=['Quý','Số dịch vụ','% dịch vụ quý trước còn thấy','% báo giá có nhãn gộp','% cặp có tốc độ chuyển đổi','Còn thấy, thấp nhất','Còn thấy, cao nhất']), '70b_doi_phan_loai_gon')
# %% [markdown]
# ## 71. Tần suất theo ba giai đoạn, và khi giữ cùng tốc độ
# %%
hai = V.groupby('dv').ky.agg(lambda s: (s==KY[0]).sum()>=4 and (s!=KY[0]).sum()>=4); H2 = V[V.dv.map(hai)]
o = [(nm, k, len(x), x.hang.nunique(), x.y.mean(), *ci_hang(x)) for nm, X in (('Mọi cặp', V), ('Chỉ cặp cùng tốc độ chuyển', V[V.cung]), ('Chỉ dịch vụ có từ 4 cặp ở cả hai phía Q2/2021', H2), ('Dịch vụ hai phía và cùng tốc độ', H2[H2.cung])) for k in ['Cả giai đoạn']+KY for x in [X if k=='Cả giai đoạn' else X[X.ky==k]]]
luu(pd.DataFrame(o, columns=['Mẫu','Giai đoạn','Số cặp','Số hãng','% đổi phí','CI dưới','CI trên']), '71_ba_giai_doan'); luu(pd.DataFrame([('Số dịch vụ có từ 4 cặp ở cả hai phía', H2.dv.nunique())], columns=['Chỉ số','Giá trị']), '71c_so_dich_vu')
b = V.assign(ss=~V.cung); o = [('Cùng tốc độ', b[b.cung].y.mean(), b.cung.sum()), ('Khác tốc độ', b[b.ss].y.mean(), b.ss.sum())]; b['s1'] = 1.*b.ss; m = pf.feols('y~s1|hang^period+corridor', b, vcov={'CRV1':'hang'}).tidy().loc['s1']
o += [('Chênh lệch trong cùng hãng và quý (điểm %)', m['Estimate'], np.nan), ('CI dưới', m['2.5%'], np.nan), ('CI trên', m['97.5%'], np.nan)] + [(f'% cặp đổi tốc độ từ Q2/2021, {n}', 100*b[(b.t>=T1)&(b.kenh==k)].ss.mean(), np.nan) for k, n in (('so','kênh số'),('quay','quầy'))]; luu(pd.DataFrame(o, columns=['Chỉ số','Giá trị','Số cặp']), '71b_toc_do')
# %% [markdown]
# ## 72. RQ2 khi giữ tốc độ, bỏ lần đổi quay lại, tách ba giai đoạn
# %%
K = V[V.kenh.isin(['so','quay'])].copy(); K['so'] = 1.*(K.kenh=='so'); K['ss'] = 1.*~K.cung; n_ = P.set_index(['dv','t']).F; lay = lambda k: n_.reindex(pd.MultiIndex.from_arrays([K.dv, K.t+k])).to_numpy()
K['dao'] = K.doi & (((lay(1)-K.tr_F).abs()<=.005) | ((K.F-lay(-2)).abs()<=.005)); K['y2'] = 100.*(K.doi&~K.dao)
def wild(X, c='y', B=9999):
    m = X.groupby('hhq').so.transform('mean'); L = X[(m>0)&(m<1)].copy(); L['a'] = L[c]-L.groupby('hhq')[c].transform('mean'); L['b'] = L.so-L.groupby('hhq').so.transform('mean')
    A = (L.a*L.b).groupby(L.hang).sum().to_numpy(); D = (L.b**2).groupby(L.hang).sum().to_numpy(); S = D.sum(); W = np.random.default_rng(1).choice([-1.,1.], (B,len(A))); w = W*A; bs = w.sum(1)/S; se = np.sqrt(((w-bs[:,None]*D)**2).sum(1))/S; b0 = A.sum()/S; return np.mean(np.abs(bs/se) >= abs(b0/(np.sqrt(((A-b0*D)**2).sum())/S))), 1/((D/S)**2).sum()
o = []
for nm, X, f in [('Cách chính', K, 'y~so|hhq'), ('Thêm biến tốc độ có đổi', K, 'y~so+ss|hhq'), ('Không tính lần đổi rồi quay lại', K, 'y2~so|hhq'), ('Chỉ cặp cùng tốc độ', K[K.cung], 'y~so|hhq'), ('Chỉ cặp cùng tốc độ, bỏ Ria', K[K.cung&(K.hang!='ria')], 'y~so|hhq'), ('Cùng tốc độ, không tính quay lại', K[K.cung], 'y2~so|hhq')] + [(k, K[K.ky==k], 'y~so|hhq') for k in KY] + [(k+', cùng tốc độ', K[(K.ky==k)&K.cung], 'y~so|hhq') for k in KY]:
    m = pf.feols(f, X, vcov={'CRV1':'hang'}); r = m.tidy().loc['so']; w = wild(X, f[:2].strip('~')) if '+' not in f else (np.nan, np.nan); o.append((nm, m._N, r['Estimate'], r['2.5%'], r['97.5%'], r['Pr(>|t|)'], *w))
luu(pd.DataFrame(o, columns=['Cách so','Số cặp','Kênh số trừ quầy','CI dưới','CI trên','p','p, wild bootstrap','Số hãng hiệu dụng']), '72_rq2_toc_do')
# %% [markdown]
# ## 73. Đổi thuế: phí trước thuế có đổi không
# %%
o = []
for nuoc, c, t, k in (('UAE','ARE',2018*4,1.05),('Ả Rập Xê Út','SAU',2018*4,1.05),('Malaysia','MYS',2018*4+2,1/1.06),('Bahrain','BHR',2019*4,1.05),('Ả Rập Xê Út','SAU',2020*4+2,1.15/1.05),('Oman','OMN',2021*4+1,1.05),('Bahrain','BHR',2022*4,1.1/1.05)):
    x = V[(V.source_code==c)&(V.t==t)]; dung = x.doi & ((100*np.log(x.F.where(x.F>0)/x.tr_F)-100*np.log(k)).abs()<.12); nen = V[(V.source_code==c)&V.t.between(t-4,t-1)].groupby('t').y.mean().mean(); o.append((nuoc, ten(t), len(x), x.hang.nunique(), nen, 100*x.doi.mean(), 100*dung.mean(), 100*(x.doi&~dung).mean()))
luu(pd.DataFrame(o, columns=['Nước gửi','Quý','Số cặp','Số hãng','4 quý trước, TB','% đổi phí','% đổi đúng hệ số thuế','% đổi khác hệ số thuế']), '73_thue_phi_goc')
# %% [markdown]
# ## 74. RQ2: các hãng lệch về hai phía đến đâu
# %%
g = pd.read_csv(OUT+'59_rq2_tung_hang.csv', encoding='utf-8-sig'); a = g['mean'].to_numpy(); r = np.random.default_rng(0); b = np.percentile([np.median(r.choice(a, len(a))) for _ in range(4000)], [2.5,97.5]); z = g['mean']/g.se
luu(pd.DataFrame([('Số hãng', len(a)), ('Trung vị chênh lệch (điểm %)', np.median(a)), ('CI dưới của trung vị', b[0]), ('CI trên của trung vị', b[1]), ('Trung vị của độ lệch tuyệt đối (điểm %)', np.median(np.abs(a))), ('Số hãng lệch hơn 5 điểm %', (np.abs(a)>5).sum()), ('Kênh số thấp hơn, có ý nghĩa ở mức 5%', (z<-1.96).sum()), ('Kênh số cao hơn, có ý nghĩa ở mức 5%', (z>1.96).sum())], columns=['Chỉ số','Giá trị']), '74_phan_tan_hang')
# %% [markdown]
# ## 75. RQ3: bất đối xứng theo nhóm hành lang, cùng dùng tỷ giá của RPW
# %%
import currency_converter as cc
X = P[(P.X>0)&(P.ty_gia_khach>0)&(P.tr_ty_gia_khach>0)&~np.isclose(P.X,1,atol=1e-6)].copy(); X = X[((100*(1-X.ty_gia_khach/X.X)-X.M).abs()<.1)&((100*(1-X.tr_ty_gia_khach/X.tr_X)-X.tr_M).abs()<.1)&(X.dx.abs()<30)&(X.dm.abs()<20)]; X['len'] = X.dx.clip(lower=0); X['xuong'] = -X.dx.clip(upper=0)
nhan = {'IND','PHL','MEX','THA','IDN','CHN','MYS','BRA','ZAF','TUR','ROU','BGR'}; tien = d.groupby('source_code').tien.agg(lambda s: s.mode()[0]); e = X.destination_code.isin(nhan) & X.source_code.map(tien).isin(cc.CurrencyConverter().currencies) & X.tra_noi_te; o = []
for nm, x in (('Mọi hành lang', X), ('Hành lang có tỷ giá ECB', X[e]), ('Các hành lang còn lại', X[~e]), ('Còn lại, trước Q2/2021', X[~e&(X.t<T1)]), ('Còn lại, từ Q2/2021', X[~e&(X.t>=T1)])):
    m = pf.feols('dm~len+xuong', x, vcov={'CRV1':'corridor+t'}); i = [list(m._coefnames).index(k) for k in ('len','xuong')]; s = m.coef()['len']+m.coef()['xuong']; se = np.sqrt(m._vcov[np.ix_(i,i)].sum())*__import__('scipy.stats',fromlist=['t']).t.ppf(.975, x.t.nunique()-1)/1.96; o.append((nm, m._N, x.corridor.nunique(), m.coef()['len'], m.coef()['xuong'], s, s-1.96*se, s+1.96*se))
luu(pd.DataFrame(o, columns=['Mẫu','Số cặp','Số hành lang','Lên giá 1%','Mất giá 1%','Tổng','CI dưới','CI trên']), '75_bat_doi_xung_nhom')
# %% [markdown]
# ## 76. Mô phỏng khảo sát: nhiều lượt hơn, khoảng tin cậy, bỏ Rwanda, tổng chi phí, chi phí khảo sát khác nhau
# %%
def mo_phong(P, cs, q, seed=0, T0=2019*4, gia_so=1., ngan=False):
    r = np.random.default_rng(seed); ds = pd.Index(P.dv.unique()); N = len(ds); P = P.assign(i=ds.get_indexer(P.dv)); hs = pd.factorize(P.drop_duplicates('i').set_index('i').hang.sort_index())[0]; H = hs.max()+1; b, bm, ev, ex, vua = (np.zeros(N) for _ in range(5)); lan = np.full(N,-1); kq = []
    for t, g in P.groupby('t'):
        i, F, A, M, so = g.i.to_numpy(), g.F.to_numpy(), g.A.to_numpy(), g.M.to_numpy(), (g.kenh=='so').to_numpy(); moi = lan[i]<0; b[i[moi]] = g.tr_F.to_numpy()[moi]; bm[i[moi]] = g.tr_M.to_numpy()[moi]; lan[i[moi]] = t-1; w = np.where(so, gia_so, 1.)
        if t<T0: s = np.ones(len(i), bool)
        else:
            k = t-lan[i]; ph = (np.bincount(hs,ev,minlength=H)+1.5)/(np.bincount(hs,ex,minlength=H)+10); p = np.clip((ev[i]+3*ph[hs[i]])/(ex[i]+3),.001,.95); n = 1e-6*r.random(len(i)); z = {'ngau':n,'xoay':k+n,'tan':p+n,'cho':1-(1-p)**k+n,'phi':(1-(1-p)**k)*b[i]/A+1e-3*n,'lai':k+1e3*so+n}[cs]; od = np.argsort(-z); s = np.zeros(len(i), bool)
            if ngan: s[od[np.cumsum(w[od])<=q*w.sum()]] = True
            else: s[od[:int(round(q*len(i)))]] = True
        j = i[s]; ch = np.abs(F-b[i])>.005; ev[j] += ch[s]; ex[j] += t-lan[j]; b[j] = F[s]; bm[j] = M[s]; lan[j] = t
        if t>=T0: e1 = 100*(F-b[i])/A; kq.append(pd.DataFrame({'h':hs[i],'t':t,'phi':np.abs(e1),'tong':np.abs(e1+M-bm[i])}))
    return pd.concat(kq)
Q = P.sort_values(['t','dv']); R20 = 20; TEN = {'ngau':'Ngẫu nhiên','xoay':'Xoay vòng','tan':'Tần suất trong lịch sử','phi':'Tần suất × thời gian chờ × mức phí'}; KQ = {}; o = []
tb_t = lambda x, c: x.groupby('t')[c].mean().mean()
for c in TEN:
    L = [mo_phong(Q,c,.2,s) for s in range(R20 if c=='ngau' else 5)]; KQ[c] = L; v = [tb_t(x,'phi') for x in L]; B_ = [tb_t(mo_phong(Q[Q.source_code!='RWA'],c,.2,s),'phi') for s in range(5)]; o.append((TEN[c], np.mean(v), min(v), max(v), np.mean([tb_t(x,'tong') for x in L]), np.mean(B_), min(B_), max(B_)))
luu(pd.DataFrame(o, columns=['Cách chọn','Sai số phí, TB','Lượt thấp nhất','Lượt cao nhất','Sai số tổng chi phí','Bỏ Rwanda, TB','Bỏ Rwanda, thấp nhất','Bỏ Rwanda, cao nhất']), '76_mo_phong_nhieu_luot'); o = []; r = np.random.default_rng(0)
for a, b_ in (('tan','xoay'),('tan','ngau'),('ngau','xoay'),('phi','xoay')):
    k = min(len(KQ[a]),len(KQ[b_])); A1 = sum(x.groupby('h').phi.sum() for x in KQ[a][:k])/k; B1 = sum(x.groupby('h').phi.sum() for x in KQ[b_][:k])/k; z = np.c_[A1-B1, KQ[a][0].groupby('h').size()]; w = r.multinomial(len(z), np.ones(len(z))/len(z), 4000) @ z; w = w[:,0]/w[:,1]; o.append((f'{TEN[a]} trừ {TEN[b_].lower()}', z[:,0].sum()/z[:,1].sum(), *np.percentile(w,[2.5,97.5])))
luu(pd.DataFrame(o, columns=['So sánh, khảo sát 20%','Chênh lệch sai số','CI dưới','CI trên']), '76b_mo_phong_ci')
o = [(f'{g:g}', *[tb_t(mo_phong(Q,c,.2,0,gia_so=g,ngan=True),'phi') for c in ('xoay','lai')]) for g in (1,.5,.2,.1)]; luu(pd.DataFrame(o, columns=['Chi phí kênh số so với quầy','Xoay vòng đều','Xem hết kênh số, xoay vòng ở quầy']), '76c_chi_phi_khao_sat')
g = P[P.t>=2019*4]; print('giu 1 quy: phi', (100*(g.F-g.tr_F)/g.A).abs().mean(), 'tong', (g.C-g.tr_C).abs().mean())
# %% [markdown]
# ## 77. RQ4: chân trời hai quý ở các năm trước; quy tắc vừa đổi không điều chỉnh
# %%
D = pd.read_parquet(TAM+'D.parquet'); n2 = d.set_index(['dv','t']).F; D['F2'] = n2.reindex(pd.MultiIndex.from_arrays([D.dv, D.t+1])).to_numpy(); D['A2_'] = d.set_index(['dv','t']).A.reindex(pd.MultiIndex.from_arrays([D.dv, D.t+1])).to_numpy(); R1 = 'Vừa đổi, rồi đến tần suất'; o = []
for a in (2023,2024): z = D[(D.nam==a)&D.F2.notna()&np.isclose(D.A2_,D.A)]; w = (z.F2-z.tr_F).abs()>.005; o += [(a, 'Một quý', len(z), 100*z.y.mean(), auc(z.y,z[R1]), auc(z.y,z.LightGBM)), (a, 'Hai quý', len(z), 100*w.mean(), auc(w,z[R1]), auc(w,z.LightGBM))]
luu(pd.DataFrame(o, columns=['Năm','Chân trời','Số cặp','% đổi phí','AUC, quy tắc vừa đổi','AUC, LightGBM']), '77_hai_quy')
tho = D.dvu_ky_truoc.fillna(0); bat = lambda s: 100*D.y[s.sort_values(ascending=False, kind='stable').index[:int(.2*len(D))]].sum()/D.y.sum()
print(D[['dvu','so_ky','hng','dvu_ky_truoc']].describe())
o = [('Chỉ "quý trước có đổi phí không"', auc(D.y,tho)), ('Vừa đổi, rồi đến tần suất của dịch vụ, chưa điều chỉnh thêm', auc(D.y,tho+.01*D['Tần suất của dịch vụ'])), ('Quy tắc dùng trong bài (kéo tần suất về hãng tại nước gửi)', auc(D.y,D[R1])), ('LightGBM', auc(D.y,D.LightGBM))]; luu(pd.DataFrame(o, columns=['Cách đoán','AUC']), '77b_quy_tac_tho')
# %% [markdown]
# ## 78. Đuôi giá, chỉ ở đồng tiền có dùng đuôi ,99; phí theo ngoại tệ ở Nam Phi và Nga
# %%
V['tg'] = V.source_code.map(tien); xu = (V.tr_F*100).round()%100; V['d99'] = 1.*(xu==99); V['le'] = 1.*(~xu.isin([0,99])); t99 = V.groupby('tg').d99.mean(); co = t99.index[t99>=.05]; Z = V[V.tg.isin(co)]; print('dong tien co ,99:', list(co), len(Z)); o = []
for nm, X_ in (('Mọi đồng tiền', V), ('Đồng tiền có từ 5% phí đuôi ,99', Z)):
    for f_, fe in (('Cùng hãng và quý','hang^period'), ('Thêm hành lang','hang^period+corridor')):
        m = pf.feols(f'y~le+d99|{fe}', X_, vcov={'CRV1':'hang'}).tidy(); o += [(nm, f_, l, len(X_), *m.loc[k][['Estimate','2.5%','97.5%','Pr(>|t|)']]) for k, l in (('d99','Đuôi ,99 so với số chẵn'),('le','Đuôi khác so với số chẵn'))]
luu(pd.DataFrame(o, columns=['Mẫu','Giữ cố định','So sánh','Số cặp','Chênh lệch','CI dưới','CI trên','p']), '78_duoi_gia_dong_tien')
E_ = cc.CurrencyConverter(fallback_on_missing_rate=True, fallback_on_wrong_date=True); o = []
for t, c, cur in (('Nam Phi','ZAF','ZAR'),('Nga','RUS','RUB')):
    x = V[(V.source_code==c)&V.ngay.notna()&V.tr_ngay.notna()].copy()
    for to in ('USD','EUR'):
        u = {k: E_.convert(1,cur,to,date=k) for k in set(x.ngay.dt.date)|set(x.tr_ngay.dt.date)}; k = ((x.F*x.ngay.dt.date.map(u))/(x.tr_F*x.tr_ngay.dt.date.map(u))-1).abs()<.01; o.append((t, to, len(x), int(x.doi.sum()), 100*k[x.doi].mean()))
luu(pd.DataFrame(o, columns=['Nước gửi','Ngoại tệ','Số cặp','Số lần đổi phí','% lần đổi mà phí tính bằng ngoại tệ gần như giữ nguyên']), '78b_phi_ngoai_te')
# %% [markdown]
# ## 79. Bỏ mã có nhiều báo giá có làm lệch RQ2 không
# %%
R = pd.read_parquet(TAM+'rpw.parquet'); src = open('../2_python/0_do_cung_gia.py', encoding='utf-8').read(); ns = dict(pd=pd, np=np, re=re, R=R); exec(src[src.index('R.columns = [{'):src.index('trung = d.duplicated')], ns); D0 = ns['d']; D0 = D0[D0.sheet=='moi'].copy()
D0['kenh'] = D0.kenh_goc.map(d.drop_duplicates('kenh_goc').set_index('kenh_goc').kenh); D0['trung'] = D0.duplicated(['dv','t'], keep=False); o = [(n, len(x), 100*x.trung.mean()) for n, x in (('Kênh số', D0[D0.kenh=='so']), ('Quầy', D0[D0.kenh=='quay']), ('Quầy của Western Union', D0[(D0.kenh=='quay')&(D0.hang=='westernunion')]))]; luu(pd.DataFrame(o, columns=['Nhóm','Số báo giá','% bị bỏ do trùng mã']), '79_trung_theo_kenh')
g = D0.groupby(['dv','t']).agg(tap=('F', lambda s: tuple(sorted(set(s.round(2))))), A=('A','first'), kenh=('kenh','first'), hang=('hang','first'), c=('corridor','first')).reset_index().sort_values(['dv','t'])
for k in ('tap','t','A'): g['p_'+k] = g.groupby('dv')[k].shift()
g = g[(g.t-g.p_t==1)&np.isclose(g.A,g.p_A)]; g = g[g.p_tap.map(max)>0]; g['tren'] = 100.*(g.tap!=g.p_tap); g['duoi'] = [100.*(not set(a)&set(b)) for a, b in zip(g.tap, g.p_tap)]; g = g[g.kenh.isin(['so','quay'])]; g['so'] = 1.*(g.kenh=='so'); g['hhq'] = g.hang+'|'+g.c+'|'+g.t.astype(str); o = []
for n, a, b in (('Cả hai kênh theo cận dưới','duoi','duoi'),('Cả hai kênh theo cận trên','tren','tren'),('Kênh số cận trên, quầy cận dưới','tren','duoi'),('Kênh số cận dưới, quầy cận trên','duoi','tren')):
    g['y'] = np.where(g.so==1, g[a], g[b]); m = pf.feols('y~so|hhq', g, vcov={'CRV1':'hang'}); r = m.tidy().loc['so']; o.append((n, m._N, r['Estimate'], r['2.5%'], r['97.5%']))
luu(pd.DataFrame(o, columns=['Cách tính','Số cặp','Kênh số trừ quầy','CI dưới','CI trên']), '79b_rq2_ma_trung')
# %% [markdown]
# ## 79c. Bỏ đặc điểm thứ bảy (loại đồng tiền) khỏi khóa ghép
# %%
R = pd.read_parquet(TAM+'rpw.parquet'); moi = src[src.index('R.columns = [{'):src.index('S = luu(')].replace("d['dv'] = d.dv0 + d.dong_tien.astype(str)", "d['dv'] = d.dv0"); ns = dict(pd=pd, np=np, re=re, R=R); exec(moi, ns); W = ns['V'].copy()
assert (ns['d'].dv == ns['d'].dv0).all()
W['y'] = 100.*W.doi; W['so'] = 1.*(W.kenh=='so'); W['hhq'] = W.hang+'|'+W.corridor+'|'+W.t.astype(str); m = pf.feols('y~so|hhq', W[W.kenh.isin(['so','quay'])], vcov={'CRV1':'hang'}).tidy().loc['so']
luu(pd.DataFrame([('Số cặp', len(W)), ('% đổi phí mỗi quý', W.y.mean()), ('Kênh số trừ quầy', m['Estimate']), ('CI dưới', m['2.5%']), ('CI trên', m['97.5%'])], columns=['Chỉ số','Giá trị']), '79c_bo_dac_diem_7')
