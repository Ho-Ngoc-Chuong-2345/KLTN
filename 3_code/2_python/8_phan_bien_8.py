# %% [markdown]
# # Notebook phản biện 8
# Chạy SAU `0_do_cung_gia.ipynb`. Các phép thử được thêm ngày 27/12/2026 sau một bản chấm độc lập của bản v15 (hậu nghiệm). Câu hỏi chung: con số nào trong bài phụ thuộc cách định nghĩa, và kết luận có đổi theo không. Kết quả lưu ở file 98a đến 98j.
# %%
import os, numpy as np, pandas as pd, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
from scipy.stats import t as student
from sklearn.metrics import roc_auc_score as auc
import sys, importlib; sys.path.insert(0, '../2_python'); chung = importlib.import_module('9_chung')   # tên file bắt đầu bằng số nên không dùng được lệnh import thường
lam_sach, dac_trung, quy_tac_vua_doi, dong_gop, p_wild, KHOA, MU = chung.lam_sach, chung.dac_trung, chung.quy_tac_vua_doi, chung.dong_gop, chung.p_wild, chung.KHOA, chung.MU
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten): d.to_csv(OUT+ten+'.csv', index=False, encoding='utf-8-sig'); print('\n', ten); print(d.round(3).to_string()); return d
R = pd.read_parquet(TAM+'rpw.parquet'); d, P, V = (pd.read_parquet(f'{TAM}{k}.parquet') for k in ('d','P','V')); d_moi = d[d.sheet=='moi']; P = P[P.sheet=='moi'].copy()
T1, T2 = 2021*4+1, 2022*4+3; LON3 = ['westernunion','moneygram','ria']; GD = (('Trước Q2/2021', lambda x: x.t<T1), ('Q2/2021 đến Q3/2022', lambda x: x.t.between(T1,T2-1)), ('Từ Q4/2022', lambda x: x.t>=T2))
def ba_gd(x, c): return [x[c].mean()] + [x[f(x)][c].mean() for _, f in GD]
def chuan_bi(V): V = V.copy(); V['y'] = 100.*V.doi; V['so'] = 1.*(V.kenh=='so'); V['hhq'] = V.hang+'|'+V.corridor+'|'+V.t.astype(str); return V
def rq2(X, c='y', fe='hhq'):
    """Kênh số trừ quầy trong cùng ô. Trả về số cặp, ước lượng, CI, p, p của wild cluster bootstrap."""
    X = X[X.kenh.isin(['so','quay']) & X[c].notna()]; r = pf.feols(f'{c}~so|{fe}', X, vcov={'CRV1':'hang'}).tidy().loc['so']; return len(X), r['Estimate'], r['2.5%'], r['97.5%'], r['Pr(>|t|)'], p_wild(*dong_gop(X, fe, c))
V = chuan_bi(V)
# %% [markdown]
# ## 98a. Tần suất đổi phí khi định nghĩa dịch vụ khác đi
# Mỗi dòng chạy lại toàn bộ bước làm sạch và ghép với một khóa ghép khác. Hai dòng cuối giữ lại mã có nhiều báo giá thay vì bỏ.
# %%
o = []; C6 = [k for k in KHOA]
for ten, kw in (('Bảy đặc điểm (dùng trong bài)', {}), ('Thêm tốc độ chuyển vào khóa', dict(khoa=C6+['toc_do'])), ('Bỏ cách nhận tiền khỏi khóa', dict(khoa=[k for k in C6 if k!='nhan'])), ('Bỏ cách trả tiền khỏi khóa', dict(khoa=[k for k in C6 if k!='tra'])),
                ('Mã có nhiều báo giá: giữ phí thấp nhất', dict(trung='thap')), ('Mã có nhiều báo giá: giữ báo giá có số id nhỏ nhất', dict(trung='dau'))):
    x = chuan_bi(lam_sach(R, **kw)[3]); r = rq2(x); o.append((ten, len(x), *ba_gd(x,'y'), *r[1:4], r[5]))
luu(pd.DataFrame(o, columns=['Định nghĩa dịch vụ','Số cặp','% đổi phí']+[g for g,_ in GD]+['Kênh số trừ quầy','CI dưới','CI trên','p, wild bootstrap']), '98a_khoa_ghep')
# %% [markdown]
# ## 98b. Tần suất đổi phí khi ngưỡng đếm khác đi
# %%
a = 100*(V.F/V.tr_F-1).abs(); z = 100*(V.F-V.tr_F).abs()/V.A; V['cung_td'] = V.toc_do==V.tr_toc_do; o = []
for ten, k, x in [('Mọi lần đổi (dùng trong bài)', V.doi, V)]+[(f'Đổi trên {h}% mức phí cũ', V.doi&(a>h), V) for h in (1,2,5,10)]+[(f'Đổi trên {str(h).replace(".",",")} điểm % của số tiền gửi', V.doi&(z>h), V) for h in (.1,.25,.5)]+[('Chỉ cặp giữ nguyên tốc độ chuyển', V.doi, V[V.cung_td])]:
    x = x.assign(k=100.*k); r = rq2(x,'k'); o.append((ten, len(x), *ba_gd(x,'k'), *r[1:4], r[5]))
luu(pd.DataFrame(o, columns=['Cách đếm','Số cặp','% đổi phí']+[g for g,_ in GD]+['Kênh số trừ quầy','CI dưới','CI trên','p, wild bootstrap']), '98b_nguong')
# %% [markdown]
# ## 98c. Phí tham chiếu phụ thuộc cửa sổ đến đâu
# Phí tham chiếu là mức phổ biến nhất trong một cửa sổ. Cửa sổ quanh quý đang xét dùng cả các quý sau. Cửa sổ chỉ gồm quá khứ thì không, nhưng nhận ra mức mới chậm hơn. Được thiếu tối đa một quý. Hòa thì lấy mức của quý đang xét nếu nó nằm trong nhóm hòa, không thì lấy mức xuất hiện trước.
# %%
E = d_moi[['dv','t','F']].sort_values(['dv','t']).reset_index(drop=True); phi = d_moi.set_index(['dv','t']).F
def tham_chieu(cua):
    L = np.round(np.column_stack([phi.reindex(pd.MultiIndex.from_arrays([E.dv, E.t+k])).to_numpy() for k in cua]), 2); i0 = cua.index(0); ref = np.full(len(E), np.nan)
    for i, v in enumerate(L):
        w = v[~np.isnan(v)]
        if len(w) < len(cua)-1: continue
        a, idx, n = np.unique(w, return_index=True, return_counts=True); top = n==n.max(); ref[i] = v[i0] if v[i0] in a[top] else a[top][np.argmin(idx[top])]
    s = pd.Series(ref, index=pd.MultiIndex.from_frame(E[['dv','t']])); return [s.reindex(pd.MultiIndex.from_arrays([V.dv, V.t-k])).to_numpy() for k in (0,1)]
o = []
for ten, cua in (('5 quý, quanh quý đang xét (dùng trong bài)',[-2,-1,0,1,2]), ('3 quý, quanh quý đang xét',[-1,0,1]), ('7 quý, quanh quý đang xét',[-3,-2,-1,0,1,2,3]), ('3 quý, chỉ quá khứ',[-2,-1,0]), ('4 quý, chỉ quá khứ',[-3,-2,-1,0]), ('5 quý, chỉ quá khứ',[-4,-3,-2,-1,0])):
    a, b = tham_chieu(cua); k = ~np.isnan(a)&~np.isnan(b); x = V[k].assign(yr=100.*(np.abs(a-b)[k]>.005)); r = rq2(x,'yr'); o.append((ten, len(x), x.y.mean(), *ba_gd(x,'yr'), *r[1:4], r[5]))
luu(pd.DataFrame(o, columns=['Cửa sổ','Số cặp','% đổi phí báo giá, cùng mẫu','% đổi phí tham chiếu']+[g for g,_ in GD]+['Kênh số trừ quầy','CI dưới','CI trên','p, wild bootstrap']), '98c_cua_so_tham_chieu')
# %% [markdown]
# ## 98d. RQ2: bỏ từng hãng lớn, mỗi hãng một phiếu, và nhiều phép so cùng lúc
# %%
K = V[V.kenh.isin(['so','quay'])].copy(); o = []
for ten, x in [('Mọi hãng', K)]+[('Bỏ '+n, K[K.hang!=h]) for h, n in zip(LON3, ('Western Union','MoneyGram','Ria'))]+[('Bỏ cả ba', K[~K.hang.isin(LON3)])]: o.append((ten, *rq2(x)))
g = K.groupby(['hang','hhq','so']).y.mean().unstack().dropna(); g = (g[1.]-g[0.]).groupby('hang').agg(['mean','size']); r = np.random.default_rng(0)
for ten, a in (('Mỗi hãng một phiếu, mọi hãng', g['mean']), ('Mỗi hãng một phiếu, hãng có từ 30 ô', g[g['size']>=30]['mean'])): a = a.to_numpy(); se = a.std(ddof=1)/np.sqrt(len(a)); q = student.ppf(.975,len(a)-1); o.append((ten, len(a), a.mean(), a.mean()-q*se, a.mean()+q*se, 2*student.sf(abs(a.mean()/se),len(a)-1), np.nan)); print(ten, 'trung vị', np.median(a))
B = luu(pd.DataFrame(o, columns=['Mẫu','Số cặp (hoặc số hãng)','Kênh số trừ quầy','CI dưới','CI trên','p','p, wild bootstrap']), '98d_bo_tung_hang')
def holm(p): p = np.asarray(p, float); i = np.argsort(p); q = np.empty(len(p)); q[i] = np.minimum(1, np.maximum.accumulate(p[i]*(len(p)-np.arange(len(p))))); return q
b = pd.read_csv(OUT+'89_cung_ngay.csv', encoding='utf-8-sig'); b['p, Holm'] = holm(b['p, wild bootstrap']); luu(b[['Mẫu','Kênh số trừ quầy','p, wild bootstrap','p, Holm']], '98e_nhieu_phep_so')
# %% [markdown]
# ## 98f. RQ3 theo ba giai đoạn, và khi bỏ báo giá có chênh lệch tỷ giá bằng 0 hoặc âm
# Da Silva Filho (2022) cho rằng chênh lệch tỷ giá bằng 0 hoặc âm trong RPW khó tin. Ở đây bỏ mọi cặp có chênh lệch như vậy ở một trong hai quý.
# %%
X = P[(P.X>0)&(P.ty_gia_khach>0)&(P.tr_ty_gia_khach>0)&~np.isclose(P.X,1,atol=1e-6)].copy(); X = X[((100*(1-X.ty_gia_khach/X.X)-X.M).abs()<.1)&((100*(1-X.tr_ty_gia_khach/X.tr_X)-X.tr_M).abs()<.1)&(X.dx.abs()<30)&(X.dm.abs()<20)]; X['len'] = X.dx.clip(lower=0); X['xuong'] = -X.dx.clip(upper=0)
def rq3(ten, x):
    m = pf.feols('dm~len+xuong', x, vcov={'CRV1':'corridor+t'}); i = [list(m._coefnames).index(k) for k in ('len','xuong')]; c = m.coef(); s = c['len']+c['xuong']; e = np.sqrt(m._vcov[np.ix_(i,i)].sum())*student.ppf(.975, x.t.nunique()-1); return ten, m._N, x.t.nunique(), c['len'], c['xuong'], s, s-e, s+e
duong = lambda x: (x.M>.005)&(x.tr_M>.005)
o = [rq3('Mọi quan sát', X)]+[rq3(n, X[f(X)]) for n, f in GD]+[rq3('Chênh lệch dương ở cả hai quý', X[duong(X)]), rq3('Chênh lệch bằng 0 hoặc âm ở ít nhất một quý', X[~duong(X)])]+[rq3(n+', chênh lệch dương', X[f(X)&duong(X)]) for n, f in GD]
luu(pd.DataFrame(o, columns=['Mẫu','Số cặp','Số quý','Lên giá 1%','Mất giá 1%','Tổng','CI dưới','CI trên']), '98f_rq3_ba_giai_doan')
# %% [markdown]
# ## 98g. Phí so với chênh lệch tỷ giá khi thị trường đứng yên, bỏ chênh lệch bằng 0 hoặc âm
# %%
V['cung_tien'] = np.isclose(V.X, 1, atol=1e-6); Kx = V[~V.cung_tien]; o = []
for ten, x in (('Mọi dịch vụ có đổi tiền', Kx), ('Thị trường đứng yên', Kx[Kx.dx.abs()<.1]), ('Chênh lệch dương ở cả hai quý', Kx[duong(Kx)]), ('Thị trường đứng yên, chênh lệch dương', Kx[(Kx.dx.abs()<.1)&duong(Kx)])): o.append((ten, len(x), 100*x.doi.mean(), *[100*(x.dm.abs()>h).mean() for h in (.25,.5,1)]))
luu(pd.DataFrame(o, columns=['Mẫu','Số cặp','% đổi phí','% đổi chênh lệch trên 0,25 điểm','trên 0,5 điểm','trên 1 điểm']), '98g_chenh_lech_duong')
print('% báo giá có chênh lệch bằng 0; âm:', 100*(d_moi.M.abs()<=.005).mean(), 100*(d_moi.M<-.005).mean())
# %% [markdown]
# ## 98h. RQ4: tần suất giả định khi chưa có lịch sử
# Trong bài, dịch vụ hoặc hãng chưa có lịch sử được gán tần suất 15%, chọn trước khi chấm. Thử các mức khác, và mức tính từ dữ liệu trước năm 2019.
# %%
V0 = pd.read_parquet(TAM+'V.parquet'); d0 = pd.read_parquet(TAM+'d.parquet'); m18 = V0[V0.nam<2019].doi.mean(); o = []
for ten, mu in ((f'{MU:.0%} (dùng trong bài)'.replace('.',','), MU), ('Tính từ 2016–2018', m18), ('10%', .10), ('20%', .20), ('25%', .25)):
    x = dac_trung(V0, d0, mu); x = x[x.nam>=2019]; o.append((ten, 100*mu, auc(x.y,x.h), auc(x.y,x.dvu), auc(x.y,quy_tac_vua_doi(x,mu))))
luu(pd.DataFrame(o, columns=['Tần suất giả định','Mức (%)','AUC, tần suất của hãng','AUC, tần suất của dịch vụ','AUC, quy tắc vừa đổi']), '98h_tan_suat_gia_dinh');
# %% [markdown]
# ## 98i. Ghép đúng dịch vụ hay không: phép thử ghép cố ý sai quanh ba đợt đổi thuế năm 2018
# Thêm sau bản chấm thứ ba (27/12/2026). Hệ số thuế do nhà nước đặt, nằm ngoài RPW. Nếu khóa ghép nối đúng dịch vụ thì phí phải đổi đúng hệ số đó. Nếu nối phí quý này với phí quý trước của một dịch vụ khác thì hiếm khi trùng, trừ khi hai dịch vụ vốn có cùng mức phí.
# Với mỗi dịch vụ, tính tỷ lệ trúng trên mọi dịch vụ khác cùng nước gửi (không rút ngẫu nhiên), rồi lấy trung bình.
# %%
o = []
for nuoc, c, t, k in (('UAE','ARE',2018*4,1.05),('Ả Rập Xê Út','SAU',2018*4,1.05),('Malaysia','MYS',2018*4+2,1/1.06)):
    x = V[(V.source_code==c)&(V.t==t)&(V.F>0)]; n_all = ((V.source_code==c)&(V.t==t)).sum(); F, G, dv, hg = (x[z].to_numpy() for z in ('F','tr_F','dv','hang'))
    trung = np.abs(100*np.log(F[:,None]/G[None,:])-100*np.log(k)) < .12; khac = dv[:,None] != dv[None,:]; lech = khac & (np.abs(G[:,None]-G[None,:]) > .005)
    ty = lambda m: (lambda s: 100*((trung&m).sum(1)[s>0]/s[s>0]).mean())(m.sum(1))
    o.append((nuoc, n_all, 100*np.diag(trung).sum()/n_all, ty(khac), ty(khac&(hg[:,None]==hg[None,:])), ty(lech)))
luu(pd.DataFrame(o, columns=['Nước gửi','Số cặp','Ghép theo bảy đặc điểm: % đúng hệ số thuế','Ghép với dịch vụ khác','Ghép với dịch vụ khác của cùng hãng','Ghép với dịch vụ khác có phí cũ khác']), '98i_ghep_co_y_sai')
# %% [markdown]
# ## 98j. Đối chiếu với mức phí Wise tự công bố
# Hai thông báo của Wise (25/11/2024 và 20/2/2025) ghi phí cố định và phí theo tỷ lệ, trước và sau khi đổi. Lấy mọi tuyến có đủ hai con số, trả bằng chuyển khoản, và có trong RPW: năm tuyến. Tuyến EUR → CNY bị loại vì mức phí công bố dành cho tài khoản doanh nghiệp và ví.
# Wise tính tỷ lệ trên số tiền sau khi trừ phí, nên phí = (cố định + tỷ lệ × số tiền gửi)/(1 + tỷ lệ).
# %%
CB = [('GBP → PHP','GBR','PHL','20/02/2025',.92,.0061,.60,.0061),('GBP → BDT','GBR','BGD','20/02/2025',3.07,.0072,1.79,.0072),('EUR → HUF','AUT','HUN','20/02/2025',.86,.0089,.86,.0064),('USD → VND','USA','VNM','25/11/2024',7.92,.0074,7.92,.0054),('GBP → NPR','GBR','NPL','20/02/2025',1.35,.008,1.35,.0103)]
W_ = d_moi[(d_moi.hang=='wise')&(d_moi.tra=='bank account transfer')&(d_moi.nhan=='bank account')]; o = []
for tuyen, s, e, ng, c0, p0, c1, p1 in CB:
    x = W_[(W_.source_code==s)&(W_.destination_code==e)].set_index('t'); assert x.index.is_unique; A = x.A[2024*4+3]; ph = lambda c, p: (c+p*A)/(1+p)
    o.append((tuyen, ng, A, ph(c0,p0), ph(c1,p1), *[z for t in (2024*4+3,2025*4,2025*4+2) for z in (x.ngay[t].strftime('%d/%m/%Y'), x.F[t])], int(x.dv[2024*4+3]==x.dv[2025*4])))
luu(pd.DataFrame(o, columns=['Tuyến','Ngày thông báo','Số tiền gửi','Phí cũ theo Wise','Phí mới theo Wise','Ngày thu Q4/2024','RPW Q4/2024','Ngày thu Q1/2025','RPW Q1/2025','Ngày thu Q3/2025','RPW Q3/2025','Khóa ghép nối Q4/2024 với Q1/2025']), '98j_phi_wise_cong_bo');
