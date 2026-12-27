# %% [markdown]
# # Notebook phản biện 3
# Chạy SAU `0_do_cung_gia.ipynb`. Mỗi phép thử lấy từ một dự đoán hoặc một cách đo của nghiên cứu trước. Tất cả được thêm sau khi đã biết kết quả chính (hậu nghiệm). Kết quả lưu ở file 80 đến 87.
# %%
import os, numpy as np, pandas as pd, pyfixest as pf, warnings; warnings.filterwarnings('ignore')
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'; 
def luu(d, ten): d.to_csv(OUT+ten+'.csv', index=False, encoding='utf-8-sig'); print('\n', ten); print(d.round(3).to_string()); return d
d, P, V = (pd.read_parquet(f'{TAM}{k}.parquet') for k in ('d','P','V')); d = d[d.sheet=='moi'].copy(); P = P[P.sheet=='moi'].copy()
T1, T2 = 2021*4+1, 2022*4+3
V['y'] = 100.*V.doi; V['cung'] = V.toc_do==V.tr_toc_do; V['hhq'] = V.hang+'|'+V.corridor+'|'+V.period; V['hq'] = V.hang+'|'+V.period; V = V.sort_values(['dv','t']).reset_index(drop=True); V['so'] = 1.*(V.kenh=='so')
def hq(f, X, bien, cum='hang'): m = pf.feols(f, X, vcov={'CRV1':cum}); r = m.tidy(); return [(k, m._N, *r.loc[k][['Estimate','2.5%','97.5%','Pr(>|t|)']]) for k in bien]
phi = d.set_index(['dv','t']).F; lay = lambda X, k: phi.reindex(pd.MultiIndex.from_arrays([X.dv, X.t+k])).to_numpy()
# %% [markdown]
# ## 80. Chi phí đổi giá thấp hơn thì mỗi lần đổi phải nhỏ hơn (Barro 1972; Brynjolfsson và Smith 2000)
# %%
C = V[V.doi & (V.F>0) & V.kenh.isin(['so','quay'])].copy(); C['lon'] = (100*np.log(C.F/C.tr_F)).abs(); C['lonA'] = 100*(C.F-C.tr_F).abs()/C.A; C['n5'] = 100.*(C.lon<5); C['n1'] = 100.*(C.lon<1); C['hh'] = C.hang+'|'+C.corridor; o = []
o += [(f'{l}, trung vị hoặc tỷ lệ gộp', c, len(x), g(x), np.nan, np.nan, np.nan) for c, x in (('Kênh số', C[C.so==1]), ('Quầy', C[C.so==0])) for l, g in (('Độ lớn (log × 100)', lambda x: x.lon.median()), ('% lần đổi dưới 5%', lambda x: x.n5.mean()), ('% lần đổi dưới 1%', lambda x: x.n1.mean()))]
for y, l in (('lon','Độ lớn (log × 100)'),('n5','% lần đổi dưới 5%'),('n1','% lần đổi dưới 1%')):
    for fe, n in (('hhq','cùng hãng, hành lang, quý'),('hh+period','cùng hãng và hành lang')): o += [(l, 'Kênh số trừ quầy, '+n, *r[1:]) for r in hq(f'{y}~so|{fe}', C, ['so'])]
luu(pd.DataFrame(o, columns=['Chỉ số','Nhóm hoặc cách so','Số lần đổi','Giá trị','CI dưới','CI trên','p']), '80_do_lon_theo_kenh')
# %% [markdown]
# ## 81. Khoảng cách với đối thủ (Karadi, Schoenle và Wursten): càng lệch càng dễ đổi, và đổi về phía đối thủ
# Giả dược: cùng cách tính nhưng lấy đối thủ ở một hành lang khác của cùng nước gửi, chọn ngẫu nhiên. Phần do quay về trung bình thuần túy sẽ xuất hiện cả ở giả dược.
# %%
d['fa'] = 100*d.F/d.A; hh = d.groupby(['corridor','t','hang']).fa.median().reset_index(); B = {k: (g.hang.to_numpy(), g.fa.to_numpy()) for k, g in hh.groupby(['corridor','t'])}
def dt(c, t, h):
    if (c,t) not in B: return np.nan
    a, f = B[(c,t)]; f = f[a!=h]; return np.median(f) if len(f)>=3 else np.nan
u = V[['corridor','t','hang','source_code']].drop_duplicates().copy(); u['dt'] = [dt(c,t-1,h) for c,t,h in zip(u.corridor,u.t,u.hang)]
r = np.random.default_rng(0); hl = {k: sorted(g.corridor.unique()) for k, g in d.groupby(['source_code','t'])}
def gia(c, t, s):
    L = [x for x in hl.get((s,t-1),[]) if x!=c]; return r.choice(L) if L else None
u['cg'] = [gia(c,t,s) for c,t,s in zip(u.corridor,u.t,u.source_code)]; u['dtg'] = [dt(c,t-1,h) if c else np.nan for c,t,h in zip(u.cg,u.t,u.hang)]
G = V.merge(u.drop(columns='source_code'), on=['corridor','t','hang']); G['fa'] = 100*G.tr_F/G.tr_A; G['kc'] = G.fa-G.dt; G['kcg'] = G.fa-G.dtg; G['dfa'] = 100*(G.F-G.tr_F)/G.A
G = G[G.kc.notna()&G.kcg.notna()&(G.kc.abs()<10)&(G.kcg.abs()<10)].copy(); o = []
for a, b in ((-10,-3),(-3,-1.5),(-1.5,-.5),(-.5,.5),(.5,1.5),(1.5,3),(3,10)):
    x = G[(G.kc>a)&(G.kc<=b)]; z = x[x.doi]; o.append((f'{a} đến {b}', len(x), x.y.mean(), 100*(z.dfa<0).mean(), z.dfa.mean()))
luu(pd.DataFrame(o, columns=['Phí trừ trung vị đối thủ (điểm %)','Số cặp','% đổi phí','% giảm phí trong các lần đổi','Mức đổi TB (điểm %)']), '81_khoang_cach_doi_thu')
o = []; Z = G[G.doi&(G.dfa.abs()<10)].copy(); Z['giam'] = 100.*(Z.dfa<0)
for n, k in (('Đối thủ cùng hành lang','kc'),('Giả dược: đối thủ ở hành lang khác','kcg')):
    G['k'] = G[k]; G['ak'] = G[k].abs(); Z['k'] = Z[k]; Z['ak'] = Z[k].abs()
    for l, y, x, X in (('Xác suất đổi phí (điểm %), theo độ lớn khoảng cách','y','ak',G),('% giảm phí khi đã đổi, theo khoảng cách','giam','k',Z),('Mức đổi phí (điểm %), theo khoảng cách','dfa','k',Z)): o += [(n, l, *q[1:]) for q in hq(f'{y}~{x}|hang^period+corridor', X, [x])]
G['a1'], G['a2'] = G.kc.abs(), G.kcg.abs(); Z['a1'], Z['a2'] = Z.kc, Z.kcg
for l, y, X in (('Xác suất đổi phí (điểm %), theo độ lớn khoảng cách','y',G),('Mức đổi phí (điểm %), theo khoảng cách','dfa',Z)): o += [(('Đưa cùng lúc: cùng hành lang','Đưa cùng lúc: giả dược')[i], l, *q[1:]) for i, q in enumerate(hq(f'{y}~a1+a2|hang^period+corridor', X, ['a1','a2']))]
luu(pd.DataFrame(o, columns=['Đối thủ dùng để so','Kết quả đo','Số cặp','Hệ số cho 1 điểm %','CI dưới','CI trên','p']), '81b_khoang_cach_hoi_quy')
# %% [markdown]
# ## 82. Hãng có một mức phí cho nhiều hành lang không (DellaVigna và Gentzkow 2019)
# %%
D = d[d.F>0]; o = []; rr = np.random.default_rng(0)
k0 = ['source_code','t','tra','kenh_goc','nhan','A']; M1 = D[['hang','corridor','F']+k0].drop_duplicates(['hang','corridor']+k0)
a = M1.merge(M1, on=k0, suffixes=('','_2'))
c1 = a[(a.hang==a.hang_2)&(a.corridor<a.corridor_2)]; c2 = a[(a.hang<a.hang_2)&(a.corridor==a.corridor_2)]; c3 = a[(a.hang<a.hang_2)&(a.corridor!=a.corridor_2)]
b = lambda x: 100*((x.F-x.F_2).abs()<=.005)
for n, x in (('Cùng hãng, khác hành lang',c1),('Khác hãng, cùng hành lang',c2),('Khác hãng, khác hành lang',c3)): v = b(x); o.append((n, len(x), v.mean(), v.groupby(x.hang+'|'+x.source_code).mean().median()))
luu(pd.DataFrame(o, columns=['Cặp báo giá (cùng nước gửi, quý, kênh, cách trả, cách nhận)','Số cặp','% cùng đúng một mức phí','Trung vị theo hãng tại nước gửi']), '82_dong_nhat_phi')
c1 = c1.assign(gn=b(c1)); hd = c1.groupby(['hang','source_code']).agg(gn=('gn','mean'), n=('gn','size'), hl=('corridor','nunique')).reset_index(); fr = V.groupby(['hang','source_code']).agg(tan=('y','mean'), cap=('y','size')).reset_index(); z = hd.merge(fr); z = z[(z.cap>=50)&(z.n>=50)]; z['nh'] = pd.cut(z.gn,[-1,25,75,101],labels=['Dưới 25%','25 đến 75%','Trên 75%'])
s = V.merge(z[['hang','source_code','nh']]); s['lan'] = s.groupby(['hang','source_code','t']).doi.transform('sum'); s['co'] = s.groupby(['hang','source_code','t']).doi.transform('size'); q = s[s.doi&(s.co>=5)]; q = q.assign(kh=(q.lan-1)/(q.co-1)*100)
luu(z.groupby('nh',observed=True).agg(**{'Số hãng tại nước gửi':('gn','size'),'Trung vị % đổi phí mỗi quý':('tan','median')}).join(q.groupby('nh',observed=True).kh.mean().rename('Khi một dịch vụ đổi, % dịch vụ khác của hãng tại nước gửi cũng đổi')).reset_index().rename(columns={'nh':'% cặp hành lang có cùng mức phí'}), '82b_dong_nhat_va_tan_suat')
# %% [markdown]
# ## 83. Phí tham chiếu (Eichenbaum, Jaimovich và Rebelo 2011) và lần đổi quay lại: khuyến mại hay ghi nhầm
# Phí tham chiếu là mức phổ biến nhất trong cửa sổ năm quý quanh quý đang xét (cần ít nhất bốn quý; hòa thì lấy mức của quý đang xét nếu nó nằm trong nhóm hòa, không thì lấy mức xuất hiện trước).
# %%
E = d[['dv','t','F']].sort_values(['dv','t']); L = np.column_stack([lay(E,k) for k in (-2,-1,0,1,2)]); ref = np.full(len(E), np.nan)
for i, v in enumerate(np.round(L,2)):
    w = v[~np.isnan(v)]
    if len(w)<4: continue
    a, idx, n = np.unique(w, return_index=True, return_counts=True); top = a[n==n.max()]; ref[i] = v[2] if v[2] in top else a[n==n.max()][np.argmin(idx[n==n.max()])]
E['ref'] = ref; rs = E.set_index(['dv','t']).ref; V['ref'] = rs.reindex(pd.MultiIndex.from_arrays([V.dv,V.t])).to_numpy(); V['tr_ref'] = rs.reindex(pd.MultiIndex.from_arrays([V.dv,V.t-1])).to_numpy(); W = V[V.ref.notna()&V.tr_ref.notna()].copy(); W['yr'] = 100.*((W.ref-W.tr_ref).abs()>.005); W['lech'] = 100.*((W.F-W.ref).abs()>.005); K = W[W.kenh.isin(['so','quay'])]; o = []
for n, x in (('Mọi cặp có phí tham chiếu',W),('Kênh số',K[K.so==1]),('Quầy',K[K.so==0]),('Trước Q2/2021',W[W.t<T1]),('Q2/2021 đến Q3/2022',W[W.t.between(T1,T2-1)]),('Từ Q4/2022',W[W.t>=T2])): o.append((n, len(x), x.y.mean(), x.yr.mean(), x.lech.mean()))
luu(pd.DataFrame(o, columns=['Mẫu','Số cặp','% đổi phí báo giá','% đổi phí tham chiếu','% báo giá lệch khỏi phí tham chiếu']), '83_phi_tham_chieu')
o = [(n, *r[1:]) for n, y, X in (('Đổi phí báo giá, cùng mẫu','y',K),('Đổi phí tham chiếu','yr',K),('Đổi phí tham chiếu, cùng tốc độ chuyển','yr',K[K.cung]),('Báo giá lệch khỏi phí tham chiếu','lech',K)) for r in hq(f'{y}~so|hhq', X, ['so'])]; luu(pd.DataFrame(o, columns=['Kết quả đo','Số cặp','Kênh số trừ quầy','CI dưới','CI trên','p']), '83b_rq2_tham_chieu')
V['F1'], V['F_2'], V['F2'] = lay(V,1), lay(V,-2), lay(V,2); ql = V[V.doi&V.F1.notna()].copy(); ql['ve'] = (ql.F1-ql.tr_F).abs()<=.005; ql['giam'] = ql.F<ql.tr_F
ke = d.groupby(['corridor','hang','t']).F.agg(lambda s: set(np.round(s,2))).to_dict(); ql['anh'] = [np.round(f,2) in ke.get((c,h,t-1),()) for f,c,h,t in zip(ql.F,ql.corridor,ql.hang,ql.t)]; o = []
for n, x in (('Mọi lần đổi còn thấy ở quý sau',ql),('Lần đổi là giảm phí',ql[ql.giam]),('Lần đổi là tăng phí',ql[~ql.giam]),('Đổi cùng lúc với tốc độ',ql[~ql.cung]),('Đổi khi tốc độ giữ nguyên',ql[ql.cung])): o.append((n, len(x), 100*x.ve.mean()))
o += [('% là giảm phí, trong các lần quay lại', int(ql.ve.sum()), 100*ql[ql.ve].giam.mean()), ('% là giảm phí, trong các lần không quay lại', int((~ql.ve).sum()), 100*ql[~ql.ve].giam.mean()), ('% phí mới trùng phí quý trước của dịch vụ khác cùng hãng và hành lang, lần quay lại', int(ql.ve.sum()), 100*ql[ql.ve].anh.mean()), ('% phí mới trùng như trên, lần không quay lại', int((~ql.ve).sum()), 100*ql[~ql.ve].anh.mean())]
luu(pd.DataFrame(o, columns=['Nhóm','Số lần đổi','% quay lại đúng mức cũ ở quý sau, hoặc tỷ lệ nêu ở cột nhóm']), '83c_quay_lai')
# %% [markdown]
# ## 84. Tốc độ chuyển đổi: thật hay ghép nhầm
# %%
V['ss'] = 100.*~V.cung; V['anh'] = [np.round(f,2) in ke.get((c,h,t-1),()) for f,c,h,t in zip(V.F,V.corridor,V.hang,V.t)]
kt = d.groupby(['corridor','hang','t','toc_do']).F.agg(lambda s: set(np.round(s,2))).to_dict(); V['anh_td'] = [np.round(f,2) in kt.get((c,h,t-1,s),()) for f,c,h,t,s in zip(V.F,V.corridor,V.hang,V.t,V.toc_do)]; o = []
nh = [('Trước Q2/2021',V.t<T1),('Quý 2/2021',V.t==T1),('Q3/2021 đến Q3/2022',V.t.between(T1+1,T2-1)),('Quý 4/2022',V.t==T2),('Từ Q1/2023',V.t>T2)]
V['ndv'] = V.groupby(['hang','source_code','t']).dv.transform('size'); V['tl'] = V.groupby(['hang','source_code','t']).ss.transform('mean')
for n, m in nh:
    x = V[m]; s = x[x.ss>0]; g = s[s.doi]; h = x[(x.ss==0)&x.doi]; l = s[s.ndv>=5]; o.append((n, x.ss.mean(), 100*(l.tl>=80).mean(), s.y.mean(), x[x.ss==0].y.mean(), 100*g.anh_td.mean(), 100*h.anh.mean()))
luu(pd.DataFrame(o, columns=['Giai đoạn','% cặp có tốc độ đổi','% cặp đổi tốc độ nằm trong đợt đổi từ 80% dịch vụ của hãng tại nước gửi','% đổi phí khi tốc độ đổi','% đổi phí khi tốc độ giữ nguyên','Khi cả hai đổi: % phí mới trùng dịch vụ cùng hãng, hành lang đã có tốc độ đó ở quý trước','Khi chỉ phí đổi: % phí mới trùng dịch vụ khác cùng hãng, hành lang']), '84_toc_do_doi')
V['s1'] = (V.ss>0)*1.; o = [(n, *r[1:]) for n, X in [('Mọi giai đoạn',V)]+[(n,V[m]) for n, m in nh] for r in hq('y~s1|hang^period+corridor', X, ['s1'])]
V['la'] = V.anh_td&V.doi&(V.ss>0); K = V[V.kenh.isin(['so','quay'])].copy(); K['y3'] = 100.*(K.doi&~K.la); o += [('RQ2, không tính lần đổi nghi ghép nhầm', *r[1:]) for r in hq('y3~so|hhq', K, ['so'])]+[('Tần suất gộp, không tính lần đổi nghi ghép nhầm', len(V), 100*(V.doi&~V.la).mean(), np.nan, np.nan, np.nan)]
luu(pd.DataFrame(o, columns=['Mẫu','Số cặp','Giá trị (điểm %)','CI dưới','CI trên','p']), '84b_toc_do_hoi_quy')
# %% [markdown]
# ## 85. Theo lịch hay theo trạng thái: mùa vụ và nhịp một năm (Fabiani và cộng sự 2006; Nakamura và Steinsson 2008)
# %%
V['q'] = V.t%4+1; g = V.groupby(['q','t']).y.mean().groupby('q').mean(); o = [(f'Quý {k}, TB các năm', int((V.q==k).sum()), v, np.nan, np.nan, np.nan) for k, v in g.items()]
for k in (1,2,3): V[f'q{k}'] = 1.*(V.q==k)
V['nam_'] = V.t//4; o += [(f'Quý {r[0][1]} trừ quý 4, cùng dịch vụ và năm', *r[1:]) for r in hq('y~q1+q2+q3|dv+nam_', V, ['q1','q2','q3'])]
luu(pd.DataFrame(o, columns=['Chỉ số','Số cặp','Giá trị','CI dưới','CI trên','p']), '85_mua_vu')
A = V[['dv','t','hang','period','corridor','y','doi']].copy(); c = A.set_index(['dv','t']).doi
for k in range(1,9): A[f'l{k}'] = c.reindex(pd.MultiIndex.from_arrays([A.dv,A.t-k])).astype(float).to_numpy()
A = A[A[[f'l{k}' for k in range(1,9)]].notna().all(axis=1)].copy(); m = pf.feols('y~'+'+'.join(f'l{k}' for k in range(1,9))+'|dv+period', A, vcov={'CRV1':'hang'}); rr = m.tidy(); luu(pd.DataFrame([(k, m._N, *rr.loc[f'l{k}'][['Estimate','2.5%','97.5%','Pr(>|t|)']]) for k in range(1,9)], columns=['Đã đổi phí cách đây (quý)','Số cặp','Xác suất đổi quý này (điểm %)','CI dưới','CI trên','p']), '85b_nhip_nam')
# %% [markdown]
# ## 86. Kiểm lại các nhận xét của lượt phản biện độc lập bản v3
# Ngưỡng độ lớn; so với Cavallo (2017); loại hãng; mức phí so với đối thủ khi phí đã đứng yên; hãng nào tạo ra thay đổi rất nhỏ.
# %%
def wild(X, c='y', B=9999):
    m = X.groupby('hhq').so.transform('mean'); L = X[(m>0)&(m<1)].copy(); L['a'] = L[c]-L.groupby('hhq')[c].transform('mean'); L['b'] = L.so-L.groupby('hhq').so.transform('mean')
    A = (L.a*L.b).groupby(L.hang).sum().to_numpy(); D = (L.b**2).groupby(L.hang).sum().to_numpy(); S = D.sum(); W = np.random.default_rng(1).choice([-1.,1.], (B,len(A))); w = W*A; bs = w.sum(1)/S; se = np.sqrt(((w-bs[:,None]*D)**2).sum(1))/S; b0 = A.sum()/S; return np.mean(np.abs(bs/se) >= abs(b0/(np.sqrt(((A-b0*D)**2).sum())/S)))
LON3 = ['westernunion','moneygram','ria']; K = V[V.kenh.isin(['so','quay'])].copy(); K['a'] = np.where(K.doi&(K.F>0), 100*np.abs(np.log(K.F.where(K.F>0)/K.tr_F)), np.nan); K['dao'] = K.doi & ((np.abs(K.F1-K.tr_F)<=.005)|(np.abs(K.F-K.F_2)<=.005)); o = []
for th in (0,2,5,10,20):
    K['z'] = 100.*(K.doi&~(K.a<th))
    for n, x in (('Mọi cặp',K),('Cùng tốc độ',K[K.cung]),('Cùng tốc độ, bỏ ba hãng lớn',K[K.cung&~K.hang.isin(LON3)]),('Cùng tốc độ, bỏ lần quay lại',K[K.cung&~K.dao])): r = hq('z~so|hhq', x, ['so'])[0]; o.append((f'Đổi từ {th}% trở lên' if th else 'Mọi lần đổi', n, r[1], x[x.so==0].z.mean(), *r[2:], wild(x,'z')))
Z = K[K.a.notna()].copy(); Z['z'] = 100.*(Z.a<5)
for n, x in (('Mọi cặp',Z),('Cùng tốc độ',Z[Z.cung]),('Cùng tốc độ, bỏ ba hãng lớn',Z[Z.cung&~Z.hang.isin(LON3)]),('Bỏ ba hãng lớn',Z[~Z.hang.isin(LON3)]),('Bỏ lần quay lại',Z[~Z.dao])): r = hq('z~so|hhq', x, ['so'])[0]; o.append(('Trong các lần đổi: tỷ lệ đổi dưới 5%', n, r[1], x[x.so==0].z.mean(), *r[2:], wild(x,'z')))
luu(pd.DataFrame(o, columns=['Kết quả đo','Mẫu','Số cặp','TB ở quầy (%)','Kênh số trừ quầy','CI dưới','CI trên','p','p, wild bootstrap']), '86_nguong_do_lon')
g = K.groupby(['hhq','kenh']).agg(doi=('doi','max'), F=('F','median')).unstack().dropna(); a, b = g[('doi','so')].astype(bool), g[('doi','quay')].astype(bool); u = K[K.nhan=='cash'].groupby(['hhq','kenh']).F.median().unstack().dropna(); C1 = K[K.nhan=='cash'].groupby(['hhq','kenh']).C.median().unstack().dropna(); bang = ((g[('F','so')]-g[('F','quay')]).abs()<.005)
e = 100*(a.mean()*b.mean())/(a.mean()+b.mean()-a.mean()*b.mean()); o = [('Số ô hãng, hành lang, quý có cả hai kênh', len(g)), ('% ô có phí trung vị bằng nhau', 100*bang.mean()), ('% như trên, cùng nhận tiền mặt', 100*((u.so-u.quay).abs()<.005).mean()), ('% ô phí kênh số thấp hơn, cùng nhận tiền mặt', 100*(u.so<u.quay-.005).mean()), ('% ô tổng chi phí kênh số thấp hơn, cùng nhận tiền mặt', 100*(C1.so<C1.quay-.005).mean()), ('% ô có đổi phí, kênh số', 100*a.mean()), ('% ô có đổi phí, quầy', 100*b.mean()), ('% đổi ở cả hai kênh, trong các ô có ít nhất một kênh đổi', 100*(a&b).sum()/(a|b).sum()), ('% như trên nếu hai kênh đổi độc lập', e)]
luu(pd.DataFrame(o, columns=['Đại lượng','Giá trị']), '86b_so_voi_cavallo')
s = V[V.doi&(V.F>0)].copy(); s['a'] = 100*np.abs(np.log(s.F/s.tr_F)); q = s[s.a<1]; w = q.hang.value_counts(normalize=True); luu(pd.DataFrame([('% lần đổi dưới 1%, mọi hãng', 100*(s.a<1).mean()), ('% như trên, bỏ Wise', 100*(s[s.hang!='wise'].a<1).mean()), ('% như trên, bỏ Wise và MoneyGram', 100*(s[~s.hang.isin(['wise','moneygram'])].a<1).mean()), ('% số lần đổi dưới 1% thuộc Wise', 100*w.get('wise',0)), ('% số lần đổi dưới 1% thuộc MoneyGram', 100*w.get('moneygram',0))], columns=['Đại lượng','Giá trị']), '86c_thay_doi_rat_nho')
# khoảng cách với đối thủ, chỉ phí đã đứng yên ít nhất một quý
S = G.merge(V[['dv','t','F_2']], on=['dv','t']); S = S[(S.F_2-S.tr_F).abs()<=.005].copy(); S['tang'] = 100.*(S.doi&(S.F>S.tr_F)); S['giam'] = 100.*(S.doi&(S.F<S.tr_F)); o = []
for a, b in ((-10,-3),(-3,-1.5),(-1.5,-.5),(-.5,.5),(.5,1.5),(1.5,3),(3,10)): x = S[(S.kc>a)&(S.kc<=b)]; o.append((f'{a:g} đến {b:g}'.replace('.',','), len(x), x.y.mean(), x.tang.mean(), x.giam.mean()))
luu(pd.DataFrame(o, columns=['Phí trừ trung vị đối thủ ở quý trước (điểm % của số tiền gửi)','Số cặp','% đổi phí','% tăng phí','% giảm phí']), '86d_doi_thu_phi_dung_yen'); o = []
for l, y in (('Xác suất tăng phí','tang'),('Xác suất giảm phí','giam')):
    for n, f, k in (('Riêng đối thủ cùng hành lang','kc',['kc']),('Riêng giả dược','kcg',['kcg']),('Đưa cùng lúc','kc+kcg',['kc','kcg'])): o += [(l, n, {'kc':'Đối thủ cùng hành lang','kcg':'Giả dược: hành lang khác'}[r[0]], *r[1:]) for r in hq(f'{y}~{f}|hang^period+corridor', S, k)]
luu(pd.DataFrame(o, columns=['Kết quả đo (điểm %)','Cách chạy','Khoảng cách tính với','Số cặp','Hệ số cho 1 điểm %','CI dưới','CI trên','p']), '86e_doi_thu_gia_duoc')
# %% [markdown]
# ## 87. Ba cơ chế từ nghiên cứu trước: số đối thủ, sự có mặt của Wise, và hàng hay đổi giá
# %%
n_ = d.groupby(['corridor','t']).hang.nunique(); w_ = d[d.hang=='wise'].groupby(['corridor','t']).size(); k = pd.MultiIndex.from_arrays([V.corridor,V.t-1]); V['lnh'] = np.log(n_.reindex(k).to_numpy()); V['wise'] = 1.*w_.reindex(k).notna().to_numpy(); V['hnq'] = V.hang+'|'+V.source_code+'|'+V.period; o = []
o += [('Nhiều hãng hơn (log số hãng tăng 1) làm phí đổi thường xuyên hơn?', *r[1:]) for r in hq('y~lnh|hnq', V[V.lnh.notna()], ['lnh'])]; o += [('Hành lang có Wise làm hãng khác đổi phí thường xuyên hơn?', *r[1:]) for r in hq('y~wise|hnq', V[V.hang!='wise'], ['wise'])]
X = V[(V.X>0)&(V.ty_gia_khach>0)&~np.isclose(V.X,1,atol=1e-6)&(V.dx.abs()<30)&(V.dm.abs()<20)].copy(); f = V.groupby('dv').doi.agg(['mean','size']); X = X[X.dv.map(f['size'])>=8]; X['cao'] = 1.*(X.dv.map(f['mean'])>X.dv.map(f['mean']).median()); X['dxc'] = X.dx*X.cao; o += [('Dịch vụ hay đổi phí giữ lại phần biến động tỷ giá khác nhóm ít đổi? (hệ số chênh)', *r[1:]) for r in hq('dm~dx+dxc+cao', X, ['dxc'], 'corridor')]
luu(pd.DataFrame(o, columns=['Câu hỏi','Số cặp','Hệ số','CI dưới','CI trên','p']), '87_co_che_khac')
# %% [markdown]
# ## 87b. Loại hãng, tổng số hãng thuần số so với hãng khác, trong cùng hành lang và quý
# %%
sh = V[V.kenh.isin(['so','quay'])].groupby('hang').so.mean(); V['thuan'] = 1.*(V.hang.map(sh)==1); V['cq'] = V.corridor+'|'+V.period; o = []
for n, x in (('Mọi hãng',V[V.kenh!='khac']),('Bỏ Wise',V[(V.kenh!='khac')&(V.hang!='wise')])): o += [('Hãng chỉ có kênh số trừ hãng khác, '+n, *r[1:]) for r in hq('y~thuan|cq', x, ['thuan'])]
luu(pd.DataFrame(o, columns=['Phép so','Số cặp','Chênh lệch (điểm %)','CI dưới','CI trên','p']), '87b_loai_hang')
# %% [markdown]
# ## 88. Mô phỏng khảo sát: chọn theo tỷ lệ với tần suất (Cho và Garcia-Molina 2003)
# %%
s_ = open('../2_python/2_phan_bien_2.py', encoding='utf-8').read(); exec(s_[s_.index('def mo_phong('):s_.index("Q = P.sort_values(['t','dv'])")].replace("'lai':k+1e3*so+n}", "'lai':k+1e3*so+n,'tyle':np.log(np.maximum(r.random(len(i)),1e-12))/p}"))
Q = P.sort_values(['t','dv']); tb_t = lambda x, c: x.groupby('t')[c].mean().mean(); o = []
for c, n in (('xoay','Xoay vòng'),('ngau','Ngẫu nhiên'),('tyle','Ngẫu nhiên, xác suất tỷ lệ với tần suất'),('tan','Luôn chọn nơi tần suất cao nhất')):
    for q in (.2,.4): v = [tb_t(mo_phong(Q,c,q,s),'phi') for s in range(5)]; o.append((n, f'{100*q:.0f}%', np.mean(v), min(v), max(v)))
luu(pd.DataFrame(o, columns=['Cách chọn','Tỷ lệ khảo sát','Sai số phí, TB','Lượt thấp nhất','Lượt cao nhất']), '88_mo_phong_ty_le')
# %% [markdown]
# ## 89. Hai kênh có được khảo sát cùng ngày không, và điều đó quyết định RQ2 đến đâu
# RPW thu giá bằng hai cách: người đóng vai khách, và tự động từ API hoặc trang web. Dữ liệu không ghi mỗi báo giá thu bằng cách nào, nhưng có ghi ngày. Một ô (hãng, hành lang, quý) là *cùng ngày* nếu có báo giá kênh số và báo giá quầy cùng ngày ở cả quý này lẫn quý trước.
# Chọn theo ngày của quý này có thể chọn theo kết quả, nếu báo giá có thay đổi thì hay được khảo sát lại vào ngày khác. Vì vậy có thêm cách chỉ dựa vào ngày của quý trước.
# %%
K = V[V.kenh.isin(['so','quay'])].copy(); K['yr'] = (100.*((K.ref-K.tr_ref).abs()>.005)).where(K.ref.notna()&K.tr_ref.notna()).astype(float); K['a5'] = 100.*(K.doi&~((100*np.log(K.F.where(K.F>0)/K.tr_F)).abs()<5)).astype(float)
m = K.groupby('hhq').so.transform('mean'); H = K[(m>0)&(m<1)].copy(); H['ng'] = H.hhq+'|'+H.ngay.astype(str)+'|'+H.tr_ngay.astype(str); H['ngt'] = H.hhq+'|'+H.tr_ngay.astype(str)
m = H.groupby('ng').so.transform('mean'); H['cn'] = (m>0)&(m<1); H['cno'] = H.groupby('hhq').cn.transform('max'); m = H.groupby('ngt').so.transform('mean'); H['ct'] = (m>0)&(m<1); H['cto'] = H.groupby('hhq').ct.transform('max'); H['gd'] = np.where(H.t<T1,1,np.where(H.t<T2,2,3)); LON3 = ['westernunion','moneygram','ria']
def wild2(X, fe, c, B=9999):
    L = X.copy(); L['a'] = L[c]-L.groupby(fe)[c].transform('mean'); L['b'] = L.so-L.groupby(fe).so.transform('mean'); L = L[L.groupby(fe).so.transform('nunique')>1]; A = (L.a*L.b).groupby(L.hang).sum().to_numpy(); D = (L.b**2).groupby(L.hang).sum().to_numpy(); S = D.sum(); W = np.random.default_rng(1).choice([-1.,1.],(B,len(A))); w = W*A; bs = w.sum(1)/S; se = np.sqrt(((w-bs[:,None]*D)**2).sum(1))/S; b0 = A.sum()/S; return np.mean(np.abs(bs/se)>=abs(b0/(np.sqrt(((A-b0*D)**2).sum())/S)))
o = []
def ghi(n, x, fe='hhq', c='y'):
    x = x[x[c].notna()]; r = hq(f'{c}~so|{fe}', x, ['so'])[0]; o.append((n, x.hhq.nunique(), x.hang.nunique(), x[x.so==1][c].mean(), x[x.so==0][c].mean(), *r[2:], wild2(x, fe, c)))
ghi('Mọi ô có cả hai kênh', H); ghi('Hai kênh khảo sát cùng ngày ở cả hai quý', H[H.cn], 'ng'); ghi('Hai kênh không cùng ngày', H[~H.cno]); ghi('Phân theo ngày của quý trước: cùng ngày', H[H.ct], 'ngt'); ghi('Phân theo ngày của quý trước: khác ngày', H[~H.cto])
for k, n in ((1,'Trước Q2/2021'),(2,'Q2/2021 đến Q3/2022'),(3,'Từ Q4/2022')): ghi(f'{n}, cùng ngày', H[H.cn&(H.gd==k)], 'ng')
for k, n in ((2,'Q2/2021 đến Q3/2022'),(3,'Từ Q4/2022')): ghi(f'{n}, khác ngày', H[~H.cno&(H.gd==k)])
ghi('Cùng ngày, bỏ ba hãng lớn', H[H.cn&~H.hang.isin(LON3)], 'ng'); ghi('Khác ngày, bỏ ba hãng lớn', H[~H.cno&~H.hang.isin(LON3)]); ghi('Cùng ngày và cùng tốc độ', H[H.cn&H.cung], 'ng'); ghi('Cùng ngày, chỉ đếm lần đổi từ 5%', H[H.cn], 'ng', 'a5'); ghi('Cùng ngày, phí tham chiếu', H[H.cn], 'ng', 'yr'); ghi('Khác ngày, phí tham chiếu', H[~H.cno], 'hhq', 'yr'); ghi('Mọi ô, phí tham chiếu', H, 'hhq', 'yr')
luu(pd.DataFrame(o, columns=['Mẫu','Số ô','Số hãng','% đổi, kênh số','% đổi, quầy','Kênh số trừ quầy','CI dưới','CI trên','p','p, wild bootstrap']), '89_cung_ngay'); o = []
g = H[H.gd>1]
for h, n in (('westernunion','Western Union'),('moneygram','MoneyGram'),('ria','Ria'),(None,'Các hãng còn lại')):
    x = g[g.hang==h] if h else g[~g.hang.isin(LON3)]; o.append((n, x.hhq.nunique(), 100*x.drop_duplicates('hhq').cno.mean(), *[x[(x.so==s)&(x.cno==c)].y.mean() for c in (True,False) for s in (1,0)]))
luu(pd.DataFrame(o, columns=['Hãng, từ Q2/2021','Số ô','% ô cùng ngày','Cùng ngày: kênh số','Cùng ngày: quầy','Khác ngày: kênh số','Khác ngày: quầy']), '89b_ba_hang_lon'); o = []
for n, x in (('Quầy',g[g.so==0]),('Kênh số',g[g.so==1])):
    x = x.assign(kh=1.*~x.cno.astype(bool)); r = hq('y~kh|dv+period', x, ['kh'])[0]; z = x[x.doi&x.F1.notna()]; o.append((n, *r[1:], *[100*((q.F1-q.tr_F).abs()<=.005).mean() for q in (z[z.cno.astype(bool)], z[~z.cno.astype(bool)])]))
luu(pd.DataFrame(o, columns=['Kênh','Số cặp','Quý khác ngày trừ quý cùng ngày, trong cùng dịch vụ','CI dưới','CI trên','p','% lần đổi quay lại, cùng ngày','% lần đổi quay lại, khác ngày']), '89c_cung_dich_vu')
# tần suất chung: báo giá thu khác ngày phổ biến của hãng tại nước gửi
V['mo'] = V.groupby(['hang','source_code','t']).ngay.transform(lambda s: s.mode().iloc[0] if len(s.mode()) else pd.NaT); V['lngay'] = V.ngay!=V.mo; q = V[V.t>=T1]; luu(pd.DataFrame([(n, len(x), 100*x.lngay.mean(), x[~x.lngay].y.mean(), x[x.lngay].y.mean()) for n, x in (('Trước Q2/2021, mọi kênh',V[V.t<T1]),('Từ Q2/2021, kênh số',q[q.kenh=='so']),('Từ Q2/2021, quầy',q[q.kenh=='quay']))], columns=['Mẫu','Số cặp','% báo giá lệch ngày phổ biến của hãng','% đổi phí khi đúng ngày','% đổi phí khi lệch ngày']), '89d_lech_ngay')
# %% [markdown]
# ## Hình: chênh lệch giữa hai kênh theo ngày khảo sát
# %%
import matplotlib.pyplot as plt, matplotlib.ticker as mt
from matplotlib import font_manager as fm
f0 = next((n for n in ('Times New Roman','Liberation Serif','Tinos','DejaVu Serif') if any(x.name==n for x in fm.fontManager.ttflist)), 'serif')
plt.rcParams.update({'font.family':f0,'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8a8984','axes.grid':True,'axes.axisbelow':True,'grid.color':'#ecebe7','figure.facecolor':'white','savefig.dpi':220})
z = pd.read_csv(OUT+'89_cung_ngay.csv', encoding='utf-8-sig').set_index('Mẫu').loc[['Mọi ô có cả hai kênh','Hai kênh không cùng ngày','Khác ngày, bỏ ba hãng lớn','Hai kênh khảo sát cùng ngày ở cả hai quý','Cùng ngày, bỏ ba hãng lớn','Mọi ô, phí tham chiếu']]
ten_ = ['Mọi ô có cả hai kênh','Khác ngày','Khác ngày, bỏ ba hãng lớn','Cùng ngày','Cùng ngày, bỏ ba hãng lớn','Mọi ô, theo phí tham chiếu']; f, a = plt.subplots(figsize=(6.8,3.0)); y = np.arange(len(z))[::-1]
a.hlines(y, z['CI dưới'], z['CI trên'], color='#b9cfea', lw=5); a.plot(z['Kênh số trừ quầy'], y, 'o', color='#2a78d6', ms=8); a.axvline(0, color='#1a1a1a', lw=1); a.set_yticks(y, ten_); a.xaxis.set_major_formatter(mt.FuncFormatter(lambda v,_: f'{v:g}'.replace('-','−'))); a.set_xlabel('Kênh số trừ quầy: chênh lệch % đổi phí mỗi quý (điểm %)'); a.grid(axis='y', visible=False); HINH = os.environ.get('HINH', '../../4_ket_qua/2_hinh') + '/'; os.makedirs(HINH, exist_ok=True); f.savefig(HINH+'5.4_theo_ngay_khao_sat.png', bbox_inches='tight'); plt.close(f)
