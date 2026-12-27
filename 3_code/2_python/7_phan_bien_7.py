# %% [markdown]
# # Notebook phản biện 7
# Chạy SAU `0_do_cung_gia.ipynb`. Lượt tự phản biện 9 (26/12/2026). Chương 6 khuyên người gửi xem giá trên ứng dụng trước, dựa vào một tỷ lệ gộp. Ở đây tỷ lệ đó được tách theo nhóm hãng, vì ba hãng lớn chiếm phần lớn số ô.
# %%
import os, numpy as np, pandas as pd
OUT = os.environ.get('OUT', '../../4_ket_qua/1_bang') + '/'; TAM = os.environ.get('TAM', '../tam') + '/'
def luu(d, ten): d.to_csv(OUT+ten+'.csv', index=False, encoding='utf-8-sig'); print('\n', ten); print(d.round(3).to_string()); return d
D = pd.read_parquet(TAM+'d.parquet'); D = D[(D.sheet=='moi')&D.kenh.isin(['so','quay'])&D.C.notna()&D.F.notna()]
LON3 = ['westernunion','moneygram','ria']; NH = D.firm_type.str.contains('bank') & ~D.firm_type.str.contains('non-bank'); B3 = D.hang.isin(LON3)
# %% [markdown]
# ## Bảng 96. Trong cùng hãng, hành lang, quý và cách nhận tiền: kênh số có rẻ hơn quầy không
# Một ô là một tổ hợp hãng × hành lang × quý × cách nhận tiền có cả hai kênh. So trung vị của tổng chi phí. Khoảng tin cậy lấy mẫu lại theo hãng, 2.000 lượt.
# %%
def so_o(x):
    u = x.groupby(['hang','corridor','t','nhan','kenh'])[['C','F']].median().unstack().dropna(); z = (u[('C','so')]-u[('C','quay')]).rename('dc').reset_index(); z.columns = ['hang','corridor','t','nhan','dc']; z['re'] = 100.*(z.dc < -.005); z['dat'] = 100.*(z.dc > .005); return z
def dong(ten, x):
    z = so_o(x); a = z.groupby('hang').agg(s=('re','sum'), n=('re','size'), m=('re','mean')); r = np.random.default_rng(1); i = r.integers(0, len(a), (2000,len(a))); s, n = a.s.to_numpy(), a.n.to_numpy(); b = s[i].sum(1)/n[i].sum(1); lo, hi = np.percentile(b,[2.5,97.5]) if len(a) > 5 else (np.nan,np.nan)
    return ten, len(z), len(a), z.re.mean(), lo, hi, z.dat.mean(), z.dc.median(), a.m.mean()
TM = D.nhan=='cash'
S = luu(pd.DataFrame([dong('Mọi hãng, mọi cách nhận', D), dong('Mọi hãng, nhận tiền mặt', D[TM]), dong('Ba hãng lớn, nhận tiền mặt', D[TM&B3]), dong('Ngoài ba hãng lớn, nhận tiền mặt', D[TM&~B3]), dong('Ngân hàng, mọi cách nhận', D[NH]), dong('Công ty khác, mọi cách nhận', D[~NH&~B3]), dong('Đến Việt Nam, mọi cách nhận', D[D.destination_code=='VNM']), dong('Từ năm 2023, mọi cách nhận', D[D.nam>=2023])], columns=['Nhóm','Số ô','Số hãng','% ô kênh số rẻ hơn','CI dưới','CI trên','% ô kênh số đắt hơn','Chênh lệch trung vị (điểm %)','Mỗi hãng một phiếu (%)']), '96_muc_gia_hai_kenh')
# %% [markdown]
# ## Bảng 97. Kênh số trừ quầy khi bỏ cả các đối tác bán dưới thương hiệu của ba hãng lớn
# Một số ngân hàng và bưu điện bán dịch vụ của Western Union, MoneyGram hoặc Ria nhưng RPW ghi dưới tên riêng. Ở đây chúng cũng bị bỏ. Cách so như bảng 89: cùng hãng, hành lang và quý; ô cùng ngày so thêm trong cùng cặp ngày.
# %%
from scipy.stats import t as T
V = pd.read_parquet(TAM+'V.parquet'); V = V[V.kenh.isin(['so','quay'])].copy(); V['so'] = (V.kenh=='so')*1.; V['y'] = 100.*V.doi
O = ['hang','corridor','t']; ON = O+['ngay','tr_ngay']
def hai_ben(x, g): a = x.groupby(g).so.transform('mean'); return (a>0)&(a<1)
def uoc(x, g):
    x = x[hai_ben(x,g)]; a = x.y-x.groupby(g).y.transform('mean'); b = x.so-x.groupby(g).so.transform('mean')
    z = pd.DataFrame({'c':x.hang,'A':a*b,'D':b*b}).groupby('c').sum(); S = z.D.sum(); k = z.A.sum()/S; e = z.A-k*z.D; n = len(z); s = np.sqrt((e**2).sum()*n/(n-1))/S; q = T.ppf(.975,n-1); return len(x), n, k, k-q*s, k+q*s
V = V[hai_ben(V,O)].copy(); V['cung'] = hai_ben(V,ON); V['o_cung'] = V.groupby(O).cung.transform('max')
TH = V.hang.str.contains(r'westernunion|moneygram|^ria|viaria', regex=True)
luu(pd.DataFrame([(ten, o)+uoc(z,g) for ten, x in (('Mọi hãng',V),('Bỏ ba hãng lớn',V[~V.hang.isin(LON3)]),('Bỏ ba hãng lớn và đối tác',V[~TH])) for o, z, g in (('Mọi ô',x,O),('Cùng ngày',x[x.cung],ON),('Khác ngày',x[~x.o_cung],O))], columns=['Mẫu','Ô','Số cặp','Số hãng','Kênh số trừ quầy','CI dưới','CI trên']), '97_bo_doi_tac');
