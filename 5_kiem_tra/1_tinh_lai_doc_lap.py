# Tính lại bằng chương trình thứ hai: đọc lại Excel bằng thư viện khác (calamine), toàn bộ xử lý viết lại bằng SQL (DuckDB) và numpy, không dùng lại dòng code nào của notebook.
import os, duckdb, numpy as np, pandas as pd, sys
from python_calamine import CalamineWorkbook
K=os.environ.get('OUT','../4_ket_qua/1_bang')+'/'; wb=CalamineWorkbook.from_path(os.environ.get('RPW','../2_du_lieu/rpw_dataset_2011_2025_q3.xlsx'))
r=wb.get_sheet_by_name('Dataset (from Q2 2016)').to_python(); h=[str(x) for x in r[0][:42]]
num={'cc1 lcu amount':'a','cc1 lcu fee':'f','cc1 fx margin':'m','cc1 lcu fx rate':'cr','cc1 total cost %':'c','inter lcu bank fx':'x','cc2 lcu fee':'f2','cc2 lcu amount':'a2'}; txt={'period':'p','corridor':'hl','firm':'hang','payment instrument':'tra','access point':'k','pickup method':'nhan','transparent':'tr','speed actual':'td','date':'ng'}
I={v:h.index(k) for k,v in {**num,**txt}.items()}; r=[z for z in r[1:] if z[0] not in ('',None)]
T=pd.DataFrame({v:[z[i] for z in r] for v,i in I.items()}); SRC=pd.DataFrame({'hl':[str(z[h.index('corridor')]) for z in r],'nc':[str(z[h.index('source_code')]) for z in r]}).drop_duplicates()   # nước gửi, đọc thẳng từ Excel

for v in num.values(): T[v]=pd.to_numeric(T[v],errors='coerce')
for v in txt.values(): T[v]=T[v].astype(str)
import re, math, collections as cl
VT={'transferwise':'wise','dahabshil':'dahabshiil','santanderenvos':'santanderenvios','akbarmoneychange':'akbarmoneychanger','uniquexchange':'uniqueexchange','punjabinationalbank':'punjabnationalbank','expressmoney':'xpressmoney','lyca':'lycaremit','lebaramoney':'lebara'}
T['hang']=[(lambda z: VT.get(z,z))(re.sub('[^a-z0-9]','',z.lower())) for z in T.hang]
# đồng tiền nhận: đi từng quý, so X của báo giá với X gần nhất của mỗi dòng tiền đã biết; tỷ số quá 2 lần là đồng tiền khác. Viết lại bằng từ điển, không dùng code của notebook
T['nt']=0; so_=cl.defaultdict(lambda: cl.defaultdict(list))
for i,(hl,h_,tt,kk,nn,p_,x_,tr_,a_,f_,m_) in enumerate(zip(T.hl,T.hang,T.tra,T.k,T.nhan,T.p,T.x,T.tr,T.a,T.f,T.m)):
    if tr_.strip().lower()=='yes' and a_>0 and f_>=0 and m_==m_: so_[(hl,h_,tt.strip().lower(),kk.strip().lower(),nn.strip().lower())][p_].append((x_ if x_>0 else 1.,i))
nt=[0]*len(T)
for quy_ in so_.values():
    biet_={}
    for p_ in sorted(quy_):
        cum=[]
        for x_,i in sorted(quy_[p_]):
            if cum and x_/cum[-1][-1][0]<=2: cum[-1].append((x_,i))
            else: cum.append([(x_,i)])
        giua=[math.exp(sum(math.log(z[0]) for z in c)/len(c)) for c in cum]; ty=sorted((max(g/b,b/g),j,k) for j,g in enumerate(giua) for k,b in biet_.items() if max(g/b,b/g)<=2); nhan_={}
        for _,j,k in ty:
            if j not in nhan_ and k not in nhan_.values(): nhan_[j]=k
        for j,g in enumerate(giua):
            k=nhan_.setdefault(j,max([*biet_,*nhan_.values()],default=-1)+1); biet_[k]=g
            for _,i in cum[j]: nt[i]=k
T['nt']=nt
q=duckdb.connect(); q.register('t0',T)
q.execute(r"""create table q as with b as (select *, cast(p[1:4] as int)*4+cast(p[6:6] as int) as t,
 replace(regexp_replace(lower(hang),'[^a-z0-9]','','g'),'transferwise','wise') h, lower(trim(tra)) tt, lower(trim(k)) kk, lower(trim(nhan)) nn from t0 where lower(trim(tr))='yes' and a>0 and f>=0 and m is not null),
 c as (select * from b), dd as (select distinct hl,h,tt,kk,nn,nt,t,p,a,f,m,cr,c,x,f2,a2 from c),
 u as (select hl,h,tt,kk,nn,nt,t from dd group by all having count(distinct (a,f,m,c,cr))=1), v as (select dd.* from dd join u using(hl,h,tt,kk,nn,nt,t) qualify row_number() over (partition by hl,h,tt,kk,nn,nt,t order by x)=1)
 select n.*, o.f f0, o.m m0, o.x x0, o.cr cr0, abs(n.f-o.f)>0.005 doi from v n join v o on n.hl=o.hl and n.h=o.h and n.tt=o.tt and n.kk=o.kk and n.nn=o.nn and n.nt is not distinct from o.nt and n.t=o.t+1 and abs(n.a-o.a)<1e-6*o.a+1e-6""")
q.execute("create table v as select *, case when regexp_full_match(kk,'(internet|mobile phone)(\\s*,\\s*(internet|mobile phone))*') then 'so' when regexp_full_match(kk,'(agent|bank branch|post office branch|post office)(\\s*,\\s*(agent|bank branch|post office branch|post office))*') then 'quay' else 'khac' end kenh from q where f0>0".replace('\\\\','\\'))
one=lambda s:q.execute(s).fetchall()[0]; rd=lambda n:pd.read_csv(K+n+'.csv',encoding='utf-8-sig'); L=[]
def so(ten,moi,cu,tol): L.append((ten,float(moi),float(cu),abs(float(moi)-float(cu))<=tol))
t=rd('10_tan_suat').set_index('Mẫu'); n,d_=one('select count(*),avg(doi::int)*100 from v'); so('Số cặp mẫu chính',n,t['Số cặp']['Mẫu chính'],0); so('% đổi phí',d_,t['% đổi phí mỗi quý']['Mẫu chính'],.005)
for e,w in (('Trước Q2/2021','t<2021*4+2'),('Từ Q2/2021','t>=2021*4+2')): so('% đổi phí '+e,one(f'select avg(doi::int)*100 from v where {w}')[0],t['% đổi phí mỗi quý'][e],.005)
so('Mỗi hãng một phiếu',one('select avg(z)*100 from (select avg(doi::int) z from v group by h)')[0],t['% đổi phí mỗi quý']['Mỗi hãng một phiếu'],.005)
z=rd('12_do_lon').set_index('Chỉ số')['Giá trị']; so('% là tăng phí',one('select avg((f>f0)::int)*100 from v where doi')[0],z['% là tăng phí'],.01); so('Độ lớn trung vị',one('select median(abs(100*ln(f/f0))) from v where doi and f>0 and f0>0')[0],z['Độ lớn trung vị (điểm log × 100)'],.01); so('% dưới 5%',one('select avg((abs(f/f0-1)<.05)::int)*100 from v where doi and f>0 and f0>0')[0],z['% thay đổi dưới 5%'],.01)
g=rd('23_theo_hang').set_index('hang')
for x in ('remitly','wise','westernunion','moneygram','ria'): so('% đổi phí '+x,one(f"select avg(doi::int)*100 from v where h='{x}'")[0],g.doi[x],.005)
# kênh số trừ quầy, cùng hãng-hành lang-quý: hồi quy hiệu ứng cố định = hiệp phương sai trong ô / phương sai trong ô
w=q.execute("select h,(doi::int)*100.0-avg(doi::int) over w*100 y,(kenh='so')::int-avg((kenh='so')::int) over w s from v where kenh<>'khac' window w as (partition by h,hl,t)").df(); b=(w.y*w.s).sum()/(w.s**2).sum(); e=w.y-b*w.s; sc=(w.s*e).groupby(w.h).sum(); se=np.sqrt((sc**2).sum())/(w.s**2).sum()
k=rd('20_kenh_so_quay'); k=k[k['Biến']=='y'].set_index('Cách so').loc['(4) Cùng hãng, hành lang và quý']; so('Kênh số trừ quầy (4)',b,k['Kênh số trừ quầy'],.005); so('Sai số chuẩn (4), không chỉnh bậc tự do',se,k['Sai số chuẩn'],.06)
o=q.execute("select h,avg((doi::int)) filter(kenh='so')*100 a,avg((doi::int)) filter(kenh='quay')*100 b from v where kenh<>'khac' group by h,hl,t having a is not null and b is not null").df(); c=rd('21_so_trong_o').set_index('Chỉ số')['Giá trị']; so('Số ô có cả hai kênh',len(o),c['Số ô có cả hai kênh'],0); so('Chênh lệch trong ô',(o.a-o.b).mean(),c['Chênh lệch'],.005)
# chuyển tỷ giá: hồi quy numpy
X=q.execute("select hl,m-m0 dm,100*ln(x/x0) dx from q where x>0 and x0>0 and cr>0 and cr0>0 and abs(x-1)>1.1e-5 and abs(100*(1-cr/x)-m)<.1 and abs(100*(1-cr0/x0)-m0)<.1").df(); X=X[(X.dx.abs()<30)&(X.dm.abs()<20)]; A=np.c_[np.ones(len(X)),X.dx.clip(lower=0),-X.dx.clip(upper=0)]; be=np.linalg.lstsq(A,X.dm,rcond=None)[0]
u=rd('30_chuyen_ty_gia').set_index('Mẫu').loc['Mọi quan sát']; so('Số cặp tỷ giá',len(X),u['Số cặp'],5); so('Hệ số khi tiền gửi lên giá',be[1],u['Chênh lệch tăng khi tiền gửi lên giá 1%'],.001); so('Hệ số khi tiền gửi xuống giá',be[2],u['Chênh lệch đổi khi tiền gửi xuống giá 1%'],.001)
# đảo chiều
rv=one("select avg((abs(b.f-a.f0)<=.005)::int)*100, count(*) from v a join q b on a.hl=b.hl and a.h=b.h and a.tt=b.tt and a.kk=b.kk and a.nn=b.nn and a.nt is not distinct from b.nt and b.t=a.t+1 where a.doi"); print('đảo chiều (chỉ khi quý sau cùng số tiền gửi)',rv); so('% quay lại phí cũ',rv[0],rd('13_dao_chieu').iloc[0,2],.05)
# tổng quát hóa của dự báo: quy tắc và mô hình viết lại, đoán 2023–Q1/2025, học đến 2022
from sklearn.ensemble import HistGradientBoostingClassifier as HG; from sklearn.metrics import roc_auc_score as auc
q.execute("create table hq as select h,t,sum(doi::int) s,count(*) n from v group by h,t"); q.execute("create table hc as select h,t,(coalesce(sum(s) over w,0)+1.5)/(coalesce(sum(n) over w,0)+10) tl, lag(s*1.0/n) over (partition by h order by t) tr from hq window w as (partition by h order by t rows between unbounded preceding and 1 preceding)")
f=q.execute("select v.t,doi::int y,hc.tl,hc.tr,(coalesce(sum(doi::int) over w,0)+.45)/(coalesce(count(*) over w,0)+3) dv, count(*) over w k, v.t-max(case when doi then v.t end) over w tu, f0/a*100 fp, m0, kenh='so' s, case when abs(f2-f)<.005 then 1 else 0 end cd from v join hc on hc.h=v.h and hc.t=v.t window w as (partition by hl,v.h,tt,kk,nn,nt order by v.t rows between unbounded preceding and 1 preceding)").df().drop(columns='cd'); f=f.astype(float); tr,te=f[f.t<2023*4+1],f[f.t>=2023*4+1]; cc=[x for x in f if x not in('t','y')]
m=HG(max_iter=150,learning_rate=.05,max_leaf_nodes=8,min_samples_leaf=300,random_state=1).fit(tr[cc],tr.y); am=auc(te.y,m.predict_proba(te[cc])[:,1]); y=rd('41_du_bao'); y=y[y['Mẫu']=='2023–Q1/2025'].set_index('Cách đoán').AUC
so('AUC quy tắc tần suất dịch vụ',auc(te.y,te.dv),y['Tần suất của dịch vụ'],.001); so('AUC quy tắc tần suất hãng',auc(te.y,te.tl),y['Tần suất của hãng'],.001); so('AUC mô hình khác (HistGradientBoosting, 9 biến) so với LightGBM',am,y['LightGBM'],.03)

# --- kiểm tra thêm cho bản 2 ---
b=rd('50_dinh_nghia_mau').set_index('Mẫu'); so('Mẫu chọn chỉ bằng phí quý trước: số cặp',one('select count(*) from q where f0>0')[0],b['Số cặp']['Phí quý trước lớn hơn 0 (dùng trong bài)'],0); so('Dịch vụ miễn phí bắt đầu thu phí',one('select count(*) from q where f0=0 and f>0')[0],b['Số cặp']['Phần bị thêm nhầm: đang miễn phí rồi bắt đầu thu'],0); so('% đổi phí, mọi dịch vụ',one('select avg(doi::int)*100 from q')[0],b['% đổi phí']['Mọi dịch vụ, kể cả đang miễn phí'],.005)
q.register('src',SRC); u=rd('54_thue')
for i,(c,t_,k) in enumerate((('ARE',2018*4+1,1.05),('SAU',2018*4+1,1.05),('MYS',2018*4+3,1/1.06))):
    z=q.execute(f"select 100*avg(doi::int), 100*avg((abs(100*ln(f/f0)-({100*np.log(k)}))<.12)::int) from v join src using(hl) where nc='{c}' and t={t_} and f>0").fetchone(); so(f'% đổi phí ở quý đổi thuế, {c}',z[0],u.iloc[i,5],.05); so(f'% đổi đúng bằng hệ số thuế, {c}',z[1],u.iloc[i,6],.05)
z=q.execute("select (abs(100*(f-f0)/a)<20 and abs(m-m0)<20) k, 100*(f-f0)/a df, m-m0 dm, c dc from v").df()
w=q.execute("select v.*, (100*v.f/v.a+v.m)-(100*v.f0/v.a+v.m0) dc from v").df(); so('% tổng chi phí đổi trên 0,5 điểm (cộng từ hai thành phần)',100*(w.dc.abs()>.5).mean(),rd('55_tong_chi_phi').iloc[2,3],.15)
# mô phỏng nhiều kỳ viết lại bằng từ điển, từng dịch vụ một: xoay vòng và tần suất, 20%
S=q.execute("select t, hl||'|'||h||'|'||tt||'|'||kk||'|'||nn||'|'||coalesce(nt::varchar,'') dv, h, f, f0, a from q order by t, dv").df(); import collections
def mp(kieu,q_,seed):
    rg=np.random.default_rng(seed+100); biet={}; lan={}; ev=collections.Counter(); ex=collections.Counter(); hv=collections.Counter(); hx=collections.Counter(); o=[]
    for t,g in S.groupby('t'):
        dv,h_,f_,f0_,a_=(g[c].tolist() for c in ('dv','h','f','f0','a')); n=len(dv)
        for i in range(n):
            if dv[i] not in lan: biet[dv[i]]=f0_[i]; lan[dv[i]]=t-1
        if t<2019*4+1: ch=range(n)
        else:
            u=rg.random(n); diem=[(t-lan[dv[i]]) if kieu=='xoay' else min(.95,max(.001,(ev[dv[i]]+3*(hv[h_[i]]+1.5)/(hx[h_[i]]+10))/(ex[dv[i]]+3))) for i in range(n)]; ch=sorted(range(n),key=lambda i:(-diem[i],u[i]))[:int(round(q_*n))]
        cn=[]
        for i in ch:
            k=dv[i]; y=abs(f_[i]-biet[k])>.005; cn.append((k,h_[i],y,t-lan[k])); biet[k]=f_[i]; lan[k]=t
        for k,h1,y,e_ in cn: ev[k]+=y; ex[k]+=e_; hv[h1]+=y; hx[h1]+=e_
        if t>=2019*4+1: o.append(np.mean([100*abs(f_[i]-biet[dv[i]])/a_[i] for i in range(n)]))
    return np.mean(o)
u=rd('63_mo_phong'); u=u[u['Tỷ lệ']==.2].set_index('Cách chọn')['Sai số TB 2019–2025']; so('Mô phỏng nhiều kỳ, xoay vòng, 20%',np.mean([mp('xoay',.2,i) for i in range(2)]),u['Xoay vòng: nơi lâu chưa xem trước'],.01); so('Mô phỏng nhiều kỳ, theo tần suất, 20%',np.mean([mp('tan',.2,i) for i in range(2)]),u['Tần suất trong lịch sử'],.01)
# --- kiểm tra thêm cho bản 3: tốc độ chuyển, ba giai đoạn, phí trước thuế, đổi phân loại ---
q.execute("""create table sp as select cast(p[1:4] as int)*4+cast(p[6:6] as int) t, hl, replace(regexp_replace(lower(hang),'[^a-z0-9]','','g'),'transferwise','wise') h, lower(trim(tra)) tt, lower(trim(k)) kk, lower(trim(nhan)) nn, nt, lower(trim(td)) td, row_number() over () i from t0 where lower(trim(tr))='yes' and a>0 and f>=0 and m is not null""")
q.execute("create table s1 as select hl,h,tt,kk,nn,nt,t,arg_min(td,i) td from sp group by all"); j=' and '.join(f'{{0}}.{k}=v.{k}' for k in ('hl','h','tt','kk','nn'))
q.execute("create table w3 as select v.*, a.td=b.td cung from v left join s1 a on "+j.format('a')+" and a.nt is not distinct from v.nt and a.t=v.t left join s1 b on "+j.format('b')+" and b.nt is not distinct from v.nt and b.t=v.t-1")
u=rd('71_ba_giai_doan').set_index(['Mẫu','Giai đoạn'])['% đổi phí']; G=(('Trước Q2/2021','t<8086'),('Q2/2021 đến Q3/2022','t between 8086 and 8091'),('Từ Q4/2022','t>=8092'))
for n_,w_ in G: so('% đổi phí, '+n_,one('select 100*avg(doi::int) from v where '+w_)[0],u['Mọi cặp',n_],.01); so('% đổi phí cùng tốc độ, '+n_,one('select 100*avg(doi::int) from w3 where cung and '+w_)[0],u['Chỉ cặp cùng tốc độ chuyển',n_],.05)
def trong_o(w_):  # ước lượng trong ô hãng × hành lang × quý bằng SQL
    return one(f"with c as (select h,hl,t,100.0*avg(doi::int) filter(kenh='so') a,100.0*avg(doi::int) filter(kenh='quay') b,count(*) filter(kenh='so') na,count(*) filter(kenh='quay') nb from w3 where kenh<>'khac' and {w_} group by h,hl,t) select sum((a-b)*na*nb/(na+nb))/sum(na*nb*1.0/(na+nb)) from c where na>0 and nb>0")[0]
u=rd('72_rq2_toc_do').set_index('Cách so')['Kênh số trừ quầy']
for n_,w_ in (('Cách chính','true'),('Chỉ cặp cùng tốc độ','cung'),('Chỉ cặp cùng tốc độ, bỏ Ria',"cung and h<>'ria'"))+G: so('RQ2, '+n_,trong_o(w_),u[n_],.03)
u=rd('73_thue_phi_goc')
for i,(c,t_,k) in enumerate((('ARE',2018*4+1,1.05),('SAU',2018*4+1,1.05),('MYS',2018*4+3,1/1.06))): so(f'% đổi phí khác hệ số thuế, {c}',one(f"select 100*avg((doi and abs(100*ln(f/f0)-({100*np.log(k)}))>=.12)::int) from v join src using(hl) where nc='{c}' and t={t_} and f>0")[0],u.iloc[i]['% đổi khác hệ số thuế'],.05)
u=rd('70b_doi_phan_loai_gon').set_index('Quý')['% dịch vụ quý trước còn thấy']
for n_,t_ in (('Quý 2/2021',8086),('Quý 4/2022',8092)): z=one(f"select 100*avg((b.t is not null)::int), 1 from s1 v left join s1 b on {j.format('b')} and b.nt is not distinct from v.nt and b.t=v.t+1 where v.t={t_-1}")[0]; so('% dịch vụ còn thấy ở '+n_,z,u[n_],1.5)
# ===== Các con số mới của bản v4 =====
q.execute('select 1').fetchall(); q.register('t1',T)
q.execute(r"""create table s2 as select distinct corridor_ hl,h,tt,kk,nn,nt,t,ng from (select hl corridor_, cast(p[1:4] as int)*4+cast(p[6:6] as int) t, replace(regexp_replace(lower(hang),'[^a-z0-9]','','g'),'transferwise','wise') h, lower(trim(tra)) tt, lower(trim(k)) kk, lower(trim(nhan)) nn, nt, ng from t1 where lower(trim(tr))='yes' and a>0 and f>=0 and m is not null)""")
q.execute("create table n1 as select hl,h,tt,kk,nn,nt,t,min(ng) ng from s2 group by all")
q.execute("create table w4 as select v.*, a.ng n1, b.ng n0 from v left join n1 a on "+j.format('a')+" and a.nt is not distinct from v.nt and a.t=v.t left join n1 b on "+j.format('b')+" and b.nt is not distinct from v.nt and b.t=v.t-1")
q.execute("create table o4 as select h,hl,t from w4 where kenh<>'khac' group by all having count(distinct kenh)=2")
q.execute("create table cn as select h,hl,t,n1,n0 from w4 where kenh<>'khac' group by all having count(distinct kenh)=2")
L3="('westernunion','moneygram','ria')"
def uoc(bang,khoa):
    return one(f"with c as (select {khoa}, 100.0*avg(y) filter(kenh='so') a,100.0*avg(y) filter(kenh='quay') b,count(*) filter(kenh='so') na,count(*) filter(kenh='quay') nb from ({bang}) group by {khoa}) select sum((a-b)*na*nb/(na+nb))/sum(na*nb*1.0/(na+nb)) from c where na>0 and nb>0")[0]
C="select w.*, doi::int y from w4 w semi join cn using(h,hl,t,n1,n0) where kenh<>'khac'"; X="select w.*, doi::int y from w4 w semi join o4 using(h,hl,t) anti join cn using(h,hl,t) where kenh<>'khac'"
u=rd('89_cung_ngay').set_index('Mẫu'); g=lambda n:u['Kênh số trừ quầy'][n]
so('Số ô có cả hai kênh',one('select count(*) from o4')[0],u['Số ô']['Mọi ô có cả hai kênh'],0); so('Số ô cùng ngày',one('select count(*) from (select distinct h,hl,t from cn)')[0],u['Số ô']['Hai kênh khảo sát cùng ngày ở cả hai quý'],25)
so('RQ2, hai kênh cùng ngày',uoc(C,'h,hl,t,n1,n0'),g('Hai kênh khảo sát cùng ngày ở cả hai quý'),.1); so('RQ2, hai kênh khác ngày',uoc(X,'h,hl,t'),g('Hai kênh không cùng ngày'),.1)
so('RQ2, cùng ngày, bỏ ba hãng lớn',uoc(C+f' and h not in {L3}','h,hl,t,n1,n0'),g('Cùng ngày, bỏ ba hãng lớn'),.1); so('RQ2, khác ngày, bỏ ba hãng lớn',uoc(X+f' and h not in {L3}','h,hl,t'),g('Khác ngày, bỏ ba hãng lớn'),.1)
for a_,w_ in (('Trước Q2/2021','t<8086'),('Q2/2021 đến Q3/2022','t between 8086 and 8091'),('Từ Q4/2022','t>=8092')): so(f'RQ2, {a_}, cùng ngày',uoc(C+' and '+w_,'h,hl,t,n1,n0'),g(a_+', cùng ngày'),.2)
u=rd('86_nguong_do_lon').set_index(['Kết quả đo','Mẫu'])['Kênh số trừ quầy']
so('Tỷ lệ lần đổi dưới 5%, kênh số trừ quầy',uoc("select *, (abs(100*ln(f/f0))<5)::int y from v where kenh<>'khac' and doi and f>0",'h,hl,t'),u['Trong các lần đổi: tỷ lệ đổi dưới 5%','Mọi cặp'],.02)
so('Đổi từ 5% trở lên, kênh số trừ quầy',uoc("select *, (doi and (f=0 or abs(100*ln(f/f0))>=5))::int y from v where kenh<>'khac'",'h,hl,t'),u['Đổi từ 5% trở lên','Mọi cặp'],.02)
# phí tham chiếu: đếm lại bằng SQL, cửa sổ t-2..t+2
q.execute("create table f1 as select hl,h,tt,kk,nn,nt,t,round(f,2) f from (select hl,h,tt,kk,nn,nt,t,f from v union select hl,h,tt,kk,nn,nt,t-1,f0 from v)")
F_=pd.DataFrame(q.execute("with c as (select "+','.join('v.'+z for z in ('hl','h','tt','kk','nn','nt','t'))+", b.f, v.f fv, count(*) n, min(b.t) t1 from f1 v join f1 b on "+j.format('b')+" and b.nt is not distinct from v.nt and b.t between v.t-2 and v.t+2 group by all), s as (select *, sum(n) over w tong, row_number() over (partition by hl,h,tt,kk,nn,nt,t order by n desc, (f=fv)::int desc, t1) r from c window w as (partition by hl,h,tt,kk,nn,nt,t)) select hl,h,tt,kk,nn,nt,t,f ref from s where r=1 and tong>=4").fetchdf()); q.execute('select 1').fetchall(); q.register('rf',F_)
z=one("select 100*avg((abs(a.ref-b.ref)>.005)::int), 100*avg(doi::int) from v join rf a on "+j.format('a')+" and a.nt is not distinct from v.nt and a.t=v.t join rf b on "+j.format('b')+" and b.nt is not distinct from v.nt and b.t=v.t-1"); u=rd('83_phi_tham_chieu').set_index('Mẫu').loc['Mọi cặp có phí tham chiếu']
so('% đổi phí tham chiếu (dựng từ mẫu cặp)',z[0],u['% đổi phí tham chiếu'],.6); so('% đổi phí báo giá, cùng mẫu',z[1],u['% đổi phí báo giá'],.6)
# so với Cavallo
z=one("with g as (select h,hl,t,max(doi::int) filter(kenh='so') a,max(doi::int) filter(kenh='quay') b,median(f) filter(kenh='so') fa,median(f) filter(kenh='quay') fb from v where kenh<>'khac' group by all having count(distinct kenh)=2) select 100*avg((abs(fa-fb)<.005)::int), 100.0*sum(a*b)/sum(greatest(a,b)) from g"); u=rd('86b_so_voi_cavallo').set_index('Đại lượng')['Giá trị']
so('% ô hai kênh cùng mức phí',z[0],u.iloc[1],.01); so('% đổi ở cả hai kênh khi có đổi',z[1],u.iloc[7],.01)
so('% ô phí kênh số thấp hơn, cùng nhận tiền mặt',one("with g as (select h,hl,t,median(f) filter(kenh='so') fa,median(f) filter(kenh='quay') fb from v where kenh<>'khac' and nn='cash' group by all having count(distinct kenh)=2) select 100*avg((fa<fb-.005)::int) from g")[0],u.iloc[3],.01)
R=pd.DataFrame(L,columns=['Phép kiểm','Tính lại','Trong bài','Khớp']); R.to_csv(os.environ.get('KT','.')+'/2_doi_chieu.csv',index=False,encoding='utf-8-sig'); print(R.round(4).to_string()); print(R.Khớp.sum(),'/',len(R))
