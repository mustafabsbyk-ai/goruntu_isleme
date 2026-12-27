"""Eğitim+doğrulama serilerinde seri düzeyinde 10 katlı çapraz doğrulama. Sınama kümesi okunmaz."""
import sys,csv,numpy as np
sys.path.insert(0,'E:/goruntu-isleme-rapor/en_iyi_kare/scripts'); import h5_deney as h
from bestframe import datasets,ranking
def oku(p):
    D={}
    for r in csv.DictReader(open(p,encoding='utf-8')): D.setdefault(int(r['seri']),{})[int(r['kare'])]={k:float(v) if v not in('','nan') else np.nan for k,v in r.items() if k not in('seri','kare')}
    return D
A,B=oku('z3_egitim.csv'),oku('z3_dogrulama.csv'); D={**A,**B}
for part in ('egitim','dogrulama'):   # mevcut 10 ölçüt, raporlanan modelin önbelleğinden
    for r_ in csv.DictReader(open(h.CACHES[part],encoding='utf-8')):
        d=D.get(int(r_['series']),{}).get(int(r_['idx']))
        if d is not None: d.update({n:float(r_[n]) if r_[n] not in('','nan') else np.nan for n in ranking.NAMES+['lapvar_raw']})
F=[k for k in dict.fromkeys(k for d in (A,B) for s in d.values() for r in s.values() for k in r)]
Pr=[(s,i,j,p) for f in h.PAIRS for s,i,j,p,*_ in datasets.triage_pairs(f) if s in D and i in D[s] and j in D[s]]
def kur(D,Pr,F,sc=None,clip=3.):
    Z={}; M={s:np.array([[v[k].get(f,np.nan) for f in F] for k in sorted(v)]) for s,v in D.items()}
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        C={s:m-np.nanmean(m,0) for s,m in M.items()}
        if sc is None: x=np.vstack(list(C.values())); sc=np.sqrt(np.nanmean(np.clip(x,*np.nanpercentile(x,[1,99],axis=0))**2,0))+1e-9
    Z={s:np.nan_to_num(np.clip(c/sc,-clip,clip)) for s,c in C.items()}; I={s:{k:n for n,k in enumerate(sorted(v))} for s,v in D.items()}
    X=np.array([Z[s][I[s][i]]-Z[s][I[s][j]] for s,i,j,p in Pr]); return X,np.array([q[3] for q in Pr]),np.array([q[0] for q in Pr]),sc
def uydur(X,y,l2,w=None,it=30):
    w=np.zeros(X.shape[1]) if w is None else w
    for _ in range(it):
        q=1/(1+np.exp(-X@w)); g=X.T@(q-y)+l2*w; H=(X*(q*(1-q))[:,None]).T@X+l2*np.eye(len(w)); d=np.linalg.solve(H,g); w=w-d
        if abs(d).max()<1e-6: break
    return w
def katlar(s,k=10,seed=0):
    u=np.unique(s); r=np.random.default_rng(seed).permutation(len(u))%k; return r[np.searchsorted(u,s)]
def cv(X,y,s,l2,seed=0):
    f=katlar(s,10,seed); m=np.zeros(len(y))
    for k in range(10): m[f==k]=X[f==k]@uydur(X[f!=k],y[f!=k],l2)
    return m
def dog(m,y,a=0): q=(np.maximum(y,1-y)>=a)&(abs(y-.5)>1e-9); return ((m>0)==(y>.5))[q].mean()*100
def fark(m1,m2,y,s,a=.7,n=4000):
    q=(np.maximum(y,1-y)>=a)&(abs(y-.5)>1e-9); d=(((m1>0)==(y>.5)).astype(float)-((m2>0)==(y>.5)))[q]; u,i=np.unique(s[q],return_inverse=True); c=np.bincount(i); t=np.bincount(i,d); g=np.random.default_rng(0).integers(len(u),size=(n,len(u))); return d.mean()*100,np.percentile(t[g].sum(1)/c[g].sum(1),[2.5,97.5])*100
if __name__=='__main__':
    print(len(D),'seri',len(Pr),'çift',len(F),'ölçüt'); X,y,s,sc=kur(D,Pr,F)
    old=[F.index(n) for n in ranking.NAMES]; net=X[:,F.index('lapvar_raw')]
    b=cv(X[:,old],y,s,3); print('ham netlik',dog(net,y),dog(net,y,.7)); print('mevcut 10 ölçüt BT',dog(b,y),dog(b,y,.7))
    for l2 in (30,100,300,1000,3000): m=cv(X,y,s,l2); print('tüm ölçütler L2',l2,dog(m,y),dog(m,y,.7),fark(m,b,y,s),fark(m,net,y,s))
    q=(np.maximum(y,1-y)>=.7); R=sorted(((abs(dog(X[:,k],y,.7)-50),F[k],dog(X[:,k],y,.7)) for k in range(len(F))),reverse=True); print([(n,round(d,1)) for _,n,d in R[:40]])
    w=uydur(X,y,300); print([(F[k],round(w[k],3)) for k in np.argsort(-abs(w))[:30]])
