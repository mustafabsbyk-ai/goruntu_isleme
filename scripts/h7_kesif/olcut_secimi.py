import numpy as np,re
from concurrent.futures import ProcessPoolExecutor
from dene3 import *
G={'netlik':r'^(sharp|lapvar|lap\d_(tum|konu)|blok|ten_|yeniden|kenar_yog)','arka plan':r'^lap\d_ap','hareket':r'^(motion|yon_)','gürültü':r'^noise','pozlama/kontrast':r'^(clip|crushed|exposure|parlak|medyan|yayilim|std|entropi|konu_(parlak|std|fark))','renk':r'^(doygun|renkli|sicak)','kadraj':r'^(composition|konu_(alan|mx|y$|yay)|kenar_(mx|y$|yay)|sinir|ust_bos|alt_kenar|simetri|egim|cizgi)','geometri':r'^(geo_|tipik)','yüz':r'^(yuz_|eyes|gaze)'}
g=lambda n:next(k for k,p in G.items() if re.match(p,n))
def loss(m,y): return float(np.mean(np.logaddexp(0,m)-y*m))
def ileri(X,y,s,n,l2=100):
    f=katlar(s,5,1); S=[]; hist=[]
    for _ in range(n):
        b=min(((np.mean([loss(X[f==k][:,S+[c]]@uydur(X[f!=k][:,S+[c]],y[f!=k],l2,it=5),y[f==k]) for k in range(5)]),c) for c in range(X.shape[1]) if c not in S)); S.append(b[1]); hist.append(b[0])
    return S,hist
def is_(a):
    k,X,y,s=a
    if k<0: return k,ileri(X,y,s,20)
    f=katlar(s,10,0); q=f!=k; return k,ileri(X[q],y[q],s[q],20)
if __name__=='__main__':
    X,y,s,sc=kur(D,Pr,F); f=katlar(s,10,0); b=cv(X[:,[F.index(n) for n in ranking.NAMES]],y,s,3); t=cv(X,y,s,100)
    for n in G:
        a=np.array([g(q)!=n for q in F]); o=~a; print(f'{n:<18} çıkarınca {dog(cv(X[:,a],y,s,100),y,.7):.1f}  mevcut+bu grup {dog(cv(np.c_[X[:,o],X[:,[F.index(z) for z in ranking.NAMES]]],y,s,100),y,.7):.1f}')
    # yüzlü/yüzsüz çiftler
    fc={k for k,v in D.items() if np.mean([r['yuz_n']>0 for r in v.values()])>=.5}; q=np.array([z in fc for z in s]); print('yüzlü çift',q.sum(),'mevcut/zengin',dog(b[q],y[q],.7),dog(t[q],y[q],.7),'yüzsüz',dog(b[~q],y[~q],.7),dog(t[~q],y[~q],.7))
    with ProcessPoolExecutor(9) as ex: R=dict(ex.map(is_,[(k,X,y,s) for k in range(-1,10)]))
    for n in (6,8,10,12,15,18,20):
        m=np.zeros(len(y))
        for k in range(10): S=R[k][0][:n]; m[f==k]=X[f==k][:,S]@uydur(X[f!=k][:,S],y[f!=k],100)
        print(n,'ölçüt (iç içe seçim)',round(dog(m,y),1),round(dog(m,y,.7),1),fark(m,b,y,s))
    S,H=R[-1]; w=uydur(X[:,S],y,100); print([(F[c],round(h_,4),round(v,3)) for c,h_,v in zip(S,H,w)])
    import collections; print(collections.Counter(F[c] for k in range(10) for c in R[k][0][:15]).most_common(35))
