"""Zengin klasik ölçütler. kullanım: zengin.py <çıktı.csv> <işçi> <klasör...>"""
import sys,csv,os,math
from concurrent.futures import ProcessPoolExecutor,as_completed
P='E:/goruntu-isleme-rapor/en_iyi_kare'; sys.path.insert(0,P)
import cv2,numpy as np
from bestframe import datasets,features,quality,ranking
from bestframe import config,faces
config.FACE_HIRES=False; faces.haar_faces=lambda img:([],[]); faces.retry_faces=lambda *a,**k:[]
from bestframe.imageio import read_image,to_gray
L=lambda v:float(math.log(1e-6+max(v,0)))
def ek(st,m,info):
    img,g=st['img'],st['gray'].astype(np.float32); h,w=g.shape; o={}
    raw=to_gray(img); s2=info['noise']**2
    mk=np.ones((h,w),bool) if m is None else m>0
    if mk.sum()<100: mk[:]=True
    # çok ölçekli netlik (piramit; tüm kare, konu, arka plan)
    gg=g
    for k in range(4):
        lp=cv2.Laplacian(gg,cv2.CV_32F); e=lp*lp; mm=cv2.resize(mk.astype(np.uint8),(gg.shape[1],gg.shape[0]),interpolation=cv2.INTER_NEAREST)>0
        o[f'lap{k}_tum']=L(e.mean()); o[f'lap{k}_konu']=L(e[mm].mean()) if mm.any() else math.nan
        o[f'lap{k}_ap']=L(e[~mm].mean()) if (~mm).sum()>50 else math.nan
        if k==0:
            b=cv2.resize(e,(12,12),interpolation=cv2.INTER_AREA); q=np.sort(b.ravel())
            o['blok_ust']=L(q[-14:].mean()); o['blok_orta']=L(np.median(q)); o['blok_merkez']=L(b[3:9,3:9].mean())
            o['blok_yayilim']=float((b/b.sum()*np.log(b/b.sum()+1e-12)).sum())
        gg=cv2.pyrDown(gg)
    gx,gy=cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1); mag=np.hypot(gx,gy)
    o['ten_tum']=L((mag**2).mean()); o['ten_ust']=L(np.percentile(mag,99)); o['ten_merkez']=L((mag[h//4:3*h//4,w//4:3*w//4]**2).mean())
    sg=mag>np.percentile(mag,90); b=cv2.GaussianBlur(g,(0,0),2); mb=np.hypot(cv2.Sobel(b,cv2.CV_32F,1,0),cv2.Sobel(b,cv2.CV_32F,0,1))
    o['yeniden_bulanik']=float((mb[sg]/(mag[sg]+1e-3)).mean())
    a=np.histogram(np.arctan2(gy,gx)[sg],36,weights=mag[sg])[0]+1e-6; a/=a.sum(); o['yon_entropi']=float(-(a*np.log(a)).sum())
    # yoğunluk/histogram/renk
    f=raw.astype(np.float32)/255; H=np.histogram(raw,256,(0,256))[0]/raw.size
    p5,p50,p95=np.percentile(f,[5,50,95]); o.update(parlaklik=float(f.mean()),medyan=float(p50),yayilim=float(p95-p5),std=float(f.std()),entropi=float(-(H[H>0]*np.log2(H[H>0])).sum()))
    o['konu_parlak']=float(f[mk].mean()); o['konu_std']=float(f[mk].std()); o['konu_fark']=float(abs(f[mk].mean()-f[~mk].mean())) if (~mk).any() else math.nan
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); o['doygunluk']=float(hsv[...,1].mean()/255)
    B,G,R=[c.astype(np.float32) for c in cv2.split(img)]; rg,yb=R-G,(R+G)/2-B
    o['renklilik']=float((np.hypot(rg.std(),yb.std())+.3*np.hypot(rg.mean(),yb.mean()))/100); lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB).reshape(-1,3).mean(0); o['sicaklik']=float(lab[2]/128)
    # konu maskesi / kadraj
    s=st['smask']>0; o['konu_alan']=float(s.mean())
    c=(mag/mag.sum()); X,Y=np.meshgrid(np.linspace(-1,1,w),np.linspace(-1,1,h)); cx,cy=float((c*X).sum()),float((c*Y).sum())
    o['kenar_mx']=abs(cx); o['kenar_y']=cy; o['kenar_yay']=float(np.sqrt((c*((X-cx)**2+(Y-cy)**2)).sum()))
    if s.any():
        sx,sy=float(X[s].mean()),float(Y[s].mean()); o.update(konu_mx=abs(sx),konu_y=sy,konu_yay=float(np.hypot(X[s].std(),Y[s].std())))
        r=np.concatenate([s[:4].ravel(),s[-4:].ravel(),s[:,:4].ravel(),s[:,-4:].ravel()]); o['sinir']=float(r.mean())
    n=max(4,min(h,w)//12); ed=mag>40; o['kenar_yog']=float(ed.mean()); br=np.ones((h,w),bool); br[n:-n,n:-n]=False; o['sinir_kenar']=float(ed[br].mean()/(ed.mean()+1e-3)); o['ust_bos']=float(ed[:h//3].mean()/(ed.mean()+1e-3)); o['alt_kenar']=float(ed[2*h//3:].mean()/(ed.mean()+1e-3))
    o['simetri']=float(np.corrcoef(cv2.resize(g,(32,32)).ravel(),cv2.resize(g,(32,32))[:,::-1].ravel())[0,1])
    ln=cv2.HoughLinesP(cv2.Canny(raw,60,160),1,np.pi/360,80,minLineLength=w//6,maxLineGap=8)
    if ln is not None:
        ln=ln.reshape(-1,4).astype(float); an=np.degrees(np.arctan2(ln[:,3]-ln[:,1],ln[:,2]-ln[:,0])); le=np.hypot(ln[:,3]-ln[:,1],ln[:,2]-ln[:,0])
        d=np.abs((an+45)%90-45); q=d<15; o['egim']=float(np.average(d[q],weights=le[q])) if q.any() else math.nan; o['cizgi']=L(le.sum()/w)
    # yüz
    F=st['faces']; o['yuz_n']=len(F)
    if F:
        x,y,bw,bh=max(F,key=lambda f:f.box[2]).box; o.update(yuz_boy=L(bw/w),yuz_mx=abs((x+bw/2)/w*2-1),yuz_y=(y+bh/2)/h*2-1,yuz_kenar=min(x,y,w-x-bw,h-y-bh)/bw)
        v=lambda k:[float(z) for z in (k(f) for f in F) if z is not None and z==z]
        for n_,k in (('ear',lambda f:f.ear),('blink',lambda f:getattr(f,'blink',None)),('yaw',lambda f:abs(f.yaw)),('gaze',lambda f:f.gaze),('gulus',lambda f:(getattr(f,'mouth',None) or f.details.get('mouth') or f.details or {}).get('smile'))):
            z=v(k); 
            if z: o['yuz_'+n_]=float(np.mean(z)); o['yuz_'+n_+'_min']=float(min(z))
        cy_,cx_=slice(max(0,y),y+bh),slice(max(0,x),x+bw); r=g[cy_,cx_]
        if r.size>100:
            r=cv2.resize(r,(96,96),interpolation=cv2.INTER_AREA); o['yuz_net']=L(cv2.Laplacian(r,cv2.CV_32F).var()); o['yuz_parlak']=float(f[cy_,cx_].mean()); o['yuz_std']=float(f[cy_,cx_].std())
    return o
def geometri(S):
    """Seri içi benzerlik dönüşümü: yakınlaştırma, kayma, dönme (ORB+RANSAC), kareler arası hareket."""
    n=len(S); orb=cv2.ORB_create(800); G=[cv2.resize(s['gray'],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA) for s in S]; K=[orb.detectAndCompute(g,None) for g in G]; bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    A=np.full((n,n,4),np.nan); N=np.zeros((n,n))
    for i in range(n):
        for j in range(i+1,n):
            if K[i][1] is None or K[j][1] is None: continue
            m=[p[0] for p in bf.knnMatch(K[i][1],K[j][1],k=2) if len(p)==2 and p[0].distance<.78*p[1].distance]
            if len(m)<10: continue
            a=np.float32([K[i][0][q.queryIdx].pt for q in m]);b=np.float32([K[j][0][q.trainIdx].pt for q in m])
            M,inl=cv2.estimateAffinePartial2D(a,b,ransacReprojThreshold=4)
            if M is None or inl.sum()<10: continue
            hh,ww=G[i].shape; z=math.log(math.hypot(M[0,0],M[1,0])+1e-9); r=math.atan2(M[1,0],M[0,0])
            if abs(z)>1.2 or abs(r)>.6: continue
            t=(M@np.array([ww/2,hh/2,1]))-np.array([G[j].shape[1]/2,G[j].shape[0]/2]); v=(z,t[0]/ww,t[1]/hh,r); A[i,j]=v; A[j,i]=[-q for q in v]; N[i,j]=N[j,i]=inl.sum()
    out=[]
    for j in range(n):
        q=~np.isnan(A[:,j,0]); o={'geo_n':int(q.sum()),'geo_eslesme':float(np.log1p(N[:,j].sum()/max(1,n-1)))}
        if q.any(): v=A[q,j].mean(0); o.update(geo_yakin=v[0],geo_x=v[1],geo_y=v[2],geo_don=v[3],geo_uzak=float(np.hypot(v[1],v[2])),geo_adon=abs(v[3]))
        out.append(o)
    T=np.array([cv2.resize(s['img'],(24,24),interpolation=cv2.INTER_AREA).ravel()/255. for s in S]); d=np.sqrt(((T[:,None]-T[None])**2).mean(2)); 
    for j in range(n): out[j]['tipiklik']=float(d[j].sum()/max(1,n-1))
    return out
def seri(sid,fr):
    cv2.setNumThreads(1); ks=sorted(fr); im=[read_image(fr[k]) for k in ks]; tut=[]; om=features.measure
    def yaka(st,roi=None,kind=None,**k):
        f,i=om(st,roi,kind,**k); tut.append((st,roi,f,i)); return f,i
    features.measure=yaka; features.compute_series(im); features.measure=om
    ge=geometri([t[0] for t in tut]); R=[]
    for k,(st,roi,f,i),g in zip(ks,tut,ge): i=dict(i,noise=f['noise_sigma']); R.append({'seri':sid,'kare':k,'lapvar_raw':i['lapvar_raw'],**f,**ek(st,roi,i),**g})
    return R
if __name__=='__main__':
    out=sys.argv[1]; assert not os.path.exists(out)
    J={}
    for d in sys.argv[3:]: J.update(datasets.triage_series(d))
    lim=int(os.environ.get('LIM',0)); it=sorted(J.items())[:lim or None]; R=[]
    with ProcessPoolExecutor(int(sys.argv[2])) as ex:
        for n,f in enumerate(as_completed([ex.submit(seri,*x) for x in it]),1):
            R+=f.result()
            if n%200==0: print(n,flush=True)
    F=list(dict.fromkeys(k for r in R for k in r))
    with open(out,'w',newline='',encoding='utf-8') as o: w=csv.DictWriter(o,F,restval='nan'); w.writeheader(); w.writerows(sorted(R,key=lambda r:(r['seri'],r['kare'])))
    print(len(R),len(F))
