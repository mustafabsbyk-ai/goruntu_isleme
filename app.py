"""Yerel web arayüzü: fotoğraflar tarayıcıdan yüklenir ya da klasör yolu girilir; her seri için seçim ve
ölçüt katkı dökümü gösterilir.

    python app.py            ->  http://127.0.0.1:5000  (yalnızca bu bilgisayar)
    python app.py --ag       ->  aynı Wi-Fi'deki telefon da açabilir; telefondan çekip yükleme için.
                                 Ağdan gelen isteklerde klasör yolu kutusu kapalıdır (yalnızca yükleme).

Yüklenen fotoğraflar yuklemeler/<tarih_saat>/ altına kaydedilir; hiçbir dosya silinmez.

Tarayıcıda JavaScript açıksa iş arka planda yürür: /basla işi başlatır, /durum/<id> ilerlemeyi verir,
/rapor/<id> sonucu tek dosyalık HTML, /secilenler/<id> işaretlenen kareleri ZIP olarak indirir. JavaScript kapalıysa form doğrudan / adresine gönderilir.
"""
import argparse
import html
import re
import secrets
import socket
import sys
import tempfile
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from bestframe.imageio import HEIF_EXTS, IMAGE_EXTS, list_images
from bestframe.pipeline import process_folder
from bestframe.gorunum import CEMBER, CSS, SHARED_JS
from bestframe.report import render_body, render_html

ROOT = Path(__file__).resolve().parent
UPLOADS = ROOT / "yuklemeler"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 600 * 1024 * 1024   # 600 MB

JOBS = {}                       # iş kimliği -> durum sözlüğü (yalnızca bellekte)
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()     # MediaPipe/OpenCV nesneleri paylaşıldığı için aynı anda tek iş yürür
MAX_JOBS = 12

UI_CSS = r"""
.bant{background:radial-gradient(90% 130% at 82% 30%,#16308a 0,transparent 62%),linear-gradient(180deg,var(--ana2),var(--ana) 70%);color:var(--anayazi);overflow:clip}
.tepe{display:flex;justify-content:space-between;align-items:center;gap:14px;padding-block:20px 14px;position:relative;z-index:1}
.tepe b{display:flex;align-items:center;gap:.4em;font:700 clamp(25px,3.5vw,42px)/1.1 Unbounded,"Segoe UI",sans-serif;letter-spacing:-.02em}
.tepe b::before{content:"";flex:none;width:1.15em;aspect-ratio:1;border-radius:50%;background:radial-gradient(circle,#050d2b 0 22%,transparent 23% 34%,#050d2b 35% 46%,transparent 47%),conic-gradient(from 210deg,#4de8ff,#7c9bff,#c77dff,#ff86c4,#ffd68a,#4de8ff)}
.tepe button{min-height:44px;background:transparent;border:0;color:inherit;font:inherit;font-size:15px;text-decoration:underline;
text-underline-offset:4px;cursor:pointer}
.giris{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:24px 64px;align-items:center;padding-block:34px 132px;position:relative;isolation:isolate}
.giris h1{font-size:clamp(36px,6.1vw,80px);line-height:1.06;font-weight:800;letter-spacing:-.035em;padding-bottom:.08em;color:transparent;
background:var(--yanar) calc(var(--px,30)*1%) 0/170% 100%;-webkit-background-clip:text;background-clip:text;animation:parla 2.4s .2s cubic-bezier(.3,.1,.2,1) backwards}
@keyframes parla{from{background-position:140% 0}}
.giris p{font-size:19px;max-width:33em;margin:20px 0 0;color:#d3def8}
/* objektif kaplaması: halkalar yalnızca döndürülür (transform), yeniden çizilmez */
.giris::before{content:"";position:absolute;z-index:-1;width:min(900px,120vw);aspect-ratio:1;right:max(-180px,-14vw);top:50%;margin-top:max(-480px,-64vw);border-radius:50%;opacity:.62;
background:conic-gradient(#4de8ff,#3b62ff 14%,#c77dff 30%,#ff86c4 42%,#ffd68a 50%,#1b3bb5 62%,#4de8ff 76%,#8a5cff 90%,#4de8ff);
-webkit-mask:radial-gradient(closest-side,transparent 52%,rgba(0,0,0,.28) 52.4% 60%,transparent 60.4% 63%,#000 63.3% 64.4%,transparent 64.8% 76%,rgba(0,0,0,.4) 76.3% 88%,transparent 88.4% 94%,#000 94.4% 95.4%,transparent 95.8%);
mask:radial-gradient(closest-side,transparent 52%,rgba(0,0,0,.28) 52.4% 60%,transparent 60.4% 63%,#000 63.3% 64.4%,transparent 64.8% 76%,rgba(0,0,0,.4) 76.3% 88%,transparent 88.4% 94%,#000 94.4% 95.4%,transparent 95.8%);
animation:don 60s linear infinite;will-change:transform}
@keyframes don{to{transform:rotate(1turn)}}
body:has(.banyo.on) .giris::before{animation-play-state:paused}
.ornek{background:var(--film);color:var(--filmyazi);transform:rotate(-1.6deg);padding:30px 12px;display:grid;
grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 14px;position:relative;box-shadow:0 30px 70px -20px rgba(1,4,22,.9);
background-image:repeating-linear-gradient(90deg,transparent 0 10px,#2a4296 10px 22px,transparent 22px 31px),
repeating-linear-gradient(90deg,transparent 0 10px,#2a4296 10px 22px,transparent 22px 31px);
background-size:100% 11px;background-position:0 9px,0 calc(100% - 9px);background-repeat:no-repeat}
/* film yüzeyindeki yansıma imleçle kayar */
.ornek::after{content:"";position:absolute;inset:0;pointer-events:none;mix-blend-mode:screen;opacity:.5;
background:linear-gradient(115deg,transparent 30%,#4de8ff66 40%,#c77dff77 48%,#ff86c466 55%,#ffd68a55 61%,transparent 70%) calc(var(--px,30)*1%) 0/240% 100% no-repeat}
.ornek div{position:relative}.ornek svg.r{display:block;width:100%;height:auto}
.ornek span{position:absolute;left:10px;bottom:7px;font-size:clamp(11px,1.15vw,14px);color:#fff;text-shadow:0 1px 4px #000,0 0 10px #0008}
.ornek .cember{inset:-5%;width:110%;height:110%}.ornek .cember path{stroke:url(#halka0);stroke-width:2.4}
.ornek .dalga{animation:dalga 5s ease-in-out infinite alternate}@keyframes dalga{to{transform:translateX(-7px)}}
.ornek .vapur{animation:vapur 7s ease-in-out infinite alternate}@keyframes vapur{to{transform:translate(9px,1px)}}
.masa{background:linear-gradient(var(--kagit),var(--kagit)) padding-box,var(--yanar) border-box;border:2px solid transparent;border-radius:14px;padding:22px clamp(16px,2.6vw,32px) 26px;margin-top:-84px;position:relative;
box-shadow:0 26px 60px -24px rgba(1,4,22,.8)}
.sekmeler{display:flex;gap:26px;margin-bottom:18px;border-bottom:1.5px solid var(--cizgi)}
.sekme{min-height:44px;padding:0 0 4px;border:0;border-bottom:4px solid transparent;margin-bottom:-1.5px;background:none;color:var(--soluk);font-size:14px;font-weight:500;cursor:pointer}
.sekme.on{color:var(--ink);border-color:var(--kalem)}
.bolme{display:none}.bolme.on{display:block}
.birak{position:relative;display:flex;flex-wrap:wrap;align-items:center;gap:12px 24px;min-height:128px;padding:20px 24px;border:2px dashed var(--soluk);
border-radius:5px;cursor:pointer;transition:background .15s,border-color .15s}
.birak:hover,.birak.ust2{border-color:var(--kalem);background:var(--masa)}
.birak input{position:absolute;inset:0;width:100%;opacity:0;cursor:pointer}
.birak:focus-within{outline:3px solid var(--kenar);outline-offset:2px}
.birak svg{width:86px;flex:none;transition:transform .25s}.birak:hover svg,.birak.ust2 svg{transform:rotate(-5deg) translateY(-3px)}
.birak strong{display:block;font:500 17px/1.35 Unbounded,"Segoe UI",sans-serif;margin-bottom:4px}.birak small{font-size:15px;color:var(--soluk)}
.onizle{display:flex;flex-wrap:wrap;gap:7px;margin-top:14px}.onizle:empty{display:none}
.onizle>*{width:74px;height:74px;object-fit:cover;background:var(--film);color:var(--filmyazi);display:grid;place-items:center;font-size:13px}
.onizle{max-height:340px;overflow-y:auto}.onizle>.kare{position:relative;width:96px;height:96px}
.onizle>.kare>:first-child{width:100%;height:100%;object-fit:cover;display:grid;place-items:center}
.kare .sil{position:absolute;top:0;right:0;width:32px;height:32px;padding:0;border:0;background:rgba(0,0,0,.72);color:#fff;font:700 20px/1 "Segoe UI",sans-serif;cursor:pointer}
.kare .sil:hover,.kare .sil:focus-visible{background:#b3245c}.kare .sil:focus-visible,.onizle .daha:focus-visible{outline:3px solid var(--kenar);outline-offset:-3px}
.onizle .daha{width:96px;height:96px;border:0;font:inherit;font-size:15px;cursor:pointer}
.temizle{min-height:44px;padding:0;border:0;background:none;color:var(--ink);font:inherit;text-decoration:underline;text-underline-offset:4px;cursor:pointer}.temizle[hidden]{display:none}
.satir{display:flex;gap:10px 22px;align-items:center;flex-wrap:wrap;margin-top:18px}
.satir .bilgi{flex:1 1 200px;color:var(--soluk)}
input[type=text]{width:100%;min-height:50px;padding:10px 14px;border:1.5px solid var(--soluk);border-radius:5px;background:var(--masa);color:var(--ink);font:inherit}
.hata{border:1.5px solid var(--eksi);border-radius:5px;padding:11px 15px;margin:16px 0 0}
.banyo{display:none}.banyo.on{display:block}
.banyo h2{margin-bottom:3px}.banyo p{margin:0;color:var(--soluk);font-variant-numeric:tabular-nums}
.kuvet{display:flex;flex-wrap:wrap;gap:8px;background:#050d2b;padding:16px;margin:16px 0 12px;border-radius:5px;min-height:122px}
.kuvet>*{width:88px;height:88px;object-fit:cover;background:#27408f;filter:sepia(1) saturate(4) hue-rotate(185deg) brightness(.42) contrast(.75);transition:filter 1.2s ease}
.kuvet>.cikti{filter:none}.kuvet>div.cikti{background:#dfe8ff}
.kuvet>.sirada{animation:calkala 1s ease-in-out infinite alternate}@keyframes calkala{from{transform:rotate(-2deg)}to{transform:rotate(2deg) translateY(-3px)}}
.ray{height:6px;background:var(--cizgi)}.ray i{display:block;height:100%;width:1%;background:var(--yanar) 0 0/100vw 100%;transition:width .4s}
.arac{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between;padding-top:36px}
.arac h1{width:fit-content;padding-bottom:.08em}
:root:not([data-theme=light]) .arac h1{color:transparent;background:var(--yanar);-webkit-background-clip:text;background-clip:text}
.arac div{display:flex;gap:10px;flex-wrap:wrap}
.nasil{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px 48px;padding-block:52px 60px}
.nasil h3{font-size:16px;font-weight:500;margin:0 0 8px}.nasil p{margin:0;color:var(--soluk)}
@media (max-width:820px){.giris::before{top:auto;bottom:-60px;margin:0;opacity:.4}.giris{padding-top:20px;grid-template-columns:minmax(0,1fr)}.nasil{grid-template-columns:minmax(0,1fr)}}
"""

# Açılıştaki örnek şerit: aynı sahnenin dört çekimi (çizim; gerçek fotoğraf kullanılmaz).
SAHNE = """<svg class=r viewBox="0 0 240 150" aria-hidden=true><use href="#manzara" {ek}/>{ust}</svg>"""
ORNEK = ("<div class=ornek role=img aria-label='Aynı sahnenin dört karesi; net olan işaretli'>"
         "<div>" + SAHNE.format(ek='filter="url(#bul)"', ust="") + "<span class=el>bulanık</span></div>"
         "<div>" + SAHNE.format(ek="", ust='<rect width=240 height=150 fill="#04090d" opacity=".74"/>') + "<span class=el>karanlık</span></div>"
         "<div>" + SAHNE.format(ek="", ust="") + "<span class=el>bu kalsın</span>" + CEMBER.replace("halka", "halka0") + "</div>"
         "<div>" + SAHNE.format(ek="", ust='<rect width=240 height=150 fill="#fff" opacity=".7"/>') + "<span class=el>patlamış</span></div></div>"
         """<svg width=0 height=0 style="position:absolute" aria-hidden=true><defs>
<filter id=bul x="0" y="0" width="1" height="1"><feGaussianBlur stdDeviation="5 1.2"/></filter>
<linearGradient id=gok x1=0 y1=0 x2=0 y2=1><stop offset=0 stop-color="#5fb2d6"/><stop offset=1 stop-color="#fbe3b4"/></linearGradient>
<linearGradient id=su x1=0 y1=0 x2=0 y2=1><stop offset=0 stop-color="#2c8ea3"/><stop offset=1 stop-color="#0d4d66"/></linearGradient>
<g id=manzara><rect width=240 height=150 fill="url(#gok)"/><circle cx=62 cy=46 r=13 fill="#fff4cf"/>
<path d="M0 88C30 66 52 74 78 80c24-18 50-22 84-4 26-8 50-8 78 4v24H0z" fill="#6f9aa0"/>
<path d="M0 92c40-10 70-8 110-3s90-5 130 1v20H0z" fill="#466f6c"/><rect y=98 width=240 height=52 fill="url(#su)"/>
<g><path d="M196 104V52l4-5h9l4 5v52z" fill="#f6f1e6"/><path d="M205 47h4l4 5v52h-8z" fill="#cfc5b4"/><path d="M196 63h17v10h-17zM196 84h17v10h-17z" fill="#d2402c"/>
<path d="M198 47h13v-8h-13z" fill="#ffe08a"/><path d="M196 39l8.500-8 8.500 8z" fill="#8d2a1c"/><path d="M178 112c4-10 14-10 26-10s22 1 26 10z" fill="#3b4d49"/></g>
<g class=vapur><path d="M62 104h86l-9 17H73z" fill="#f7f7f2"/><path d="M71 115h71l-3 6H73z" fill="#1d3d55"/><path d="M76 92h58v12H76z" fill="#fff"/><path d="M84 81h36v11H84z" fill="#f1ede2"/>
<path d="M80 95h5v5h-5zM89 95h5v5h-5zM98 95h5v5h-5zM107 95h5v5h-5zM116 95h5v5h-5zM125 95h5v5h-5zM89 84h5v5h-5zM98 84h5v5h-5zM107 84h5v5h-5z" fill="#2d5873"/>
<path d="M99 67h9v14h-9z" fill="#e4a92c"/><path d="M99 67h9v4h-9z" fill="#1c2b33"/></g>
<g class=dalga fill=none stroke="#bfe3e4" stroke-width=2 stroke-linecap=round opacity=.75><path d="M14 127q7-5 14 0t14 0M92 134q7-5 14 0t14 0M168 129q7-5 14 0t14 0M50 142q7-5 14 0t14 0M200 141q7-5 14 0t14 0"/></g>
<path d="M128 38q6-7 11 0 5-7 11 0M150 52q4-5 8 0 4-5 8 0" fill=none stroke="#27424d" stroke-width=2.200 stroke-linecap=round /></g></defs></svg>""")

PAGE = r"""<!doctype html><html lang=tr><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>En İyi Kare</title>
<link rel=icon href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath fill='%23071233' d='M2 5h28v22H2z'/%3E%3Cpath fill='%23fbfbf8' d='M8 10h16v12H8z'/%3E%3Cellipse cx='16' cy='16' rx='11' ry='8' fill='none' stroke='%23c77dff' stroke-width='3'/%3E%3C/svg%3E">
<script>try{var t=localStorage.getItem('gorunum');if(t)document.documentElement.dataset.theme=t}catch(e){}</script>
<style>@@CSS@@ @@UICSS@@</style></head><body>
<header class=bant><div class="kap tepe"><b>En İyi Kare</b><button type=button id=tema>Işığı değiştir</button></div>
<div class="kap giris" id=tanitim><div><h1>Hangisi kalsın?</h1>
<p>Aynı anın art arda çekilmiş fotoğraflarını bırakın. Program onları sahnelere ayırır, her sahnede kalacak kareyi işaretler
ve nedenini yazar. Fark çok küçükse kararı size bırakır.</p></div>@@ORNEK@@</div></header>
<main class=kap>
<section class=masa id=masa><div id=giris>
@@TABS@@
<div class="bolme on" data-b=yukle><form class=is method=post enctype=multipart/form-data action="/">
<label class=birak id=birak><input type=file name=photos id=photos multiple accept="image/*,.heic,.heif">
<svg viewBox="0 0 86 70" aria-hidden=true><g stroke="var(--ink)" stroke-width=2 fill="var(--kagit)"><path d="M8 17l46-9 8 42-46 9z"/><path d="M22 14h48v44H22z"/></g>
<path d="M27 19h38v28H27z" fill="var(--ana)"/><path d="M27 47l12-14 9 9 6-5 11 10z" fill="var(--kenar)"/><circle cx=56 cy=27 r=4 fill="var(--kagit)"/></svg>
<span><strong>Fotoğrafları buraya bırakın ya da tıklayıp seçin</strong><small>JPG, PNG, WEBP veya HEIC. Fotoğraflar bu bilgisayarda kalır.</small></span></label>
<div class=onizle id=onizle></div>
<div class=satir><span class=bilgi id=bilgi>Henüz fotoğraf seçilmedi.</span>
<button type=button class=temizle id=temizle hidden>Tümünü kaldır</button>
<label class=tut><input type=checkbox name=nocluster @@NC@@>Hepsi aynı sahne</label><button class="dugme dolu">Kareleri incele</button></div></form></div>
@@FOLDER@@
<div id=hata role=alert>@@ERR@@</div></div>
<div class=banyo id=banyo aria-live=polite><h2 id=asama>Hazırlanıyor</h2><p><span id=sayi></span> <span id=sure></span></p>
<div class=kuvet id=kuvet></div><div class=ray><i id=ray></i></div></div></section>
<div id=sonuc>@@RESULT@@</div>
<section class=nasil id=nasil>
<div><h3>Netlik ve ışık</h3><p>Kumlanma netlik sanılmaz. Karanlık kare önce aydınlatılıp değerlendirilir, beyaza patlayan bölge ise kusur sayılır.</p></div>
<div><h3>Gözler ve ifade</h3><p>Kapalı ya da kısık göz, dönük baş ve konuşurken açık kalmış ağız aranır. Her kişi kendi diğer kareleriyle karşılaştırılır.</p></div>
<div><h3>Son söz sizde</h3><p>Öneriyi değiştirebilir, tutmak istediğiniz kareleri işaretleyip birlikte indirebilirsiniz.</p></div></section>
</main>
<script>@@SHAREDJS@@</script>
<script>
(function(){
var $=function(s){return document.querySelector(s)},hepsi=function(s){return [].slice.call(document.querySelectorAll(s))};
$('#tema').onclick=function(){var r=document.documentElement,c=r.dataset.theme||'dark',
  n=c==='light'?'dark':'light';r.dataset.theme=n;try{localStorage.setItem('gorunum',n)}catch(e){}};
hepsi('.sekme').forEach(function(t){t.onclick=function(){hepsi('.sekme,.bolme').forEach(function(e){e.classList.toggle('on',e.dataset.b===t.dataset.b)})}});
// Başlık ve film üzerindeki yansıma imleci izler; fare yoksa durağan kalır.
$('.bant').addEventListener('pointermove',function(ev){this.style.setProperty('--px',(ev.clientX/innerWidth*100).toFixed(1))});
var birak=$('#birak'),sec=$('#photos'),url=[],hepsiAcik=false;
function kucuk(f,k){var e;if(url[k]){e=new Image();e.src=url[k];e.alt=''}else{e=document.createElement('div');e.textContent=f?(f.name.split('.').pop()||'').toUpperCase():''}return e}
function goster(){url.forEach(function(u){if(u)URL.revokeObjectURL(u)});hepsiAcik=false;
  url=[].slice.call(sec.files||[]).map(function(f){return /^image\/(jpeg|png|webp|gif|bmp)$/.test(f.type)?URL.createObjectURL(f):null});ciz()}
// Kare yalnızca seçimden çıkarılır; bilgisayardaki özgün dosyaya dokunulmaz.
function kaldir(i){var d=new DataTransfer();[].slice.call(sec.files).forEach(function(f,k){if(k!==i)d.items.add(f)});
  if(url[i])URL.revokeObjectURL(url[i]);url.splice(i,1);sec.files=d.files;ciz();
  var b=hepsi('#onizle .sil');(b[Math.min(i,b.length-1)]||sec).focus()}
function ciz(){var fs=[].slice.call(sec.files||[]),mb=0,y=$('#onizle'),ust=y.scrollTop,g=hepsiAcik?fs.length:Math.min(fs.length,24);y.textContent='';
  fs.forEach(function(f,i){mb+=f.size;if(i>=g)return;var k=document.createElement('div'),b=document.createElement('button');k.className='kare';k.title=f.name;
    b.type='button';b.className='sil';b.textContent='×';b.title='Seçimden kaldır';b.setAttribute('aria-label',f.name+' fotoğrafını seçimden kaldır');
    b.onclick=function(){kaldir(i)};k.appendChild(kucuk(f,i));k.appendChild(b);y.appendChild(k)});
  if(fs.length>g){var m=document.createElement('button');m.type='button';m.className='daha';m.textContent='+'+(fs.length-g);m.title='Kalan fotoğrafları göster';
    m.setAttribute('aria-label','Kalan '+(fs.length-g)+' fotoğrafı göster');m.onclick=function(){hepsiAcik=true;ciz();hepsi('#onizle .sil')[g].focus()};y.appendChild(m)}
  y.scrollTop=ust;$('#temizle').hidden=!fs.length;
  $('#bilgi').textContent=fs.length?fs.length+' fotoğraf, '+(mb/1048576).toFixed(1).replace('.',',')+' MB':'Henüz fotoğraf seçilmedi.'}
['dragenter','dragover'].forEach(function(e){birak.addEventListener(e,function(ev){ev.preventDefault();birak.classList.add('ust2')})});
['dragleave','drop'].forEach(function(e){birak.addEventListener(e,function(ev){ev.preventDefault();birak.classList.remove('ust2')})});
birak.addEventListener('drop',function(ev){if(ev.dataTransfer.files.length){sec.files=ev.dataTransfer.files;goster()}});
sec.addEventListener('change',goster);
$('#temizle').onclick=function(){sec.value='';goster();sec.focus()};

var t0=0,saat=null;
function kuvet(n,dosyali){var k=$('#kuvet'),g=Math.min(n,40);k.textContent='';for(var i=0;i<g;i++)k.appendChild(kucuk(dosyali?sec.files[i]:null,dosyali?i:-1))}
function ilerle(ad,oran,sayi,biten){$('#asama').textContent=ad;$('#ray').style.width=Math.max(1,Math.min(100,oran*100))+'%';$('#sayi').textContent=sayi||'';
  hepsi('#kuvet>*').forEach(function(e,i,h){var s=biten*h.length;e.classList.toggle('cikti',i+1<=s);e.classList.toggle('sirada',biten<1&&i===Math.floor(s))})}
function basla(){$('#giris').style.display='none';$('#banyo').classList.add('on');$('#sonuc').textContent='';t0=Date.now();
  saat=setInterval(function(){$('#sure').textContent=Math.round((Date.now()-t0)/1000)+' saniye'},500)}
function bitir(){clearInterval(saat);$('#banyo').classList.remove('on');$('#giris').style.display=''}
function hata(m){bitir();var p=document.createElement('p');p.className='hata';p.textContent=m;$('#hata').replaceChildren(p)}
function gonder(fd){return new Promise(function(ok,no){var x=new XMLHttpRequest();x.open('POST','/basla');
  x.upload.onprogress=function(e){if(e.lengthComputable){var k=e.loaded/e.total;ilerle('Fotoğraflar aktarılıyor',k*0.2,'%'+Math.round(k*100),0)}};
  x.onload=function(){var j;try{j=JSON.parse(x.responseText)}catch(_){j={error:'Sunucu yanıtı okunamadı ('+x.status+').'}}
    x.status===200&&j.id?ok(j):no(new Error(j.error||('Hata '+x.status)))};
  x.onerror=function(){no(new Error('Sunucuya bağlanılamadı. Program penceresi (baslat.bat) açık mı?'))};x.send(fd)})}
function bekle(ms){return new Promise(function(r){setTimeout(r,ms)})}
async function izle(id){for(;;){var j=await (await fetch('/durum/'+id)).json();
  if(j.state==='done')return j;if(j.state==='error')throw new Error(j.error);
  var k=j.total?j.done/j.total:0;ilerle(j.stage,0.2+0.78*k,j.total?j.done+' / '+j.total+' kare,':'',k);await bekle(400)}}
hepsi('form.is').forEach(function(f){f.addEventListener('submit',async function(ev){
  ev.preventDefault();$('#hata').textContent='';var dosyali=!!f.querySelector('#photos'),fd=new FormData(f);
  if(dosyali&&!sec.files.length){hata('Önce fotoğraf seçin.');return}
  basla();kuvet(dosyali?sec.files.length:0,dosyali);ilerle('Fotoğraflar aktarılıyor',0.01,'',0);
  try{var s=await gonder(fd);if(!dosyali)kuvet(s.total,false);var j=await izle(s.id);ilerle('Hazır',1,'',1);await bekle(900);bitir();sonuc(s.id,j)}
  catch(e){hata(e.message)}})});
function sonuc(id,j){var el=$('#sonuc');$('#tanitim').style.display=$('#masa').style.display=$('#nasil').style.display='none';
  el.innerHTML='<div class=arac><h1>Seçilen kareler</h1><div><button class="dugme dolu" type=button id=indir></button>'+
    '<a class=dugme href="/rapor/'+id+'">Raporu indir</a><button class=dugme type=button id=yeni>Yeni fotoğraflar</button></div></div>'+j.html;
  function say(){var n=hepsi('.tutk:checked').length;$('#indir').textContent=n?'Tutulan '+n+' fotoğrafı indir':'Kare işaretleyin';$('#indir').disabled=!n}
  el.onchange=say;say();
  $('#indir').onclick=function(){location.href='/secilenler/'+id+'?k='+hepsi('.tutk:checked').map(function(c){return c.value}).join(',')};
  $('#yeni').onclick=function(){el.textContent='';$('#tanitim').style.display=$('#masa').style.display=$('#nasil').style.display='';
    hepsi('form.is').forEach(function(f){f.reset()});goster();scrollTo(0,0)};scrollTo(0,0)}
})();
</script></body></html>"""

TABS = """<div class=sekmeler><button type=button class="sekme on" data-b=yukle>Fotoğraf seç</button>
<button type=button class=sekme data-b=klasor>Klasör aç</button></div>"""

FOLDER_FORM = r"""<div class=bolme data-b=klasor><form class=is method=post action="/">
<label for=folder>Fotoğrafların bulunduğu klasör</label>
<input type=text name=folder id=folder placeholder="C:\Fotograflar\tatil" value="{folder}">
<div class=satir><span class=bilgi>Fotoğraflar yerinden okunur, kopyalanmaz ve değiştirilmez.</span>
<label class=tut><input type=checkbox name=nocluster {nc}>Hepsi aynı sahne</label><button class="dugme dolu">Kareleri incele</button></div></form></div>"""


def is_local():
    return request.remote_addr in ("127.0.0.1", "::1")


def safe_name(name, used):
    """Yüklenen dosya adını yalnızca ad kısmına indirir, sorunlu karakterleri atar, çakışmayı önler."""
    name = Path(name.replace("\\", "/")).name
    stem, ext = Path(name).stem, Path(name).suffix.lower()
    stem = re.sub(r"[^\w\-. ]", "_", stem).strip(" .") or "kare"
    cand, k = f"{stem}{ext}", 2
    while cand.lower() in used:
        cand, k = f"{stem}_{k}{ext}", k + 1
    used.add(cand.lower())
    return cand


def save_uploads(files):
    files = [f for f in files if f and f.filename]
    ok = [f for f in files if Path(f.filename).suffix.lower() in IMAGE_EXTS | HEIF_EXTS]
    if not ok:
        raise FileNotFoundError("Görüntü dosyası seçilmedi (jpg, png, webp, heic ...).")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out, k = UPLOADS / stamp, 2
    while out.exists():
        out, k = UPLOADS / f"{stamp}_{k}", k + 1
    out.mkdir(parents=True)
    used = set()
    for f in ok:
        f.save(out / safe_name(f.filename, used))
    skipped = [f"atlandı: {f.filename} (görüntü değil)" for f in files if f not in ok]
    return out, skipped


def prepare_target():
    """İstekteki yüklemeleri kaydeder ya da (yalnızca bu bilgisayardan) klasör yolunu doğrular."""
    local = is_local()
    folder = request.form.get("folder", "").strip().strip('"') if local else ""
    warnings = []
    uploads = request.files.getlist("photos")
    if any(f.filename for f in uploads):
        target, warnings = save_uploads(uploads)
    elif local and folder:
        target = Path(folder)
        if not target.is_dir():
            raise FileNotFoundError(f"Klasör bulunamadı: {folder}")
    else:
        raise FileNotFoundError("Fotoğraf seçin" + (" ya da klasör yolu girin." if local else "."))
    return target, warnings


def render_page(result="", err="", folder="", nc=False):
    local = is_local()
    chk = "checked" if nc else ""
    folder_form = FOLDER_FORM.format(folder=html.escape(folder), nc=chk) if local else ""
    return (PAGE.replace("@@CSS@@", CSS).replace("@@UICSS@@", UI_CSS).replace("@@SHAREDJS@@", SHARED_JS)
            .replace("@@ORNEK@@", ORNEK).replace("@@TABS@@", TABS if local else "").replace("@@FOLDER@@", folder_form)
            .replace("@@NC@@", chk).replace("@@ERR@@", f"<p class=hata>{html.escape(err)}</p>" if err else "")
            .replace("@@RESULT@@", result))


@app.route("/", methods=["GET", "POST"])
def index():
    """JavaScript kapalıyken kullanılan eşzamanlı yol; JS açıkken form /basla'ya gider."""
    folder = request.form.get("folder", "").strip().strip('"') if is_local() else ""
    nc = bool(request.form.get("nocluster"))
    result = err = ""
    if request.method == "POST":
        try:
            target, warnings = prepare_target()
            res = process_folder(target, warnings=warnings, cluster=not nc)
            result = render_body(res, warnings)
        except Exception as e:  # arayüzde kullanıcıya göster
            err = str(e)
    return render_page(result, err, folder, nc)


def _run_job(job, target, warnings, cluster):
    def progress(done, total):
        job.update(stage="Kareler inceleniyor", done=done, total=total)

    with RUN_LOCK:
        try:
            job["stage"] = "Fotoğraflar okunuyor, sahneler gruplanıyor"
            res = process_folder(target, warnings=warnings, cluster=cluster, progress=progress)
            job["stage"] = "Rapor hazırlanıyor"
            job.update(html=render_body(res, warnings, live=True),
                       report=render_html(res, title="Seçilen kareler", warnings=warnings),
                       paths=[[f.path for f in r.frames] for r in res], state="done", finished=time.time())
        except Exception as e:  # kullanıcıya gösterilir
            job.update(state="error", error=str(e), finished=time.time())


@app.post("/basla")
def start_job():
    try:
        target, warnings = prepare_target()
        total = len(list_images(target))
        if not total:
            raise FileNotFoundError(f"Klasörde okunabilen görüntü yok: {target}")
    except Exception as e:
        return jsonify(error=str(e)), 400
    job_id = secrets.token_urlsafe(12)
    job = {"state": "running", "stage": "Sırada bekleniyor", "done": 0, "total": total,
           "stamp": datetime.now().strftime("%Y%m%d_%H%M%S")}
    with JOBS_LOCK:
        JOBS[job_id] = job
        finished = sorted((j.get("finished", 0), k) for k, j in JOBS.items() if j["state"] != "running")
        for _, k in finished[:max(0, len(JOBS) - MAX_JOBS)]:   # yalnızca bellekteki eski sonuçlar bırakılır
            JOBS.pop(k, None)
    threading.Thread(target=_run_job, args=(job, target, warnings, not request.form.get("nocluster")),
                     daemon=True).start()
    return jsonify(id=job_id, total=total)


@app.get("/durum/<job_id>")
def job_status(job_id):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(state="error", error="İş bulunamadı (sunucu yeniden başlatılmış olabilir)."), 404
    return jsonify({k: v for k, v in job.items() if k not in ("report", "paths")})


@app.get("/rapor/<job_id>")
def job_report(job_id):
    job = JOBS.get(job_id)
    if not job or job["state"] != "done":
        return "Rapor bulunamadı.", 404
    return Response(job["report"], mimetype="text/html",
                    headers={"Content-Disposition": f"attachment; filename=en_iyi_kare_rapor_{job['stamp']}.html"})


@app.get("/secilenler/<job_id>")
def job_kept(job_id):
    """Kullanıcının işaretlediği kareleri özgün hâlleriyle tek ZIP dosyasında verir (?k=sahne:kare,...)."""
    job = JOBS.get(job_id)
    if not job or job["state"] != "done":
        return "Sonuç bulunamadı.", 404
    try:
        keys = [tuple(map(int, t.split(":"))) for t in request.args.get("k", "").split(",") if t]
        if any(i < 0 or j < 0 for i, j in keys):
            raise ValueError
        chosen = [job["paths"][i][j] for i, j in dict.fromkeys(keys)]
    except (ValueError, IndexError):
        return "Geçersiz seçim.", 400
    if not chosen:
        return "Kare işaretlenmedi.", 400
    tmp, used = tempfile.TemporaryFile(), set()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:   # fotoğraflar zaten sıkıştırılmış
        for p in chosen:
            z.write(p, safe_name(p.name, used))
    tmp.seek(0)
    return send_file(tmp, mimetype="application/zip", as_attachment=True,
                     download_name=f"secilen_kareler_{job['stamp']}.zip")


@app.errorhandler(413)
def too_large(_):
    if request.path == "/basla":
        return jsonify(error="Yükleme çok büyük (en çok 600 MB). Fotoğrafları birkaç parti hâlinde yükleyin."), 413
    return "<p>Yükleme çok büyük (en çok 600 MB).</p>", 413


def lan_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))   # paket gönderilmez; yalnızca yerel arayüz adresi seçilir
            return s.getsockname()[0]
    except OSError:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ag", action="store_true", help="aynı ağdaki cihazlara aç (telefondan yükleme)")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--tarayici", action="store_true", help="sunucu başlayınca tarayıcıyı aç")
    a = ap.parse_args()
    if a.tarayici:
        import threading
        import webbrowser
        threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{a.port}"]).start()
    host = "0.0.0.0" if a.ag else "127.0.0.1"
    print(f"Bu bilgisayarda: http://127.0.0.1:{a.port}", file=sys.stderr)
    if a.ag:
        ip = lan_ip()
        print(f"Telefonda (aynı Wi-Fi): http://{ip or '<bilgisayarın IP adresi>'}:{a.port}  "
              f"(Windows güvenlik duvarı sorarsa 'Özel ağ' için izin verin)", file=sys.stderr)
    print("Durdurmak için Ctrl+C", file=sys.stderr)
    app.run(host=host, port=a.port, debug=False)
