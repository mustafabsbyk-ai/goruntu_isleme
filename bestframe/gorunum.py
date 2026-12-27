"""Arayüz ve HTML raporunun ortak görünümü (CSS ve betik). Dış kaynak yüklenmez; çevrimdışı çalışır.

Görünüm, fotoğrafçıların kontak baskı üzerinde kare seçmesinden alınmıştır: kareler film şeridinde durur,
kalacak kare yağlı kalemle daire içine alınır, elenen karenin üstü çizilir.
"""

_ACIK = ("--masa:#eceeea;--kagit:#fbfbf8;--ink:#16211f;--soluk:#5a6764;--cizgi:#cfd5cf;--ana:#3c4222;--ana2:#2f341a;"
         "--anayazi:#f3f8f5;--kalem:#dd3018;--film:#17191a;--delik:#eceeea;--filmyazi:#f1f1ec;--filmsoluk:#a9b0ad;"
         "--kenar:#f0b93a;--art:#525b26;--eksi:#c9412b;color-scheme:light;")
_KOYU = ("--masa:#1d1413;--kagit:#291c1a;--ink:#f4e9e4;--soluk:#bba59e;--cizgi:#4a3430;--ana:#6d1c14;--ana2:#561610;"
         "--anayazi:#fdeee8;--kalem:#ff6a4d;--film:#0b0908;--delik:#38241f;--filmyazi:#f4ece7;--filmsoluk:#b09f98;"
         "--kenar:#f0b93a;--art:#5cc0ae;--eksi:#ff8369;color-scheme:dark;")

CSS = """
:root{%s}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){%s}}
:root[data-theme=dark]{%s}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--masa);color:var(--ink);overflow-x:clip;
font:16px/1.55 "Segoe UI","Helvetica Neue",Arial,sans-serif}
h1,h2,h3,.say b,.ad,.dugme,.sekme{font-family:Bahnschrift,"DIN Alternate","Segoe UI",sans-serif}
h1{font-size:clamp(32px,4.6vw,52px);line-height:1.05;margin:0;font-weight:600}
h2{font-size:27px;line-height:1.15;margin:0;font-weight:600}
a{color:inherit}
.kap{max-width:1240px;margin:0 auto;padding:0 max(16px,3vw)}
.el{font-family:"Segoe Print","Ink Free","Bradley Hand","Comic Sans MS",cursive}
.dugme{display:inline-flex;align-items:center;justify-content:center;min-height:46px;padding:9px 20px;border-radius:5px;
border:1.5px solid var(--ink);background:transparent;color:var(--ink);font-size:16px;cursor:pointer;text-decoration:none}
.dugme:hover{background:var(--ink);color:var(--masa)}
.dugme.dolu{background:var(--kalem);border-color:var(--kalem);color:#fff}
.dugme.dolu:hover{filter:brightness(1.1)}
.dugme:disabled{opacity:.45;cursor:not-allowed}
:focus-visible{outline:3px solid var(--kenar);outline-offset:2px}
:root[data-theme=dark] .dugme.dolu{color:#260a05}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]) .dugme.dolu{color:#260a05}}

/* özet satırı */
.say{display:flex;flex-wrap:wrap;gap:4px 30px;align-items:baseline;margin:10px 0 0;color:var(--soluk)}
.say b{font-size:34px;line-height:1.1;color:var(--ink);font-weight:600;margin-right:7px;font-variant-numeric:tabular-nums}
.uyari{background:var(--kagit);border:1.5px solid var(--kalem);border-radius:5px;padding:12px 16px 12px 34px;margin:20px 0 0}
.uyari li{margin:3px 0}

/* sahne */
.sahne{padding:34px 0 38px;border-top:1.5px solid var(--cizgi);margin-top:32px}
.sbas{display:flex;flex-wrap:wrap;gap:2px 16px;align-items:baseline;margin-bottom:18px}
.sbas span{color:var(--soluk)}
.ust{display:grid;grid-template-columns:fit-content(58%%) minmax(0,1fr);gap:26px 46px;align-items:center}
.ust.iki{grid-template-columns:minmax(0,1fr)}
.secilen{display:flex;flex-wrap:wrap;gap:34px;padding:10px}
.secilen .kare{flex:0 1 auto}
.kare{margin:0;position:relative}
.foto{position:relative;display:block;width:fit-content;max-width:100%%}
.foto img{display:block;max-width:100%%;cursor:zoom-in}
.secilen .foto img{max-height:520px;border:9px solid #fff;box-shadow:0 2px 3px rgba(0,0,0,.22),0 14px 26px -12px rgba(0,0,0,.45)}
.iki .secilen .foto img{max-height:430px}
.iki>div:last-child{order:-1}
.iki .secilen{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%%,330px),1fr));align-items:start}
.secilen figcaption{margin-top:16px;width:0;min-width:100%%}
.cember{position:absolute;inset:-3.5%%;width:107%%;height:107%%;pointer-events:none;overflow:visible}
.cember path{fill:none;stroke:var(--kalem);stroke-width:1.25;stroke-linecap:round;opacity:.92;stroke-dasharray:1;stroke-dashoffset:0;
animation:ciz 1.1s .25s cubic-bezier(.5,.1,.3,1) both}
@keyframes ciz{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
.karar{font-size:21px;line-height:1.35;margin:0 0 12px;overflow-wrap:anywhere}
.neden{margin:0;padding-left:20px}.neden li{margin:5px 0;overflow-wrap:anywhere}
.guven{margin:18px 0 0;color:var(--soluk);font-size:15px}
.cetvel{position:relative;height:18px;margin:7px 0 3px;border-bottom:1.5px solid var(--ink);
background:repeating-linear-gradient(90deg,var(--soluk) 0 1px,transparent 1px 10%%) 0 100%%/100%% 7px no-repeat}
.cetvel i{position:absolute;bottom:-5px;width:4px;height:22px;margin-left:-2px;background:var(--kalem);border-radius:2px}
.uc{display:flex;justify-content:space-between;font-size:13px}

/* film şeridi */
.serit{display:flex;flex-wrap:wrap;row-gap:16px;margin-top:28px}
.serit .kare{background:var(--film);color:var(--filmyazi);padding:27px 9px 29px;flex:0 1 auto;width:min(100%%,248px);
background-image:repeating-linear-gradient(90deg,transparent 0 8px,var(--delik) 8px 18px,transparent 18px 25px),
repeating-linear-gradient(90deg,transparent 0 8px,var(--delik) 8px 18px,transparent 18px 25px);
background-size:100%% 9px,100%% 9px;background-position:0 8px,0 calc(100%% - 8px);background-repeat:no-repeat}
.serit .foto{height:172px;width:100%%;display:grid;place-items:center}
.serit .foto .ic{position:relative;height:172px;width:fit-content;max-width:100%%}
.serit .foto img{height:172px;object-fit:cover;transition:opacity .2s}
.serit .foto:hover img{opacity:.85}
.serit .elendi img{filter:grayscale(1) brightness(.62)}
.carpi{position:absolute;inset:6%%;width:88%%;height:88%%;pointer-events:none}
.carpi path{fill:none;stroke:#ff4a2e;stroke-width:3;stroke-linecap:round;stroke-dasharray:1;animation:ciz .5s .5s both}
.no{color:var(--kenar);font:600 13px/1 Consolas,monospace;margin:9px 0 5px;display:flex;justify-content:space-between;gap:8px}
.ad{font-weight:600;font-size:15px;overflow-wrap:anywhere;margin:0}
.serit .ad{font-size:14px;color:var(--filmsoluk);font-weight:400}
.not{margin:3px 0 0;font-size:15px;line-height:1.4}
.serit .elendi .not{color:#ff9d8a}
.tut{display:inline-flex;gap:9px;align-items:center;min-height:44px;cursor:pointer;font-size:15px;user-select:none}
.tut input{width:20px;height:20px;accent-color:var(--kalem);margin:0;cursor:pointer}

/* teknik döküm */
details summary{cursor:pointer;font-size:14px;min-height:32px;display:list-item;padding:5px 0;color:var(--soluk)}
.serit details summary{color:var(--filmsoluk)}
.olcu{font-size:13px;margin:4px 0;overflow-wrap:anywhere}
.cubuk{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr) 42px;gap:7px;align-items:center;font-size:13px;margin:4px 0;line-height:1.2}
.yol{position:relative;height:9px;border-left:0;background:linear-gradient(currentColor,currentColor) 50%% 0/1px 100%% no-repeat}
.yol i{position:absolute;top:1px;bottom:1px}.yol .arti{background:var(--art)}.yol .eksi{background:var(--eksi)}
.serit .yol .arti{background:#58bfae}.serit .yol .eksi{background:#ff7d63}
.cubuk .deg{text-align:right;font-variant-numeric:tabular-nums}
.notlar{font-size:13px;margin:6px 0 0;padding-left:17px;overflow-wrap:anywhere}
.teknik{margin-top:20px}.teknik ul{margin:6px 0;padding-left:20px;font-size:14px;overflow-wrap:anywhere}
.yuz{position:absolute;border:2px solid;display:none}
.yuzler .yuz{display:block}
.y-acik{border-color:#46d18a}.y-kapali{border-color:#ff4a2e}.y-belirsiz{border-color:#f0b93a}
.dip{color:var(--soluk);font-size:14px;padding:22px 0 44px;border-top:1.5px solid var(--cizgi);margin-top:8px;display:flex;flex-wrap:wrap;gap:6px 22px;align-items:center}
.dip i{display:inline-block;width:13px;height:13px;border-width:2px;border-style:solid;margin-right:6px;vertical-align:-2px}

/* yan yana karşılaştırma */
#bak{position:fixed;inset:0;z-index:20;background:#0c0d0d;color:#f1f1ec;display:none;flex-direction:column;padding:14px max(14px,2vw)}
#bak.on{display:flex}
#bak .ub{display:flex;justify-content:space-between;gap:14px;align-items:center;font-size:15px;min-height:46px}
#bak button{min-height:44px;padding:6px 16px;background:transparent;color:inherit;border:1.5px solid #6e7573;border-radius:5px;font:inherit;cursor:pointer}
#bak button:hover{border-color:#fff}
#bak .iki2{flex:1;display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%%,340px),1fr));gap:14px;min-height:0;margin-top:8px}
#bak figure{margin:0;display:flex;flex-direction:column;min-height:0}
#bak .cer{flex:1;min-height:0;overflow:hidden;display:grid;place-items:center;cursor:crosshair}
#bak .cer img{max-width:100%%;max-height:100%%;object-fit:contain;transition:transform .12s linear}
#bak figcaption{padding:9px 0 2px;font-size:15px;overflow-wrap:anywhere}
#bak figcaption b{color:#ff8b75;font-weight:600}
@media (max-width:820px){.ust{grid-template-columns:minmax(0,1fr)}.secilen{gap:26px}}
@media (max-width:560px){.serit .kare{width:50%%;padding-inline:6px}.serit .foto,.serit .foto .ic,.serit .foto img{height:128px}}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media print{body{background:#fff}.sahne{break-inside:avoid}.tut,.arac,#bak{display:none!important}}
""" % (_ACIK, _KOYU, _KOYU)

CEMBER = ("<svg class=cember viewBox='0 0 100 100' preserveAspectRatio=none aria-hidden=true><path pathLength=1 "
          "d='M61 2.6C39-.6 10 .8 3.4 11.500-1.5 24 1.200 62 2.600 80c1.200 14 14 17.600 40 18.200 27 .7 50 .4 54-9 3.400-12 2.800-50 "
          "1.200-68C96.500 6 80 2.300 47 3.900'/></svg>")
CARPI = ("<svg class=carpi viewBox='0 0 100 100' preserveAspectRatio=none aria-hidden=true>"
         "<path pathLength=1 d='M5 7C32 33 66 62 95 94'/><path pathLength=1 d='M94 5C70 34 31 66 6 95'/></svg>")

# Fotoğrafa tıklanınca önerilen kareyle yan yana açılır; imleç gezdirildiğinde iki kare aynı noktadan büyür.
SHARED_JS = r"""
(function(){
  var kareler=[],sira=0;
  function yeni(t,c){var e=document.createElement(t);if(c)e.className=c;return e}
  function kutu(){var e=document.getElementById('bak');if(e)return e;
    e=yeni('div');e.id='bak';e.setAttribute('role','dialog');e.setAttribute('aria-label','Kareleri karşılaştır');
    e.innerHTML='<div class=ub><span>Büyütmek için imleci fotoğrafın üzerinde gezdirin.</span><span><button type=button data-y=-1>Önceki</button> '+
      '<button type=button data-y=1>Sonraki</button> <button type=button data-k>Kapat</button></span></div><div class=iki2></div>';
    e.addEventListener('click',function(ev){var b=ev.target.closest('button');if(!b)return;
      if(b.dataset.y)goster(sira+(+b.dataset.y));else e.classList.remove('on')});
    e.addEventListener('pointermove',function(ev){var c=ev.target.closest('.cer');if(!c)return;var r=c.getBoundingClientRect(),
      o=((ev.clientX-r.left)/r.width*100)+'% '+((ev.clientY-r.top)/r.height*100)+'%';
      e.querySelectorAll('.cer img').forEach(function(i){i.style.transformOrigin=o;i.style.transform='scale(2.4)'})});
    e.addEventListener('pointerout',function(ev){if(ev.target.closest('.cer')&&!(ev.relatedTarget&&ev.relatedTarget.closest&&ev.relatedTarget.closest('.cer')))
      e.querySelectorAll('.cer img').forEach(function(i){i.style.transform=''})});
    document.body.appendChild(e);return e}
  function ekle(yer,kare,bas){var f=yeni('figure'),c=yeni('div','cer'),i=new Image(),t=yeni('figcaption'),b=yeni('b'),
      n=kare.querySelector('.not'),a=kare.querySelector('.ad');
    i.src=kare.querySelector('img').src;i.alt=a.textContent;c.appendChild(i);b.textContent=bas+' ';t.appendChild(b);
    t.appendChild(document.createTextNode(a.textContent+(n?' · '+n.textContent:'')));f.appendChild(c);f.appendChild(t);yer.appendChild(f)}
  function goster(n){sira=(n+kareler.length)%kareler.length;var k=kareler[sira],e=kutu(),y=e.querySelector('.iki2'),
      on=kareler[0];y.textContent='';
    if(k!==on)ekle(y,on,on.closest('.iki')?'Seçenek':'Önerilen');
    ekle(y,k,k.closest('.secilen')?(k.closest('.iki')?'Seçenek':'Önerilen'):k.querySelector('.no span').textContent+'. sıra');
    e.classList.add('on');e.querySelector('[data-k]').focus()}
  document.addEventListener('click',function(ev){var im=ev.target.closest&&ev.target.closest('.sahne .foto');if(!im)return;
    kareler=[].slice.call(im.closest('.sahne').querySelectorAll('.kare'));goster(kareler.indexOf(im.closest('.kare')))});
  document.addEventListener('change',function(ev){if(ev.target.id==='yuzgoster')document.body.classList.toggle('yuzler',ev.target.checked)});
  document.addEventListener('keydown',function(ev){var e=document.getElementById('bak');if(!e||!e.classList.contains('on'))return;
    if(ev.key==='Escape')e.classList.remove('on');if(ev.key==='ArrowRight')goster(sira+1);if(ev.key==='ArrowLeft')goster(sira-1)});
})();
"""
