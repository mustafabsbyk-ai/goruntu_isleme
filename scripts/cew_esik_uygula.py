"""Kontrollü çekimin ham ölçümlerine (JSON) CEW'de seçilen eşikleri uygular.
config.py'yi değiştirmez; eşikler yalnızca bu süreçte bellekte ayarlanır."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bestframe import config, faces

rows = json.load(open(sys.argv[1], encoding="utf-8"))


def decide(raw):
    a = faces.eye_decision(raw["ear_r"], raw["blink"], raw["look"], raw["down"])[0]
    b = faces.eye_decision(raw["ear_l"], raw["blink"], raw["look"], raw["down"])[0]
    return faces.combine_eyes(a, b) if raw["evaluable"] else "belirsiz"


# 1) sağlama: varsayılan eşiklerle JSON'daki kararlar yeniden üretilmeli
diff = [r["file"] for r in rows if r["raw"] and decide(r["raw"]) != r["mp"]]
print("varsayilan esiklerle farkli karar:", len(diff), diff[:5])

# 2) CEW eşikleri
config.EAR_CLOSED, config.EAR_OPEN, config.BLINK_CLOSED, config.BLINK_OPEN = 0.12, 0.20, 0.45, 0.35
for r in rows:
    r["mp_cew"] = decide(r["raw"]) if r["raw"] else "belirsiz"

g = defaultdict(list)
for r in rows:
    g[r["pose"]].append(r)
print(f"\n{'poz':<24}{'n':>4}  {'acik/kapali/belirsiz':<22}{'dogr.':>7}   (onceki)")
for p in sorted(g):
    rs = g[p]; c = Counter(r["mp_cew"] for r in rs)
    acc = sum(r["mp_cew"] == r["expected"] for r in rs) / len(rs)
    old = sum(r["mp"] == r["expected"] for r in rs) / len(rs)
    print(f"{p:<24}{len(rs):>4}  {c['açık']}/{c['kapalı']}/{c['belirsiz']:<17}{acc:>7.1%}   ({old:.1%})")
for key, lab in (("mp", "onceki esikler"), ("mp_cew", "CEW esikleri")):
    b = [r for r in rows if r["expected"] in ("açık", "kapalı")]
    dec = [r for r in b if r[key] != "belirsiz"]
    ok = sum(r[key] == r["expected"] for r in dec)
    nop3 = [r for r in dec if not r["pose"].startswith("P3")]
    print(f"{lab:<15}: acik/kapali dogruluk {ok}/{len(dec)} = {ok/len(dec):.1%}, belirsiz {1-len(dec)/len(b):.1%}, "
          f"uc durumlu {sum(r[key]==r['expected'] for r in rows)/len(rows):.1%}, P3 haric {sum(r[key]==r['expected'] for r in nop3)}/{len(nop3)}")
    for gl in "YG":
        x = [r for r in dec if r["glasses"] == gl]
        print(f"   {gl}: {sum(r[key]==r['expected'] for r in x)}/{len(x)}")
