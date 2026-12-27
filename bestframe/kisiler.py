"""Kareler arası kişi eşleştirmesi (aynı sahnenin seri çekim kareleri).

Seri çekimde kişiler karede yaklaşık aynı yerde durur; yüzler bu nedenle konum ve boyutlarına göre
eşleştirilir. Kameranın küçük kayması, eşleşen yüzlerin ortanca ötelemesiyle giderilir. Derin öğrenmeye
dayalı yüz tanıma kullanılmaz: amaç kimliği bilmek değil, "1. karedeki soldaki kişi ile 2. karedeki
soldaki kişi aynı kişidir" bağını kurmaktır.
"""
import math

import numpy as np

from . import config


def _desc(face, size):
    """Yüzün normalleştirilmiş merkezi ve genişliği (görüntü genişliğine göre)."""
    x, y, w, h = face.box
    W, H = size
    return np.array([(x + w / 2) / W, (y + h / 2) / H]), w / W


def _cost(c1, s1, c2, s2):
    """Yüz genişliği cinsinden merkez uzaklığı + boyut oranı farkı."""
    return float(np.linalg.norm(c1 - c2) / ((s1 + s2) / 2 + 1e-9) + abs(math.log((s1 + 1e-9) / (s2 + 1e-9))))


def _greedy(cost, max_cost):
    """Artan maliyetle açgözlü bire bir eşleme (küçük yüz sayılarında Macar yöntemine eşdeğer sonuç verir)."""
    pairs, used_r, used_c = [], set(), set()
    if cost.size == 0:
        return pairs
    for k in np.argsort(cost, axis=None):
        r, c = np.unravel_index(k, cost.shape)
        if cost[r, c] > max_cost:
            break
        if r not in used_r and c not in used_c:
            pairs.append((int(r), int(c)))
            used_r.add(r)
            used_c.add(c)
    return pairs


def match_people(face_lists, sizes, max_cost=None):
    """face_lists: kare başına yüz listesi (çalışma koordinatı); sizes: kare başına (genişlik, yükseklik).

    Dönüş: kare başına, yüz sırasıyla kişi numarası listesi (0'dan başlar; soldan sağa numaralanır)
    ve kişi sayısı. En çok yüz içeren kare başlangıç alınır; her kişinin konumu, eşleşen yüzlerin
    ortalamasıyla güncellenir. Her kare iki geçişte eşlenir: ilk geçişin ortanca ötelemesi (kamera
    kayması) ikinci geçişte düzeltilir."""
    max_cost = config.PERSON_MATCH_MAX if max_cost is None else max_cost
    n = len(face_lists)
    ids = [[-1] * len(fl) for fl in face_lists]
    if not any(face_lists):
        return ids, 0
    order = sorted(range(n), key=lambda i: -len(face_lists[i]))
    tracks = []    # her kişi: [merkez toplamı, genişlik toplamı, sayı]
    for i in order:
        D = [_desc(f, sizes[i]) for f in face_lists[i]]
        if not D:
            continue
        if tracks:
            T = [(t[0] / t[2], t[1] / t[2]) for t in tracks]
            shift = np.zeros(2)
            for _ in range(2):
                cost = np.array([[_cost(c + shift, s, tc, ts) for tc, ts in T] for c, s in D])
                pairs = _greedy(cost, max_cost)
                if pairs:
                    shift = np.median([T[t][0] - D[f][0] for f, t in pairs], axis=0)
        else:
            pairs = []
        done = set()
        for f, t in pairs:
            ids[i][f] = t
            tracks[t][0] = tracks[t][0] + D[f][0]
            tracks[t][1] += D[f][1]
            tracks[t][2] += 1
            done.add(f)
        for f, (c, s) in enumerate(D):
            if f not in done:
                ids[i][f] = len(tracks)
                tracks.append([c.copy(), s, 1])
    # soldan sağa yeniden numaralandırma (açıklamada "soldan 2. kişi" diyebilmek için)
    left = sorted(range(len(tracks)), key=lambda t: tracks[t][0][0] / tracks[t][2])
    remap = {old: new for new, old in enumerate(left)}
    return [[remap[k] for k in fl] for fl in ids], len(tracks)


def series_people(ids, n_people, min_share=0.5):
    """Serinin kişileri: karelerin en az min_share'inde görülen kişi numaraları (geçici/yanlış tespitler hariç)."""
    n = len(ids)
    seen = [sum(1 for fl in ids if p in fl) for p in range(n_people)]
    return [p for p in range(n_people) if seen[p] >= min_share * n and seen[p] >= 1]


def expected_box(face_lists, ids, sizes, person, size):
    """Kişinin bulunmadığı karede beklenen kutusu (diğer karelerdeki ortalama, bu karenin boyutunda)."""
    cs, ws, hs = [], [], []
    for fl, il, sz in zip(face_lists, ids, sizes):
        for f, k in zip(fl, il):
            if k == person:
                c, s = _desc(f, sz)
                cs.append(c)
                ws.append(s)
                hs.append(f.box[3] / sz[1])
    if not cs:
        return None
    c, w, h = np.mean(cs, axis=0), float(np.mean(ws)), float(np.mean(hs))
    W, H = size
    return (int((c[0] - w / 2) * W), int((c[1] - h / 2) * H), int(w * W), int(h * H))


def relative_openness(face_lists, ids):
    """Kare başına göreli göz açıklığı: her kişinin EAR'ı, o kişinin serideki en yüksek EAR'ına bölünür;
    karedeki kişilerin en düşüğü alınır. Farklı kişilerin doğal göz açıklığı karşılaştırılmaz."""
    best = {}
    for fl, il in zip(face_lists, ids):
        for f, k in zip(fl, il):
            if f.evaluable and f.state == "açık" and f.ear == f.ear:
                best[k] = max(best.get(k, 0.0), f.ear)
    out = []
    for fl, il in zip(face_lists, ids):
        v = [f.ear / best[k] for f, k in zip(fl, il)
             if f.evaluable and f.state == "açık" and f.ear == f.ear and best.get(k, 0) > 0]
        out.append(float(min(v)) if v else math.nan)
    return out
