"""Katılımcı yorumlarını ölçüt gruplarına ayıran İngilizce anahtar kelime sözlüğü.

Yalnızca eğitim serilerinin yorumlarına bakılarak kurulmuştur. Bir yorum birden çok gruba girebilir. Anlamı gruba
bağlanamayan sözcükler (view, scenic, interesting, pose, people, quality) bilerek dışarıda bırakılmıştır.
"""
import re

SOZLUK = {
    "netlik": [
        r"(un)?blur\w*", r"blury", r"(un)?clear(er|est)?", r"clarity", r"sharp\w*", r"crisp\w*", r"fuzzy", r"hazy",
        r"detail\w*", r"pixel\w*", r"resolution", r"shak(y|en|ing)",
        r"(un)?focus(ed|ing|es)?(?! (more |mainly |just |only )?(on|upon)\b)", r"out of focus", r"in focus"],
    "ışık/ton": [
        r"(over|under)?expos(ed|ure)", r"(too |very |so )?dark(er|est|ness)?", r"bright(er|est|ness)?", r"light(er|ing|ning)?",
        r"lit", r"sunlight", r"daylight", r"dim(mer)?", r"glare", r"shad(ow\w*|e|ed|y)", r"washed[ -]?out", r"contrast\w*",
        r"flash", r"silhouette\w*", r"grain(y|ier)?", r"nois(e|y)"],
    "renk": [r"colou?r\w*", r"vivid\w*", r"vibran\w*", r"saturat\w*", r"hues?", r"tint\w*", r"black and white"],
    "kadraj": [
        r"compos(ed|ition|itions|ure)?", r"angle[sd]?", r"fram(e|ed|ing)", r"(off[ -]?)?cent(er|re)(ed|ing)?", r"crop\w*",
        r"cuts? (off|out)", r"cutting (off|out)", r"zoom\w*", r"close(r|st|up|ups|ness)?(?! to (his|her|their) eyes)", r"far(ther|thest)?",
        r"further", r"distan(ce|t)", r"wide(r|st)?", r"layout", r"(un|off )?balanc\w*", r"tilt\w*", r"crooked", r"straight",
        r"horizon", r"perspective", r"position(ed|ing)?", r"clutter\w*", r"busy", r"distract\w*", r"(full|whole|entire) view"],
    "yüz": [
        r"faces?", r"facial", r"smil\w*", r"eyes", r"(?<!to the )(?<!the )eye", r"blink\w*", r"expressions?", r"happ(y|ier|iest)", r"laugh\w*", r"grin\w*",
        r"frown\w*", r"mouth", r"teeth", r"look(s|ing|ed)? (directly |straight |right )?(at|into|in|to|toward|towards) (the )?(camera|lens)",
        r"look(s|ing|ed)? (away|down)", r"facing (the )?(camera|lens)"],
}
DESEN = {g: re.compile(r"\b(?:" + "|".join(k) + r")\b") for g, k in SOZLUK.items()}


def gruplar(metin):
    """Yorumun andığı ölçüt grupları."""
    t = re.sub(r"\s+", " ", metin.lower().replace("’", "'"))
    return {g for g, d in DESEN.items() if d.search(t)}
