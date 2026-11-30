"""Write dashboard-preview.html: the brick edition plus the extra UI layers, as a complete HTML document.
dashboard-lego.html and the live index.html are not modified (publishing = copying the preview over index.html).
Usage: python dashboard-project/src/apply_finish.py      (run after apply_lego.py)"""
import pathlib
import re

SRC = pathlib.Path(__file__).resolve().parent
ROOT = SRC.parent
LAYERS = ["finish", "flow", "replay"]   # step 1 visual finish; step 2 page flow; step 4 five-step 3D replay

page = (ROOT / "dashboard-lego.html").read_text(encoding="utf-8")
# step 4: the 3D replay takes the place of the scroll story (the scientist pictures stay in the page and
# are used as the replay's guide; the old story script finds nothing to attach to and does nothing)
replay = (SRC / "replay.html").read_text(encoding="utf-8").strip()
page, n_story = re.subn(r'<section id="story" class="sec-block">.*?</section>', lambda m: replay, page, count=1, flags=re.S)
assert n_story == 1, "story section not found"
assert "three.js/r128/three.min.js" in page, "Three.js script tag missing"
anchor = '<header class="topbar">'
assert anchor in page, "header anchor not found"
css = "".join('<style id="%s">\n%s</style>\n' % (n, (SRC / (n + ".css")).read_text(encoding="utf-8")) for n in LAYERS)
page = page.replace(anchor, css + anchor, 1).rstrip() + "\n"
for n in LAYERS:
    js = (SRC / (n + ".js")).read_text(encoding="utf-8").replace("</", "<\\/")
    page += "<script>\n" + js + "\n</script>\n"

doc = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
       '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
       '</head>\n<body>\n' + page + "</body>\n</html>\n")
(ROOT / "dashboard-preview.html").write_text(doc, encoding="utf-8", newline="\n")
print("wrote dashboard-preview.html", len(doc.encode("utf-8")), "bytes")
