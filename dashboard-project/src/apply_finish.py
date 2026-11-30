"""Write dashboard-preview.html: the brick edition plus the extra UI layers, as a complete HTML document.
dashboard-lego.html and the live index.html are not modified (publishing = copying the preview over index.html).
Usage: python dashboard-project/src/apply_finish.py      (run after apply_lego.py)"""
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
ROOT = SRC.parent
LAYERS = ["finish", "flow"]   # visual finish (step 1); page flow: problem-first cards and Results tabs (step 2)

page = (ROOT / "dashboard-lego.html").read_text(encoding="utf-8")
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
