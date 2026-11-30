"""Write dashboard-preview.html: the brick edition plus the step-1 visual finish, as a complete HTML document.
dashboard-lego.html and the live index.html are not modified.
Usage: python dashboard-project/src/apply_finish.py      (run after apply_lego.py)"""
import pathlib

SRC = pathlib.Path(__file__).resolve().parent
ROOT = SRC.parent
page = (ROOT / "dashboard-lego.html").read_text(encoding="utf-8")
css = (SRC / "finish.css").read_text(encoding="utf-8")
js = (SRC / "finish.js").read_text(encoding="utf-8").replace("</", "<\\/")

anchor = '<header class="topbar">'
assert anchor in page, "header anchor not found"
page = page.replace(anchor, '<style id="finish">\n' + css + "</style>\n" + anchor, 1)
page = page.rstrip() + "\n<script>\n" + js + "\n</script>\n"

doc = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
       '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
       '</head>\n<body>\n' + page + "</body>\n</html>\n")
(ROOT / "dashboard-preview.html").write_text(doc, encoding="utf-8", newline="\n")
print("wrote dashboard-preview.html", len(doc.encode("utf-8")), "bytes")
