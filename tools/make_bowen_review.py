"""Build a self-contained, blinded review page for marking Bowen smear type.

Reference examples of known thick and thin films (tools/reference_examples, from the
NM-AIST thick and thin folders, CC0) open before the first mark. The definitions follow
WHO MM-SOP-08: a thin film is read where red cells lie side by side with minimal
overlap; a thick film shows white cells on the lysed background.

The page shows each image in a fixed shuffled order with no file name or folder, so
the reviewer cannot see whether the image came from the positive or negative folder.
Marks are saved in the browser as the reviewer works, and exported as
``bowen_review.csv`` in the format ``smearsense.convert.bowen`` reads.

Usage:
    python tools/make_bowen_review.py data/raw/bowen_nigeria [out.html]
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image, ImageOps

WIDTH = 640
QUALITY = 72

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Bowen smear type review</title>
<style>
body{margin:0;font:15px/1.4 Arial,sans-serif;background:#1d1d1d;color:#eee;display:flex;height:100vh}
#side{width:330px;padding:16px;box-sizing:border-box;background:#2a2a2a;overflow:auto}
#main{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;padding:12px}
#img{max-width:100%;max-height:82vh;cursor:zoom-in}
#img.zoom{max-width:none;max-height:none;cursor:zoom-out}
#wrap{overflow:auto;max-width:100%;max-height:82vh}
h1{font-size:17px;margin:0 0 10px}
kbd{background:#444;border-radius:3px;padding:1px 6px}
.btn{display:block;width:100%;margin:6px 0;padding:9px;border:0;border-radius:4px;font-size:15px;cursor:pointer}
.thick{background:#2f6f4f;color:#fff}.thin{background:#8a4b14;color:#fff}.unclear{background:#555;color:#fff}
.on{outline:3px solid #ffd54a}
#ex{position:fixed;inset:0;background:#141414;overflow:auto;display:none;z-index:9;padding:18px 26px;box-sizing:border-box}
#ex.open{display:block}
#ex h2{margin:0 0 6px;font-size:19px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:16px;margin-top:12px}
.card{background:#2a2a2a;border-radius:6px;overflow:hidden}
.card img{width:100%;display:block;cursor:zoom-in}
.card p{margin:8px 10px 10px}
.tag{display:inline-block;padding:1px 8px;border-radius:3px;font-weight:bold;margin-right:6px}
#big{position:fixed;inset:0;background:#000;display:none;z-index:10;align-items:center;justify-content:center;cursor:zoom-out}
#big img{max-width:98vw;max-height:98vh}
#status{font-size:20px;margin:8px 0}
input{width:100%;padding:6px;box-sizing:border-box}
small{color:#aaa}
</style></head><body>
<div id="side">
<h1>Smear type review</h1>
<p>Mark each photograph by what kind of film it shows, not by whether parasites are present. Look at the reference examples first (<kbd>E</kbd>).</p>
<p><b>Thick</b>: red cells are lysed, so there is no layer of intact red cells. White cells, platelets and any parasites lie on a pale background, sometimes with faint pink remains of red cells. A thick film whose red cells did not lyse fully, with cells piled in several layers, is still thick.<br>
<b>Thin</b>: one layer of intact red cells lying side by side with little overlap; any parasites sit inside red cells.<br>
<b>Unclear</b>: cannot be told, for example out of focus, covered by stain deposit, or no cells in view. Choose it rather than guess.</p>
<p>Reviewer name<br><input id="who" placeholder="your name"></p>
<button class="btn thick" onclick="mark('thick')"><kbd>1</kbd> Thick</button>
<button class="btn thin" onclick="mark('thin')"><kbd>2</kbd> Thin</button>
<button class="btn unclear" onclick="mark('unclear')"><kbd>3</kbd> Unclear</button>
<button class="btn" onclick="examples(true)"><kbd>E</kbd> Reference examples</button>
<p><kbd>&larr;</kbd> <kbd>&rarr;</kbd> move, <kbd>Space</kbd> next unmarked, click image to zoom.</p>
<div id="status"></div>
<button class="btn" onclick="exportCsv()">Download bowen_review.csv</button>
<small>Marks are kept in this browser if the page is closed. Send the downloaded CSV back to the team.</small>
</div>
<div id="main"><div id="wrap"><img id="img" alt="field"></div><div id="pos"></div></div>
<div id="ex"><h2>Reference examples</h2><div>Known thick and thin films from another public set (NM-AIST Tanzania, Lufyagila et al., Data in Brief 2024, CC0), photographed at 100x oil like the images you will mark. Click an example to enlarge it. Press <kbd>E</kbd> or <kbd>Esc</kbd> to return.</div><button class="btn" style="max-width:260px" onclick="examples(false)">Start or continue marking</button><div class="cards">__EXAMPLES__</div></div>
<div id="big" onclick="this.style.display='none'"><img id="bigimg" alt="example"></div>
<script>
const ITEMS = __ITEMS__;
const KEY = "bowen_review___KEY__";
let marks = JSON.parse(localStorage.getItem(KEY) || "{}");
let i = 0;
const who = document.getElementById("who");
who.value = localStorage.getItem(KEY + "_who") || "";
who.oninput = () => localStorage.setItem(KEY + "_who", who.value);
function show(){
  const it = ITEMS[i];
  const img = document.getElementById("img");
  img.src = "data:image/jpeg;base64," + it.b64; img.classList.remove("zoom");
  const m = marks[it.id];
  document.querySelectorAll(".btn").forEach(b => b.classList.toggle("on", !!m && b.classList.contains(m)));
  const done = Object.keys(marks).length;
  document.getElementById("pos").textContent = "Image " + (i + 1) + " of " + ITEMS.length + (m ? "  (" + m + ")" : "");
  document.getElementById("status").textContent = done + " of " + ITEMS.length + " marked";
}
function mark(t){ marks[ITEMS[i].id] = t; localStorage.setItem(KEY, JSON.stringify(marks)); if (i < ITEMS.length - 1) i++; show(); }
function nextUnmarked(){ for (let k = 1; k <= ITEMS.length; k++){ const j = (i + k) % ITEMS.length; if (!marks[ITEMS[j].id]){ i = j; break; } } show(); }
document.getElementById("img").onclick = e => e.target.classList.toggle("zoom");
document.addEventListener("keydown", e => {
  if (e.target === who) return;
  if (e.key === "Escape"){ document.getElementById("big").style.display = "none"; examples(false); return; }
  if (e.key === "e" || e.key === "E"){ examples(!document.getElementById("ex").classList.contains("open")); return; }
  if (document.getElementById("ex").classList.contains("open")) return;
  if (e.key === "1") mark("thick"); else if (e.key === "2") mark("thin"); else if (e.key === "3") mark("unclear");
  else if (e.key === "ArrowRight" && i < ITEMS.length - 1){ i++; show(); }
  else if (e.key === "ArrowLeft" && i > 0){ i--; show(); }
  else if (e.key === " "){ e.preventDefault(); nextUnmarked(); }
});
function exportCsv(){
  const left = ITEMS.length - Object.keys(marks).length;
  if (left && !confirm(left + " images are not marked yet. Unmarked images are dropped from the test set. Download anyway?")) return;
  if (!who.value.trim()){ alert("Please enter your name first."); who.focus(); return; }
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const rows = [["file_name","site","smear_status","width","height","smear_type","reviewer"].join(",")];
  for (const it of [...ITEMS].sort((a, b) => a.meta.file_name < b.meta.file_name ? -1 : 1)){
    const m = it.meta;
    rows.push([q(m.file_name), m.site, m.smear_status, m.width, m.height, marks[it.id] || "", q(who.value.trim())].join(","));
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\\n") + "\\n"], {type: "text/csv"}));
  a.download = "bowen_review.csv"; a.click();
}
function examples(open){ document.getElementById("ex").classList.toggle("open", open); }
function enlarge(img){ document.getElementById("bigimg").src = img.src; document.getElementById("big").style.display = "flex"; }
show();
if (!Object.keys(marks).length) examples(true);
</script></body></html>
"""


def thumb(path: Path) -> str:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if im.width > WIDTH:
        im = im.resize((WIDTH, round(im.height * WIDTH / im.width)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=QUALITY)
    return base64.b64encode(buf.getvalue()).decode("ascii")


EXAMPLES = Path(__file__).with_name("reference_examples")
COLOURS = {"thick": "#2f6f4f", "thin": "#8a4b14", "unclear": "#555"}
CAPTIONS = {
    "1_thick.jpg": "Red cells are gone. White cells (dark blue) lie on a pale, even background.",
    "2_thick.jpg": "With parasites: small dots with red chromatin lie free on the background, not inside red cells.",
    "3_thick.jpg": "Pale pink patches are remains of lysed red cells. Faint red cell remains do not make a film thin.",
    "4_thin.jpg": "One layer of intact red cells, side by side with little overlap, each with a clear outline.",
    "5_thin.jpg": "With parasites: the rings sit inside red cells, which only a thin film shows.",
    "6_thin.jpg": "A white cell among intact red cells; the red cells still form one layer.",
    "7_unclear.jpg": "Too far out of focus to judge the red cells: mark Unclear rather than guess.",
}


def example_cards() -> str:
    """Reference cards from tools/reference_examples (NM-AIST thick and thin folders, CC0)."""
    sources = {r["file"]: r for r in json.loads((EXAMPLES / "SOURCES.json").read_text(encoding="utf-8"))}
    cards = []
    for name, caption in CAPTIONS.items():
        kind = sources[name]["type"]
        b64 = base64.b64encode((EXAMPLES / name).read_bytes()).decode("ascii")
        cards.append(f'<div class="card"><img src="data:image/jpeg;base64,{b64}" onclick="enlarge(this)" alt="{kind} example">'
                     f'<p><span class="tag" style="background:{COLOURS[kind]}">{kind.capitalize()}</span>{caption}'
                     f'<br><small>NM-AIST {sources[name]["source_file"]}</small></p></div>')
    return "".join(cards)


def main(raw_dir: str, out: str | None = None) -> None:
    raw = Path(raw_dir)
    with open(raw / "bowen_review.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Fixed order that mixes the two folders: sort by a hash of the file name.
    rows.sort(key=lambda r: hashlib.sha256(r["file_name"].encode()).hexdigest())
    items = []
    for n, r in enumerate(rows):
        meta = {k: r[k] for k in ("file_name", "site", "smear_status", "width", "height")}
        items.append({"id": hashlib.sha256(r["file_name"].encode()).hexdigest()[:12], "b64": thumb(raw / r["file_name"]), "meta": meta})
    key = hashlib.sha256("".join(r["file_name"] for r in rows).encode()).hexdigest()[:8]
    html = PAGE.replace("__EXAMPLES__", example_cards()).replace("__ITEMS__", json.dumps(items)).replace("__KEY__", key)
    dest = Path(out) if out else raw / "bowen_review.html"
    dest.write_text(html, encoding="utf-8")
    print(f"{len(items)} images -> {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main(*sys.argv[1:])
