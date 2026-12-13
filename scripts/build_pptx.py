"""Convert the built HTML deck (slides/index.html) to an editable slides/deck.pptx.

    pip install python-pptx playwright && playwright install chromium
    python scripts/build_pptx.py          (CHROMIUM_PATH=/path/to/chrome to use an already installed Chromium)

Layout is measured in headless Chromium with Arial and tightened Georgia forced. The file uses Arial and
Cambria (lining numerals, so "k90" reads correctly in headings), which headless Chromium doesn't have;
Georgia at -0.055em matches its width. Text, the table and speaker notes stay editable.
"""
import os

from lxml import etree
from playwright.sync_api import sync_playwright
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "slides")
PX = 6350  # EMU per CSS px: 1920 px maps onto a 13.333 in wide slide
SERIF, SANS, MEASURE_SERIF = "Cambria", "Arial", "Georgia"

FORCE_FONTS = f"""
#stage section, #stage section * {{ font-family: {SANS} !important; }}
#stage h1, #stage h2 {{ font-family: {MEASURE_SERIF} !important; letter-spacing: -0.055em !important; }}
"""

EXTRACT = r"""() => {
  const s = document.querySelector('#stage > section.on'), o = s.getBoundingClientRect();
  const box = e => { const r = e.getBoundingClientRect();
    return {x: r.left - o.left, y: r.top - o.top, w: r.width, h: r.height}; };
  const runs = e => { const out = [];
    const walk = (n, parent) => n.childNodes.forEach(c => {
      if (c.nodeType === 3) { if (c.textContent) out.push({text: c.textContent, ...font(parent)}); }
      else if (c.nodeType === 1 && c.tagName === 'BR') out.push({text: '', br: true, ...font(parent)});
      else if (c.nodeType === 1) walk(c, c); });
    walk(e, e); return out; };
  const font = e => { const c = getComputedStyle(e);
    return {size: parseFloat(c.fontSize), bold: parseInt(c.fontWeight) >= 600, color: c.color,
            family: c.fontFamily, upper: c.textTransform === 'uppercase',
            spacing: parseFloat(c.letterSpacing) || 0, va: c.verticalAlign}; };
  const lh = e => parseFloat(getComputedStyle(e).lineHeight) || null;
  const items = [];
  for (const e of s.querySelectorAll('*')) {
    if (e.closest('aside') || e.closest('table') && e.tagName !== 'TABLE') continue;
    if (e.closest('ul') && e.tagName !== 'UL') continue;
    const c = getComputedStyle(e), t = e.tagName;
    if (t === 'TABLE') {
      items.push({kind: 'table', ...box(e), rows: [...e.rows].map(r => ({h: r.getBoundingClientRect().height,
        cells: [...r.cells].map(d => { const k = getComputedStyle(d); return {text: d.textContent, runs: runs(d),
          borderR: k.borderRightColor, borderRW: parseFloat(k.borderRightWidth) || 0,
          w: d.getBoundingClientRect().width, ...font(d), align: k.textAlign,
          border: k.borderBottomColor, borderW: parseFloat(k.borderBottomWidth),
          padX: parseFloat(k.paddingLeft), padY: parseFloat(k.paddingTop),
          bg: k.backgroundColor !== 'rgba(0, 0, 0, 0)' ? k.backgroundColor : getComputedStyle(d.parentElement).backgroundColor}; })}))});
    } else if (t === 'UL') {
      items.push({kind: 'list', ...box(e), lh: lh(e), gap: parseFloat(c.rowGap) || 0, pad: parseFloat(c.paddingLeft),
        items: [...e.children].map(runs)});
    } else if (t === 'IMG') {
      items.push({kind: 'img', ...box(e), src: e.getAttribute('src'), alt: e.alt, nw: e.naturalWidth, nh: e.naturalHeight,
        bg: c.backgroundColor, radius: parseFloat(c.borderTopLeftRadius) || 0});
    } else if (/^(H[1-6]|P)$/.test(t)) {
      items.push({kind: 'text', tag: t, ...box(e), lh: lh(e), runs: runs(e), abs: c.position === 'absolute', align: c.textAlign});
    } else if (t === 'DIV') {
      const bg = c.backgroundColor, dashed = c.borderTopStyle === 'dashed', bar = parseFloat(c.borderLeftWidth) || 0;
      if (dashed || bg !== 'rgba(0, 0, 0, 0)')
        items.push({kind: 'box', ...box(e), bg, dashed, line: c.borderTopColor, lineW: parseFloat(c.borderTopWidth) || 0,
          radius: parseFloat(c.borderTopLeftRadius) || 0});
      else if (bar > 0)
        items.push({kind: 'bar', ...box(e), w: bar, color: c.borderLeftColor});
    }
  }
  const a = s.querySelector('aside');
  return {id: s.id, bg: getComputedStyle(s).backgroundColor, items, notes: a ? a.textContent : ''};
}"""


def rgb(css):
    return RGBColor(*[int(float(v)) for v in css[css.index("(") + 1:-1].split(",")[:3]])


def geom(it):
    return [Emu(int(it[k] * PX)) for k in ("x", "y", "w", "h")]


def fill_run(par, r):
    if r.get("br"):  # <br> in the HTML: a line break inside the same paragraph
        par.add_line_break()
        return
    run = par.add_run()
    run.text = r["text"].upper() if r["upper"] else r["text"]
    f = run.font
    f.size, f.bold, f.color.rgb = Pt(r["size"] / 2), r["bold"], rgb(r["color"])
    f.name = SERIF if MEASURE_SERIF in r["family"] else SANS
    if r.get("va") in ("super", "sub"):  # keep 10^9, theta_T etc. raised/lowered
        run._r.get_or_add_rPr().set("baseline", "30000" if r["va"] == "super" else "-25000")
        # the browser already shrank <sub>/<sup> (~0.83); PowerPoint shrinks offset text
        # again, so give it back the parent size to avoid shrinking twice
        f.size = Pt(r["size"] / 2 / 0.83)
    if r["spacing"] > 0:  # negative spacing is only the measuring adjustment on headings
        run._r.get_or_add_rPr().set("spc", str(int(r["spacing"] / 2 * 100)))


def setup_frame(tf):
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0


def set_paragraph(par, lh):
    if lh:
        par.line_spacing = Pt(lh / 2)


def add_text(slide, it, title_used):
    x, y, w, h = geom({**it, "w": it["w"] + 6})
    if it["tag"] in ("H1", "H2") and not title_used:
        sh = slide.shapes.title
        sh.left, sh.top, sh.width, sh.height = x, y, w, h
    else:
        sh = slide.shapes.add_textbox(x, y, w, h)
    tf = sh.text_frame
    setup_frame(tf)
    par = tf.paragraphs[0]
    par.alignment = {"center": 2, "right": 3}.get(it.get("align"), 1)  # the title placeholder defaults to centered
    set_paragraph(par, it["lh"])
    for r in it["runs"]:
        fill_run(par, r)
    return it["tag"] in ("H1", "H2")


def add_list(slide, it):
    tf = slide.shapes.add_textbox(*geom({**it, "w": it["w"] + 6})).text_frame
    setup_frame(tf)
    pad = int(it["pad"] * PX)
    for i, runs in enumerate(it["items"]):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        set_paragraph(par, it["lh"])
        if it["gap"] and i < len(it["items"]) - 1:
            par.space_after = Pt(it["gap"] / 2)
        pPr = par._p.get_or_add_pPr()
        pPr.set("marL", str(pad))
        pPr.set("indent", str(-pad))
        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "•")
        for r in runs:
            fill_run(par, r)


def add_box(slide, it):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if it["radius"] else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(kind, *geom(it))
    sh.shadow.inherit = False
    if it["radius"]:
        sh.adjustments[0] = it["radius"] / min(it["w"], it["h"])
    if it.get("bg", "rgba(0, 0, 0, 0)") != "rgba(0, 0, 0, 0)":
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(it["bg"])
    else:
        sh.fill.background()
    if it.get("dashed"):
        sh.line.color.rgb = rgb(it["line"])
        sh.line.width = Pt(it["lineW"] / 2)
        sh.line.dash_style = MSO_LINE.DASH
    else:
        sh.line.fill.background()


def add_image(slide, it):
    add_box(slide, it)  # the white card behind the figure
    k = min(it["w"] / it["nw"], it["h"] / it["nh"])
    w, h = it["nw"] * k, it["nh"] * k
    x, y = it["x"] + (it["w"] - w) / 2, it["y"] + (it["h"] - h) / 2
    pic = slide.shapes.add_picture(os.path.join(D, it["src"]), Emu(int(x * PX)), Emu(int(y * PX)), Emu(int(w * PX)), Emu(int(h * PX)))
    pic._element.nvPicPr.cNvPr.set("descr", it["alt"])


def add_table(slide, it):
    rows = it["rows"]
    gf = slide.shapes.add_table(len(rows), len(rows[0]["cells"]), *geom(it))
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    for attr in ("firstRow", "bandRow"):
        tblPr.set(attr, "0")
    tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # No Style, No Grid
    for j, c in enumerate(rows[0]["cells"]):
        tbl.columns[j].width = Emu(int(c["w"] * PX))
    for i, row in enumerate(rows):
        tbl.rows[i].height = Emu(int(row["h"] * PX))
        for j, c in enumerate(row["cells"]):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Emu(int(c["padX"] * PX))
            cell.margin_top = cell.margin_bottom = Emu(int(c["padY"] * PX))
            par = cell.text_frame.paragraphs[0]
            par.alignment = {"center": 2, "right": 3}.get(c["align"], 1)
            for run in c["runs"] or [c]:  # runs keep sub/superscripts (e.g. k_func)
                fill_run(par, run)
            if c.get("bg", "rgba(0, 0, 0, 0)") != "rgba(0, 0, 0, 0)":
                cell.fill.solid()
                cell.fill.fore_color.rgb = rgb(c["bg"])
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if c.get("borderRW"):  # vertical gaps between cells (e.g. the mod-7 grid)
                lr = etree.SubElement(cell._tc.get_or_add_tcPr(), qn("a:lnR"))
                lr.set("w", str(int(c["borderRW"] * PX)))
                etree.SubElement(etree.SubElement(lr, qn("a:solidFill")), qn("a:srgbClr")).set("val", str(rgb(c["borderR"])))
            ln = etree.SubElement(cell._tc.get_or_add_tcPr(), qn("a:lnB"))
            ln.set("w", str(int(c["borderW"] * PX)))
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:srgbClr")).set("val", str(rgb(c["border"])))
            tcPr = cell._tc.get_or_add_tcPr()  # schema order: border lines before the cell fill
            for fill in tcPr.findall(qn("a:solidFill")) + tcPr.findall(qn("a:noFill")):
                tcPr.remove(fill)
                tcPr.append(fill)


def main():
    prs = Presentation()
    prs.slide_width, prs.slide_height = Emu(1920 * PX), Emu(1080 * PX)
    layout = prs.slide_layouts[5]  # Title Only: keeps real slide titles for outline view and screen readers
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        page = b.new_page(viewport={"width": 1920, "height": 1080})
        page.goto("file://" + os.path.join(D, "index.html"))
        page.add_style_tag(content=FORCE_FONTS)
        page.wait_for_timeout(300)
        n = page.evaluate("S.length")
        for i in range(n):
            page.evaluate(f"show({i})")
            page.wait_for_timeout(100)
            data = page.evaluate(EXTRACT)
            slide = prs.slides.add_slide(layout)
            slide.background.fill.solid()
            slide.background.fill.fore_color.rgb = rgb(data["bg"])
            title_used = False
            for it in data["items"]:
                k = it["kind"]
                if k == "text":
                    title_used = add_text(slide, it, title_used) or title_used
                elif k == "list":
                    add_list(slide, it)
                elif k == "img":
                    add_image(slide, it)
                elif k == "table":
                    add_table(slide, it)
                elif k == "box":
                    add_box(slide, it)
                elif k == "bar":
                    add_box(slide, {**it, "bg": it["color"], "radius": 0})
            slide.notes_slide.notes_text_frame.text = data["notes"]
        b.close()
    out = os.path.join(D, "deck.pptx")
    prs.save(out)
    print(f"wrote {os.path.relpath(out, ROOT)} ({n} slides)")


if __name__ == "__main__":
    main()
