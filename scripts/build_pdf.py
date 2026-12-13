"""Print the built HTML deck (slides/index.html) to slides/deck.pdf, one 1920x1080 page per slide, no notes.

    python scripts/build_pdf.py     (needs playwright; CHROMIUM_PATH=/path/to/chrome to use an installed Chromium)

The PDF embeds the fonts and figures, so it looks the same on any computer; upload it alongside deck.pptx.
"""
import os

from playwright.sync_api import sync_playwright

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "slides")

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
    page = b.new_page(viewport={"width": 1920, "height": 1080})
    page.goto("file://" + os.path.join(D, "index.html"))
    page.wait_for_timeout(1500)  # web fonts
    page.emulate_media(media="print")
    page.pdf(path=os.path.join(D, "deck.pdf"), width="1920px", height="1080px", print_background=True, tagged=True, outline=True,
             margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
    b.close()
print("wrote slides/deck.pdf")
