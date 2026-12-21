"""Turn HTML with LaTeX formulas into a PDF through headless Chrome."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from latex2mathml.converter import convert

STYLE = """
@page { size: A4; margin: 14mm 16mm; }
body { font: 9.6pt/1.36 'Liberation Serif', 'Times New Roman', serif; color: #111; margin: 0; }
h1 { font-size: 16pt; margin: 0 0 2pt; } h2 { font-size: 11.6pt; margin: 9pt 0 3pt; break-after: avoid; }
p, ul, ol { margin: 3pt 0 5pt; } li { margin: 1pt 0; } .sub { color: #444; margin-bottom: 6pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.7pt; margin: 4pt 0 6pt; break-inside: avoid; }
th { text-align: left; border-bottom: 1px solid #333; } td, th { padding: 2pt 5pt; vertical-align: top; }
td { border-bottom: 1px solid #ddd; }
figure { margin: 4pt 0 6pt; text-align: center; break-inside: avoid; } figcaption { font-size: 8.4pt; color: #333; }
.key { border-left: 3px solid #2a78d6; padding: 3pt 8pt; background: #f1f6fc; margin: 5pt 0; break-inside: avoid; }
.row { display: flex; gap: 10pt; align-items: center; break-inside: avoid; } .row > * { flex: 1; }
.wide-right > :last-child { flex: 2; }
math { font-family: 'STIX Two Math', 'Latin Modern Math', 'DejaVu Math TeX Gyre', math; font-size: 0.92em; }
.caption { color: #444; margin: 5pt 0 2pt; break-after: avoid; }
math[display=block] { margin: 4pt 0; } code { font-size: 8.4pt; }
"""


def space_functions(tex):
    """Add thin spaces around sin and cos, which Chrome's MathML would otherwise glue together."""
    tex = re.sub(r"(?<=[\w)])\s*(\\(?:sin|cos))", r"\\,\1", tex)
    return re.sub(r"(\\(?:sin|cos)(?:\^\d)?)\s*(?=[a-z\d\\])", r"\1\\,", tex)


def render_math(html):
    """Replace $$...$$ and $...$ with MathML that Chrome draws natively."""
    html = re.sub(r"\$\$(.+?)\$\$", lambda m: convert(space_functions(m[1]), display="block"), html, flags=re.S)
    return re.sub(r"\$(.+?)\$", lambda m: convert(space_functions(m[1])), html, flags=re.S)


def figure(path, caption, width="100%"):
    """Return an HTML figure that points to an image file."""
    return f'<figure><img src="{Path(path).resolve().as_uri()}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


def scientific(value):
    """Format a small number as LaTeX, for example 3.2 x 10^-8."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def write_pdf(title, body, output):
    """Print the page to a PDF file."""
    chrome = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chromium-browser"))), None)
    if chrome is None:
        raise RuntimeError("Building the PDF needs Google Chrome or Chromium")
    page = f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>{title}</title><style>{STYLE}</style>{render_math(body)}</html>'
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "report.html"
        source.write_text(page)
        subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={folder}/profile",
                        f"--print-to-pdf={Path(output).resolve()}", source.as_uri()], check=True, capture_output=True, timeout=60)
