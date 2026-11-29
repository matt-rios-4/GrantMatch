"""Convierte PSet3_memo.md en HTML con CSS de impresion y lo imprime a PDF con Chrome headless."""
import subprocess, sys, tempfile
from pathlib import Path
import markdown

AQUI = Path(__file__).resolve().parent
DOCS = AQUI.parent
SALIDA = DOCS / "PSet3_memo_Cazares_Apellido2.pdf"  # renombrar al ajustar los apellidos
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: A4; margin: 1.3cm 1.5cm 1.3cm 1.5cm; }
html { font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; font-size: 9pt; line-height: 1.25; color: #111; }
body { margin: 0; }
h1 { font-size: 15pt; margin: 0 0 2pt 0; }
h2 { font-size: 11.3pt; margin: 9pt 0 3pt 0; border-bottom: 1px solid #888; padding-bottom: 1pt; break-after: avoid; }
h3 { font-size: 10pt; margin: 6pt 0 2pt 0; break-after: avoid; }
p { margin: 3pt 0; text-align: justify; }
ul, ol { margin: 2pt 0 3pt 0; padding-left: 15pt; }
li { margin: 1pt 0; }
table { border-collapse: collapse; width: 100%; font-size: 7.4pt; margin: 3pt 0; break-inside: avoid; line-height: 1.2; }
th, td { border: 0.5px solid #999; padding: 1.4pt 3pt; text-align: left; vertical-align: top; }
th { background: #e9edf2; }
td.n, th.n { text-align: right; }
code { font-family: Menlo, monospace; font-size: 7.8pt; background: #f3f3f3; padding: 0 1pt; }
.sub { color: #333; font-size: 9pt; margin: 0 0 4pt 0; }
.fig { margin: 4pt 0; text-align: center; break-inside: avoid; }
.fig img { max-width: 100%; }
.fig .cap { font-size: 7.8pt; color: #333; text-align: center; margin-top: 1pt; }
.row { display: flex; gap: 8pt; align-items: flex-start; margin: 4pt 0; break-inside: avoid; }
.row > div { flex: 1; min-width: 0; }
.row img { width: 100%; }
.anexos { break-before: page; }
.anexos table { font-size: 7.3pt; }
"""

def main():
    sys.path.insert(0, str(AQUI))
    from tablas import TABLAS
    md = (AQUI / "PSet3_memo.md").read_text(encoding="utf-8")
    for k, f in TABLAS.items():
        md = md.replace("{{" + k + "}}", f())
    html_body = markdown.markdown(md, extensions=["tables", "attr_list", "md_in_html", "sane_lists"])
    html = f"<!doctype html><html lang='es'><head><meta charset='utf-8'><title>PSet 3 GrantMatch</title><style>{CSS}</style></head><body>{html_body}</body></html>"
    # el HTML vive en docs/memo para que las rutas relativas a ../figuras funcionen
    ruta_html = AQUI / "PSet3_memo.html"
    ruta_html.write_text(html, encoding="utf-8")
    with tempfile.TemporaryDirectory() as perfil:
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--user-data-dir={perfil}",
                        "--no-pdf-header-footer", f"--print-to-pdf={SALIDA}",
                        "--virtual-time-budget=10000", ruta_html.as_uri()],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(SALIDA)

if __name__ == "__main__":
    main()
