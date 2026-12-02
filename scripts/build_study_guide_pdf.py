"""Turn docs/STUDY_GUIDE.md into docs/STUDY_GUIDE.pdf.

Markdown -> HTML (python `markdown` package) -> PDF (Microsoft Edge, headless).
Run from the project root:  python scripts/build_study_guide_pdf.py
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "STUDY_GUIDE.md"
HTML = ROOT / "docs" / "STUDY_GUIDE.html"
PDF = ROOT / "docs" / "STUDY_GUIDE.pdf"
EDGE_PATHS = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)

STYLE = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt; line-height: 1.5;
       color: #1a1a1a; max-width: 720px; margin: 0 auto; }
h1 { font-size: 24pt; margin-bottom: 4pt; }
h2 { font-size: 16pt; margin-top: 26pt; padding-top: 8pt; border-top: 1.5px solid #1a1a1a;
     page-break-after: avoid; }
h3 { font-size: 12pt; margin-top: 16pt; page-break-after: avoid; }
code, pre { font-family: Consolas, 'Cascadia Mono', monospace; font-size: 8.6pt; }
code { background: #f0f1f3; padding: 1px 3px; border-radius: 2px; }
pre { background: #f5f6f8; border-left: 3px solid #2146c7; padding: 8px 10px;
      white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; margin: 10pt 0; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border-bottom: 1px solid #c9cdd3; padding: 4px 9px; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #1a1a1a; }
hr { border: none; margin: 0; }
"""


def main() -> None:
    body = markdown.markdown(
        SOURCE.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"]
    )
    HTML.write_text(
        f"<!doctype html><html><head><meta charset='utf-8'><title>StarPulse study guide</title>"
        f"<style>{STYLE}</style></head><body>{body}</body></html>",
        encoding="utf-8",
    )
    edge = next((path for path in EDGE_PATHS if path.exists()), None)
    if edge is None:
        print(f"Edge not found. Open {HTML} in a browser and print to PDF.")
        return
    subprocess.run(
        [str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={PDF}", HTML.as_uri()],
        check=True, capture_output=True,
    )  # fmt: skip
    HTML.unlink()
    print(f"Saved {PDF} ({PDF.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
