"""Build the documents in docs/.

    docs/STUDY_GUIDE.md               -> docs/STUDY_GUIDE.pdf
    docs/CODE_TEXTBOOK.template.html  -> docs/CODE_TEXTBOOK.html -> docs/CODE_TEXTBOOK.pdf

The textbook template contains lines such as

    @@code src/starpulse/model.py 139-147
    @@code src/starpulse/train.py 184-190 247-252

Each is replaced by those lines of the real file (several ranges are joined
with a "..." line). The code shown in the book is therefore always copied
from the source, never retyped. If a file is edited, check that the line
ranges still point at the right lines.

PDFs are printed with Microsoft Edge (headless).
Run from the project root:  python scripts/build_study_guide_pdf.py
"""

from __future__ import annotations

import html
import subprocess
import textwrap
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
EDGE_PATHS = (
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
)

STUDY_GUIDE_STYLE = """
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


def code_block(file_name: str, ranges: list[str]) -> str:
    """HTML for the given line ranges of one source file."""
    source = (ROOT / file_name).read_text(encoding="utf-8").splitlines()
    pieces = []
    for line_range in ranges:
        first, last = (int(part) for part in line_range.split("-"))
        if not 1 <= first <= last <= len(source):
            raise ValueError(f"{file_name} has no lines {line_range}")
        pieces.append(textwrap.dedent("\n".join(source[first - 1 : last])))
    code = html.escape("\n...\n".join(pieces))
    where = ", ".join(ranges).replace("-", "–")
    return f'<div class="file">{file_name}, lines {where}</div>\n<pre><code>{code}</code></pre>'


def expand_code(template: str) -> str:
    """Replace every '@@code <file> <first>-<last> ...' line by the real source lines."""
    out = []
    for line in template.splitlines():
        if line.startswith("@@code "):
            _, file_name, *ranges = line.split()
            out.append(code_block(file_name, ranges))
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def print_pdf(page: Path, pdf: Path) -> None:
    """Print one HTML file to PDF with headless Edge."""
    edge = next((path for path in EDGE_PATHS if path.exists()), None)
    if edge is None:
        print(f"Edge not found. Open {page} in a browser and print to PDF.")
        return
    subprocess.run(
        [str(edge), "--headless", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf}", page.as_uri()],
        check=True, capture_output=True,
    )  # fmt: skip
    print(f"Saved {pdf} ({pdf.stat().st_size / 1024:.0f} kB)")


def build_study_guide() -> None:
    source = DOCS / "STUDY_GUIDE.md"
    body = markdown.markdown(
        source.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"]
    )
    page = DOCS / "STUDY_GUIDE.html"
    page.write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>StarPulse study guide</title>"
        f"<style>{STUDY_GUIDE_STYLE}</style></head><body>{body}</body></html>",
        encoding="utf-8",
    )
    print_pdf(page, DOCS / "STUDY_GUIDE.pdf")
    page.unlink()


def build_textbook() -> None:
    template = DOCS / "CODE_TEXTBOOK.template.html"
    if not template.exists():
        return
    page = DOCS / "CODE_TEXTBOOK.html"
    page.write_text(expand_code(template.read_text(encoding="utf-8")), encoding="utf-8")
    print(f"Saved {page}")

    # In the PDF the self-check answers must be visible, so open every <details>.
    printable = DOCS / "CODE_TEXTBOOK.print.html"
    printable.write_text(
        page.read_text(encoding="utf-8").replace("<details>", "<details open>"), encoding="utf-8"
    )
    print_pdf(printable, DOCS / "CODE_TEXTBOOK.pdf")
    printable.unlink()


def main() -> None:
    build_study_guide()
    build_textbook()


if __name__ == "__main__":
    main()
