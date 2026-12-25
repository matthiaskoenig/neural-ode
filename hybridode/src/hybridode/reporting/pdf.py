"""A report as an A4 PDF: its markdown as HTML with the figures embedded, printed by a local browser.

The browser is an installed Chrome, Chromium or Edge, which runs without a window. A machine without one,
such as a runner of the CI, gets a warning and no PDF: the markdown is the report, the PDF a copy of it.
"""

import base64
import logging
import os
import re
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

#: the browsers which can print a page, by the name of their command
COMMANDS = ("google-chrome", "chrome", "chromium", "chromium-browser", "microsoft-edge", "msedge")
#: where Windows and macOS install them, which is not on the path
WINDOWS = ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe")
MACOS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
)
#: seconds the browser may take
TIMEOUT = 180

STYLE = """
@page { size: A4; margin: 15mm 13mm; }
body { font: 9.5pt/1.45 "Segoe UI", Helvetica, Arial, sans-serif; color: #1e293b; margin: 0; }
h1 { font-size: 17pt; margin: 0 0 8px; }
h2 { font-size: 13.5pt; margin: 20px 0 6px; padding-bottom: 3px; border-bottom: 1px solid #cbd5e1; }
h3 { font-size: 11pt; margin: 14px 0 4px; }
h4, h5, h6 { font-size: 10pt; margin: 11px 0 4px; }
h1, h2, h3, h4, h5, h6 { break-after: avoid; overflow-wrap: anywhere; }
p, li { overflow-wrap: anywhere; }
table { border-collapse: collapse; width: 100%; margin: 6px 0 12px; font-size: 7.4pt; line-height: 1.3; }
th, td { border: 1px solid #cbd5e1; padding: 2px 4px; text-align: left; overflow-wrap: anywhere; }
th { background: #f1f5f9; }
tr { break-inside: avoid; }
code { font: 0.92em Consolas, Menlo, monospace; background: #f1f5f9; }
pre { background: #f1f5f9; padding: 6px; white-space: pre-wrap; overflow-wrap: anywhere; }
p.figure { text-align: center; margin: 10px 0 4px; break-inside: avoid; break-after: avoid; }
img { max-width: 100%; max-height: 215mm; }
"""


def find_browser() -> Path | None:
    """An installed browser which can print a page, or `None`."""
    for command in COMMANDS:
        found = shutil.which(command)
        if found:
            return Path(found)
    roots = [os.environ.get(name) for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")]
    installed = [Path(root) / name for name in WINDOWS for root in roots if root]
    return next((path for path in (*installed, *map(Path, MACOS)) if path.is_file()), None)


def to_html(report: Path) -> str:
    """The markdown file of a report as one HTML page with its figures inside.

    A link to another file keeps its text only: a PDF would store it as an absolute path of this machine.
    """

    def embed(match: re.Match[str]) -> str:
        data = base64.b64encode((report.parent / match.group(1)).read_bytes()).decode("ascii")
        return f'<p class="figure"><img src="data:image/png;base64,{data}"'

    text = report.read_text(encoding="utf-8")
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(text)
    body = re.sub(r'<a href="(?!https?://)[^"]*">(.*?)</a>', r"\1", body)
    body = re.sub(r'<p><img src="([^":]+)"', embed, body)
    title = escape(text.splitlines()[0].lstrip("# "))
    return (
        f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
        f"<style>{STYLE}</style></head>\n<body>\n{body}</body></html>\n"
    )


def write_pdf(report: Path) -> Path | None:
    """Prints the markdown file of a report to a PDF of the same name next to it.

    Returns:
        The path of the PDF, or `None` with a warning where there is no browser or it fails.
    """
    browser = find_browser()
    if browser is None:
        logger.warning("no PDF of %s: no Chrome, Chromium or Edge was found", report.name)
        return None
    path = report.with_suffix(".pdf").resolve()
    # the profile of its own keeps the browser apart from one which is open; it may hold files a moment longer
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
        page = Path(work) / "report.html"
        page.write_text(to_html(report), encoding="utf-8")
        command = [
            str(browser),
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={Path(work) / 'profile'}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={path}",
            page.as_uri(),
        ]
        try:
            subprocess.run(command, capture_output=True, check=True, timeout=TIMEOUT)  # noqa: S603
        except (OSError, subprocess.SubprocessError) as error:
            logger.warning("no PDF of %s: the browser failed (%s)", report.name, type(error).__name__)
            return None
    if not path.is_file():
        logger.warning("no PDF of %s: the browser wrote none", report.name)
        return None
    return path
