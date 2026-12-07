"""HTML report -> PDF export.

Prints with the Chrome or Edge already installed on the PC, run headless - nothing extra to install.
(Edge ships with Windows 10/11.)
To pick a browser explicitly, set the environment variable ETA_BROWSER to its executable path.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_NAMES = ["google-chrome", "google-chrome-stable", "chrome", "chromium", "chromium-browser",
          "msedge", "microsoft-edge", "microsoft-edge-stable"]


def _candidates() -> list[Path]:
    c: list[Path] = []
    if sys.platform.startswith("win"):
        for env in ["PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"]:
            base = os.environ.get(env)
            if base:
                c += [Path(base) / "Google/Chrome/Application/chrome.exe",
                      Path(base) / "Microsoft/Edge/Application/msedge.exe"]
    elif sys.platform == "darwin":
        c += [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
              Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
              Path("/Applications/Chromium.app/Contents/MacOS/Chromium")]
    return c


def find_browser() -> str | None:
    """Path to a Chrome / Edge / Chromium executable, or None."""
    env = os.environ.get("ETA_BROWSER")
    if env and Path(env).exists():
        return env
    for n in _NAMES:
        p = shutil.which(n)
        if p:
            return p
    for p in _candidates():
        if p.exists():
            return str(p)
    return None


def _remove_quietly(path: str, tries: int = 5) -> None:
    """Delete a temp folder. If a file is locked, wait and retry; never raise if it still fails."""
    for _ in range(tries):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.5)
    shutil.rmtree(path, ignore_errors=True)   # leftovers are removed by the OS temp cleanup


def html_to_pdf(html_path: str | Path, pdf_path: str | Path | None = None,
                browser: str | None = None, timeout: int = 300) -> Path | None:
    """Save an HTML file as PDF. Returns the PDF path, or None on failure (reason is printed)."""
    html_path = Path(html_path).resolve()
    pdf_path = Path(pdf_path).resolve() if pdf_path else html_path.with_suffix(".pdf")
    browser = browser or find_browser()
    if not browser:
        print("  [pdf] Chrome/Edge not found - skipping PDF. "
              "Open the HTML in a browser and use 'Print -> Save as PDF', or set ETA_BROWSER to the browser path.")
        return None
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    if pdf_path.exists():
        pdf_path.unlink()
    # Use a temporary profile so we don't clash with a browser that is already open.
    # On Windows, browser child processes can hold profile files for a moment after exit,
    # so deleting the temp folder may fail; cleanup retries and then ignores the failure.
    prof = tempfile.mkdtemp(prefix="eta_pdf_")
    try:
        base = [browser, "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                "--disable-extensions", "--disable-sync", f"--user-data-dir={prof}",
                "--no-pdf-header-footer", "--print-to-pdf-no-header", f"--print-to-pdf={pdf_path}"]
        if not sys.platform.startswith("win") and hasattr(os, "geteuid") and os.geteuid() == 0:
            base.append("--no-sandbox")  # needed when running as root on Linux
        for headless in ["--headless=new", "--headless"]:  # fallback for older browsers
            try:
                subprocess.run(base[:1] + [headless] + base[1:] + [html_path.as_uri()],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout, check=False)
            except (OSError, subprocess.TimeoutExpired) as e:
                print(f"  [pdf] Failed to launch browser: {e}")
                return None
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                return pdf_path
    finally:
        _remove_quietly(prof)
    print(f"  [pdf] PDF export failed: {html_path.name}")
    return None
