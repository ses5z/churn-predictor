"""Starts the Streamlit app, opens every page with Playwright, saves screenshots to docs/.
Skipped automatically if Playwright browsers are not installed."""

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["Overview", "Predict a customer", "Batch scoring", "Model performance", "About"]
PORT = 8598


@pytest.fixture(scope="module")
def server():
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app/app.py",
            "--server.port",
            str(PORT),
            "--server.headless",
            "true",
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health")
            break
        except Exception:
            time.sleep(1)
    yield
    proc.terminate()


def test_every_page_opens(server):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:
            pytest.skip("Chromium not installed (run: playwright install chromium)")
        page = browser.new_page(viewport={"width": 1300, "height": 900})
        page.goto(f"http://localhost:{PORT}")
        page.wait_for_selector("text=Churn Predictor")
        for name in PAGES:
            page.get_by_text(name, exact=True).first.click()
            page.wait_for_timeout(2500)
            assert page.locator('[data-testid="stException"]').count() == 0, f"error on {name}"
            page.screenshot(path=str(ROOT / "docs" / f"{name.lower().replace(' ', '_')}.png"), full_page=True)
        browser.close()
