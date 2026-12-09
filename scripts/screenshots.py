"""Screenshots for the README: MLflow UI, an Evidently drift report, the FastAPI docs.

Needs `make mlflow-ui` (port 5000) and `make serve` (port 8000) running.
    pip install playwright && python -m playwright install chromium
    python scripts/screenshots.py
"""

import os
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("docs/images")
DRIFT_MONTH = os.getenv("DRIFT_MONTH", "2024-06")


def mlflow_page(page, route: str) -> None:
    """Open an MLflow UI page in 'Model training' mode, with the side chat panel closed."""
    page.goto(f"http://localhost:5000/{route}", wait_until="load")
    page.wait_for_timeout(3000)
    if page.get_by_text("Model training", exact=True).count():
        page.get_by_text("Model training", exact=True).first.click()
        page.wait_for_timeout(1500)
    close = page.locator("button[aria-label='Close']")
    if close.count():
        close.first.click()
        page.wait_for_timeout(1000)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROME_PATH") or None)
        page = browser.new_page(viewport={"width": 1400, "height": 850})

        mlflow_page(page, "#/experiments/1/runs")
        page.screenshot(path=OUT / "mlflow_runs.png")
        mlflow_page(page, "#/models/taxi-duration")
        page.screenshot(path=OUT / "mlflow_registry.png")

        report = Path(f"reports/drift_{DRIFT_MONTH}.html").resolve()
        page.goto(report.as_uri(), wait_until="load")
        page.wait_for_timeout(6000)
        page.screenshot(path=OUT / "drift_report.png")

        page.goto("http://localhost:8000/docs", wait_until="load")
        page.wait_for_selector(".opblock", timeout=30000)  # Swagger UI has rendered
        page.wait_for_timeout(1000)
        page.screenshot(path=OUT / "fastapi_docs.png")
        browser.close()
    print("saved:", ", ".join(sorted(f.name for f in OUT.glob("*.png"))))


if __name__ == "__main__":
    main()
