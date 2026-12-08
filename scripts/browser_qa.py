"""Local browser QA with an explicitly synthetic microphone and real inference API."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import httpx
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--browser", default=None)
    p.add_argument("--checkpoint", default="artifacts/experiments/ast_local_smoke/split/best_model")
    a = p.parse_args()
    out = ROOT / "design/implementation"
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CRY_REASON_CHECKPOINT"] = a.checkpoint
    env["CRY_MODE"] = "reason_only"
    log = (out / "server.log").open("w")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--ws-max-size",
            "262144",
            "--ws-max-queue",
            "8",
        ],
        cwd=ROOT,
        env=env,
        stdout=log,
        stderr=log,
    )
    result = {"screenshots": [], "checks": []}
    errors = []
    try:
        ready = False
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError("Local server exited before readiness; inspect server.log")
            try:
                if httpx.get("http://127.0.0.1:8000/health", timeout=0.5).status_code == 200:
                    ready = True
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        if not ready:
            raise RuntimeError("Server readiness timeout")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                executable_path=a.browser,
                headless=True,
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
            )
            context = browser.new_context(
                viewport={"width": 1440, "height": 1080}, permissions=["microphone"]
            )
            page = context.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto("http://127.0.0.1:8000")
            expect(page.locator("#connection")).to_have_text("Server connected")
            page.screenshot(path=str(out / "desktop-idle.png"), full_page=True)
            result["screenshots"].append("desktop-idle.png")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            for nav in ["files", "experiments", "datasets", "models", "settings", "live"]:
                page.locator(f'nav a[data-page="{nav}"]').click()
                expect(page.locator(f"#page-{nav}")).to_be_visible()
            result["checks"].append("All six navigation pages")
            page.locator("#theme").click()
            assert page.locator("html").get_attribute("data-theme") == "light"
            page.locator("#theme").click()
            page.locator("#parent-toggle").click()
            assert "parent-mode" in page.locator("body").get_attribute("class")
            page.screenshot(path=str(out / "desktop-parent.png"), full_page=True)
            page.locator("#parent-toggle").click()
            page.locator("#start").click()
            expect(page.locator("#mic-status")).to_have_text("Microphone active", timeout=15000)
            expect(page.locator("#history-table")).to_be_visible(timeout=30000)
            page.locator("#developer").evaluate("(e)=>e.open=true")
            page.screenshot(path=str(out / "desktop-live.png"), full_page=True)
            result["screenshots"].append("desktop-live.png")
            page.locator("#stop").click()
            expect(page.locator("#mic-status")).to_have_text("Microphone not active")
            expect(page.locator("#start")).to_be_enabled()
            result["checks"].append(
                "Synthetic microphone, real AudioWorklet, WebSocket inference, history, stop"
            )
            page.locator("#clear-history").click()
            expect(page.locator("#history-empty")).to_be_visible()
            page.locator('nav a[data-page="files"]').click()
            page.locator("#file-input").set_input_files(
                {"name": "invalid.wav", "mimeType": "audio/wav", "buffer": b"not audio"}
            )
            expect(page.locator("#file-status")).to_contain_text(
                "invalid", ignore_case=True, timeout=10000
            )
            page.locator('nav a[data-page="live"]').click()
            page.set_viewport_size({"width": 390, "height": 844})
            page.locator("#developer").evaluate("(e)=>e.open=false")
            page.screenshot(path=str(out / "mobile-live.png"), full_page=True)
            result["screenshots"].append("mobile-live.png")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.locator("#menu").click()
            expect(page.locator("#sidebar")).to_have_class("sidebar open")
            page.locator('nav a[data-page="settings"]').click()
            expect(page.locator("#page-settings")).to_be_visible()
            result["checks"].append("Mobile layout and menu, theme, parent mode, invalid upload")
            context.close()
            browser.close()
        if errors:
            raise RuntimeError("Browser JavaScript errors: " + str(errors))
        result["status"] = "passed"
    except Exception as e:
        result.update(status="failed", error=type(e).__name__, detail=str(e)[:2000])
        raise
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        log.close()
        (out / "browser_qa.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
