"""Smoke test the static app over HTTP under a project path. Requires Playwright."""

import functools
import http.server
import os
import sqlite3
import tempfile
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def check():
    root = Path(__file__).resolve().parents[1]
    handler = functools.partial(QuietHandler, directory=str(root))
    with (
        http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as server,
        sync_playwright() as pw,
    ):
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/web/"
        gpu = bool(os.getenv("CHECK_WEBGPU"))
        args = (
            [
                "--enable-features=Vulkan",
                "--use-vulkan=swiftshader",
                "--use-angle=swiftshader",
                "--disable-vulkan-surface",
                "--enable-unsafe-webgpu",
                "--enable-unsafe-swiftshader",
            ]
            if gpu
            else []
        )
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM"), args=args)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
        page.on(
            "request",
            lambda r: (
                errors.append(r.url)
                if not r.url.startswith(url) and not r.url.startswith("blob:")
                else None
            ),
        )
        page.set_default_timeout(20000)
        page.goto(url)
        page.wait_for_selector("#root")

        def capture(name):
            if os.getenv("CAPTURE_DIR"):
                page.screenshot(path=str(Path(os.environ["CAPTURE_DIR"]) / f"en-{name}.png"))

        page.set_viewport_size({"width": 1440, "height": 1000})
        page.goto(url + "?groups=grade#compare")
        page.wait_for_selector("[data-summary] table")
        capture("grade-comparison")
        assert "+41.47" in page.inner_text("[data-detail]")
        page.click("[data-swap]")
        assert "41.47" in page.inner_text("[data-detail]") and "+41.47" not in page.inner_text(
            "[data-detail]"
        )
        page.click("[data-page=pca]")
        assert page.input_value("[data-view]") == "biplot"
        assert page.is_checked("[data-contour]")
        assert page.input_value("[data-biplot-scale]") == "correlation"
        page.locator("[data-scores]").evaluate(
            "e=>e.closest('section').scrollIntoView({block:'center'})"
        )
        capture("biplot")
        page.click("[data-manage]")
        page.fill("input[name=red]", "Base <X>")
        page.select_option("[name=focusGroup]", "red")
        page.click("#modal button.primary")
        print("isolated", page.locator("[data-scores] canvas").get_attribute("data-marked"))
        assert page.locator("[data-scores] canvas").get_attribute("data-marked") == "768"
        page.click("[data-page=data]")
        print("worksheet", page.inner_text("#position"))
        assert "768" in page.inner_text("#position")
        page.click("[data-unfocus]")
        assert "1,536" in page.inner_text("#position")
        page.click("[data-page=pca]")
        page.click("[data-clear]")
        page.click("[data-mode=blue]")
        page.click("[data-shape]")
        plot = page.locator("[data-scores] canvas")
        plot.scroll_into_view_if_needed()
        box = plot.bounding_box()
        for i, (x, y) in enumerate(
            [(0.25, 0.2), (0.61, 0.22), (0.51, 0.61), (0.36, 0.66), (0.25, 0.2)]
        ):
            page.mouse.move(box["x"] + box["width"] * x, box["y"] + box["height"] * y, steps=6)
            if not i:
                page.mouse.down()
        page.mouse.up()
        print("lasso", plot.get_attribute("data-marked"))
        count = int(plot.get_attribute("data-marked"))
        assert (
            count > 5
            and count < 1536
            and count == int(page.locator("[data-zlines] canvas").get_attribute("data-marked"))
        )
        page.click("[data-undo]")
        assert plot.get_attribute("data-marked") == "0"
        page.click("[data-redo]")
        assert plot.get_attribute("data-marked") == str(count)
        page.set_viewport_size({"width": 390, "height": 850})
        page.click("[data-lang=fr]")
        page.click("[data-category]")
        page.click("#modal button.primary")
        page.locator("[data-scores]").evaluate(
            "e=>e.closest('section').scrollIntoView({block:'center'})"
        )
        capture("mobile-biplot")
        assert page.evaluate("document.documentElement.scrollWidth") == 390
        page.goto(url)
        page.wait_for_selector("#root")
        page.set_viewport_size({"width": 1440, "height": 960})
        page.click('[data-lang="en"]')
        page.click("[data-page=trends]")

        def action(ele, x, y, x1, y1):
            element = page.locator(ele).first
            element.scroll_into_view_if_needed()
            box = element.bounding_box()

            def move(w, h):
                page.mouse.move(box["x"] + box["width"] * w, box["y"] + box["height"] * h, steps=5)

            move(x, y)
            page.mouse.down()
            move(x1, y1)
            page.mouse.up()

        def count(sel):
            return int(page.locator(sel + " canvas").first.get_attribute("data-marked"))

        page.click("[data-mode=red]")
        action("[data-line] canvas", 0.2, 0.4, 0.28, 0.55)
        n = count("[data-line]")
        print("red", n)
        assert 50 < n < 200
        page.check("[data-stacked]")
        assert all(
            int(c.get_attribute("data-marked")) == n
            for c in page.locator("[data-line] canvas").all()
        )
        page.click("[data-page=pca]")
        print("pca", count("[data-scores]"), count("[data-zlines]"))
        assert count("[data-scores]") == n == count("[data-zlines]")
        page.click("[data-mode=blue]")
        action("[data-scores] canvas", 0.3, 0.36, 0.5, 0.65)
        n2 = count("[data-scores]")
        assert n2 > n and n2 == count("[data-zlines]")
        print("brush", n2)
        page.locator("[data-scores]").scroll_into_view_if_needed()
        page.locator("[data-scores]").evaluate(
            "e=>e.closest('section').scrollIntoView({block:'center'})"
        )
        capture("selection")
        page.locator("[data-scale]").select_option("correlation")
        page.locator("[data-bar]").nth(1).click()
        page.locator("[data-loading-map]").evaluate(
            "x=>x.closest('section').scrollIntoView({block:'center'})"
        )
        capture("loadings")
        with page.expect_download() as svg:
            page.click("[data-save-map]")
        assert b"<svg" in svg.value.path().read_bytes()
        page.click("[data-page=trends]")
        assert count("[data-line]") == n2
        capture("marked")
        page.click("[data-undo]")
        assert count("[data-line]") == n
        page.click("[data-clear]")
        assert count("[data-line]") == 0
        page.click("[data-match]")
        page.select_option("#modal select[name=comparison]", "eq")
        page.fill("#modal input[name=a]", "1")
        page.click("#modal button.primary")
        assert count("[data-line]") == 768
        page.click("[data-page=models]")
        page.locator("details:has([data-latent-bars]) summary").click()
        assert page.locator("[data-latent-bars] button").count() == 2
        page.select_option("[data-latent-kind]", "w")
        page.click("[data-clear]")
        page.click('[data-mode=""]')

        for width, lang in [(1440, "en"), (390, "fr")]:
            page.set_viewport_size({"width": width, "height": 930})
            page.click(f'[data-lang="{lang}"]')
            for name in [
                "overview",
                "data",
                "prepare",
                "trends",
                "compare",
                "corr",
                "trials",
                "events",
                "pca",
                "models",
                "forecast",
                "monitor",
                "energy",
            ]:
                if width < 990:
                    page.click("#menu")
                page.click(f'[data-page="{name}"]')
                page.wait_for_timeout(100)
                if page.evaluate("document.documentElement.scrollWidth") > width:
                    errors.append(f"Overflow at {width} on {name}")
                if not page.locator("#root h2").count():
                    errors.append(f"Missing heading at {width} on {name}")
                if os.getenv("CAPTURE_DIR"):
                    page.screenshot(
                        path=str(Path(os.environ["CAPTURE_DIR"]) / f"{lang}-{name}.png")
                    )
                print(
                    lang,
                    name,
                    page.locator("#root").inner_text().replace("\n", " ")[:75],
                    page.locator("#root .warning:visible").all_text_contents()[:1],
                )
        page.click('[data-lang="en"]')
        page.click("#menu")
        page.click('[data-page="corr"]')
        assert "-0.2757" in page.inner_text("#root")
        page.locator("#lags input[type=checkbox]").check()
        page.click("#lags button.primary")
        page.wait_for_selector("#lags canvas")
        if gpu:
            assert "WebGPU (FP32)" in page.inner_text("#lags [role=status]")
            error, counts = page.evaluate("""async () => {
                const {gpuLags,atLag}=await import('./lag.js')
                const x=Array.from({length:3456},(_,i)=>i%14?Math.sin(i/12)+10:null)
                const y=x.map((_,i)=>i%25?Math.cos(i/12)+9:null)
                const result=await gpuLags(x,y,125)
                return [Math.max(...result.map(p=>Math.abs(p.r-atLag(x,y,p.lag).r))),
                        result.every(p=>p.n===atLag(x,y,p.lag).n)]
            }""")
            print("GPU max error", error)
            assert counts and error < 2e-5
        page.click("#save")
        with page.expect_download() as save:
            page.click("[data-export]")
        assert save.value.suggested_filename.endswith(".plantmv.json")
        page.click("#dismiss")
        page.click("#filters")
        page.select_option("#source", "grade")
        page.fill("#value", "1")
        page.fill("#reason", "Grade comparison")
        page.click("#filterForm button")
        assert "768" in page.inner_text(".pagehead")
        page.click("[data-delete]")
        page.select_option("#a", "load")
        page.click("#derive button")
        assert "load_lag" in page.locator("#root").inner_text()
        page.click("#undo")
        assert "load_lag" not in page.locator("#root").inner_text()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trial.sqlite"
            db = sqlite3.connect(path)
            db.execute("create table sample (t TEXT, value REAL)")
            db.executemany(
                "insert into sample values (?,?)", [("2025-01-01", 3), ("2025-01-02", 5)]
            )
            db.commit()
            db.close()
            page.click("#import")
            page.locator("#modal input[type=file]").set_input_files(path)
            page.wait_for_selector("select[name=dbtable] option", state="attached")
            page.click("#modal button[type=submit]")
            page.wait_for_selector(".kpis button")
            assert "2 observations" in page.inner_text(".pagehead")
            assert "4" in page.inner_text(".kpis")
            page.click("#import")
            page.locator("#modal input[type=file]").set_input_files(
                {
                    "name": "roundtrip.json",
                    "mimeType": "application/json",
                    "buffer": save.value.path().read_bytes(),
                }
            )
            page.click("#modal button[type=submit]")
            assert "1,536 observations" in page.inner_text(".pagehead")
            page.click("#save")
            page.click("#modal button[type=submit]")
            page.wait_for_selector("#modal", state="hidden")
            page.click(".project")
            page.wait_for_selector("#modal [data-saved] button")
        print("Errors", errors)
        assert not errors
        browser.close()
        server.shutdown()


if __name__ == "__main__":
    check()
