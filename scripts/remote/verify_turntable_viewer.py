#!/usr/bin/env python3
"""Headless Chromium functional & visual verification of deliverables/turntable_viewer/index.html."""
import functools
import http.server
import json
import os
import socketserver
import threading
import time
from playwright.sync_api import sync_playwright

TB = "/home/higgs/turntable-vton-bench"
VIEWER_DIR = os.path.join(TB, "deliverables", "turntable_viewer")
OUT_DIR = os.path.join(TB, "outputs", "phase2_viewer_verify")


def start_server(directory: str):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    return httpd, port


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    httpd, port = start_server(VIEWER_DIR)
    url = f"http://127.0.0.1:{port}/index.html"
    console_errors, page_errors, failed_requests = [], [], []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox", "--disable-gpu-sandbox"])
            page = browser.new_page(viewport={"width": 1440, "height": 960})
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))
            page.on("response", lambda r: failed_requests.append(f"{r.status} {r.url}") if r.status >= 400 else None)

            page.goto(url, wait_until="networkidle")
            page.wait_for_function("() => document.getElementById('single-frame').complete && document.getElementById('single-frame').naturalWidth === 720")

            # 1. Switch to Track 1 + Burgundy Cardigan (0 deg)
            page.click('[data-scenario="scenario_d_cardigan"]')
            page.wait_for_timeout(300)
            angle_before = page.text_content("#angle-readout")
            src_before = page.get_attribute("#single-frame", "src")
            page.screenshot(path=os.path.join(OUT_DIR, "viewer_t1_cardigan_0deg.png"))

            # 2. Simulate horizontal mouse drag on the 360 stage!
            box = page.locator("#stage").bounding_box()
            y = box["y"] + box["height"] * 0.5
            x_start = box["x"] + box["width"] * 0.25
            x_end = x_start + max(260, box["width"] * 0.65) * 0.5  # ~180 deg drag
            page.mouse.move(x_start, y)
            page.mouse.down()
            page.mouse.move(x_end, y, steps=18)
            page.mouse.up()
            page.wait_for_timeout(300)
            angle_after_drag = page.text_content("#angle-readout")
            src_after_drag = page.get_attribute("#single-frame", "src")
            page.screenshot(path=os.path.join(OUT_DIR, "viewer_t1_cardigan_dragged.png"))

            # 3. Switch to Track 3 + Charcoal Sweatshirt + jump to 60 deg
            page.click('[data-track="track_3"]')
            page.click('[data-scenario="scenario_c_sweatshirt"]')
            page.click('[data-jump="6"]')
            page.wait_for_timeout(300)
            angle_t3 = page.text_content("#angle-readout")
            score_t3 = page.text_content("#meta-score")
            page.screenshot(path=os.path.join(OUT_DIR, "viewer_t3_sweatshirt_60deg.png"))

            # 4. Switch to 3-Track Simultaneous Compare Mode + Stripe Longsleeve + 180 deg back
            page.click('[data-track="compare"]')
            page.click('[data-scenario="scenario_b_stripe"]')
            page.click('[data-jump="18"]')
            page.wait_for_timeout(400)
            cmp_dims = page.evaluate("""() => ['track_1','track_2','track_3'].map(t => {
                const el = document.getElementById('cmp-' + t);
                return {t, w: el.naturalWidth, h: el.naturalHeight, src: el.getAttribute('src')};
            })""")
            page.screenshot(path=os.path.join(OUT_DIR, "viewer_compare_3tracks_stripe_180deg.png"))

            browser.close()
    finally:
        httpd.shutdown()

    metrics = {
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "angle_before_drag": angle_before,
        "angle_after_drag": angle_after_drag,
        "drag_changed_angle": (angle_before != angle_after_drag) and (src_before != src_after_drag),
        "src_before_drag": src_before,
        "src_after_drag": src_after_drag,
        "track3_check": {"angle": angle_t3, "score": score_t3},
        "compare_mode_images": cmp_dims,
        "all_checks_passed": (
            len(console_errors) == 0
            and len(page_errors) == 0
            and len(failed_requests) == 0
            and angle_before != angle_after_drag
            and all(x["w"] == 720 and x["h"] == 1280 for x in cmp_dims)
        ),
    }
    with open(os.path.join(OUT_DIR, "viewer_verify_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    assert metrics["all_checks_passed"], "Viewer verification failed!"


if __name__ == "__main__":
    main()
