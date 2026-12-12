"""Log in to the local Kestra UI and take the screenshots the tutorial needs.

Every page is best effort: a page that fails is logged and skipped, so the run still reports its outputs.
"""

import json
import os
import sys

from playwright.sync_api import sync_playwright

BASE = "http://localhost:8080"
OUT = sys.argv[1]
ids = json.load(open(os.path.join(OUT, "ids.json")))
user, password = os.environ["KESTRA_USER"], os.environ["KESTRA_PASS"]

chat_id = ids.get("chat")
notes_id = ids.get("notes")
pages = [
    ("01-chat-outputs", f"/ui/main/executions/company.ai/chat_completion_gmi_cloud/{chat_id}/outputs"),
    ("03-notes-gantt", f"/ui/main/executions/company.ai/gmi-cloud-release-notes-from-merged-prs/{notes_id}/gantt"),
    ("04-notes-logs", f"/ui/main/executions/company.ai/gmi-cloud-release-notes-from-merged-prs/{notes_id}/logs"),
    ("05-notes-overview", f"/ui/main/executions/company.ai/gmi-cloud-release-notes-from-merged-prs/{notes_id}/overview"),
    ("06-flow-editor", "/ui/main/flows/edit/company.ai/gmi-cloud-release-notes-from-merged-prs/edit"),
]

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
    page.goto(f"{BASE}/ui/login", wait_until="networkidle")
    try:
        page.locator("input[type=email], input[name=username], input[name=email]").first.fill(user)
        page.locator("input[type=password]").first.fill(password)
        page.locator("input[type=password]").first.press("Enter")
        page.wait_for_load_state("networkidle")
    except Exception as e:  # noqa: BLE001
        print("login form not found:", e)
    page.screenshot(path=os.path.join(OUT, "00-after-login.png"))
    for name, path in pages:
        try:
            page.goto(BASE + path, wait_until="networkidle", timeout=45000)
            page.wait_for_timeout(2500)
            page.screenshot(path=os.path.join(OUT, f"{name}.png"))
            print("ok", name, page.url)
        except Exception as e:  # noqa: BLE001
            print("failed", name, path, e)
    # Topology: open the flow editor and switch its panel to Topology.
    try:
        page.goto(BASE + "/ui/main/flows/edit/company.ai/gmi-cloud-release-notes-from-merged-prs/edit", wait_until="networkidle")
        page.get_by_text("Topology", exact=True).first.click()
        page.wait_for_timeout(2500)
        page.screenshot(path=os.path.join(OUT, "02-notes-topology.png"))
        print("ok 02-notes-topology")
    except Exception as e:  # noqa: BLE001
        print("failed 02-notes-topology", e)
    # Chat output: open the Input/Output tab and select the chat_completion task output.
    try:
        page.goto(BASE + f"/ui/main/executions/company.ai/chat_completion_gmi_cloud/{chat_id}/outputs", wait_until="networkidle")
        page.get_by_text("chat_completion", exact=True).last.click()
        page.wait_for_timeout(1500)
        page.screenshot(path=os.path.join(OUT, "01b-chat-task-output.png"))
        print("ok 01b-chat-task-output")
        try:
            page.get_by_text("textOutput").first.click()
            page.wait_for_timeout(1500)
            page.screenshot(path=os.path.join(OUT, "01c-chat-text-output.png"))
            print("ok 01c-chat-text-output")
        except Exception as nested:  # noqa: BLE001
            print("textOutput row not visible; kept task-output screenshot", nested)
    except Exception as e:  # noqa: BLE001
        print("failed 01b-chat-task-output", e)
    # The execute form, opened from the flow page.
    try:
        page.goto(BASE + "/ui/main/flows/edit/company.ai/gmi-cloud-release-notes-from-merged-prs/overview", wait_until="networkidle")
        page.get_by_role("button", name="Execute").first.click()
        page.wait_for_timeout(2000)
        page.screenshot(path=os.path.join(OUT, "07-execute-form.png"))
        print("ok 07-execute-form")
    except Exception as e:  # noqa: BLE001
        print("failed 07-execute-form", e)
    browser.close()
