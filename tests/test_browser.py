"""Headless Chromium + actual ASGI routes, including submitted jobs and generated PNG."""
import os
import shutil
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright
from climatelab.api import app


def test_interactive_lab():
    with TestClient(app) as client, sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=os.getenv("CHROMIUM") or shutil.which("chromium"))
        page=browser.new_page(viewport={"width":1280,"height":900})
        errors=[]
        page.on("pageerror",lambda exc: errors.append(str(exc)))
        def serve(route):
            req=route.request
            result=client.request(req.method,urlsplit(req.url).path,content=req.post_data,
                                  headers={"Content-Type":"application/json"})
            route.fulfill(status=result.status_code,body=result.content,content_type=result.headers.get("content-type"))
        page.route("http://lab.test/**",serve)
        page.goto("http://lab.test/")
        page.wait_for_selector("#source option",state="attached")
        assert page.locator("nav button").count()==5 and not page.locator(".map").count()
        assert page.locator("#target").input_value()==""
        for k,v in dict(target="2018-06-01",issue="2018-05-01",baseFirst="1991",baseLast="2010",
                        manual="2000:1, 2005:3").items():
            page.locator("#"+k).fill(v)
        page.locator("#generate").click()
        page.wait_for_function("document.querySelector('.map')?.naturalWidth===1350",timeout=120000)
        page.locator("#manual").fill("2000:3, 2005:1")
        assert not page.locator(".map").count()
        page.locator('[data-tab="analogs"]').click()
        page.locator("#archiveFirst").fill("1970");page.locator("#archiveLast").fill("2017")
        page.locator("#idx-AO").check();page.locator("#calc").click()
        page.wait_for_selector("#rankResult tbody tr")
        page.locator('[data-tab="forecast"]').click();page.locator("#predict").click()
        page.wait_for_selector("#forecastResult .stats")
        page.set_viewport_size({"width":390,"height":844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#save").click();page.reload()
        assert page.locator("#target").input_value()==""
        page.locator("#restore").click()
        assert page.locator("#target").input_value()=="2018-06-01"
        assert not errors
        browser.close()
