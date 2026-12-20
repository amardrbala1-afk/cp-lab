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


def test_explicit_lag_before_ranking(monkeypatch, tmp_path):
    monkeypatch.setenv("CPLAB_CACHE", str(tmp_path))
    with TestClient(app) as client, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=os.getenv("CHROMIUM") or shutil.which("chromium"))
        page = browser.new_page(viewport={"width":390,"height":844})
        calls = []
        def serve(route):
            req = route.request
            path = urlsplit(req.url).path
            calls.append(path)
            r = client.request(req.method, path, content=req.post_data, headers={"Content-Type":"application/json"})
            route.fulfill(status=r.status_code, body=r.content, content_type=r.headers.get("content-type"))
        page.route("http://lab.test/**", serve)
        page.goto("http://lab.test/")
        page.locator('[data-tab="analogs"]').click()
        for key,value in dict(issue="2026-12-20", target="2027-01-01", archiveFirst="1979", archiveLast="2025").items():
            page.locator("#"+key).fill(value)
        for key in ["AO","NAO","PNA","PDO"]:
            page.locator("#idx-"+key).check()
        page.locator("#calc").click()
        page.wait_for_selector("#useCoverage")
        assert "/api/analogs" not in calls
        assert page.locator("#lag").input_value()=="0"
        page.locator("#useCoverage").click()
        page.wait_for_function("document.querySelector('#coverageResult').innerText.includes('اكتملت')")
        assert page.locator("#lag").input_value()==page.locator("#monthLag").input_value()=="1"
        assert page.locator("#issue").input_value()=="2026-12-20"
        page.locator("#calc").click()
        page.wait_for_selector("#rankResult tbody tr")
        assert calls.count("/api/analogs")==1
        page.locator('[data-tab="data"]').click()
        page.locator("#inventory").click()
        page.wait_for_selector("#dataResult tbody tr")
        assert page.locator("#dataResult tbody tr").count()==37
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        browser.close()
