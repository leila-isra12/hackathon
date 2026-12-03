"""Download the site's public homepage and its JavaScript files into site_js/
so we can read exactly how the real web page calls /api/session/login.
No login, no API calls: only the public page and its scripts."""
import os
import re
from urllib.parse import urljoin

import requests

BASE = "https://heist.etclub.online/"
OUT = "site_js"
os.makedirs(OUT, exist_ok=True)

html = requests.get(BASE, timeout=30).text
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)
print("saved index.html")

# Every <script src="..."> and <link href="...js"> referenced by the page
urls = set(re.findall(r'src="([^"]+\.js[^"]*)"', html)) | set(re.findall(r'href="([^"]+\.js[^"]*)"', html))
bundles = []
for u in sorted(urls):
    full = urljoin(BASE, u)
    name = os.path.basename(full.split("?")[0])
    r = requests.get(full, timeout=30)
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(r.text)
    print(f"saved {name} ({len(r.text)} chars, status {r.status_code})")
    bundles.append(r.text)

# Lazy-loaded page chunks referenced inside the main bundle (e.g. assets/VaultPage-xxxx.js)
chunks = set()
for text in bundles:
    chunks |= set(re.findall(r"assets/[A-Za-z0-9_-]+\.js", text))
for c in sorted(chunks):
    r = requests.get(urljoin(BASE, c), timeout=30)
    name = os.path.basename(c)
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(r.text)
    print(f"saved {name} ({len(r.text)} chars, status {r.status_code})")
