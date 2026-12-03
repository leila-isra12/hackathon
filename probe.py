"""Find out why the API returns 403 to the script but not to the browser.
Only calls GET /api/session/me (no login, no credentials) once per variant."""
import requests

URL = "https://heist.etclub.online/api/session/me"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

# Headers a real Chrome fetch() from the site's own page sends
BROWSER_FETCH = {
    "User-Agent": UA,
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Content-Type": "application/json",
    "X-Review-Heist": "web",
    "Referer": "https://heist.etclub.online/",
    "Sec-Fetch-Site": "same-origin",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
    "sec-ch-ua": '"Chromium";v="131", "Not_A Brand";v="24", "Google Chrome";v="131"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
}


def show(name, r):
    print(f"{name:45s} -> {r.status_code}  {r.text[:120]!r}")


# 1. requests, only the two headers the site's JS sets
show("1 requests, minimal headers",
     requests.get(URL, headers={"Content-Type": "application/json", "X-Review-Heist": "web"}, timeout=30))

# 2. requests, full browser-like fetch headers
show("2 requests, full browser fetch headers", requests.get(URL, headers=BROWSER_FETCH, timeout=30))

# 3. curl_cffi: same headers AND a real Chrome TLS fingerprint (only if installed)
try:
    from curl_cffi import requests as creq
    show("3 curl_cffi impersonate=chrome + headers",
         creq.get(URL, headers={k: v for k, v in BROWSER_FETCH.items() if k != "User-Agent"},
                  impersonate="chrome", timeout=30))
except ImportError:
    print("3 curl_cffi not installed (run: pip install curl_cffi) -> skipped")
