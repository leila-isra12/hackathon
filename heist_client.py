"""Shared client + decoder for the Review Heist site (used by recon.py and scrape.py)."""
import os
import requests
from dotenv import load_dotenv

BASE = "https://heist.etclub.online"

# Headers a real Chrome fetch() from the site's own page sends.
# The API answers 403 to clients that only send the two app headers (checked with probe.py).
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Content-Type": "application/json",
    "X-Review-Heist": "web",
    "Referer": BASE + "/",
    "Sec-Fetch-Site": "same-origin",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
    "sec-ch-ua": '"Chromium";v="131", "Not_A Brand";v="24", "Google Chrome";v="131"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
}

# Decoder constants, ported from the site's JS bundle
H = 65521
J = 30011


def fnv1a_32(s: str) -> int:
    """FNV-1a 32-bit hash over the UTF-8 bytes of s."""
    h = 0x811C9DC5
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def decode_pieces(pieces, span, flow_token, joiner=""):
    """Return (text, n_real) or (None, 0) if decoding fails.

    flow_token must be the one returned IN the reveal response.
    """
    i = fnv1a_32(flow_token)
    r = i % (H - 1) + 1
    l = (i >> 16) % H
    d = pow(r, H - 2, H)  # modular inverse of r (H is prime)

    def p(m):
        return ((m - l) % H) * d % H

    u = p(span) - J
    if u < 0 or u > len(pieces):
        return None, 0
    real = [(p(pc["o"]), pc["t"]) for pc in pieces]
    real = [x for x in real if x[0] < u]
    real.sort(key=lambda x: x[0])
    return joiner.join(t for _, t in real), len(real)


def make_session():
    load_dotenv()
    email, password = os.getenv("HEIST_EMAIL"), os.getenv("HEIST_PASSWORD")
    if not email or not password:
        raise SystemExit("Set HEIST_EMAIL and HEIST_PASSWORD in .env (see .env.example)")
    s = requests.Session()
    s.headers.update(HEADERS)
    return s, email, password


def api(s, method, path, body=None, timeout=30):
    """One API call. POSTs also send Origin, like Chrome does. Returns the raw Response."""
    if method == "POST":
        return s.post(BASE + path, json=body, headers={"Origin": BASE}, timeout=timeout)
    return s.get(BASE + path, timeout=timeout)


def login(s, email, password):
    # Same order as the browser: GET /api/session/me on page load, then POST the login.
    me = api(s, "GET", "/api/session/me")
    print("session/me:", me.status_code)
    r = api(s, "POST", "/api/session/login", {"email": email, "password": password})
    if not r.ok:
        # Show why the server refused (body + headers), never the credentials
        print("LOGIN FAILED:", r.status_code)
        print("Response headers:", dict(r.headers))
        print("Response body:", r.text[:2000])
    r.raise_for_status()
    return r.json()
