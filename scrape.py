"""Step 2: scrape the Review Heist archive, strictly sequentially.

- reveals every NON-collapsed card on a page before asking for the next page (same as the site's UI)
- appends every raw reveal response to raw_reveals.jsonl immediately (one JSON object per line)
- appends every raw page/bootstrap response to raw_pages.jsonl (for coverage investigation)
- resumable: cards already in raw_reveals.jsonl are not revealed again
- polite: random delay between requests, exponential backoff on 429/5xx (honours Retry-After),
  re-login on 401
- never calls /api/archive/export or anything "premium" (traps)

Usage:
    python scrape.py --max-pages 3     # test run
    python scrape.py                   # full run (stops when nextCursor is null)
"""
import argparse
import json
import random
import re
import time
from datetime import datetime

import requests

from heist_client import make_session, login, api

REVEALS = "raw_reveals.jsonl"
PAGES = "raw_pages.jsonl"
LOG = "scrape.log"
NORMAL_SIGNAL = re.compile(r"^\d{4}-[A-Z0-9]{6}$")  # e.g. 0001-HERRAB (decoys looked like 5413-D60B56)


class Restart(Exception):
    """The flowToken chain is broken (401, or the server rejected the token): re-bootstrap."""


def log(msg):
    line = f"{datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_jsonl(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def load_done():
    """reviewTokens and signalCodes already revealed (for resuming), plus unique reviewIds."""
    tokens, codes, ids = set(), set(), set()
    try:
        with open(REVEALS, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # half-written last line after a crash
                tokens.add(rec["card"]["reviewToken"])
                codes.add(rec["card"]["signalCode"])
                if rec["response"].get("reviewId"):
                    ids.add(rec["response"]["reviewId"])
    except FileNotFoundError:
        pass
    return tokens, codes, ids


class Scraper:
    def __init__(self, delay, reveal_interval, max_retries=10):
        self.delay = delay
        self.reveal_interval = reveal_interval
        self.max_retries = max_retries
        self.s, self.email, self.password = make_session()
        self.archive_size = None
        self.last_reveal = 0.0

    def pause(self, path):
        # polite random delay between every request: delay * [0.7, 1.5]
        time.sleep(self.delay * random.uniform(0.7, 1.5))
        # The server allows ~6 reveals per minute (test run): keep reveals >= reveal_interval apart
        if path.endswith("/reveal"):
            gap = self.reveal_interval * random.uniform(1.0, 1.15) - (time.time() - self.last_reveal)
            if gap > 0:
                time.sleep(gap)

    def do_login(self):
        for attempt in range(self.max_retries):
            try:
                resp = login(self.s, self.email, self.password)
                break
            except requests.ConnectionError as e:  # DNS / network down: wait and retry
                wait = min(30 * 2 ** attempt, 600)
                log(f"network error during login ({e.__class__.__name__}); retry in {wait}s")
                time.sleep(wait)
        else:
            raise SystemExit("Could not log in (network). Check your connection.")
        self.archive_size = resp.get("archiveSize")
        log(f"logged in | archiveSize={self.archive_size} | stage={resp.get('currentStage')}")

    def call(self, method, path, body=None):
        """One API call with retries. Returns parsed JSON. Raises Restart when the chain breaks."""
        n429 = 0
        for attempt in range(self.max_retries):
            self.pause(path)
            try:
                r = api(self.s, method, path, body)
            except requests.RequestException as e:
                wait = min(2 ** attempt * 5, 300)
                log(f"network error on {path}: {e.__class__.__name__}; retry in {wait}s")
                time.sleep(wait)
                continue
            if path.endswith("/reveal"):
                self.last_reveal = time.time()

            if r.status_code == 401:
                log(f"401 on {path}: session expired, logging in again")
                self.do_login()
                raise Restart()
            if r.status_code == 429:
                # One long cooldown instead of rapid retries (those seemed to extend the lockout)
                n429 += 1
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(75 * 2 ** (n429 - 1), 600)
                rl = {k: v for k, v in r.headers.items() if "rate" in k.lower() or "retry" in k.lower()}
                log(f"429 on {path}; cooling down {wait:.0f}s | headers={rl} | body={r.text[:200]!r}")
                time.sleep(wait)
                continue
            if r.status_code >= 500:
                wait = min(2 ** attempt * 5, 300)
                log(f"{r.status_code} on {path}; waiting {wait:.0f}s (attempt {attempt + 1})")
                time.sleep(wait)
                continue
            if not r.ok:
                # 400/403/409...: most likely a stale flowToken. Log the body and restart the chain.
                log(f"{r.status_code} on {path}: {r.text[:300]}")
                raise Restart()

            data = r.json()
            notice = data.get("notice")
            if notice:
                log(f"NOTICE on {path}: {notice}")
                if notice.get("tone") in ("warning", "danger"):
                    raise SystemExit("Stopping on a warning notice: inspect it before continuing.")
            return data
        raise SystemExit(f"Giving up on {path} after {self.max_retries} attempts")

    def run(self, max_pages=None, max_restarts=10):
        self.do_login()
        restarts = 0
        while True:
            try:
                return self.walk(max_pages)
            except Restart:
                restarts += 1
                if restarts > max_restarts:
                    raise SystemExit("Too many restarts; stopping. Check scrape.log.")
                log(f"restarting from bootstrap ({restarts}/{max_restarts})")
                time.sleep(10)

    def walk(self, max_pages):
        """Walk the archive from the first page. Already-revealed cards are skipped (resume)."""
        done_tokens, done_codes, ids = load_done()
        log(f"resume state: {len(ids)} unique reviewIds already in {REVEALS}")

        page = self.call("GET", "/api/archive/bootstrap")
        page_no = 1
        while True:
            flow = page["flowToken"]
            append_jsonl(PAGES, {"page_no": page_no, "ts": time.time(), "response": page})
            cards = page.get("cards", [])
            visible = [c for c in cards if not c.get("collapsed")]

            # Honeypot watch: report anything unusual, but only collapsed cards are skipped.
            odd = [c["signalCode"] for c in visible if not NORMAL_SIGNAL.match(str(c.get("signalCode")))]
            if odd:
                log(f"page {page_no}: visible cards with unusual signalCode: {odd}")
            extra_keys = set(page) - {"flowToken", "nextCursor", "hasMore", "layoutVariant",
                                      "pageSize", "cards", "notice", "links"}
            if extra_keys:
                log(f"page {page_no}: new top-level fields: {sorted(extra_keys)}")

            new = 0
            for c in visible:
                if c["reviewToken"] in done_tokens or c["signalCode"] in done_codes:
                    continue
                rv = self.call("POST", "/api/archive/reveal",
                               {"reviewToken": c["reviewToken"], "flowToken": flow})
                flow = rv["flowToken"]  # every response gives the token for the NEXT call
                append_jsonl(REVEALS, {"page_no": page_no, "ts": time.time(), "card": c, "response": rv})
                done_tokens.add(c["reviewToken"])
                done_codes.add(c["signalCode"])
                if rv.get("reviewId"):
                    ids.add(rv["reviewId"])
                new += 1

            pct = 100 * len(ids) / self.archive_size if self.archive_size else 0
            log(f"page {page_no}: {len(cards)} cards, {len(cards) - len(visible)} collapsed (skipped), "
                f"{new} revealed now | total unique {len(ids)}/{self.archive_size} ({pct:.1f}%)")

            cursor = page.get("nextCursor")
            if not cursor:
                log("nextCursor is null: end of archive")
                return
            if max_pages and page_no >= max_pages:
                log(f"stopping after {max_pages} pages (--max-pages)")
                return
            page = self.call("POST", "/api/archive/page", {"cursor": cursor, "flowToken": flow})
            page_no += 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pages", type=int, default=None, help="stop after N pages (testing)")
    ap.add_argument("--delay", type=float, default=1.0, help="base seconds between requests")
    ap.add_argument("--reveal-interval", type=float, default=11.0,
                    help="minimum seconds between two reveals (server allows ~6/min)")
    args = ap.parse_args()
    Scraper(delay=args.delay, reveal_interval=args.reveal_interval).run(max_pages=args.max_pages)
