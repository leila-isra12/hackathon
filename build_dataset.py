"""Step 3: raw_reveals.jsonl -> train.csv (id, review, sentiment) + coverage report.

Decoding joins the real pieces with " " (pieces are whole words; checked on the test run).
Safe to run while scrape.py is still running (a half-written last line is skipped).
"""
import json
import re
from collections import Counter

import pandas as pd

from heist_client import decode_pieces

REVEALS = "raw_reveals.jsonl"
PAGES = "raw_pages.jsonl"


def archive_size_from_log(default=4449):
    """Latest archiveSize the server reported at login (scrape.log)."""
    try:
        sizes = re.findall(r"archiveSize=(\d+)", open("scrape.log", encoding="utf-8").read())
        return int(sizes[-1]) if sizes else default
    except FileNotFoundError:
        return default


def main():
    rows, bad_lines = [], 0
    fails, empties, mismatches = [], [], 0
    with open(REVEALS, encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad_lines += 1
                continue
            resp, card = rec["response"], rec["card"]
            text, _ = decode_pieces(resp.get("pieces", []), resp.get("span", 0), resp.get("flowToken", ""), " ")
            if text is None:
                fails.append(card["signalCode"])
                continue
            if not text.strip():
                empties.append(card["signalCode"])
                continue
            mismatches += card.get("sentimentLabel") != resp.get("sentimentLabel")
            rows.append({"id": resp["reviewId"], "review": text.strip(),
                         "sentiment": resp["sentimentLabel"].strip().lower(),
                         "signalCode": card["signalCode"], "page_no": rec["page_no"]})

    df = pd.DataFrame(rows)
    n_raw = len(df)
    df = df.drop_duplicates("id", keep="first")
    size = archive_size_from_log()

    print(f"reveal records: {n_raw + len(fails) + len(empties)} (+{bad_lines} unreadable lines)")
    print(f"decode failures: {len(fails)} {fails[:10]}")
    print(f"empty texts: {len(empties)} {empties[:10]}")
    print(f"card/reveal label mismatches: {mismatches}")
    print(f"duplicates removed: {n_raw - len(df)}")
    print(f"UNIQUE IDs: {len(df)} / archiveSize {size} = {100 * len(df) / size:.2f}% coverage")
    print("label distribution:", df["sentiment"].value_counts().to_dict())
    print("pages with reveals:", df["page_no"].nunique(), "| last page:", df["page_no"].max())

    # signalCode numbers have gaps (e.g. 0006, 0018 absent on page 1): list them for investigation
    nums = sorted(int(c.split("-")[0]) for c in df["signalCode"])
    missing = sorted(set(range(1, nums[-1] + 1)) - set(nums))
    print(f"signalCode numbers: max {nums[-1]}, {len(missing)} gaps (first: {missing[:15]})")

    # pages walked vs pages with reveals (catches pages where cards were skipped)
    try:
        page_cards = {}
        for line in open(PAGES, encoding="utf-8"):
            try:
                p = json.loads(line)
            except json.JSONDecodeError:
                continue
            vis = [c["signalCode"] for c in p["response"]["cards"] if not c["collapsed"]]
            page_cards.setdefault(p["page_no"], set()).update(vis)
        have = set(df["signalCode"])
        unrevealed = {no: sorted(v - have) for no, v in page_cards.items() if v - have}
        print(f"pages seen: {len(page_cards)} | visible cards never revealed: "
              f"{sum(map(len, unrevealed.values()))} {dict(list(unrevealed.items())[:5])}")
    except FileNotFoundError:
        pass

    df[["id", "review", "sentiment"]].to_csv("train.csv", index=False, encoding="utf-8")
    print("wrote train.csv")


if __name__ == "__main__":
    main()
