"""Step 1 recon: login, bootstrap, reveal ONE non-collapsed card. Prints JSON (minus piece list)."""
import json
from heist_client import make_session, login, decode_pieces, api


def show(title, obj):
    print(f"\n===== {title} =====")
    print(json.dumps(obj, ensure_ascii=False, indent=2))


s, email, password = make_session()

login_resp = login(s, email, password)
show("LOGIN", login_resp)
print("Cookies set:", list(s.cookies.keys()))

boot = api(s, "GET", "/api/archive/bootstrap")
print("\nbootstrap status", boot.status_code, "| headers:", dict(boot.headers))
boot = boot.json()
json.dump(boot, open("recon_bootstrap.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
cards = boot.get("cards", [])
show("BOOTSTRAP (cards truncated to first 3)", {**boot, "cards": cards[:3]})
print(f"\n#cards={len(cards)}  collapsed={sum(bool(c.get('collapsed')) for c in cards)}  "
      f"seen={sum(bool(c.get('seen')) for c in cards)}")
print("All card keys:", sorted({k for c in cards for k in c}))
print("cardVariant values:", sorted({str(c.get('cardVariant')) for c in cards}))
print("signalCode values:", sorted({str(c.get('signalCode')) for c in cards}))
for c in cards:
    if c.get("collapsed"):
        show("A COLLAPSED card (NOT revealing it)", c)
        break

# Reveal the first non-collapsed card only
target = next(c for c in cards if not c.get("collapsed"))
show("CARD TO REVEAL", target)
rv = api(s, "POST", "/api/archive/reveal",
         {"reviewToken": target["reviewToken"], "flowToken": boot["flowToken"]})
print("\nreveal status", rv.status_code)
rv = rv.json()
json.dump(rv, open("recon_reveal.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
pieces = rv.get("pieces", [])
show("REVEAL (pieces omitted)", {k: v for k, v in rv.items() if k != "pieces"})
print(f"\n#pieces={len(pieces)}  first 5 pieces: {pieces[:5]}")

for j in ("", " "):
    txt, n = decode_pieces(pieces, rv["span"], rv["flowToken"], joiner=j)
    print(f"\nDecoded (joiner={j!r}, real pieces={n}):\n{txt!r}")
