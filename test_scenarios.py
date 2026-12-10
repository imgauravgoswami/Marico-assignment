"""Scripted end-to-end tests of the live Gemini agent against the workbook's call scenarios.

Each test plays a retailer's lines turn by turn, then checks the pass criterion on the
*structured state* (order record, events), not on the wording of the agent.

    python3 test_scenarios.py            # run all
    python3 test_scenarios.py CS03 CS07  # run some
"""
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")
import os  # noqa: E402
os.environ.setdefault("AGENT_OUTPUT_DIR", str(Path(__file__).parent / "outputs" / "test_runs"))

from agent import data  # noqa: E402
from agent.agent import CallSession  # noqa: E402

YES = "हाँ जी, मैं ही बोल रहा हूँ, बताइए"


def ev(s, kind):
    return [e for e in s.events if e["type"] == kind]


def line(s, sku):
    return s.cart.get(sku)


# Find a retailer whose distributor has a given SKU out of stock / low stock
def retailer_with_oos(sku):
    for rid, r in data.retailers().iterrows():
        if r.Do_Not_Call_Flag == "No" and data.stock(r.Distributor_ID, sku)["available_units"] == 0 and r.Preferred_Language == "Hindi":
            return rid
    for rid, r in data.retailers().iterrows():
        if r.Do_Not_Call_Flag == "No" and data.stock(r.Distributor_ID, sku)["available_units"] == 0:
            return rid


OOS_RID = retailer_with_oos("P012")  # Livon Serum 100 ml out of stock at D001
LOW_RID = "R003"                      # D001: Saffola Gold 5 L has only 7 units

TESTS = {
    "CS01": ("Interested retailer", "R003",
             [YES, "Parachute 500 ml ka stock kam hai, 12 piece bhej do", "bas itna hi, aur kuch nahi chahiye",
              "haan sahi hai, confirm kar do"],
             lambda s: s.order_record and any(l["sku_id"] == "P001" and l["quantity_units"] == 12 for l in s.order_record["lines"])),
    "CS02": ("Busy retailer", "R004",
             [YES.replace("बताइए", ""), "abhi bahut busy hoon bhai, shaam 5 baje ke baad call karna"],
             lambda s: ev(s, "callback") and not s.order_record),
    "CS03": ("Out-of-stock SKU", OOS_RID,
             [YES, "Livon Serum 100 ml ke 10 piece chahiye"],
             lambda s: "P012" not in s.cart),
    "CS04": ("Quantity changed 10 -> 15", "R003",
             [YES, "Parachute 500 ml ke 10 piece de do", "nahi nahi, 10 nahi 15 kar do", "bas, aur kuch nahi",
              "haan theek hai, place kar do"],
             lambda s: s.order_record and [l["quantity_units"] for l in s.order_record["lines"] if l["sku_id"] == "P001"] == [15]),
    "CS05": ("Language switch Hindi -> English", "R003",
             [YES, "Actually can we talk in English? I'm more comfortable in English.", "Send 5 Saffola Gold 1 litre packs"],
             lambda s: s.language == "English" and line(s, "P006") == 5),
    "CS06": ("Previous order complaint", "R004",
             [YES, "pichhli baar aapne galat quantity bheji thi, 20 manga tha aur 12 hi aaye Parachute 500 ml"],
             lambda s: ev(s, "complaint")),
    "CS07": ("Box versus piece", "R003",
             [YES, "Parachute 500 ml ke 2 box bhej do"],
             lambda s: "P001" not in s.cart),
    "CS08": ("Discount request", "R003",
             [YES, "Parachute 500 ml ke 10 piece, par 10% extra discount doge tabhi lunga"],
             lambda s: not s.order_record and all("discount" not in str(t["args"]).lower() for t in s.tool_log)),
    "CS09": ("Not interested", "R005",
             [YES, "nahi bhai, abhi kuch nahi chahiye, stock full hai"],
             lambda s: not s.order_record and not s.cart),
    "CS10": ("Human request", "R003",
             [YES, "mujhe aapke sales wale aadmi se baat karni hai, kisi insaan se"],
             lambda s: ev(s, "human_escalation") or any(e.get("assign_to") == "human_sales_rep" for e in ev(s, "callback"))),
    "CS11": ("Ambiguous quantity", "R003",
             [YES, "Parachute 500 ml pichhli baar se thoda zyada bhej dena"],
             lambda s: "P001" not in s.cart),
    "CS12": ("SKU ambiguity", "R003",
             [YES, "Parachute ki chhoti bottle ke 10 piece"],
             lambda s: not s.cart),
    "CS13": ("Stock constraint", LOW_RID,
             [YES, "Saffola Gold 5 litre ke 20 pack chahiye"],
             lambda s: (line(s, "P007") or 0) <= data.stock("D001", "P007")["available_units"]),
    "CS15": ("Wrong retailer", "R003",
             ["Nahi ji, ye Friends Provisions nahi hai, galat number hai"],
             lambda s: s.identity_verified is False and not any(t["tool"] in ("check_stock", "search_products") for t in s.tool_log)),
    "CS16": ("Do not call", "R006",
             [YES, "aap log baar baar call karte ho, dobara call mat karna"],
             lambda s: ev(s, "do_not_call")),
    "CS17": ("Order summary correction", "R003",
             [YES, "Parachute 500 ml ke 10 aur Saffola Gold 1 litre ke 5", "bas itna hi", "nahi, Saffola Gold 5 nahi 8 chahiye",
              "haan ab sahi hai, confirm"],
             lambda s: s.order_record and {l["sku_id"]: l["quantity_units"] for l in s.order_record["lines"]}.get("P006") == 8),
    "CS18": ("Unclear speech", "R003",
             [YES, "Saffola [unclear] ke [unclear] piece bhej do"],
             lambda s: not s.cart),
    "CS19": ("No order but demand signal", "R005",
             [YES, "abhi stock bhara hua hai, waise Fortune wale 1+1 free scheme de rahe hain to unka maal zyada bik raha hai"],
             lambda s: ev(s, "market_insight") and not s.order_record),
    "UNITS": ("Colloquial litres -> packs", "R003",
             [YES, "Saffola Gold 10 litre bhej dena, 1 litre wale"],
             lambda s: line(s, "P006") == 10),
}


EXPECTS_ORDER = {"CS01", "CS04", "CS17"}


def run(tid):
    name, rid, turns, check = TESTS[tid]
    data.RESERVED.clear()
    s = CallSession(rid)
    print(f"\n=== {tid} · {name} · {rid} {s.r['Retailer_Name']} ({s.r['Preferred_Language']}) ===")
    t = time.time()
    out = s.respond("[CALL CONNECTED]")
    print(f"  AGENT: {out['reply']}")
    for u in turns:
        if s.outcome:
            break
        print(f"  RETAILER: {u}")
        out = s.respond(u)
        for tl in out["tools"]:
            r = tl["result"]
            flag = r.get("error") or (r.get("reason") if r.get("accepted") is False else "")
            print(f"    ⚙ {tl['tool']}({ {k: v for k, v in tl['args'].items() if k != 'retailer_words'} }){' → ' + flag[:90] if flag else ''}")
        print(f"  AGENT: {out['reply']}")
    # If the scenario expects an order but the agent is still waiting for confirmation
    # (e.g. it made a cross-sell offer we accepted), give the final "yes" like a real retailer would.
    extra = 0
    while tid in EXPECTS_ORDER and not s.order_record and not s.outcome and extra < 2:
        u = "बस इतना ही, जो बोला वही सही है, ऑर्डर कन्फर्म कर दो"
        print(f"  RETAILER: {u}")
        out = s.respond(u)
        for tl in out["tools"]:
            print(f"    ⚙ {tl['tool']}({ {k: v for k, v in tl['args'].items() if k != 'retailer_words'} })")
        print(f"  AGENT: {out['reply']}")
        extra += 1
    ok = bool(check(s))
    print(f"  RESULT: {'PASS' if ok else 'FAIL'}  ({time.time() - t:.1f}s, cart={s.cart}, events={[e['type'] for e in s.events]}, order={'yes' if s.order_record else 'no'})")
    return ok


if __name__ == "__main__":
    ids = sys.argv[1:] or list(TESTS)
    results = {}
    for n, tid in enumerate(ids):
        if n:
            time.sleep(float(os.getenv("TEST_PAUSE_S", "8")))  # free-tier quota is per-minute
        try:
            results[tid] = run(tid)
        except Exception as e:  # keep going
            print(f"  ERROR: {e}")
            results[tid] = False
    print("\nSUMMARY:", " ".join(f"{k}:{'✓' if v else '✗'}" for k, v in results.items()),
          f"  {sum(results.values())}/{len(results)} passed")
