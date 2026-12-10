"""Data layer: loads the synthetic Marico workbook and exposes the business-logic
helpers the agent's tools rely on (inventory, pricing, recommendations, call priority).

All rules that must never be violated (stock limits, billing price, unit conversion)
live here in deterministic code, NOT in the LLM prompt.
"""
from __future__ import annotations

import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WORKBOOK = ROOT / "Marico_Synthetic_Data.xlsx"


@lru_cache(maxsize=1)
def _load():
    x = pd.read_excel(WORKBOOK, sheet_name=None)
    retailers = x["Retailer_Master"].merge(
        x["Retailer_Preferences"].drop(columns=["Preferred_Language"]), on="Retailer_ID", how="left"
    )
    return {
        "retailers": retailers.set_index("Retailer_ID", drop=False),
        "products": x["Product_Master"].set_index("SKU_ID", drop=False),
        "history": x["Purchase_History"],
        "inventory": x["Distributor_Inventory"],
        "scenarios": x["Call_Scenarios"],
    }


def retailers():
    return _load()["retailers"]


def products():
    return _load()["products"]


def scenarios():
    return _load()["scenarios"].to_dict(orient="records")


# Runtime overrides (e.g. do-not-call flags recorded during calls)
DNC_OVERRIDES: set[str] = set()
# Stock reserved by confirmed orders in this session (so two orders can't oversell)
RESERVED: dict[tuple[str, str], int] = {}


def get_retailer(rid: str) -> dict | None:
    r = retailers()
    if rid not in r.index:
        return None
    d = r.loc[rid].to_dict()
    if rid in DNC_OVERRIDES:
        d["Do_Not_Call_Flag"] = "Yes"
    return d


def get_product(sku: str) -> dict | None:
    p = products()
    return p.loc[sku].to_dict() if sku in p.index else None


def product_label(sku: str) -> str:
    p = get_product(sku)
    return f"{p['Product_Name']} {p['Pack_Size']}" if p else sku


def stock(distributor_id: str, sku: str) -> dict:
    inv = _load()["inventory"]
    row = inv[(inv.Distributor_ID == distributor_id) & (inv.SKU_ID == sku)]
    if row.empty:
        return {"available_units": 0, "status": "Not stocked by distributor", "last_updated": None}
    row = row.iloc[0]
    avail = max(0, int(row.Available_Stock_Units) - RESERVED.get((distributor_id, sku), 0))
    status = "Out of stock" if avail == 0 else ("Low stock" if avail <= 15 else "Available")
    return {"available_units": avail, "status": status, "last_updated": str(row.Last_Updated)}


def history_for(rid: str) -> list[dict]:
    h = _load()["history"]
    rows = h[h.Retailer_ID == rid].sort_values("Days_Since_Last_Order")
    return rows.to_dict(orient="records")


# --------------------------------------------------------------------------------------
# Catalogue search (fuzzy, so "parachute chhota", "saffola gold 5L" etc. resolve)
# --------------------------------------------------------------------------------------
_SYNONYMS = {
    "ltr": "litre", "liter": "litre", "lit": "litre", "l": "litre", "ml": "ml",
    "gm": "g", "gram": "g", "grams": "g", "kilo": "kg",
    "tel": "oil", "तेल": "oil", "पैराशूट": "parachute", "सफोला": "saffola",
}


def _norm(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"(\d+)\s*(ml|l|ltr|litre|liter|g|gm|kg)\b", r"\1 \2", s)
    toks = re.findall(r"[a-z]+|\d+|[^\x00-\x7f]+", s)
    return [_SYNONYMS.get(t, t) for t in toks]


def search_catalogue(query: str, distributor_id: str) -> list[dict]:
    q = set(_norm(query))
    out = []
    for sku, p in products().iterrows():
        hay = set(_norm(f"{p.Brand} {p.Product_Name} {p.Pack_Size} {p.Category}"))
        score = len(q & hay)
        if score:
            out.append((score, sku))
    out.sort(key=lambda t: (-t[0], t[1]))
    best = out[0][0] if out else 0
    return [sku_card(sku, distributor_id) for s, sku in out if s == best][:8]


def sku_card(sku: str, distributor_id: str) -> dict:
    p = get_product(sku)
    st = stock(distributor_id, sku)
    return {
        "sku_id": sku,
        "product": p["Product_Name"],
        "pack_size": p["Pack_Size"],
        "selling_unit": p["Selling_Unit"],
        "billing_price_inr": int(p["Distributor_Billing_Price_INR"]),
        "mrp_inr": int(p["MRP_INR"]),
        "moq_units": int(p["MOQ_Units"]),
        "available_units": st["available_units"],
        "stock_status": st["status"],
    }


def alternatives(sku: str, distributor_id: str) -> list[dict]:
    """In-stock alternatives: same product other pack first, then same category same brand,
    then same category."""
    p = get_product(sku)
    cands = []
    for s, q in products().iterrows():
        if s == sku:
            continue
        rank = None
        if q.Product_Name == p["Product_Name"]:
            rank = 0
        elif q.Brand == p["Brand"] and q.Category == p["Category"]:
            rank = 1
        elif q.Category == p["Category"]:
            rank = 2
        if rank is not None and stock(distributor_id, s)["available_units"] > 0:
            cands.append((rank, s))
    cands.sort()
    return [sku_card(s, distributor_id) for _, s in cands[:3]]


# --------------------------------------------------------------------------------------
# Unit understanding
# --------------------------------------------------------------------------------------
_PACK_RE = re.compile(r"([\d.]+)\s*(ml|litre|g|kg)", re.I)


def pack_volume(sku: str) -> tuple[float, str] | None:
    m = _PACK_RE.search(str(get_product(sku)["Pack_Size"]))
    if not m:
        return None
    v, u = float(m.group(1)), m.group(2).lower()
    if u == "ml":
        return v / 1000, "litre"
    if u == "litre":
        return v, "litre"
    if u == "g":
        return v / 1000, "kg"
    return v, "kg"


def to_units(sku: str, quantity: float, unit: str) -> tuple[int | None, str]:
    """Convert a spoken quantity into sellable units. Returns (units, note).
    Box/carton/case conversions are NOT supplied in the data, so we refuse to guess."""
    unit = (unit or "piece").lower().strip()
    if re.search(r"\b(pack|packs|piece|pieces|pcs?|bottles?|sachets?|jars?|pouch(es)?|units?)\b", unit) and not re.search(
            r"box|carton|case|peti|crate|dabba", unit):
        unit = "piece"   # e.g. "1-litre pack", "500 ml bottle"
    if unit in {"piece", "pieces", "pc", "pcs", "unit", "units", "pack", "packs", "bottle",
                "bottles", "sachet", "sachets", "jar", "jars", "pouch", "can", "tin"}:
        if quantity != int(quantity):
            return None, "Fractional pieces are not possible; ask for a whole number."
        return int(quantity), "units"
    if unit in {"dozen", "darjan", "dazan"}:
        return int(round(quantity * 12)), f"{quantity:g} dozen = {int(round(quantity*12))} units"
    if unit in {"litre", "litres", "liter", "liters", "l", "kg", "kilo", "kilogram", "kgs"}:
        target = "litre" if unit.startswith("l") else "kg"
        pv = pack_volume(sku)
        if not pv or pv[1] != target:
            return None, f"This SKU is not sold by {target}; ask for the number of packs."
        units = quantity / pv[0]
        if abs(units - round(units)) > 1e-6:
            return None, (f"{quantity:g} {target} does not divide evenly into {pv[0]:g} {target} packs; "
                          "ask the retailer how many packs.")
        return int(round(units)), f"{quantity:g} {target} = {int(round(units))} packs of {get_product(sku)['Pack_Size']}"
    if unit in {"box", "boxes", "carton", "cartons", "case", "cases", "peti", "dabba", "crate", "bundle", "outer"}:
        return None, ("Box/carton conversion is not available in the product master. Do NOT guess. "
                      "Ask the retailer how many pieces/packs they want.")
    return None, f"Unknown unit '{unit}'. Ask the retailer to confirm the number of pieces/packs."


# --------------------------------------------------------------------------------------
# Recommendation engine
# --------------------------------------------------------------------------------------
CROSS_SELL_MAP = {
    "Saffola Gold replenishment": ["P006", "P007"],
    "Parachute 200 ml to 500 ml trade-up": ["P001"],
    "Livon / Set Wet personal care cross-sell": ["P012", "P013", "P014", "P015"],
    "Saffola Oats cross-sell": ["P009", "P010", "P011"],
}


def recommendations(rid: str) -> dict:
    """What to recommend and how much.

    Replenishment: an SKU is 'due' when days since last order >= retailer's purchase cycle.
    Suggested qty = average monthly qty scaled to the gap since the last order
    (min = last order qty), capped by available distributor stock.
    Cross-sell: the single highest-value in-stock SKU from the retailer's
    cross-sell opportunity that they have NOT bought recently.
    """
    r = get_retailer(rid)
    did = r["Distributor_ID"]
    cycle = int(r["Purchase_Frequency_Days"])
    hist = history_for(rid)
    bought = {h["SKU_ID"] for h in hist}
    repl = []
    for h in hist:
        days = int(h["Days_Since_Last_Order"])
        avg = int(h["Average_Monthly_Quantity_Units"])
        last = int(h["Last_Order_Quantity_Units"])
        due_ratio = days / max(cycle, 1)
        suggested = max(last, round(avg * min(days, 45) / 30))
        st = stock(did, h["SKU_ID"])
        capped = min(suggested, st["available_units"])
        repl.append({
            "sku_id": h["SKU_ID"],
            "product": product_label(h["SKU_ID"]),
            "last_order_units": last,
            "previous_order_units": int(h["Previous_Order_Quantity_Units"]),
            "avg_monthly_units": avg,
            "days_since_last_order": days,
            "due": due_ratio >= 1.0,
            "due_ratio": round(due_ratio, 2),
            "suggested_units": capped,
            "available_units": st["available_units"],
            "stock_status": st["status"],
            "billing_price_inr": int(get_product(h["SKU_ID"])["Distributor_Billing_Price_INR"]),
        })
    repl.sort(key=lambda x: (-x["due"], -x["due_ratio"] * x["avg_monthly_units"] * x["billing_price_inr"]))

    cross = None
    opp = r.get("Cross_Sell_Opportunity")
    for sku in CROSS_SELL_MAP.get(opp, []):
        st = stock(did, sku)
        if st["available_units"] <= 0:
            continue
        hist_row = next((x for x in repl if x["sku_id"] == sku), None)
        # trade-up / cross-sell only makes sense if they are not already buying it regularly
        if opp != "Saffola Gold replenishment" and hist_row and hist_row["avg_monthly_units"] >= 3:
            continue
        cross = {
            "opportunity": opp,
            "sku_id": sku,
            "product": product_label(sku),
            "reason": {
                "Saffola Gold replenishment": "Retailer buys Saffola Gold regularly; keep the shelf full.",
                "Parachute 200 ml to 500 ml trade-up": "Retailer sells a lot of 200 ml; 500 ml gives better value per ml and higher ticket size.",
                "Livon / Set Wet personal care cross-sell": "Outlet buys hair oil; Livon/Set Wet are natural add-ons for the same shopper.",
                "Saffola Oats cross-sell": "Outlet buys Saffola oil; Saffola Oats extends the same health-conscious shopper.",
            }[opp],
            "suggested_units": min(st["available_units"], 6 if sku not in bought else 3),
            "available_units": st["available_units"],
            "billing_price_inr": int(get_product(sku)["Distributor_Billing_Price_INR"]),
        }
        break
    return {
        "purchase_cycle_days": cycle,
        "typical_order_value_inr": int(r["Typical_Order_Value_INR"]),
        "preferred_brands": r["Preferred_Brands"],
        "replenishment": repl,
        "cross_sell": cross,
    }


# --------------------------------------------------------------------------------------
# When to call: priority score per retailer
# --------------------------------------------------------------------------------------
def call_queue(now: datetime | None = None) -> list[dict]:
    now = now or datetime.now()
    out = []
    for rid, r in retailers().iterrows():
        dnc = r.Do_Not_Call_Flag == "Yes" or rid in DNC_OVERRIDES
        hist = history_for(rid)
        cycle = int(r.Purchase_Frequency_Days)
        due = [h for h in hist if h["Days_Since_Last_Order"] >= cycle]
        min_gap = min(h["Days_Since_Last_Order"] for h in hist) if hist else 999
        due_value = sum(
            h["Average_Monthly_Quantity_Units"] * int(get_product(h["SKU_ID"])["Distributor_Billing_Price_INR"])
            for h in due
        )
        start, end = str(r.Preferred_Calling_Window).split("-")
        in_window = start <= now.strftime("%H:%M") < end
        # score: value at risk of stock-out, weighted by how overdue the outlet is
        score = 0 if dnc else round(due_value * (min_gap / cycle), 0)
        out.append({
            "retailer_id": rid,
            "name": r.Retailer_Name,
            "city": r.City,
            "language": r.Preferred_Language,
            "segment": r.Retailer_Segment,
            "outlet_type": r.Outlet_Type,
            "distributor_id": r.Distributor_ID,
            "calling_window": r.Preferred_Calling_Window,
            "in_window_now": in_window,
            "do_not_call": dnc,
            "skus_due": len(due),
            "days_since_any_order": int(min_gap),
            "purchase_cycle_days": cycle,
            "due_value_inr": int(due_value),
            "priority_score": score,
        })
    out.sort(key=lambda x: (x["do_not_call"], -x["priority_score"]))
    return out
