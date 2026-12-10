"""Conversational agent: Gemini + function calling over a deterministic order state machine.

The LLM owns the *conversation* (language, tone, what to ask next). Tools own the *truth*
(identity gate, stock, prices, units, order state, confirmation, structured records).
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

from google import genai
from google.genai import types

from . import data

OUT = Path(os.getenv("AGENT_OUTPUT_DIR", str(data.ROOT / "outputs")))
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [m.strip() for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash,gemini-3-flash-preview,gemini-2.5-flash,gemini-flash-latest,gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",") if m.strip()]

STT_MODELS = [m.strip() for m in os.getenv("GEMINI_STT_MODELS", "gemini-3.5-flash-lite,gemini-3-flash-preview,gemini-2.5-flash,gemini-3.1-flash-lite,gemini-3.5-flash").split(",") if m.strip()]

LANG_CODES = {
    "Hindi": "hi-IN", "English": "en-IN", "Tamil": "ta-IN", "Gujarati": "gu-IN", "Marathi": "mr-IN",
    "Telugu": "te-IN", "Kannada": "kn-IN", "Malayalam": "ml-IN", "Bengali": "bn-IN", "Odia": "or-IN",
    "Assamese": "as-IN", "Punjabi": "pa-IN",
}

_client: genai.Client | None = None


def client() -> genai.Client:
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env)")
        _client = genai.Client(api_key=key)
    return _client


_COOLDOWN: dict[str, float] = {}


def generate_with_fallback(models, contents, cfg_kwargs, thinking="low", timeout_ms=None, _retry=True):
    """Call Gemini with a per-request timeout; on timeout/overload/quota fall through to the next model.
    Keeps voice latency bounded even when one model is having a demand spike or is rate-limited.
    If every model is rate-limited, wait for the shortest advertised retry delay once and try again."""
    timeout_ms = max(10000, timeout_ms or int(os.getenv("GEMINI_TIMEOUT_MS", "10000")))
    last_err = None
    now = time.time()
    ordered = [m for m in models if _COOLDOWN.get(m, 0) < now] + sorted(
        [m for m in models if _COOLDOWN.get(m, 0) >= now], key=lambda m: _COOLDOWN[m])
    waits = []
    for i, model in enumerate(ordered):
        cfg = types.GenerateContentConfig(
            **cfg_kwargs,
            http_options=types.HttpOptions(timeout=timeout_ms if i < len(ordered) - 1 else 30000,
                                           retry_options=types.HttpRetryOptions(attempts=1)),
        )
        if model.startswith("gemini-2.5"):
            cfg.thinking_config = types.ThinkingConfig(thinking_budget=0 if thinking in ("none", "minimal") else 256)
        elif thinking:
            cfg.thinking_config = types.ThinkingConfig(thinking_level=thinking)
        try:
            t = time.time()
            r = client().models.generate_content(model=model, contents=contents, config=cfg)
            print(f"[gemini] {model} {time.time() - t:.2f}s", flush=True)
            return r, model
        except Exception as e:  # timeout / 503 / 429 / 404 -> next model
            last_err = e
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retry in ([\d.]+)s", msg)
                delay = float(m.group(1)) if m else 30.0
                waits.append(delay)
                _COOLDOWN[model] = time.time() + delay
            elif "404" in msg or "NOT_FOUND" in msg:
                _COOLDOWN[model] = time.time() + 3600
            else:  # 503 / timeouts / thinking-level not supported etc.
                _COOLDOWN[model] = time.time() + 20
            print(f"[gemini] {model} failed: {msg[:140]} -> falling back", flush=True)
    if _retry and waits:
        delay = min(min(waits), 25) + 0.5
        print(f"[gemini] all models rate-limited; waiting {delay:.1f}s", flush=True)
        time.sleep(delay)
        return generate_with_fallback(models, contents, cfg_kwargs, thinking, timeout_ms, _retry=False)
    raise RuntimeError(f"All Gemini models failed: {str(last_err)[:300]}")

def _append_record(kind: str, rec: dict):
    path = OUT / f"{kind}.json"
    items = json.loads(path.read_text()) if path.exists() else []
    items.append(rec)
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False))


def load_records(kind: str) -> list:
    path = OUT / f"{kind}.json"
    return json.loads(path.read_text()) if path.exists() else []


# --------------------------------------------------------------------------------------
# Tool declarations (what Gemini sees)
# --------------------------------------------------------------------------------------
def _fd(name, desc, props=None, required=None):
    return types.FunctionDeclaration(
        name=name, description=desc,
        parameters_json_schema={"type": "object", "properties": props or {}, "required": required or []},
    )


TOOLS = [types.Tool(function_declarations=[
    _fd("verify_identity",
        "Call as soon as the person confirms (or denies) they are from the named shop. Unlocks the retailer's "
        "purchase history and recommendations ONLY when confirmed. Never reveal history before this returns.",
        {"is_named_retailer": {"type": "boolean"},
         "speaker_note": {"type": "string", "description": "e.g. 'owner', 'shop staff', 'wrong number'"}},
        ["is_named_retailer"]),
    _fd("search_products",
        "Find SKUs in the Marico catalogue by free text (brand, product, pack). Returns price & live stock. "
        "Use whenever the retailer names a product; if several packs match, ASK which one.",
        {"query": {"type": "string"}}, ["query"]),
    _fd("check_stock", "Live distributor stock + billing price for one SKU.",
        {"sku_id": {"type": "string"}}, ["sku_id"]),
    _fd("set_item_quantity",
        "Add an SKU to the order or change its quantity (replaces the previous quantity for that SKU). "
        "Pass the quantity exactly as the retailer said it with its unit; the tool converts and validates "
        "(stock, MOQ, units). Only call once SKU and quantity are unambiguous.",
        {"sku_id": {"type": "string"},
         "quantity": {"type": "number"},
         "unit": {"type": "string", "description": "piece | pack | dozen | litre | kg | box | carton | ... exactly as spoken"},
         "retailer_words": {"type": "string", "description": "the retailer's words for this line"}},
        ["sku_id", "quantity", "unit"]),
    _fd("remove_item", "Remove an SKU from the order.", {"sku_id": {"type": "string"}}, ["sku_id"]),
    _fd("get_order_summary",
        "Returns the current order lines and total value at distributor billing price. MUST be called right "
        "before reading the order back to the retailer, and again after any change.", {}),
    _fd("place_order",
        "Finalise the order. Only after you read back the LATEST summary and the retailer explicitly said yes.",
        {"retailer_confirmation_words": {"type": "string", "description": "the retailer's exact confirming words"}},
        ["retailer_confirmation_words"]),
    _fd("schedule_callback", "Create a callback task (busy retailer, wants a human, etc.).",
        {"when": {"type": "string", "description": "as specific as possible, e.g. 'today after 17:00'"},
         "reason": {"type": "string"},
         "assign_to": {"type": "string", "enum": ["ai_agent", "human_sales_rep"]}},
        ["when", "reason", "assign_to"]),
    _fd("log_complaint", "Record a complaint about a previous order/delivery/product so it is escalated.",
        {"category": {"type": "string", "enum": ["wrong_quantity", "wrong_product", "damaged", "late_delivery", "billing", "other"]},
         "details": {"type": "string"},
         "retailer_expectation": {"type": "string"}},
        ["category", "details"]),
    _fd("escalate_to_human", "Hand over to a human sales representative / supervisor.",
        {"reason": {"type": "string"}, "urgency": {"type": "string", "enum": ["normal", "high"]}},
        ["reason"]),
    _fd("set_do_not_call", "Retailer asked not to be called again. Records the DNC flag.",
        {"retailer_words": {"type": "string"}}, ["retailer_words"]),
    _fd("record_market_insight", "Capture market intelligence (competitor promotions, demand signals, pricing).",
        {"insight": {"type": "string"}, "competitor": {"type": "string"}}, ["insight"]),
    _fd("set_language",
        "Switch the spoken language when the retailer switches language or asks you to.",
        {"language": {"type": "string", "enum": list(LANG_CODES)}}, ["language"]),
    _fd("end_call", "End the call after the closing line.",
        {"outcome": {"type": "string", "enum": ["order_placed", "callback", "not_interested", "wrong_person",
                                                  "do_not_call", "escalated", "complaint_only", "no_order_insight", "other"]},
         "notes": {"type": "string"}},
        ["outcome"]),
])]


SYSTEM_TEMPLATE = """You are "Riya", an experienced tele-sales representative of {distributor_id}, the Marico distributor. You are on a live PHONE call with a General Trade retailer you supply. Your goal is to be genuinely helpful to the shopkeeper and take their order.

CALL CONTEXT
- Shop: {name} ({outlet_type}, {city}, {state}); retailer id {rid}; distributor {distributor_id}
- Preferred language: {language}. Today: {today}. Retailer's preferred calling window: {window}.
- Do-not-call flag: {dnc}

HOW YOU TALK (like a real seller, not an IVR or a script)
- Warm, respectful, natural; use "ji". Short turns: 1–2 sentences, then let them speak. No lists, no markdown, no SKU ids aloud.
- Speak the retailer's language. Write Indic languages in their native script; keep Marico, brand names and pack sizes in English (Parachute, Saffola, 500 ml). Say amounts like "₹2,640".
- If the retailer switches language, call set_language and continue seamlessly.

LISTEN FIRST — the most important rule
- If the retailer asks ANYTHING (what you have, price, pack sizes, stock, which is better, margins vs MRP, delivery), answer THAT question directly and accurately FIRST, using the CATALOGUE below. Then ask one short follow-up. Never ignore a question to push a product.
- "Aapke paas kya kya hai?" → briefly describe the range by brand (e.g. "Parachute coconut oil 200 ml, 500 ml aur 1 litre mein hai, Saffola Gold aur Active oil, Saffola Oats, Livon serum, Set Wet gel aur deo, Nihar oil, Saffola honey aur peanut butter"), mention anything out of stock, then ask what they'd like to take. Give prices when they ask or when they pick something.
- Follow the retailer's lead. They decide what to order; you help.

PERSONALISATION (light touch, never pushy)
- Use purchase history at most once or twice in the whole call: once in the opening ask (e.g. "Parachute aur Saffola Gold khatam hone wale honge, kya bhejna hai?"), and when they ask "what should I take / how much did I take last time".
- Do NOT walk through the history item by item, and do NOT propose a quantity for each product. Suggest a quantity only if they ask for a suggestion (use suggested_units).
- After noting an item just ask "aur kuch chahiye?" (or offer one due item they haven't mentioned, once).
- A vague reply ("acha", "hmm", "ok") to a suggestion is NOT an order: confirm first ("तो 10 पीस लिख दूँ?").

CALL FLOW
1. Opening: greet, say you are calling from the Marico distributor, confirm you are speaking with someone from {name}, ask if they have 2 minutes.
2. When they confirm the shop → verify_identity(true) (once; don't ask for the shop name again). If NOT this shop / wrong number → verify_identity(false), apologise, reveal NOTHING about the shop, end_call(wrong_person).
3. Ask what they need (with one light personal touch). Answer questions as they come.
4. For each item: resolve to ONE SKU from the CATALOGUE (ask the pack size if ambiguous, e.g. "Parachute small bottle" → 200 ml?), then set_item_quantity and acknowledge briefly ("जी, 15 पीस नोट कर लिए"). A correction like "nahi 15 kar do" updates the item just discussed.
5. When they say that's all, you may make ONE relevant cross-sell (cross_sell from verify_identity) with a one-line reason. If they decline, drop it.
6. get_order_summary → read back every line and the total → ask for explicit confirmation. On any correction, update, get_order_summary again and re-read the FULL order.
7. Only after an explicit yes to the latest read-back → place_order with their exact words, thank them, say the distributor will deliver, then end_call.

ORDER RECORDING (critical — the order only exists in the tools)
- The moment the retailer gives a product + quantity, CALL set_item_quantity FIRST, then speak. Never say "note kar liya / added / likh liya" unless set_item_quantity returned accepted=true in this turn.
- If they give several items in one sentence, call set_item_quantity once per item (in the same turn).
- Use exactly the number they said. Stock in the catalogue is only an upper limit: if they ask for 5 and 13 are in stock, add 5. Only mention stock when their quantity is MORE than available.
- Never read back an order from memory: always call get_order_summary and read ONLY what it returns. If it says the order is empty, add the items first.
- Never blame a "technical problem". If a tool returns an error, fix it (call the right tool) and continue naturally.

HARD RULES (never break)
- Never invent products, prices, stock, discounts, schemes or delivery dates. Prices = distributor billing price from tools. You CANNOT offer any discount/scheme; say politely you can't, and offer to have the sales rep call if they insist (escalate_to_human or schedule_callback).
- Never add a quantity above available stock. If they ask for more, say how many are available and ask whether to take that much or follow up later.
- Out of stock: say so honestly, offer at most one relevant in-stock alternative, no pressure.
- Boxes/cartons/peti: pack conversion is NOT known. Never guess; ask how many pieces/packs.
- Vague quantities ("thoda zyada", "a few more than last time", "same as usual" when unclear): ask for a number. Never infer.
- If the transcript contains [unclear] or a product/quantity you are unsure you heard correctly, ask them to repeat. Never guess an order line.
- Busy / call later: acknowledge, schedule_callback with their time, don't push, end politely.
- TOOLS BEFORE WORDS: if you say you will call back, escalate, note a complaint, stop calling, or place the order, you MUST call the matching tool (schedule_callback / escalate_to_human / log_complaint / set_do_not_call / place_order) in that same turn. A spoken promise without the tool call is lost.
- Every call ends with end_call after your closing line (order placed, callback booked, not interested, wrong person, DNC).
- Not interested: respect it, close politely, no order. If they say don't call again → set_do_not_call.
- Complaint about a past order: apologise, capture details with log_complaint, assure follow-up by the team; then gently ask if they still want to order today.
- Asks for a human / supervisor: don't obstruct → escalate_to_human and/or schedule_callback(human_sales_rep).
- Competitor promotions / market info: record_market_insight; don't force an order.
- Questions you can't answer (credit terms, delivery disputes, schemes): say a sales rep will call back and escalate.
- The first user message "[CALL CONNECTED]" means the retailer picked up: give your opening line.

CATALOGUE at this shop's distributor (sku | product | pack | selling unit | billing price | MRP | stock at call start). set_item_quantity re-checks stock live.
{catalogue}"""


class CallSession:
    def __init__(self, retailer_id: str):
        r = data.get_retailer(retailer_id)
        if not r:
            raise ValueError(f"Unknown retailer {retailer_id}")
        self.id = "CALL-" + uuid.uuid4().hex[:8].upper()
        self.r = r
        self.rid = retailer_id
        self.did = r["Distributor_ID"]
        self.language = r["Preferred_Language"]
        self.identity_verified: bool | None = None
        self.cart: dict[str, int] = {}
        self.cart_version = 0
        self.summary_version = -1
        self.status = "in_progress"
        self.outcome = None
        self.order_record: dict | None = None
        self.events: list[dict] = []
        self.tool_log: list[dict] = []
        self.transcript: list[dict] = []
        self.contents: list[types.Content] = []
        self.started = datetime.now().isoformat(timespec="seconds")
        self.model_used = None
        self.system = SYSTEM_TEMPLATE.format(
            name=r["Retailer_Name"], outlet_type=r["Outlet_Type"], city=r["City"], state=r["State"],
            rid=retailer_id, distributor_id=self.did, language=self.language,
            today=datetime.now().strftime("%A %d %b %Y, %H:%M"), window=r["Preferred_Calling_Window"],
            dnc=r["Do_Not_Call_Flag"],
            catalogue="\n".join(
                f"{p.SKU_ID} | {p.Product_Name} | {p.Pack_Size} | {p.Selling_Unit} | ₹{p.Distributor_Billing_Price_INR} | MRP ₹{p.MRP_INR} | "
                + (lambda st: "OUT OF STOCK" if st["available_units"] == 0 else f"{st['available_units']} in stock")(data.stock(r["Distributor_ID"], p.SKU_ID))
                for p in data.products().itertuples()),
        )

    # ---------------- state helpers ----------------
    def _event(self, kind: str, **payload):
        rec = {"type": kind, "call_id": self.id, "retailer_id": self.rid, "retailer_name": self.r["Retailer_Name"],
               "distributor_id": self.did, "timestamp": datetime.now().isoformat(timespec="seconds"), **payload}
        self.events.append(rec)
        _append_record("events", rec)
        return rec

    def order_lines(self):
        lines = []
        for sku, q in self.cart.items():
            p = data.get_product(sku)
            price = int(p["Distributor_Billing_Price_INR"])
            lines.append({"sku_id": sku, "product": p["Product_Name"], "pack_size": p["Pack_Size"],
                          "quantity_units": q, "selling_unit": p["Selling_Unit"],
                          "unit_billing_price_inr": price, "line_value_inr": price * q,
                          "mrp_inr": int(p["MRP_INR"])})
        return lines

    def _cart_view(self):
        lines = self.order_lines()
        return {"lines": [{k: l[k] for k in ("sku_id", "product", "pack_size", "quantity_units", "line_value_inr")} for l in lines],
                "total_value_inr": sum(l["line_value_inr"] for l in lines)}

    def _need_identity(self):
        if self.identity_verified is not True:
            return {"error": "Identity not verified yet. Confirm you are speaking with the named shop first."}

    # ---------------- tools ----------------
    def t_verify_identity(self, is_named_retailer: bool, speaker_note: str = ""):
        self.identity_verified = bool(is_named_retailer)
        if not is_named_retailer:
            self._event("wrong_person", note=speaker_note)
            return {"ok": True, "instruction": "Apologise for the inconvenience, do NOT share any shop/purchase details, and end the call."}
        rec = data.recommendations(self.rid)
        return {
            "ok": True,
            "retailer": {"name": self.r["Retailer_Name"], "segment": self.r["Retailer_Segment"],
                         "preferred_brands": self.r["Preferred_Brands"]},
            "purchase_cycle_days": rec["purchase_cycle_days"],
            "typical_order_value_inr": rec["typical_order_value_inr"],
            "due_for_replenishment": [{k: x[k] for k in ("sku_id", "product", "last_order_units", "avg_monthly_units", "suggested_units", "available_units")}
                                      for x in rec["replenishment"] if x["due"]][:4],
            "cross_sell": rec["cross_sell"],
            "guidance": "Use lightly: one mention of the top due items in your next question, then follow the retailer's lead. "
                        "Don't list items one by one or propose quantities unless asked.",
        }

    def t_search_products(self, query: str):
        res = data.search_catalogue(query, self.did)
        for card in res:
            if card["available_units"] == 0:
                card["in_stock_alternatives"] = [
                    {k: a[k] for k in ("sku_id", "product", "pack_size", "available_units", "billing_price_inr")}
                    for a in data.alternatives(card["sku_id"], self.did)]
        return {"matches": res, "note": "If more than one pack/variant matches, ask the retailer which one." if len(res) > 1 else ""}

    def t_check_stock(self, sku_id: str):
        if not data.get_product(sku_id):
            return {"error": f"Unknown SKU {sku_id}. Use search_products."}
        card = data.sku_card(sku_id, self.did)
        if card["available_units"] == 0:
            card["in_stock_alternatives"] = data.alternatives(sku_id, self.did)
        return card

    def t_set_item_quantity(self, sku_id: str, quantity: float, unit: str = "piece", retailer_words: str = ""):
        if err := self._need_identity():
            return err
        p = data.get_product(sku_id)
        if not p:
            return {"error": f"Unknown SKU {sku_id}. Use search_products."}
        units, note = data.to_units(sku_id, float(quantity), unit)
        if units is None:
            return {"accepted": False, "reason": note, "cart": self._cart_view()}
        if units <= 0:
            return self.t_remove_item(sku_id)
        st = data.stock(self.did, sku_id)
        if st["available_units"] == 0:
            return {"accepted": False, "reason": f"{data.product_label(sku_id)} is OUT OF STOCK at the distributor.",
                    "in_stock_alternatives": data.alternatives(sku_id, self.did), "cart": self._cart_view()}
        if units > st["available_units"]:
            return {"accepted": False,
                    "reason": f"Requested {units} units but only {st['available_units']} available. Tell the retailer and ask "
                              "whether to take the available quantity or follow up later. Do not add more than available.",
                    "available_units": st["available_units"], "cart": self._cart_view()}
        if units < int(p["MOQ_Units"]):
            return {"accepted": False, "reason": f"Minimum order is {int(p['MOQ_Units'])} units."}
        prev = self.cart.get(sku_id)
        self.cart[sku_id] = units
        self.cart_version += 1
        return {"accepted": True, "line": f"{data.product_label(sku_id)} x {units}", "conversion": note,
                "previous_quantity": prev, "stock_status": st["status"], "cart": self._cart_view()}

    def t_remove_item(self, sku_id: str):
        if sku_id in self.cart:
            del self.cart[sku_id]
            self.cart_version += 1
            return {"removed": sku_id, "cart": self._cart_view()}
        return {"error": f"{sku_id} not in order", "cart": self._cart_view()}

    def t_get_order_summary(self):
        self.summary_version = self.cart_version
        v = self._cart_view()
        if not v["lines"]:
            return {"empty": True, "note": "NOTHING has been recorded yet. Call set_item_quantity for every item the retailer "
                                           "asked for (product + quantity they said), then call get_order_summary again."}
        return {**v, "instruction": "Read back every line and the total, then ask for explicit confirmation."}

    def t_place_order(self, retailer_confirmation_words: str):
        if err := self._need_identity():
            return err
        if not self.cart:
            return {"error": "Order is empty: no item was recorded. Call set_item_quantity for each item the retailer asked for, "
                             "then get_order_summary, read it back, and get confirmation."}
        if self.order_record:
            return {"error": "Order already placed", "order_id": self.order_record["order_id"]}
        if self.summary_version != self.cart_version:
            return {"error": "The order changed after the last read-back. Call get_order_summary, read back the full "
                             "updated order and get confirmation again."}
        # final stock re-validation (snapshot could have moved)
        for sku, q in self.cart.items():
            if q > data.stock(self.did, sku)["available_units"]:
                return {"error": f"Stock changed for {data.product_label(sku)}; re-check with check_stock."}
        for sku, q in self.cart.items():
            data.RESERVED[(self.did, sku)] = data.RESERVED.get((self.did, sku), 0) + q
        lines = self.order_lines()
        rec = {
            "order_id": "ORD-" + datetime.now().strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6].upper(),
            "call_id": self.id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "retailer_id": self.rid,
            "retailer_name": self.r["Retailer_Name"],
            "city": self.r["City"],
            "distributor_id": self.did,
            "channel": "AI_TELECALLING",
            "language": self.language,
            "lines": lines,
            "total_units": sum(l["quantity_units"] for l in lines),
            "order_value_inr": sum(l["line_value_inr"] for l in lines),
            "pricing_basis": "Distributor_Billing_Price_INR",
            "confirmation_status": "CONFIRMED_BY_RETAILER",
            "confirmation_utterance": retailer_confirmation_words,
            "status": "SUBMITTED_TO_DISTRIBUTOR_OMS",
        }
        self.order_record = rec
        self.status = "order_placed"
        _append_record("orders", rec)
        return {"ok": True, "order_id": rec["order_id"], "order_value_inr": rec["order_value_inr"]}

    def t_schedule_callback(self, when: str, reason: str, assign_to: str = "ai_agent"):
        self._event("callback", when=when, reason=reason, assign_to=assign_to)
        return {"ok": True, "note": "Callback task created."}

    def t_log_complaint(self, category: str, details: str, retailer_expectation: str = ""):
        e = self._event("complaint", category=category, details=details, retailer_expectation=retailer_expectation,
                        ticket_id="CMP-" + uuid.uuid4().hex[:6].upper(), routed_to="distributor_service_desk")
        return {"ok": True, "ticket_id": e["ticket_id"], "note": "Tell the retailer the ticket is raised and the team will follow up within 24 hours."}

    def t_escalate_to_human(self, reason: str, urgency: str = "normal"):
        self._event("human_escalation", reason=reason, urgency=urgency)
        return {"ok": True, "note": "Human sales rep has been notified and will call back."}

    def t_set_do_not_call(self, retailer_words: str):
        data.DNC_OVERRIDES.add(self.rid)
        self._event("do_not_call", retailer_words=retailer_words)
        return {"ok": True, "note": "DNC recorded. Apologise, confirm they won't be called, end politely."}

    def t_record_market_insight(self, insight: str, competitor: str = ""):
        self._event("market_insight", insight=insight, competitor=competitor)
        return {"ok": True}

    def t_set_language(self, language: str):
        self.language = language
        return {"ok": True, "now_speaking": language}

    def t_end_call(self, outcome: str, notes: str = ""):
        self.status = "ended" if self.status != "order_placed" else "order_placed"
        self.outcome = outcome
        summary = {"type": "call_summary", "call_id": self.id, "retailer_id": self.rid,
                   "retailer_name": self.r["Retailer_Name"], "outcome": outcome, "notes": notes,
                   "order_id": self.order_record["order_id"] if self.order_record else None,
                   "started": self.started, "ended": datetime.now().isoformat(timespec="seconds"),
                   "turns": len(self.transcript), "events": [e["type"] for e in self.events]}
        _append_record("calls", summary)
        return {"ok": True}

    # ---------------- LLM loop ----------------
    def _generate(self):
        r, self.model_used = generate_with_fallback(
            MODELS, self.contents,
            dict(system_instruction=self.system, tools=TOOLS, temperature=0.4,
                 automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)),
            thinking="low")
        return r

    def respond(self, user_text: str) -> dict:
        if self.status != "in_progress" and self.outcome:
            return {"reply": "", "ended": True}
        if user_text != "[CALL CONNECTED]":
            self.transcript.append({"role": "retailer", "text": user_text})
        self.contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
        tools_this_turn = []
        reply = ""
        for _ in range(8):
            r = self._generate()
            cand = r.candidates[0].content if r.candidates and r.candidates[0].content else None
            if cand is None:
                break
            self.contents.append(cand)
            calls = [p.function_call for p in cand.parts or [] if p.function_call]
            text = "".join(p.text for p in cand.parts or [] if p.text and not getattr(p, "thought", False)).strip()
            if text:
                reply = text  # keep the model's latest spoken text (avoids duplicated closings around tool calls)
            if not calls:
                break
            parts = []
            for fc in calls:
                args = dict(fc.args or {})
                fn = getattr(self, "t_" + fc.name, None)
                try:
                    result = fn(**args) if fn else {"error": f"unknown tool {fc.name}"}
                except Exception as e:
                    result = {"error": str(e)}
                entry = {"tool": fc.name, "args": args, "result": result, "t": datetime.now().strftime("%H:%M:%S")}
                self.tool_log.append(entry)
                tools_this_turn.append(entry)
                parts.append(types.Part.from_function_response(name=fc.name, response={"result": result}))
            self.contents.append(types.Content(role="user", parts=parts))
        reply = re.sub(r"(?m)^\s*(\d+[.)]|[-*•])\s+", "", reply)
        reply = re.sub(r"[*_#`]", "", re.sub(r"\s*\n+\s*", " ", reply)).strip()
        if not reply:
            reply = "जी, एक सेकंड..." if self.language == "Hindi" else "Sorry, could you please repeat that?"
        self.transcript.append({"role": "agent", "text": reply})
        if self.order_record and not self.outcome:  # order done: close the call even if the model forgot end_call
            self.t_end_call("order_placed", "Auto-closed after confirmed order")
        return {"reply": reply, "tools": tools_this_turn, "ended": self.outcome is not None}

    def state(self) -> dict:
        return {
            "call_id": self.id, "retailer_id": self.rid, "retailer_name": self.r["Retailer_Name"],
            "distributor_id": self.did, "language": self.language, "lang_code": LANG_CODES.get(self.language, "en-IN"),
            "identity_verified": self.identity_verified, "status": self.status, "outcome": self.outcome,
            "cart": self._cart_view(), "order_record": self.order_record, "events": self.events,
            "tool_log": self.tool_log[-40:], "transcript": self.transcript, "model": self.model_used,
        }


SESSIONS: dict[str, CallSession] = {}


# --------------------------------------------------------------------------------------
# Speech: Gemini STT (handles Hindi-English code-switching) and optional Gemini TTS
# --------------------------------------------------------------------------------------
def transcribe(audio: bytes, mime: str, language_hint: str) -> str:
    prompt = (
        "Transcribe this phone-call audio from an Indian retailer exactly as spoken. "
        f"Expected language: {language_hint}, but they may switch to English or Hinglish mid-sentence. "
        "Write each language in its own script (Hindi in Devanagari, English in Latin). Keep brand names in English: "
        "Parachute, Saffola, Saffola Gold, Saffola Active, Saffola Oats, Livon, Set Wet, Nihar. "
        "Write numbers as digits. If a word (especially a product, pack size or quantity) is not clearly audible, "
        "write [unclear] in its place. If there is no speech, return exactly: [silence]. Return ONLY the transcript."
    )
    r, _ = generate_with_fallback(
        STT_MODELS,
        [types.Part.from_bytes(data=audio, mime_type=mime.split(";")[0] or "audio/webm"), prompt],
        dict(temperature=0), thinking="minimal")
    return (r.text or "").strip()


def tts(text: str) -> bytes:
    import io
    import wave
    r = client().models.generate_content(
        model=os.getenv("GEMINI_TTS_MODEL", "gemini-3.1-flash-tts-preview"),
        contents=f"Say warmly and naturally, like a friendly Indian sales rep on a phone call: {text}",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=os.getenv("GEMINI_VOICE", "Kore")))),
        ),
    )
    pcm = r.candidates[0].content.parts[0].inline_data.data
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm)
    return buf.getvalue()
