# Marico AI Telecalling Agent: Prototype

An outbound voice agent ("Riya") that calls a General Trade retailer on behalf of the Marico distributor. It works out which retailer it is speaking to, uses their purchase history to personalise the call, checks live distributor stock, takes the order in the retailer's language, reads the order back, gets an explicit "yes", and then writes a structured order record for the distributor's order management system (OMS).

All data comes from `Marico_Synthetic_Data.xlsx`. All of it is synthetic.

---

## 1. Run it

```bash
pip install -r requirements.txt
cp .env.example .env      # then put your Gemini API key in .env
python3 app.py            # open http://localhost:8000 in Chrome / Brave
```

* Search for a store in the **store picker**. The list is sorted by call priority, explained in section 3. Click **📦 Catalog** to see that store's catalogue, stock at its distributor, buying pattern and the agent's suggestions.
* Click **📞 Start call** and allow the microphone. It is a **live call**: just talk. You can interrupt the agent at any time, and it stops and listens. Speak any language (Hindi, English, Hinglish, Marathi, Tamil…) and it follows you. You can also type as the retailer.
* The right-hand panel shows the **live order**, the tasks raised (callbacks, complaints, escalations, do-not-call (DNC) flags, market insights), the store profile, the agent's tool trace and the final **order JSON**.
* The **Orders & tasks** tab lists everything sent to the mock distributor OMS (`GET /api/oms/orders`).
* Use headphones to avoid echo.

Automated scenario tests run the real Gemini agent against the workbook's `Call_Scenarios` (text mode):

```bash
python3 test_scenarios.py          # all
python3 test_scenarios.py CS04 CS07
```

---

## 2. Architecture (Deliverable B)

```
 Retailer (browser mic / phone line)
     │  16 kHz PCM audio, streamed continuously            ▲ 24 kHz PCM audio (agent voice)
     ▼                                                     │
 FastAPI WebSocket bridge  /ws/call/{retailer}   (agent/live.py)
     │  one bidirectional streaming session per call
     ▼
 Gemini Live (gemini-3.1-flash-live-preview)
   voice activity detection · barge-in · multilingual speech understanding ·
   reasoning · function calling · native speech output (~1 s to first audio)
     │ tool calls                                          ▲ tool results
     ▼                                                     │
 Tool layer = order state machine (agent/agent.py)
   verify_identity  search_products  check_stock  set_item_quantity  remove_item
   get_order_summary  place_order  schedule_callback  log_complaint
   escalate_to_human  set_do_not_call  record_market_insight  set_language  end_call
     ▼
 Data layer (agent/data.py): Retailer · Product · Purchase history · Distributor inventory · Preferences
   recommendation engine · call-priority scoring · unit conversion · stock reservation
     ▼
 outputs/orders.json (OMS feed) · events.json (tasks) · calls.json (call log)
```

| Layer | Prototype choice | Production choice |
|---|---|---|
| Telephony | Browser mic and speaker over WebSocket (simulated outbound call) | SIP trunk / Exotel / Plivo / Twilio media streams into the same bridge; consent-based dialler |
| Speech in / out | Gemini Live native audio (speech-to-speech, VAD, barge-in, code-switching) | Same, with a pronunciation lexicon and regional voice personas |
| LLM | Gemini Live with function calling. Text mode (`/api/call/*`, used by tests) uses `gemini-3.5-flash` with multi-model fallback | Provisioned throughput, versioned prompts, evaluation suite as a CI gate |
| Conversation logic | LLM handles the dialogue. **Tools enforce every business rule** | Same pattern |
| Data | Excel workbook loaded with pandas | Distributor DMS/OMS APIs, retailer CRM, feature store |
| Output | JSON order record, written to disk and exposed through the API | Webhook / API into distributor DMS with idempotency keys |

**Design principle:** the LLM is in charge of the conversation, and the code is in charge of the facts. The model cannot add an item that is out of stock, add more than the available stock, guess a box conversion, place an order that has not been read back, or invent a price. Code enforces each of these, so a prompt failure cannot break a business rule:

* `set_item_quantity` turns spoken units into sellable units. Pieces, packs and dozens convert directly. Litres and kilograms convert into packs, so 10 litre of Saffola Gold 1 L becomes 10 packs, and 10 litre of the 5 L pack becomes 2. **Box, carton and peti requests are rejected** because the data has no pack conversion. The tool also rejects out-of-stock items (and returns in-stock alternatives), quantities above stock, and quantities below the minimum order quantity (MOQ).
* `place_order` is refused if the cart changed after the last `get_order_summary`. That forces the agent to read the order back again after any correction (CS17). Stock is checked again at that point, and then the units are reserved so a second call cannot sell the same stock.
* `verify_identity` must be called before any purchase history is released to the model. A wrong person therefore cannot hear the shop's data (CS15).
* No discount tool exists, so the agent has no way to grant one (CS08).

### Structured order record (sample)

```json
{
  "order_id": "ORD-20261210-EFEFF2", "call_id": "CALL-BAE64790",
  "retailer_id": "R003", "retailer_name": "Friends Provisions", "distributor_id": "D001",
  "channel": "AI_TELECALLING", "language": "Hindi",
  "lines": [{"sku_id": "P001", "product": "Parachute Coconut Oil", "pack_size": "500 ml",
             "quantity_units": 15, "unit_billing_price_inr": 176, "line_value_inr": 2640, "mrp_inr": 220}],
  "total_units": 15, "order_value_inr": 2640, "pricing_basis": "Distributor_Billing_Price_INR",
  "confirmation_status": "CONFIRMED_BY_RETAILER", "confirmation_utterance": "haan theek hai, place kar do",
  "status": "SUBMITTED_TO_DISTRIBUTOR_OMS"
}
```

### Scaling to 5 lakh outlets per day

* **Throughput:** 500,000 outlets in a 9-hour calling day is about 15 calls per second. At an average of 2.5 minutes per call, about 2,300 calls run at the same time; with retries for unanswered calls, plan for a peak of about 3,000 concurrent calls.
* **Stateless call workers:** each call is a short-lived session with its state in Redis. Workers scale horizontally on Kubernetes behind the telephony media gateway.
* **Precomputed context:** every night a batch job computes each retailer's due SKUs, suggested quantities, cross-sell and priority score, and stores them in a feature store. During the call, the only live lookups are stock and order writes.
* **Dialler:** a queue sharded by distributor and language. It respects calling windows, DNC flags, retry and backoff rules, and is paced against agent capacity.
* **LLM capacity:** use provisioned throughput or a committed quota for the flash-tier models, with a multi-model fallback (already in the prototype). Context caching for the static prompt and catalogue cuts cost and latency.
* **Cost lever:** spoken output is about 150 tokens a turn and a call is about 12 turns. LLM cost per call is a few paise. Telephony and STT/TTS minutes dominate, so negotiate per-minute rates and keep calls short.
* **Observability:** every tool call is logged, so each call can be audited and scored automatically (order accuracy, rule violations, sentiment).

---

## 3. Business logic (Deliverable C)

### When to call a retailer (`data.call_queue`)
* **Never** call retailers with `Do_Not_Call_Flag = Yes`, or retailers flagged DNC during an earlier call. The server blocks the call.
* An SKU is **due** when its days since last order are at least the retailer's `Purchase_Frequency_Days`.
* `priority = Σ(avg monthly units × billing price of due SKUs) × (days since most recent order ÷ purchase cycle)`. In other words, value at risk of stock-out, weighted by how overdue the outlet is.
* Call inside the retailer's `Preferred_Calling_Window`. The UI highlights retailers whose window is open now. Callbacks override the window.

### What to recommend (`data.recommendations`)
* Lead with the **due** SKUs, ranked by how overdue they are × monthly volume × price. Mention the last order quantity ("pichhli baar 12 piece liye the").
* Only recommend items that are in stock at the retailer's own distributor (mapped through `Retailer_Master.Distributor_ID`).

### How much to recommend
* `suggested = max(last order qty, avg monthly qty × min(days since last order, 45) / 30)`, capped at available stock.
* The agent proposes this number only if the retailer asks. Otherwise it asks how much they need. It never infers a number from vague phrases like "thoda zyada".

### When to cross-sell
* Once per call, after the retailer has finished their own items and before the read-back.
* The item comes from `Cross_Sell_Opportunity`: Saffola Gold replenishment, Parachute 200 ml → 500 ml trade-up, Livon / Set Wet personal care, or Saffola Oats. It must be in stock and not already bought regularly. The agent gives a one-line reason and accepts a refusal without repeating the offer.
* No cross-sell on calls involving a complaint, a busy retailer or a refusal.

### When to escalate to a human
* The retailer asks for a person, a supervisor or a sales rep.
* The retailer asks for a discount or scheme, or about credit terms or a delivery dispute. The agent cannot promise these.
* A complaint about a previous order. A ticket is logged with `log_complaint` and routed to the distributor service desk.
* Repeated `[unclear]` speech, or anything the tools cannot resolve.

### Exception handling (mapped to the workbook scenarios)
| Scenario | How it is handled |
|---|---|
| CS02 Busy / CS09 Not interested | `schedule_callback` with their time, no push; polite close, no order |
| CS03 Out of stock | Tool rejects the SKU and returns ≤3 in-stock alternatives (same product in another pack, then same brand, then same category). Agent offers one |
| CS04 / CS17 Quantity change / read-back correction | `set_item_quantity` replaces the quantity. `place_order` is blocked until a fresh read-back |
| CS05 Language switch | `set_language` switches TTS/STT language; conversation history is kept |
| CS06 Complaint | Apology, `log_complaint` ticket, then a gentle offer to continue the order |
| CS07 Box vs piece | Tool refuses the box conversion; agent asks for the number of pieces |
| CS08 Discount | No discount tool; agent declines politely and offers a sales-rep callback |
| CS10 Human request | `escalate_to_human` and a callback assigned to `human_sales_rep` |
| CS11 / CS18 Vague quantity / unclear speech | Agent asks for a number or a repeat; nothing is added |
| CS12 SKU ambiguity | Agent asks which pack before adding |
| CS13 Stock constraint | Tool states the available quantity; agent offers the available amount or a follow-up |
| CS14 Cross-sell | One contextual offer |
| CS15 Wrong person | `verify_identity(false)`; history is never released |
| CS16 Do not call | `set_do_not_call`; retailer is removed from the queue |
| CS19 Competitor promotion | `record_market_insight`; no forced order |

---

## 4. Business impact (Deliverable D)

| Lever | Mechanism | Indicative effect |
|---|---|---|
| Retailer engagement | Every due outlet is called every cycle, in their own language and calling window. Callbacks are honoured | Coverage moves from 40–60 human calls per telecaller per day to every outlet, every cycle |
| Calling productivity | Thousands of calls run in parallel. Humans handle only escalations, complaints and high-value negotiations | Over 10× outlets covered per rupee of telecalling cost |
| Order conversion | Calls are timed to the purchase cycle and open with the exact due SKUs and last quantities. Stock is confirmed live, so there are no "promise then cancel" orders | Higher strike rate, fewer cancelled lines |
| Average order value | Volume-based suggestions, one relevant cross-sell, and pack trade-ups (200 ml → 500 ml) | +5–15% lines per bill in pilots of this kind |
| Assortment penetration | Cross-sell is driven by data (Livon / Set Wet into hair-oil outlets, Oats into Saffola outlets) | More SKUs per outlet; Marico can track this by brand |
| Cost per order | AI minutes cost a few rupees, compared with a human cost per call; orders flow straight into the OMS with no manual typing | Lower cost per order, zero transcription errors |
| Market intelligence | Competitor schemes and demand signals are captured as structured data | A near real-time trade-intelligence feed |
| Service quality | Complaints are captured and ticketed on the same call | Faster resolution, better retailer trust |

---

## 5. Roadmap to production (Deliverable E)

1. **Pilot (4–6 weeks):** one distributor, Hindi plus one regional language, 2,000 outlets. Real telephony through a consented dialler, with a human-in-the-loop review of every order before release. Measure conversion, order accuracy, AOV and complaint rate against a human control group.
2. **Voice quality:** move to streaming speech-to-speech (Gemini Live native audio) for under 1 s latency and barge-in. Add a pronunciation lexicon for brand names. Use regional voice personas.
3. **Integration:** real-time stock and pricing from the distributor DMS. Order creation through the OMS API with idempotency. Live schemes and discount rules (so the agent can offer *authorised* schemes). Credit-limit checks.
4. **Intelligence:** replace the rule-based recommender with a model trained on secondary sales (seasonality, festivals, outlet clusters, cross-sell uplift). Run A/B tests on scripts and offers.
5. **Governance:** consent and DNC registry (TRAI), call recording disclosure, PII minimisation, prompt and version control, an automated evaluation suite (the extended `test_scenarios.py`) as a CI gate, and red-team tests for pricing and discount leakage.
6. **Scale:** the dialler, feature store and worker architecture from section 2. Language rollout across all 10+ languages. Dashboards for the sales team (calls, strike rate, AOV, escalations).

---

## Files

| Path | Purpose |
|---|---|
| `app.py` | FastAPI server and REST API |
| `agent/agent.py` | Gemini conversation engine, tools, order state machine, STT/TTS |
| `agent/data.py` | Data loading, inventory, unit conversion, recommendations, call priority |
| `agent/live.py` | Real-time voice bridge: browser WebSocket ⇄ Gemini Live, tool execution |
| `static/index.html` | Call console (store picker, catalog, live voice call, live order, records) |
| `test_scenarios.py` | Automated scenario tests against the live agent |
| `outputs/` | `orders.json` (OMS feed), `events.json` (tasks), `calls.json` (call log) |
