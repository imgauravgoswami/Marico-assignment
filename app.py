"""Marico AI Telecalling Agent - web server.
Run:  python3 app.py   then open http://localhost:8000
"""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form, WebSocket  # noqa: E402
from fastapi.responses import FileResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agent import data  # noqa: E402
from agent.agent import SESSIONS, CallSession, load_records, transcribe, tts  # noqa: E402
from agent.live import run_live_call  # noqa: E402

app = FastAPI(title="Marico AI Telecalling Agent")
STATIC = Path(__file__).parent / "static"


@app.api_route("/", methods=["GET", "HEAD"])
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/queue")
def queue():
    return data.call_queue()


@app.get("/api/scenarios")
def scenarios():
    return data.scenarios()


@app.get("/api/retailer/{rid}/catalog")
def retailer_catalog(rid: str):
    """Catalogue as seen for one store: distributor stock + price + this store's buying pattern."""
    r = data.get_retailer(rid)
    if not r:
        raise HTTPException(404, "Unknown retailer")
    rec = data.recommendations(rid)
    hist = {x["sku_id"]: x for x in rec["replenishment"]}
    cross = rec["cross_sell"]
    items = []
    for sku in data.products().index:
        card = data.sku_card(sku, r["Distributor_ID"])
        p = data.get_product(sku)
        h = hist.get(sku)
        items.append({
            **card, "brand": p["Brand"], "category": p["Category"],
            "bought_before": bool(h),
            "last_order_units": h["last_order_units"] if h else None,
            "avg_monthly_units": h["avg_monthly_units"] if h else None,
            "days_since_last_order": h["days_since_last_order"] if h else None,
            "due": bool(h and h["due"]),
            "suggested_units": h["suggested_units"] if h else None,
            "cross_sell": bool(cross and cross["sku_id"] == sku),
        })
    items.sort(key=lambda x: (not x["due"], not x["bought_before"], not x["cross_sell"], x["sku_id"]))
    return {"retailer_id": rid, "distributor_id": r["Distributor_ID"],
            "purchase_cycle_days": rec["purchase_cycle_days"], "typical_order_value_inr": rec["typical_order_value_inr"],
            "preferred_brands": rec["preferred_brands"], "cross_sell": cross, "items": items}


class StartReq(BaseModel):
    retailer_id: str
    override_dnc: bool = False


@app.post("/api/call/start")
def start(req: StartReq):
    r = data.get_retailer(req.retailer_id)
    if not r:
        raise HTTPException(404, "Unknown retailer")
    if r["Do_Not_Call_Flag"] == "Yes" and not req.override_dnc:
        raise HTTPException(409, "Retailer is on the Do-Not-Call list. Call blocked.")
    s = CallSession(req.retailer_id)
    SESSIONS[s.id] = s
    out = s.respond("[CALL CONNECTED]")
    return {**out, "state": s.state()}


class MsgReq(BaseModel):
    text: str


def _sess(cid):
    s = SESSIONS.get(cid)
    if not s:
        raise HTTPException(404, "Unknown call")
    return s


@app.post("/api/call/{cid}/message")
def message(cid: str, req: MsgReq):
    s = _sess(cid)
    out = s.respond(req.text.strip())
    return {**out, "state": s.state()}


@app.post("/api/call/{cid}/audio")
async def audio(cid: str, file: UploadFile = File(...)):
    """Speech turn: Gemini transcribes the retailer's audio, then the agent responds."""
    s = _sess(cid)
    blob = await file.read()
    from starlette.concurrency import run_in_threadpool
    text = await run_in_threadpool(transcribe, blob, file.content_type or "audio/webm", s.language)
    if not text or text.strip() == "[silence]":
        return {"transcript": "", "reply": "", "state": s.state(), "silence": True}
    out = await run_in_threadpool(s.respond, text)
    return {"transcript": text, **out, "state": s.state()}


@app.get("/api/call/{cid}")
def state(cid: str):
    return _sess(cid).state()


@app.post("/api/call/{cid}/hangup")
def hangup(cid: str):
    s = _sess(cid)
    if not s.outcome:
        s.t_end_call("other", "Retailer hung up / call ended from console")
    return s.state()


@app.websocket("/ws/call/{rid}")
async def live_call(ws: WebSocket, rid: str, voice: str = "Kore", override_dnc: bool = False):
    """Real-time voice call (Gemini Live). Binary frames = PCM audio; text frames = JSON events."""
    await ws.accept()
    r = data.get_retailer(rid)
    if not r or (r["Do_Not_Call_Flag"] == "Yes" and not override_dnc):
        await ws.send_json({"type": "error", "message": "Unknown retailer" if not r else "Retailer is on the Do-Not-Call list."})
        await ws.close()
        return
    s = CallSession(rid)
    SESSIONS[s.id] = s
    await run_live_call(ws, s, voice)


class TTSReq(BaseModel):
    text: str


@app.post("/api/tts")
def speak(req: TTSReq):
    try:
        return Response(tts(req.text), media_type="audio/wav")
    except Exception as e:
        raise HTTPException(502, f"TTS failed: {e}")


@app.get("/api/records")
def records():
    return {k: load_records(k) for k in ("orders", "events", "calls")}


# Mock distributor OMS integration point: orders are already persisted to outputs/orders.json;
# this endpoint is what a distributor system would poll / receive by webhook.
@app.get("/api/oms/orders")
def oms_orders(distributor_id: str | None = None):
    o = load_records("orders")
    return [x for x in o if not distributor_id or x["distributor_id"] == distributor_id]


app.mount("/static", StaticFiles(directory=STATIC), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
