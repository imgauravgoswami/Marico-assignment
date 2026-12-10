"""Real-time voice calls over the Gemini Live API.

Browser  <--WebSocket-->  this bridge  <--Live API (bidirectional stream)-->  Gemini
  - mic: 16 kHz PCM16 frames in      - Gemini does VAD, barge-in, STT, reasoning, tool calls and TTS
  - speaker: 24 kHz PCM16 frames out - tools run here against the same CallSession (same business rules)

One streaming session replaces the STT -> LLM -> TTS round trips, so the agent starts
answering ~1 s after the retailer stops talking and can be interrupted mid-sentence.
"""
from __future__ import annotations

import asyncio
import json
import os
import traceback

from fastapi import WebSocket, WebSocketDisconnect
from google.genai import types

from .agent import TOOLS, CallSession, client

LIVE_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_LIVE_MODELS", "gemini-3.1-flash-live-preview,gemini-2.5-flash-native-audio-latest").split(",") if m.strip()]

LIVE_ADDENDUM = """

VOICE CALL NOTES
- You are speaking out loud in real time. Keep every turn short and conversational; pause for the retailer.
- If you are interrupted, stop and listen; respond to what they just said.
- If audio is unclear about a product or quantity, ask them to repeat. Never guess an order line."""


def _config(sess: CallSession, voice: str) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=sess.system + LIVE_ADDENDUM,
        tools=TOOLS,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))),
        context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
    )


async def run_live_call(ws: WebSocket, sess: CallSession, voice: str = "Kore"):
    async def send(obj):
        try:
            await ws.send_text(json.dumps(obj, ensure_ascii=False, default=str))
        except Exception:
            pass

    live_cm, session, model_used, last_err = None, None, None, None
    for model in LIVE_MODELS:
        try:
            live_cm = client().aio.live.connect(model=model, config=_config(sess, voice))
            session = await live_cm.__aenter__()
            model_used = model
            break
        except Exception as e:
            last_err = e
            print(f"[live] {model} connect failed: {str(e)[:160]}", flush=True)
    if session is None:
        await send({"type": "error", "message": f"Could not open a Gemini Live session: {str(last_err)[:200]}"})
        await ws.close()
        return

    sess.model_used = model_used
    await send({"type": "connected", "model": model_used, "state": sess.state()})
    ending = asyncio.Event()

    async def browser_to_gemini():
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                raise WebSocketDisconnect()
            if msg.get("bytes"):
                await session.send_realtime_input(
                    audio=types.Blob(data=msg["bytes"], mime_type="audio/pcm;rate=16000"))
            elif msg.get("text"):
                m = json.loads(msg["text"])
                if m.get("type") == "text" and m.get("text", "").strip():
                    sess.transcript.append({"role": "retailer", "text": m["text"]})
                    await session.send_realtime_input(text=m["text"])
                elif m.get("type") == "audio_end":
                    await session.send_realtime_input(audio_stream_end=True)
                elif m.get("type") == "hangup":
                    return

    async def gemini_to_browser():
        user_buf, agent_buf = "", ""
        while True:
            async for m in session.receive():
                if m.tool_call:
                    responses = []
                    for fc in m.tool_call.function_calls:
                        args = dict(fc.args or {})
                        fn = getattr(sess, "t_" + fc.name, None)
                        try:
                            result = fn(**args) if fn else {"error": f"unknown tool {fc.name}"}
                        except Exception as e:
                            result = {"error": str(e)}
                        from datetime import datetime
                        entry = {"tool": fc.name, "args": args, "result": result, "t": datetime.now().strftime("%H:%M:%S")}
                        sess.tool_log.append(entry)
                        responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response={"result": result}))
                        if fc.name == "end_call":
                            ending.set()
                        await send({"type": "tool", "tool": entry, "state": sess.state()})
                    await session.send_tool_response(function_responses=responses)
                sc = m.server_content
                if not sc:
                    continue
                if sc.input_transcription and sc.input_transcription.text:
                    user_buf += sc.input_transcription.text
                    await send({"type": "user_delta", "text": sc.input_transcription.text})
                if sc.model_turn:
                    for p in sc.model_turn.parts or []:
                        if p.inline_data and p.inline_data.data:
                            await ws.send_bytes(p.inline_data.data)
                if sc.output_transcription and sc.output_transcription.text:
                    agent_buf += sc.output_transcription.text
                    await send({"type": "agent_delta", "text": sc.output_transcription.text})
                if sc.interrupted:
                    await send({"type": "interrupted"})
                if sc.turn_complete or sc.interrupted:
                    if user_buf.strip():
                        sess.transcript.append({"role": "retailer", "text": user_buf.strip()})
                    if agent_buf.strip():
                        sess.transcript.append({"role": "agent", "text": agent_buf.strip()})
                    user_buf, agent_buf = "", ""
                if sc.turn_complete:
                    if sess.order_record and not sess.outcome:
                        sess.t_end_call("order_placed", "Auto-closed after confirmed order")
                        ending.set()
                    await send({"type": "turn_complete", "state": sess.state()})
                    if ending.is_set():
                        await send({"type": "ended", "state": sess.state()})
                        return

    # retailer picked up -> agent opens the call
    await session.send_realtime_input(text="[CALL CONNECTED]")
    tasks = [asyncio.create_task(browser_to_gemini()), asyncio.create_task(gemini_to_browser())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            if t.exception() and not isinstance(t.exception(), WebSocketDisconnect):
                raise t.exception()
    except Exception as e:
        traceback.print_exc()
        await send({"type": "error", "message": str(e)[:300]})
    finally:
        if not sess.outcome:
            sess.t_end_call("other", "Call ended by console / hang-up")
        try:
            await live_cm.__aexit__(None, None, None)
        except Exception:
            pass
        try:
            await ws.close()
        except Exception:
            pass
