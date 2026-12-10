"""Fake Amazon Connect A2A client: replays the documented frames against server.py."""

import asyncio
import base64
import json
import math
import struct
import sys

import websockets

EXT = "https://docs.aws.amazon.com/connect/a2a/ext/v1"
CTX = "ctx-test-1"


def req(i, data=None, ev=None, parts=None):
    return json.dumps(
        {
            "jsonrpc": "2.0",
            "method": "SendMessage",
            "id": str(i),
            "params": {
                "message": {
                    "messageId": f"m-{i}",
                    "contextId": CTX,
                    "role": "ROLE_USER",
                    "parts": parts or [{"data": data, "mediaType": "application/json"}],
                    "metadata": {f"{EXT}/eventType": ev} if ev else {},
                }
            },
        }
    )


def pcm(ms, rate=8000, hz=300, amp=9000):
    return b"".join(
        struct.pack("<h", int(amp * math.sin(2 * math.pi * hz * i / rate)))
        for i in range(rate * ms // 1000)
    )


async def chat(url, key):
    seen = []
    async with websockets.connect(
        url, additional_headers={"Authorization": f"Bearer {key}", "A2A-Extensions": EXT}
    ) as ws:
        print("upgrade echoed extensions:", ws.response.headers.get("a2a-extensions"))
        await ws.send(
            req(
                1,
                {
                    "initSession": {
                        "instanceArn": "arn:i",
                        "contactArn": "arn:c",
                        "supportedFinishTypes": ["COMPLETE", "ESCALATE"],
                        "subscribeToTracingEvents": True,
                        "contactContext": {"channel": "CHAT"},
                        "history": [
                            {
                                "messageId": "h1",
                                "role": "ROLE_USER",
                                "parts": [{"text": "My name is Dana.", "mediaType": "text/plain"}],
                            },
                            {
                                "messageId": "h2",
                                "role": "ROLE_AGENT",
                                "parts": [
                                    {"text": "Nice to meet you Dana.", "mediaType": "text/plain"}
                                ],
                            },
                        ],
                    }
                },
                "INIT_SESSION",
            )
        )
        r = json.loads(await asyncio.wait_for(ws.recv(), 5))
        assert r["id"] == "1", r
        print("OK INIT_SESSION_RESPONSE", json.dumps(r["result"]["message"]["parts"][0]["data"]))
        await ws.send(req(2, {"channelState": {"state": "READY"}}, "CHANNEL_STATE"))
        await ws.send(
            req(
                3,
                parts=[
                    {
                        "text": "What is my name? Answer in one short sentence.",
                        "mediaType": "text/plain",
                    }
                ],
            )
        )
        text = ""
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), 30))["result"]
            if "artifactUpdate" in m:
                a = m["artifactUpdate"]
                ev = a["artifact"]["metadata"][f"{EXT}/eventType"]
                seen.append((ev, a["append"], a["lastChunk"]))
                if ev == "TEXT_RESPONSE_CHUNK":
                    text += a["artifact"]["parts"][0]["text"]
            elif "statusUpdate" in m:
                seen.append(("STATUS", m["statusUpdate"]["status"]["state"]))
                break
        print("reply:", repr(text))
        kinds = [s[0] for s in seen]
        print(kinds[:3], "...", kinds[-3:])
        texts = [s for s in seen if s[0] == "TEXT_RESPONSE_CHUNK"]
        assert (
            texts[0][1] is False and texts[-1][2] is True and all(not t[2] for t in texts[:-1])
        ), texts
        assert (
            kinds.index("TRACING_SPAN") > kinds.index("TEXT_RESPONSE_CHUNK")
            and "dana" in text.lower()
        ), (kinds, text)
    print("CHAT OK")


async def main(url, key):
    seen = []
    async with websockets.connect(
        url,
        additional_headers={
            "Authorization": f"Bearer {key}",
            "A2A-Extensions": EXT,
            "traceparent": "00-550e8400e29b41d4a716446655440000-6ba7b8109dad11d1-01",
        },
    ) as ws:
        await ws.send(
            req(
                1,
                {
                    "initSession": {
                        "instanceArn": "arn:aws:connect:us-west-2:0:instance/x",
                        "contactArn": "arn:c",
                        "supportedFinishTypes": ["COMPLETE", "ESCALATE"],
                        "subscribeToTracingEvents": True,
                        "audioInputConfiguration": {
                            "encoding": "LINEAR_PCM",
                            "sampleRateHertz": 8000,
                            "sampleSizeBits": 16,
                            "channelCount": 1,
                        },
                        "audioOutputConfiguration": {
                            "encoding": "LINEAR_PCM",
                            "sampleRateHertz": 8000,
                            "sampleSizeBits": 16,
                            "channelCount": 1,
                        },
                    }
                },
                "INIT_SESSION",
            )
        )
        r = json.loads(await asyncio.wait_for(ws.recv(), 5))
        assert (
            r["id"] == "1"
            and r["result"]["message"]["metadata"][f"{EXT}/eventType"] == "INIT_SESSION_RESPONSE"
        ), r
        print("OK INIT_SESSION_RESPONSE", json.dumps(r["result"]["message"]["parts"][0]["data"]))

        await ws.send(req(2, {"channelState": {"state": "READY"}}, "CHANNEL_STATE"))

        async def collect(until_status, label):
            n_audio = 0
            while True:
                m = json.loads(await asyncio.wait_for(ws.recv(), 10))["result"]
                if "artifactUpdate" in m:
                    a = m["artifactUpdate"]
                    ev = a["artifact"]["metadata"][f"{EXT}/eventType"]
                    seen.append((ev, a["append"], a["lastChunk"]))
                    n_audio += ev == "AUDIO_RESPONSE_CHUNK" and bool(
                        a["artifact"]["parts"][0]["raw"]
                    )
                elif "statusUpdate" in m:
                    seen.append(("STATUS", m["statusUpdate"]["status"]["state"]))
                    print(f"OK {label}: {n_audio} audio chunks, trace+status received")
                    return
                else:
                    seen.append(("MSG",))

        await collect(True, "greeting turn")

        # caller speaks 1s then 1s silence at 8 kHz, in 20 ms frames
        for i in range(50):
            await ws.send(
                req(
                    100 + i,
                    parts=[{"raw": base64.b64encode(pcm(20)).decode(), "mediaType": "audio/lpcm"}],
                )
            )
            await asyncio.sleep(0.02)
        for i in range(60):
            await ws.send(
                req(
                    200 + i,
                    parts=[
                        {"raw": base64.b64encode(b"\0" * 320).decode(), "mediaType": "audio/lpcm"}
                    ],
                )
            )
            await asyncio.sleep(0.02)
        await collect(True, "reply turn")

    # protocol-order assertions
    kinds = [s[0] for s in seen]
    assert kinds.index("TRACING_SPAN") > kinds.index("AUDIO_RESPONSE_CHUNK"), kinds
    firsts = [s for s in seen if s[0] == "AUDIO_RESPONSE_CHUNK"]
    assert firsts[0][1] is False and firsts[-1][2] is True, firsts[:1] + firsts[-1:]
    print("ALL OK")


if __name__ == "__main__":
    mode = sys.argv[1]
    asyncio.run((chat if mode == "chat" else main)(sys.argv[2], sys.argv[3]))
