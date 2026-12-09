#!/usr/bin/env python3
"""Where a prompt read's time goes on Metal (the read-speed study, branch mb-read): servers of a Strata build started
the way batch_e2e.py starts them (its Server and Prompts), each with its own engine env, run inside a pause of the
live engine (tests/engine-pause.sh).  Prompts are exact-length chat prompts of source code and docs text, each with
its own content so the conversation cache reuses nothing but the chat header.

  .venv/bin/python engine/metal/tools/read_prof.py --exe build-metal/strata --config CFG --out OUT MODE [MODE ...]

Modes (each starts its own server, one at a time):
  profile           STRATA_METAL_KPROF_PROMPT=1024 + STRATA_METAL_PROFILE=1: a 2,100-token prompt (one 2,048-row
                    piece) and a 20,000-token prompt, read alone; the engine log holds one kernel table a chunk
  solo:C            STRATA_METAL_PROMPT_CHUNK=C: two 20,000-token prompts read alone (no slot decoding)
  mixed:C[:SHARE]   STRATA_METAL_PROMPT_CHUNK=C (and STRATA_BATCH_DECODE_SHARE=SHARE): 7 requests decoding in batch
                    slots, then a 20,000-token prompt read beside them: the read's wall time and parts, and the
                    decoders' tokens and longest gap during the read
Any field K=V (several: K=V,K2=V2) adds to the engine env, e.g. solo:2048:STRATA_IO_THREADS=64 (the folder and the
result key carry it).
--after N lets the measured reads write N tokens: their decode tok/s and drafts accepted (engine log), and the client's
rate over the first 200 chunks.
Results: OUT/read_prof.json, one folder per server (engine.log, server.log).
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import signal
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batch_e2e as be  # noqa: E402

READ = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms")
PARTS = re.compile(r"the prompt was read in (\d+) parts, the slots decoding (\d+) ms")
PROF = re.compile(r"strata metal: prompt (\d+) tokens in ([\d.]+) ms \(GPU ([\d.]+) ms, host rows ([\d.]+) ms, "
                  r"drafter rows ([\d.]+) ms\)")
GEN = re.compile(r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
AFTER = 1   # --after: the tokens the measured read writes (1: the read alone)


class Stream:
    """A streamed chat completion on its own thread, with each content chunk's arrival time."""

    def __init__(self, url: str, messages, max_tokens: int):
        self.url, self.messages, self.max_tokens = url, messages, max_tokens
        self.times: list[float] = []
        self.usage: dict = {}
        self.err = ""
        self.done = threading.Event()
        self.conn = None
        threading.Thread(target=self._run, daemon=True).start()

    def cancel(self) -> None:
        """Close the connection (the server ends the request) and wait for the thread."""
        c = self.conn
        if c is not None and c.sock is not None and not self.done.is_set():
            try:
                c.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.done.wait(30)

    def _run(self) -> None:
        body = {"model": "strata", "messages": self.messages, "max_tokens": self.max_tokens, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False}}
        host, port = self.url.split("//", 1)[1].split(":")
        try:
            c = http.client.HTTPConnection(host, int(port), timeout=600)
            self.conn = c
            c.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"content-type": "application/json"})
            r = c.getresponse()
            while True:
                line = r.readline()
                if not line:
                    break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                self.usage = d.get("usage") or self.usage
                for ch in d.get("choices") or []:
                    if (ch.get("delta") or {}).get("content"):
                        self.times.append(time.time())
            c.close()
        except Exception as e:  # noqa: BLE001
            self.err = f"{type(e).__name__}: {e}"
        self.done.set()


def make_run(a) -> be.Run:
    cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    cfg["cwd"] = str(be.ROOT)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    ns = argparse.Namespace(out=str(out), config=str(out / "config.json"), exe=a.exe, anon_gb=16.0, deadline=3600,
                            ports=a.ports, refs="", engine_env=[], live_port=8004)
    run = be.Run(ns)
    # a corpus of source code then docs (agent prompts are mostly code and tool output)
    code = "".join(Path(be.ROOT / f).read_text(errors="replace") for f in
                   ("engine/src/program/generate.cpp", "engine/metal/src/engine/window.cpp", "terminal/serve/server.py"))
    run.prompts.corpus = run.prompts.tok.encode(code) + run.prompts.corpus
    return run


def read_alone(srv: be.Server, run: be.Run, n: int, seed: int) -> dict:
    m = run.prompts.user(n, seed, be.OPENERS[seed % len(be.OPENERS)])
    mark = srv.elog.mark()
    t0 = time.time()
    s = Stream(srv.url, m, AFTER)
    s.done.wait(600)
    wall = time.time() - t0
    lines = srv.elog.since(mark)
    r = {"tokens": n, "seed": seed, "client_s": round(wall, 2), "err": s.err}
    for ln in lines:
        if (x := READ.search(ln)):
            r.update(prompt=int(x[1]), reused=int(x[2]), read=int(x[3]), read_ms=int(x[4]),
                     tok_s=round(1000 * int(x[3]) / max(1, int(x[4])), 1))
        if (x := PROF.search(ln)):
            r.update(prof_ms=float(x[2]), gpu_ms=float(x[3]), host_ms=float(x[4]), drafter_ms=float(x[5]))
        if AFTER > 1 and (x := GEN.search(ln)):
            r.update(generated=int(x[1]), gen_ms=int(x[2]), gen_tok_s=float(x[3]), drafts_accepted=int(x[4]),
                     drafts_offered=int(x[5]))
    if AFTER > 1 and len(s.times) > 1:   # the client's decode rate over the first (up to) 200 content chunks
        ts = s.times[:200]
        r.update(first_chunks=len(ts), first_tok_s=round((len(ts) - 1) / max(1e-3, ts[-1] - ts[0]), 1))
    if s.times:
        r["t_first"] = s.times[0]
    be.say(f"  read {n}: {r}")
    return r


def mode_profile(run: be.Run, res: dict) -> None:
    env = {"STRATA_METAL_KPROF_PROMPT": "1024", "STRATA_METAL_PROFILE": "1"}
    with be.Server(run, "profile", parallel=8, engine_env=env) as srv:
        srv.throwaway()
        res["profile"] = {"load_s": srv.load_s, "reads": [read_alone(srv, run, 2100, 11), read_alone(srv, run, 20000, 12)]}


def tag_of(extra: dict) -> str:
    return "".join(f"-{k.removeprefix('STRATA_').lower()}{v}" for k, v in extra.items())


def mode_solo(run: be.Run, res: dict, C: int, extra: dict) -> None:
    env = {"STRATA_METAL_PROMPT_CHUNK": str(C), "STRATA_METAL_PROFILE": "1", **extra}
    with be.Server(run, f"solo-{C}{tag_of(extra)}", parallel=8, engine_env=env) as srv:
        srv.throwaway()
        res[f"solo:{C}{tag_of(extra)}"] = {"load_s": srv.load_s, "env": env,
                                           "reads": [read_alone(srv, run, 20000, 21), read_alone(srv, run, 20000, 22)]}


def mode_mixed(run: be.Run, res: dict, C: int, share: str | None, extra: dict) -> None:
    env = {"STRATA_METAL_PROMPT_CHUNK": str(C), "STRATA_METAL_PROFILE": "1", **extra}
    if share:
        env["STRATA_BATCH_DECODE_SHARE"] = share
    name = f"mixed-{C}" + (f"-{share}" if share else "") + tag_of(extra)
    with be.Server(run, name, parallel=8, engine_env=env) as srv:
        srv.throwaway()
        decs = [Stream(srv.url, run.prompts.user(700, 100 + i, be.OPENERS[i]), 900) for i in range(7)]
        t_wait = time.time()
        while time.time() - t_wait < 120 and not all(len(d.times) >= 20 for d in decs):
            time.sleep(0.1)
        time.sleep(3.0)   # the decode rate before the read
        t_b = time.time()
        n_b = sum(len(d.times) for d in decs)
        time.sleep(4.0)
        rate_before = (sum(len(d.times) for d in decs) - n_b) / (time.time() - t_b)
        mark = srv.elog.mark()
        t0 = time.time()
        r = read_alone(srv, run, 20000, 31)
        t1 = r.pop("t_first", None) or time.time()   # the read ends at its first token (--after: then it decodes)
        lines = srv.elog.since(mark)
        for ln in lines:
            if (x := PARTS.search(ln)):
                r.update(parts=int(x[1]), decode_between_ms=int(x[2]))
        during = [[t for t in d.times if t0 <= t <= t1] for d in decs]
        gaps = []
        for d in decs:
            ts = [t for t in d.times if t0 - 2 <= t <= t1 + 2]
            gaps += [b - a for a, b in zip(ts, ts[1:])]
        r.update(decoders=7, decode_tok_s_before=round(rate_before, 1),
                 decode_tokens_during=sum(len(x) for x in during),
                 decode_tok_s_during=round(sum(len(x) for x in during) / max(1e-3, t1 - t0), 1),
                 longest_gap_ms=round(1000 * max(gaps), 0) if gaps else None,
                 decoders_still_running=sum(not d.done.is_set() for d in decs))
        be.say(f"  {name}: {r}")
        res[name] = {"load_s": srv.load_s, "env": env, "read": r}
        for d in decs:   # end the decoders' requests before the server stops (a clean exit)
            d.cancel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ports", default="8050-8059")
    ap.add_argument("--after", type=int, default=1, help="max_tokens of the measured reads (default 1: the read alone)")
    ap.add_argument("modes", nargs="+")
    a = ap.parse_args()
    global AFTER
    AFTER = max(1, a.after)

    def bye(sig, frame):   # the pause's alarm or a kill: stop the servers (the finally below), then leave
        be.STOP.set()
        raise SystemExit(f"signal {sig}")
    for sg in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT):
        signal.signal(sg, bye)
    run = make_run(a)
    resf = Path(a.out).resolve() / "read_prof.json"
    res = json.loads(resf.read_text()) if resf.exists() else {}
    try:
        for m in a.modes:
            fields = m.split(":")
            extra = dict(kv.split("=", 1) for x in fields if "=" in x for kv in x.split(","))
            f = [x for x in fields if "=" not in x]
            be.say(f"== {m}")
            if f[0] == "profile":
                mode_profile(run, res)
            elif f[0] == "solo":
                mode_solo(run, res, int(f[1]), extra)
            elif f[0] == "mixed":
                mode_mixed(run, res, int(f[1]), f[2] if len(f) > 2 else None, extra)
            resf.write_text(json.dumps(res, indent=1))
    finally:
        for srv in list(be.Server.LIVE):
            srv.stop()
        resf.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
