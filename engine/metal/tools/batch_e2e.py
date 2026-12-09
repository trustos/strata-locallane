#!/usr/bin/env python3
"""E1 (EN2, docs/METAL_BATCH_SPEC.md 5.3): the Metal batch slots end to end on the real weights, through serve/server.py.

Run it with the checkout's venv, inside a pause of the live engine: it refuses to start a server while the live engine
listens on --live-port (8004), or while free memory does not cover the engine plus its slots.  Each stage starts its own
servers (serve/server.py --engine strata with "parallel": N) on free ports of --ports, one server at a time, and stops
each one before the next (also on SIGALRM/SIGTERM/SIGINT).

  .venv/bin/python engine/metal/tools/batch_e2e.py --exe build-metal/strata --out OUT --deadline 1500 parity paths ...

Stages:
  parity      Eight prompts (the spec's 50, 900, 1040, 2100, 8208 and 20000 tokens, plus 300 and 4100 to make eight),
              each its own content from the first content token after the shared chat header, greedy, 256 tokens.
              Each alone on a --batch 0 server (the reference, MTP on), then all eight at once (0.25 s apart) on
              --batch 2, 4 and 8.  Every answer must equal its reference (text and token count).
  paths       On --batch 8: park + solo-again (A decodes alone, B arrives: A is STOPped into a slot, B ends at 32
              tokens, A goes back to the solo path); BYIELD (a 20K read gives way to a 50-token request); slot cache
              (a conversation's second turn continues from the slot that holds its first); cancel mid-decode (a client
              leaves, BSTOP; a later request reuses the slot); a request arriving while slots decode (8208 tokens:
              read in 4 pieces between batch windows).  Answers equal their references; the logs show each path.
  pictures    A synthetic image encoder (this script with --mmproj: deterministic SVE1 records, 8x8 grid) and --vision
              servers: text slots drain, then the picture runs solo and a text request that came after it waits for it;
              BYIELD-parked read + picture (no deadlock); a solo text answer is not STOPped for a picture; the bounded
              wait (STRATA_VISION_SOLO_WAIT_S=5) ends in GpuBusy (503 + Retry-After 5; streamed: retry_after 5).
              Every answer, the pictures' too, equals a --vision --batch 0 reference.
  throughput  1, 2, 4 and 8 clients on --batch 8, short prompts (300-1200 tokens) and ~32K contexts (a shared 31.5K
              system prompt, distinct questions), 256 tokens each; plus --batch 0 at 1 and 8 clients (short).  Reported
              as the total with prompt reads (tokens / wall) and as the batch windows' decode rate (rows / window time),
              with the median window ms per S against spec 1.7.  The process footprint after the first 20K prompt and
              at 8 busy slots, against the cap init_slots printed.
  soloagain   Two requests start together, one ends at 32 tokens and the other runs to 1024: the long one's tail tok/s
              with STRATA_METAL_SOLO_AGAIN=1 (back to the solo path with MTP) and =0 (stays in its slot).
  agent       Agent-like load: 8 clients, each a 4-turn conversation (a shared 2.6K system prompt, ~1,500 new tokens a
              turn, ~300 tokens asked), staggered starts, on --batch 8, --batch 4 and --batch 0 (one at a time): wall
              time, tokens written, prompt tokens read vs reused.  Each conversation as a server saw it is then
              replayed alone on a --batch 0 server (a throwaway first, its turns in order): every --batch 8 and 4 turn
              must equal its replay (the --batch 0 load's agreement with its replay is recorded).
  solospeed   One request at a time on --batch 8 (no slot active) and on --batch 0, the servers interleaved, the same
              prompts: the solo path's decode tok/s with --batch 8 within 2% of --batch 0, and the same answers.
  drafts      The solo path's answers do not depend on its MTP drafts: a two-turn conversation (the agent stage's
              conversation 7, whose second turn rejects drafts across QSA block boundaries) on --batch 0 with MTP
              equals the same turns decoded in --batch 8 slots (STRATA_METAL_SOLO_AGAIN=0, a companion beside them).
  convcache   The conversation cache (#2502 CC): run it with the config LocalLane runs; the stage adds
              --conversation-cache-mib 8192 --conversation-cache-slots 4 (and STRATA_SNAPSHOT_VERIFY=1).  Two
              three-turn conversations (no system prompt, ~1,500 new tokens a turn), A1 B1 A2 B2 A3 B3 one at a time on
              --batch 0 (MTP): each start parks the other conversation, each later turn restores its own.  Then on
              --batch 8: A1, B1 alone, a long companion, A2 + B2 together (restored from the cache, decoded in slots),
              A3 + B3.  Every turn is compared with the same conversation replayed alone without the cache on --batch 0
              (cached_tokens must be where the cache restored it).  Twice: with the config's drafting (a turn that
              reads from another point than its replay - the draft policy learns from timings - is counted, not
              judged) and with --suffix-draft 0 (MTP drafts only: every turn must read from the same point, equal its
              replay, and have the same drafts accepted).
  elastic     B2 (docs/METAL_ELASTIC_B_SPEC.md): --batch 8 with STRATA_METAL_SLOTS_ELASTIC=1 and STRATA_METAL_SLOTS_SIM's keep:
              8 requests; the keep raised until the room is 17 GB less what 4 slots and the 1 GB hysteresis need (other
              programs), then by 17 GB (the VM) while 3 long answers run: idle slots retire one a tick (purged, the
              footprint falls), the running ones go on, 4 more requests wait in arrival order; the keep lowered: slots
              are added back at admission; then the same two steps during a 4096-token solo decode: idle slots retire
              before its DONE, at the solo round's tick.  Every answer equals the same
              schedule on a --batch 8 server without the switch; /health's slots and room checked at each step.
  elastic0    B2 review: the same switch with the sim file's keep beyond the Mac, so every idle slot retires and none
              may be added; 5 requests 0.3 s apart must each end on the solo path in arrival order (none waiting for a
              slot, none added); with the keep lowered 3 at once are admitted to added slots.  Every answer equals the
              same request alone on --batch 0.
  elastic3    B3 (spec 4.4, 13.3 part 4): two conversations' first turns decode in --batch 8 slots; the sim file's keep
              beyond the Mac retires every idle slot, a slot whose conversation is held nowhere else (rank 3) moved into
              sequence 0 first (the live one parked); each second turn must continue from its whole first turn
              (cached_tokens = the length moved) and equal the same turn continued from its slot with no retire (B2's
              slot_source path: the same read point).  Then with STRATA_METAL_SLOTS_MOVE0=0 (B2): a second turn reads
              its prompt again.
  elastic4    B4 (spec 5.3, 5.4, 6.2 step 2; STRATA_METAL_CC_MMAP=1): five conversations' first turns one at a time on
              --batch 8 (each parks the one before; the cache's floor lowered to 256 MiB), then the sim file's keep
              beyond the Mac: the cache withdraws, evicts down to its floor before any slot retires, and the footprint
              drops by what it evicted (the memory leaves the process); every idle slot retires.  The keep lowered: the
              budget grows back to the size asked after CC_GROW_S of room, CC_GROW_QUIET_S after the last cut.  The same
              schedule without the switch is the control (no eviction, the budget stays withdrawn).  Every first turn,
              and each second turn restored from the cache, equals the control's (the same read point).
  soak[:S]    S seconds (default 300) of mixed concurrency on --batch 8 (1..8 clients, prompts 50..8208 tokens, some
              cancelled, some next turns): no ERR lines, no failed request, no footprint growth.

References are kept in --refs (keyed by the build, its arguments and the request), so a later run reuses them.
Results: OUT/results.json (every check, every figure) and one folder per server with its server.log (with
STRATA_BATCH_TRACE=1) and engine.log (STRATA_METAL_TRACE=1).  Exit status 0 when every check passed.
"""
from __future__ import annotations

import os
import sys

# ---- the synthetic image encoder (serve/server.py's Vision starts `exe --mmproj X --model Y`) ----------------------


def fake_vision_main() -> None:
    """strata-vision's protocol: READY, then `ENC <image> <out>` -> one SVE1 record (int32 'SVE1', n, nx, ny, n_embd,
    then n x n_embd floats) and `OK <n>`.  The rows are a deterministic function of the image bytes."""
    import array
    import hashlib
    import random
    import struct
    width = int(os.environ.get("STRATA_FAKE_VISION_WIDTH", "2560"))
    grid = int(os.environ.get("STRATA_FAKE_VISION_GRID", "8"))
    print("READY", flush=True)
    for line in sys.stdin:
        f = line.split()
        if len(f) != 3 or f[0] != "ENC":
            print("ERR expected: ENC <image> <out>", flush=True)
            continue
        try:
            data = open(f[1], "rb").read()
        except OSError as e:
            print(f"ERR {e}", flush=True)
            continue
        rnd = random.Random(int.from_bytes(hashlib.sha256(data).digest()[:8], "little"))
        n = grid * grid
        rows = array.array("f", (rnd.gauss(0.0, 0.02) for _ in range(n * width)))
        with open(f[2], "wb") as o:
            o.write(struct.pack("<5i", 0x31455653, n, grid, grid, width))
            o.write(rows.tobytes())
        print(f"OK {n}", flush=True)


if __name__ == "__main__" and "--mmproj" in sys.argv[1:]:
    fake_vision_main()
    sys.exit(0)

# ---- the test driver ----------------------------------------------------------------------------------------------

import argparse  # noqa: E402
import base64  # noqa: E402
import collections  # noqa: E402
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import http.client  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import signal  # noqa: E402
import socket  # noqa: E402
import statistics as stats  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]                # the repository (engine/metal/tools/ -> ../../..)
sys.path.insert(0, str(ROOT / "terminal"))                # the serve package
sys.path.insert(0, str(ROOT / "terminal" / "tools"))

GB = 1e9
ASK = ("\n\nSummarize the text above in detail, section by section, then list three questions it leaves open.")
OPENERS = ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf", "Hotel", "India", "Juliet", "Kilo", "Lima",
           "Mike", "November", "Oscar", "Papa", "Quebec", "Romeo", "Sierra", "Tango", "Uniform", "Victor", "Whiskey",
           "Yankee", "Zulu"]
SPEC_WINDOW_MS = {2: 14.4, 4: 22.5, 8: 40.7}          # spec 1.7; the target is within +10%
PARITY_LENGTHS = [50, 900, 1040, 2100, 8208, 20000, 300, 4100]
PARITY_ORDER = [5, 0, 4, 1, 3, 2, 7, 6]               # arrival order: the 20K first (a 50 arrives during its read)
STOP = threading.Event()                              # set by the signal handler: every wait ends


def now() -> float:
    return time.time()


def say(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---- memory --------------------------------------------------------------------------------------------------------

try:
    _LIBPROC = ctypes.CDLL("/usr/lib/libproc.dylib")
except OSError:
    _LIBPROC = None


def proc_mem(pid: int):
    """(phys_footprint, resident) bytes of a process (proc_pid_rusage RUSAGE_INFO_V2), or None."""
    if _LIBPROC is None:
        return None
    buf = ctypes.create_string_buffer(512)
    if _LIBPROC.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(2), buf) != 0:
        return None
    v = struct.unpack_from("<16s18Q", buf.raw)
    return v[1 + 7], v[1 + 6]


def vm_available_gb() -> float:
    """free + inactive + speculative + purgeable pages (what a new process can get without paging out)."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    tot = 0
    for name in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
        m = re.search(rf"{name}:\s+(\d+)", out)
        tot += int(m.group(1)) if m else 0
    return tot * page / 2 ** 30


def listening(port: int) -> list[int]:
    r = subprocess.run(["lsof", f"-tiTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()]


def seq_bytes(max_cells: int) -> int:
    """window_seq_bytes (window_batch.h): one slot sequence at max_cells."""
    maxc = max(4096, (max_cells + 64) // 4 * 4 + 64)
    mb = maxc // 4 + 2
    return (36 * (4 * 128 * 48 * 128 + 2 * 4 * 10240 * 3) +
            12 * (2 * maxc * 512 + 2 * maxc * 16 + 4 * 4 * 128 + 4 * 128 + 4 * mb * 128) + 4 * 9 * 10240)


# ---- logs ----------------------------------------------------------------------------------------------------------


class LogFile:
    """A log another process writes: offsets (mark) and the lines since one."""

    def __init__(self, path: Path):
        self.path = path

    def mark(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:
            return 0

    def since(self, mark: int = 0, end: int | None = None) -> list[str]:
        try:
            with open(self.path, "rb") as f:
                f.seek(mark)
                data = f.read() if end is None else f.read(max(0, end - mark))
        except OSError:
            return []
        return data.decode("utf-8", "replace").splitlines()

    def wait_for(self, pattern: str, mark: int, timeout: float) -> str | None:
        rx = re.compile(pattern)
        end = now() + timeout
        while now() < end and not STOP.is_set():
            for line in self.since(mark):
                if rx.search(line):
                    return line
            time.sleep(0.1)
        return None


RX_BWIN = re.compile(r"strata metal: batch window S=(\d+) \[(.*?)\] ([0-9.]+) ms \(GPU ([0-9.]+) ms, (\d+) dispatches"
                     r"(, selecting)?")
RX_SWIN = re.compile(r"strata metal: window pos (\d+) .*?\) ([0-9.]+) ms \(GPU ([0-9.]+) ms")
RX_PREAD = re.compile(r"strata metal: prompt (\d+) tokens in ([0-9.]+) ms")
RX_SERVE = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms .*?, (\d+) generated "
                      r"in (\d+) ms(?: \(([0-9.]+) tok/s\))?(?:, drafts accepted (\d+) of (\d+))?")


def engine_figures(lines: list[str]) -> dict:
    """What the engine's trace says about a span: batch windows by S, solo windows, prompt reads, solo legs."""
    by = {}
    rows = ms = 0.0
    for ln in lines:
        m = RX_BWIN.search(ln)
        if m:
            s = int(m.group(1))
            pos = [int(x.split("@")[1].split()[0]) for x in m.group(2).split(", ") if "@" in x]
            by.setdefault(s, []).append((float(m.group(3)), float(m.group(4)), max(pos) if pos else 0, bool(m.group(6))))
            rows += s
            ms += float(m.group(3))
    win = {}
    for s, v in sorted(by.items()):
        h = stats.median(x[0] for x in v)
        win[str(s)] = {"n": len(v), "ms_median": round(h, 2), "gpu_ms_median": round(stats.median(x[1] for x in v), 2),
                       "ms_p90": round(sorted(x[0] for x in v)[min(len(v) - 1, int(0.9 * len(v)))], 2),
                       "max_pos": max(x[2] for x in v), "selecting": sum(1 for x in v if x[3]),
                       "agg_tok_s": round(s * 1000.0 / h, 1)}
    solo = [(float(m.group(2)), float(m.group(3))) for m in map(RX_SWIN.search, lines) if m]
    reads = [(int(m.group(1)), float(m.group(2))) for m in map(RX_PREAD.search, lines) if m]
    legs = []
    for m in map(RX_SERVE.search, lines):
        if m:
            legs.append({"prompt": int(m.group(1)), "reused": int(m.group(2)), "read": int(m.group(3)),
                         "read_ms": int(m.group(4)), "generated": int(m.group(5)), "gen_ms": int(m.group(6)),
                         "drafts": [int(m.group(8)), int(m.group(9))] if m.group(8) else None})
    solo_legs = [x for x in legs if x["generated"] > 1]
    return {
        "batch_windows": win,
        "batch_rows": int(rows), "batch_ms": round(ms, 1),
        "batch_decode_tok_s": round(rows * 1000.0 / ms, 1) if ms else None,
        "solo_windows": len(solo), "solo_window_ms": round(sum(x[0] for x in solo), 1),
        "prompt_reads": len(reads), "prompt_read_tokens": sum(x[0] for x in reads),
        "prompt_read_ms": round(sum(x[1] for x in reads), 1),
        "solo_legs": len(solo_legs), "solo_generated": sum(x["generated"] for x in solo_legs),
        "solo_gen_ms": sum(x["gen_ms"] for x in solo_legs),
        "solo_decode_tok_s": round(sum(x["generated"] for x in solo_legs) * 1000.0 /
                                   max(1, sum(x["gen_ms"] for x in solo_legs)), 1) if solo_legs else None,
        "drafts": [sum(x["drafts"][0] for x in solo_legs if x["drafts"]), sum(x["drafts"][1] for x in solo_legs if x["drafts"])],
        "legs": legs,
    }


def slot_caps(lines: list[str]) -> dict:
    """The terms init_slots printed: resident and anonymous sums against their caps (GB = 1e9 B)."""
    out = {}
    for ln in lines:
        if "strata metal: batch slots:" not in ln:
            continue
        if "before the measurement" in ln:
            out["prompt_buffers_before"] = ln.split("batch slots: ", 1)[1]
        m = re.search(r"(\d+) of (\d+) fit", ln)
        if m:
            out["fit"], out["asked"] = int(m.group(1)), int(m.group(2))
        for kind in ("resident", "anonymous"):
            m = re.search(kind + r" ([0-9.]+) \+ .*?= ([0-9.]+) (<=|>) cap ([0-9.]+) GB", ln)
            if m:
                out[kind] = {"base": float(m.group(1)), "sum": float(m.group(2)), "cap": float(m.group(4))}
        m = re.search(r"process ([0-9.]+) GB", ln)
        if m:
            out["process_gb_at_init"] = float(m.group(1))
        m = re.search(r"sequences made \(([0-9.]+) GB, ([0-9.]+) GB allocated now\)", ln)
        if m:
            out["slots_gb"], out["allocated_gb"] = float(m.group(1)), float(m.group(2))
    return out


# ---- prompts -------------------------------------------------------------------------------------------------------


class Prompts:
    """Chat prompts of exact token lengths, rendered and tokenized as serve/server.py does (thinking off)."""

    def __init__(self, tokenizer_dir: str):
        import strata_tokenizer as ST
        from serve.frontend import ChatTemplate
        tp = Path(tokenizer_dir)
        vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
        toks = [None] * len(vocab)
        for t, i in vocab.items():
            toks[i] = t
        self.tok = ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"),
                                json.loads((tp / "token_type.json").read_text()))
        tpl = tp / "chat_template.jinja"
        self.tpl = ChatTemplate(tpl if tpl.exists() else ROOT / "terminal/serve/chat_template.jinja")
        docs = sorted(p for p in (ROOT / "docs").glob("*.md") if not p.name.startswith("METAL_"))
        text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in docs)
        self.corpus = self.tok.encode(text)

    def ids(self, messages) -> list[int]:
        s = self.tpl.render(messages, tools=None, add_generation_prompt=True, enable_thinking=False,
                            reasoning_effort="none")
        return self.tok.encode(s, parse_special=True)

    def count(self, messages) -> int:
        return len(self.ids(messages))

    def text(self, seed: int, n: int) -> str:
        """About n tokens of the docs corpus, from an offset the seed picks."""
        n = max(0, n)
        off = random.Random(seed).randrange(0, max(1, len(self.corpus) - n - 1))
        return self.tok.decode(self.corpus[off:off + n])

    def fit(self, total: int, make) -> list:
        """make(k, pad) -> messages whose body holds k corpus tokens followed by the string pad: the messages that
        render to exactly `total` tokens (k first, then a pad of one-token words for the last few)."""
        k = max(0, total - self.count(make(0, "")) - 8)
        for _ in range(60):
            c = self.count(make(k, ""))
            if c > total:
                k = max(0, k - (c - total) - 4)
                continue
            if total - c > 48:
                k += total - c - 8
                continue
            j = total - c
            for _ in range(12):
                m = make(k, " ok" * j)
                cj = self.count(m)
                if cj == total:
                    return m
                j += total - cj
                if j < 0:
                    break
            k = max(0, k - 16)
        raise RuntimeError(f"no body length renders to exactly {total} tokens")

    def user(self, total: int, seed: int, opener: str, ask: str = ASK) -> list:
        return self.fit(total, lambda k, pad: [{"role": "user",
                                                "content": f"{opener} report.\n\n{self.text(seed, k)}{pad}{ask}"}])


def first_content_token(p: Prompts, messages) -> int:
    ids = p.ids(messages)
    return ids[3] if len(ids) > 3 else -1


def png(seed: int, w: int = 16, h: int = 16) -> bytes:
    rnd = random.Random(seed)
    raw = b"".join(b"\x00" + bytes(rnd.randrange(256) for _ in range(w * 3)) for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def picture_message(p: Prompts, seed: int, opener: str, n_text: int = 200) -> list:
    url = "data:image/png;base64," + base64.b64encode(png(seed)).decode()
    return [{"role": "user", "content": [
        {"type": "text", "text": f"{opener} picture.\n\n{p.text(seed, n_text)}\n\nDescribe the picture, then summarize the text."},
        {"type": "image_url", "image_url": {"url": url}}]}]


# ---- HTTP client ---------------------------------------------------------------------------------------------------


class Req:
    """One chat completion on its own thread (streamed unless stream=False).  .n counts content chunks as they come;
    cancel_after=k closes the connection after k chunks (the client leaves)."""

    def __init__(self, url: str, messages, max_tokens: int, label: str = "", stream: bool = True,
                 cancel_after: int | None = None, timeout: float = 900.0):
        self.url, self.messages, self.max_tokens, self.label = url, messages, max_tokens, label
        self.stream, self.cancel_after, self.timeout = stream, cancel_after, timeout
        self.n = 0
        self.r: dict = {"label": label, "max_tokens": max_tokens}
        self.done = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "Req":
        self.th.start()
        return self

    def wait_tokens(self, k: int, timeout: float) -> bool:
        end = now() + timeout
        while now() < end and not STOP.is_set():
            if self.n >= k or self.done.is_set():
                return self.n >= k
            time.sleep(0.02)
        return False

    def wait(self, timeout: float | None = None) -> dict:
        self.done.wait(timeout if timeout is not None else self.timeout + 60)
        return self.r

    def _run(self) -> None:
        body = {"model": "strata", "messages": self.messages, "max_tokens": self.max_tokens, "temperature": 0,
                "stream": self.stream, "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
        if self.stream:
            body["stream_options"] = {"include_usage": True}
        host, port = self.url.split("//", 1)[1].split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=self.timeout)
        r = self.r
        t0 = r["t_start"] = now()
        times, text, usage = [], "", {}
        calls: dict = {}    # index -> [name, arguments] (a tool call's id is random: left out)
        try:
            conn.request("POST", "/v1/chat/completions", body=json.dumps(body),
                         headers={"content-type": "application/json"})
            resp = conn.getresponse()
            r["status"] = resp.status
            r["retry_after_header"] = resp.getheader("Retry-After")
            if not self.stream or resp.status != 200:
                raw = resp.read().decode("utf-8", "replace")
                try:
                    d = json.loads(raw)
                except ValueError:
                    d = {"raw": raw[:500]}
                if "error" in d:
                    r["error"] = d["error"]
                for ch in d.get("choices") or []:
                    text += ((ch.get("message") or {}).get("content") or "")
                    r["finish"] = ch.get("finish_reason")
                    for i, tc in enumerate((ch.get("message") or {}).get("tool_calls") or []):
                        fn = tc.get("function") or {}
                        calls[i] = [fn.get("name") or "", fn.get("arguments") or ""]
                usage = d.get("usage") or {}
                r["t_first"] = now() - t0
            else:
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    line = line.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    if line == "data: [DONE]":
                        break
                    d = json.loads(line[5:])
                    if "error" in d:
                        r["error_event"] = d["error"]
                        continue
                    usage = d.get("usage") or usage
                    for ch in d.get("choices") or []:
                        piece = (ch.get("delta") or {}).get("content") or ""
                        if ch.get("finish_reason"):
                            r["finish"] = ch["finish_reason"]
                        for tc in (ch.get("delta") or {}).get("tool_calls") or []:   # pieces, merged by index
                            cur = calls.setdefault(tc.get("index", len(calls)), ["", ""])
                            fn = tc.get("function") or {}
                            cur[0] += fn.get("name") or ""
                            cur[1] += fn.get("arguments") or ""
                        if piece:
                            if "t_first" not in r:
                                r["t_first"] = now() - t0
                            text += piece
                            times.append(round(now() - t0, 3))
                            self.n += 1
                    if self.cancel_after is not None and self.n >= self.cancel_after:
                        r["cancelled"] = True
                        sk = conn.sock or getattr(getattr(resp.fp, "raw", None), "_sock", None)
                        try:
                            if sk is not None:
                                sk.shutdown(socket.SHUT_RDWR)
                            resp.close()
                        except OSError:
                            pass
                        break
        except Exception as e:   # noqa: BLE001 - recorded, the check says what it means
            r["exception"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            conn.close()
            r["t_end"] = now() - t0
            r["text"] = text
            r["tool_calls"] = [calls[i] for i in sorted(calls)] or None
            r["chunk_times"] = times
            r["completion_tokens"] = usage.get("completion_tokens")
            r["prompt_tokens"] = usage.get("prompt_tokens")
            r["cached_tokens"] = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            self.done.set()


def ok_answer(r: dict) -> bool:
    return bool(r.get("text")) and r.get("status") == 200 and not r.get("exception") and not r.get("error_event")


def brief(r: dict) -> dict:
    return {k: r.get(k) for k in ("label", "status", "prompt_tokens", "cached_tokens", "completion_tokens", "finish",
                                  "t_first", "t_end", "cancelled", "exception", "error_event", "error")}


# ---- servers -------------------------------------------------------------------------------------------------------


class Server:
    LIVE: list["Server"] = []

    def __init__(self, run: "Run", name: str, parallel: int = 0, engine_env: dict | None = None,
                 server_env: dict | None = None, vision: bool = False, extra_args=()):
        self.run, self.name, self.parallel, self.vision = run, name, parallel, vision
        self.dir = run.out / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.engine_env = {"STRATA_METAL_TRACE": "1", **dict(x.split("=", 1) for x in run.a.engine_env),
                           **(engine_env or {})}
        self.server_env = {"STRATA_BATCH_TRACE": "1", **(server_env or {})}
        self.extra_args = list(extra_args)
        self.proc = None
        self.port = None
        self.engine_pid = None
        self.mem: list[tuple[float, float, float]] = []    # (t, footprint GB, resident GB)
        self.slog = LogFile(self.dir / "server.log")
        self.elog = LogFile(self.dir / "engine.log")
        self._stop = threading.Event()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> "Server":
        run = self.run
        if listening(run.a.live_port):
            raise SystemExit(f"the live engine listens on :{run.a.live_port}: run this inside tests/engine-pause.sh")
        need = run.anon_gb + max(self.parallel, 0) * seq_bytes(run.max_context + 128) / 2 ** 30 + 2.0
        avail = vm_available_gb()
        if avail < need:
            raise SystemExit(f"{avail:.1f} GiB free (free + inactive + speculative + purgeable) does not cover the "
                             f"engine and its slots ({need:.1f} GiB): not starting {self.name}")
        self.port = run.free_port()
        cfg = json.loads(json.dumps(run.cfg))
        cfg["exe"] = str(run.exe)
        cfg["args"] = list(cfg["args"]) + self.extra_args
        cfg.pop("parallel", None)
        if self.parallel:
            cfg["parallel"] = self.parallel
        cfg["env"] = {**(cfg.get("env") or {}), **self.engine_env}
        cfg["log"] = str(self.dir / "engine.log")
        cfg["port"] = self.port
        if self.vision:
            me = str(Path(__file__).resolve())       # the synthetic encoder: this script, with this interpreter
            enc = self.dir / "fake-vision.sh"
            enc.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{me}" "$@"\n')
            enc.chmod(0o755)
            cfg["vision"] = {"exe": str(enc), "mmproj": me, "model": me}
        (self.dir / "strata.json").write_text(json.dumps(cfg, indent=1))
        env = dict(os.environ)
        env.update(self.server_env)
        env["STRATA_FAKE_VISION_WIDTH"] = str(run.n_embd)
        say(f"[{self.name}] starting: parallel {self.parallel}, port {self.port}, vision {self.vision}, "
            f"engine env {self.engine_env}, server env {self.server_env} ({avail:.0f} GiB available)")
        log = open(self.dir / "server.log", "a")
        self.proc = subprocess.Popen([sys.executable, str(ROOT / "terminal/serve/server.py"), "--engine", "strata", "--config",
                                      str(self.dir / "strata.json"), "--port", str(self.port)], cwd=ROOT, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True, env=env)
        Server.LIVE.append(self)
        (run.out / "servers.pids").open("a").write(f"{self.proc.pid} {self.name} {self.port}\n")
        t0 = now()
        while now() - t0 < 900 and not STOP.is_set():
            if self.proc.poll() is not None:
                raise RuntimeError(f"[{self.name}] the server exited ({self.proc.returncode}) while loading; see {self.dir}")
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
                c.request("GET", "/health")
                d = json.loads(c.getresponse().read())
                c.close()
                if d.get("loaded"):
                    break
            except (OSError, ValueError, http.client.HTTPException):
                pass
            time.sleep(1.0)
        else:
            self.stop()
            raise RuntimeError(f"[{self.name}] did not load")
        self.load_s = round(now() - t0, 1)
        self.engine_pid = self._engine_pid()
        threading.Thread(target=self._sample, daemon=True).start()
        say(f"[{self.name}] up in {self.load_s} s (engine pid {self.engine_pid})")
        return self

    def _engine_pid(self) -> int | None:
        kids = subprocess.run(["pgrep", "-P", str(self.proc.pid)], capture_output=True, text=True).stdout.split()
        for k in kids:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", k], capture_output=True, text=True).stdout.strip()
            if cmd.startswith(str(self.run.exe)):
                return int(k)
        return None

    def _sample(self) -> None:
        while not self._stop.is_set() and self.engine_pid:
            m = proc_mem(self.engine_pid)
            if m:
                self.mem.append((now(), m[0] / GB, m[1] / GB))
            self._stop.wait(0.5)

    def footprint(self) -> float | None:
        m = proc_mem(self.engine_pid) if self.engine_pid else None
        return m[0] / GB if m else None

    def mem_between(self, t0: float, t1: float) -> dict:
        xs = [m for m in self.mem if t0 <= m[0] <= t1]
        if not xs:
            return {}
        return {"footprint_gb_max": round(max(x[1] for x in xs), 2), "footprint_gb_min": round(min(x[1] for x in xs), 2),
                "resident_gb_max": round(max(x[2] for x in xs), 2), "samples": len(xs)}

    def throwaway(self) -> None:
        r = Req(self.url, [{"role": "user", "content": "Zulu warm-up. Say hello."}], 8, "throwaway").start().wait(300)
        if not ok_answer(r):
            raise RuntimeError(f"[{self.name}] the throwaway request failed: {brief(r)}")

    def fill_slots(self, n: int = 8, timeout: float = 60.0) -> int:
        """Elastic slots (20.6): the start's reading errs low, so an engine may start with fewer than `n` slots and add the
        others at admission.  Send `n` short requests at once until /health shows `n` present (at most 3 rounds), as the
        first agents of a day would; returns the present count.  A no-op when `n` are present already."""
        def present() -> int:
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
                c.request("GET", "/health")
                return int(json.loads(c.getresponse().read()).get("slots", {}).get("present", 0))
            except Exception:
                return -1
        k = present()
        for r in range(3):
            if k >= n:
                break
            reqs = [Req(self.url, [{"role": "user", "content": f"Zulu fill {r}-{i}. Say hello."}], 8, f"fill{r}-{i}").start()
                    for i in range(n)]
            for q in reqs:
                q.wait(timeout)
            self.idle(20.0)
            k = present()
        say(f"  [{self.name}] fill_slots: {k} of {n} present")
        return k

    def idle(self, timeout: float = 20.0) -> bool:
        """Wait until the server has no request in flight (GET /v1/status), at most `timeout` s.  A server stopped while
        its request threads still stream can abort at exit (Python cannot take stdout's lock at interpreter shutdown
        with daemon threads writing) and raise macOS's crash dialog on the user's screen."""
        t0 = now()
        while now() - t0 < timeout and self.proc is not None and self.proc.poll() is None:
            try:
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
                c.request("GET", "/v1/status")
                d = json.loads(c.getresponse().read())
                c.close()
                if not (d.get("activity") or {}).get("in_flight"):
                    return True
            except (OSError, ValueError, http.client.HTTPException):
                return False
            time.sleep(0.5)
        return False

    def stop(self) -> None:
        self._stop.set()
        if self.proc is None:
            return
        if self.port and not STOP.is_set() and not self.idle():
            say(f"[{self.name}] still busy after 20 s: stopping it anyway")
        try:
            os.kill(self.proc.pid, signal.SIGINT)   # Ctrl+C's path (QUIT to the engine, then its exit), and a wait
            self.proc.wait(60)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.proc.wait(30)
        for pid in listening(self.port):            # anything left on its port: killed by its PID
            say(f"[{self.name}] killing pid {pid}, still listening on :{self.port}")
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if self.engine_pid:
            try:
                os.kill(self.engine_pid, 0)
                say(f"[{self.name}] the engine (pid {self.engine_pid}) outlived its server: killing it")
                os.kill(self.engine_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if self in Server.LIVE:
            Server.LIVE.remove(self)
        self.proc = None
        say(f"[{self.name}] stopped")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


# ---- the run -------------------------------------------------------------------------------------------------------


class Run:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
        self.exe = Path(a.exe).resolve()
        args = self.cfg["args"]
        self.max_context = int(args[args.index("--max-context") + 1]) if "--max-context" in args else 32768
        self.anon_gb = a.anon_gb
        self.n_embd = self._n_embd()
        self.deadline = now() + a.deadline
        lo, hi = (int(x) for x in a.ports.split("-"))
        self.ports = list(range(lo, hi + 1))
        self._pi = 0
        self.prompts = Prompts(self.cfg["tokenizer"])
        self.refs_path = Path(a.refs).resolve() if a.refs else self.out / "refs.json"
        self.refs = json.loads(self.refs_path.read_text()) if self.refs_path.exists() else {}
        res = self.out / "results.json"
        self.results = json.loads(res.read_text()) if res.exists() else {"stages": {}, "checks": []}
        st = self.exe.stat()
        self.exe_id = f"{self.exe}:{st.st_size}:{int(st.st_mtime)}"

    def _n_embd(self) -> int:
        try:
            from gguf_reader import GGUFFile
            args = self.cfg["args"]
            g = GGUFFile(Path(args[args.index("--native") + 1]))
            return int(next(v for k, v in g.metadata.items() if k.endswith(".embedding_length")))
        except Exception:   # noqa: BLE001
            return 2560

    def free_port(self) -> int:
        for _ in range(len(self.ports)):
            p = self.ports[self._pi % len(self.ports)]
            self._pi += 1
            if not listening(p):
                return p
        raise SystemExit(f"no free port in {self.a.ports}")

    def left(self) -> float:
        return self.deadline - now()

    def check(self, stage: str, name: str, ok: bool, detail=None) -> bool:
        self.results["checks"].append({"stage": stage, "name": name, "ok": bool(ok), "detail": detail,
                                       "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        say(f"  {'PASS' if ok else 'FAIL'} {stage}: {name}" + (f" - {json.dumps(detail)[:400]}" if detail is not None else ""))
        self.save()
        return ok

    def stage_result(self, stage: str, data: dict) -> None:
        self.results["stages"][stage] = data
        self.save()

    def save(self) -> None:
        (self.out / "results.json").write_text(json.dumps(self.results, indent=1))
        self.refs_path.write_text(json.dumps(self.refs, indent=1))

    # references: the same request alone on a --batch 0 server of this build
    def ref_key(self, messages, max_tokens: int, vision: bool, after: str | None) -> str:
        h = hashlib.sha1(json.dumps([self.exe_id, self.cfg["args"], vision, messages, max_tokens, after],
                                    sort_keys=True).encode()).hexdigest()
        return h[:20]

    def ensure_refs(self, stage: str, items: list, vision: bool = False) -> dict:
        """items: (name, messages, max_tokens[, after_name]) in the order they are sent alone; returns name -> ref.
        Any missing: a --batch 0 server sends the missing ones, in order (a chained item right after its first turn)."""
        keys = {}
        for it in items:
            after = keys.get(it[3]) if len(it) > 3 and it[3] else None
            keys[it[0]] = self.ref_key(it[1], it[2], vision, after)
        todo = [it for it in items if keys[it[0]] not in self.refs]
        for it in list(todo):           # a chained item's first turn goes right before it
            if len(it) > 3 and it[3]:
                first = next(x for x in items if x[0] == it[3])
                todo = [x for x in todo if x[0] != first[0]]
                todo.insert(todo.index(it), first)
        if todo:
            with Server(self, f"{stage}-ref", 0, vision=vision) as srv:
                srv.throwaway()
                for it in todo:
                    r = Req(srv.url, it[1], it[2], it[0]).start().wait()
                    if not ok_answer(r):
                        raise RuntimeError(f"reference {it[0]} failed: {brief(r)}")
                    self.refs[keys[it[0]]] = {k: r.get(k) for k in ("text", "tool_calls", "completion_tokens",
                                                                     "prompt_tokens", "cached_tokens", "finish")}
                    say(f"  ref {it[0]}: {r['prompt_tokens']} prompt ({r['cached_tokens']} cached), "
                        f"{r['completion_tokens']} tokens, {r['t_end']:.1f} s")
                self.save()
        return {name: self.refs[k] for name, k in keys.items()}

    def same(self, ref: dict, got: dict, allow_empty: bool = False) -> dict:
        """allow_empty: an empty answer (the end token first) counts when both are empty and the ref completed."""
        a, b = ref.get("text") or "", got.get("text") or ""
        eq = ((bool(a) or bool(ref.get("tool_calls")) or allow_empty) and a == b and
              ref.get("tool_calls") == got.get("tool_calls") and ref.get("completion_tokens") == got.get("completion_tokens"))
        d = {"equal": eq, "tokens": [ref.get("completion_tokens"), got.get("completion_tokens")]}
        if not eq:
            k = next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), min(len(a), len(b)))
            d.update(parts_at_char=k, ref_at=a[max(0, k - 30):k + 30], got_at=b[max(0, k - 30):k + 30],
                     got=brief(got))
        return d


# ---- stages --------------------------------------------------------------------------------------------------------


def parity_items(run: Run) -> list:
    p = run.prompts
    items = []
    for i, n in enumerate(PARITY_LENGTHS):
        items.append((f"p{n}", p.user(n, 100 + i, OPENERS[i]), 256))
    firsts = [first_content_token(p, it[1]) for it in items]
    if len(set(firsts)) != len(firsts):
        raise RuntimeError(f"the parity prompts' first content tokens are not distinct: {firsts}")
    return items


def wave_items(run: Run, n: int) -> list:
    """n prompts of 300-1200 tokens: read in a few seconds, so all n decode together (S = n windows)."""
    p = run.prompts
    return [(f"w{n}-{i}", p.user(300 + (900 * i) // max(1, n - 1), 140 + 10 * n + i, OPENERS[(i + 8) % 25]), 256)
            for i in range(n)]


def stage_parity(run: Run) -> None:
    st = "parity"
    items = parity_items(run)
    waves = {n: wave_items(run, n) for n in run.a.parity_n}
    refs = run.ensure_refs(st, items + [it for n in run.a.parity_n for it in waves[n]])
    for it in items:   # the lengths are what they say
        n = int(it[0][1:])
        run.check(st, f"{it[0]} renders to {n} tokens", refs[it[0]]["prompt_tokens"] == n,
                  {"server": refs[it[0]]["prompt_tokens"], "local": run.prompts.count(it[1])})
    data = {"refs": {k: {x: v[x] for x in ("prompt_tokens", "cached_tokens", "completion_tokens")} for k, v in refs.items()}}
    for n in run.a.parity_n:
        if run.left() < 240:
            run.check(st, f"--batch {n}: run", False, "skipped: the deadline")
            continue
        with Server(run, f"parity-b{n}", n) as srv:
            srv.throwaway()
            em, t0 = srv.elog.mark(), now()
            reqs = []
            for i in PARITY_ORDER:
                reqs.append(Req(srv.url, items[i][1], items[i][2], items[i][0]).start())
                time.sleep(0.25)
            res = {r.label: r.wait() for r in reqs}
            wall = now() - t0
            fig = engine_figures(srv.elog.since(em))
            caps = slot_caps(srv.elog.since(0))
            toks = sum(r.get("completion_tokens") or 0 for r in res.values())
            eq = {k: run.same(refs[k], v) for k, v in res.items()}
            run.check(st, f"--batch {n}: the eight spec prompts (50 .. 20000 tokens, 0.25 s apart): every answer equals "
                      "its --batch 0 reference", all(e["equal"] for e in eq.values()),
                      {k: v for k, v in eq.items() if not v["equal"]} or f"{len(eq)} of {len(eq)} equal")
            smax = max((int(s) for s in fig["batch_windows"]), default=0)
            data[f"b{n}"] = {"wall_s": round(wall, 1), "tokens": toks, "total_tok_s": round(toks / wall, 1),
                             "S_max": smax, "engine": {k: v for k, v in fig.items() if k != "legs"}, "caps": caps,
                             "mem": srv.mem_between(t0, now()), "answers": {k: brief(v) for k, v in res.items()}}
            say(f"  --batch {n}: {toks} tokens in {wall:.1f} s = {toks / wall:.1f} tok/s; batch windows "
                f"{fig['batch_decode_tok_s']} tok/s (S up to {smax}: the short answers end while the long prompts are "
                f"read); prompt reads {fig['prompt_read_tokens']} tokens in {fig['prompt_read_ms'] / 1000:.1f} s")
            # wave B: n prompts read in a few seconds, then all n decode together (S = n windows)
            res, wall, fig, mem = run_clients(srv, [(it[0], it[1], it[2]) for it in waves[n]])
            eq = {k: run.same(refs[k], v) for k, v in res.items()}
            smax = max((int(s) for s in fig["batch_windows"]), default=0)
            wn = (fig["batch_windows"].get(str(n)) or {}).get("n", 0)
            run.check(st, f"--batch {n}: {n} prompts decoding together (S = {n} windows): every answer equals its "
                      "--batch 0 reference", all(e["equal"] for e in eq.values()) and smax == n and wn >= 100,
                      {"S_max": smax, f"S{n}_windows": wn,
                       **({k: v for k, v in eq.items() if not v["equal"]} or {"equal": f"{len(eq)} of {len(eq)}"})})
            data[f"b{n}-together"] = tput_row(f"b{n}", n, res, wall, fig, mem)
    run.stage_result(st, data)


def stage_paths(run: Run) -> None:
    st = "paths"
    p = run.prompts
    A = p.user(1500, 201, "Alpha")
    B = p.user(900, 202, "Bravo")
    C = p.user(20000, 203, "Charlie")
    D = p.user(50, 204, "Delta")
    E1 = p.user(2100, 205, "Echo")
    F = p.user(900, 206, "Foxtrot")
    G = p.user(1200, 207, "Golf")
    H1, H2, H3 = p.user(900, 208, "Hotel"), p.user(1500, 209, "India"), p.user(2100, 210, "Juliet")
    H4 = p.user(600, 211, "Kilo")
    I1, I2 = p.user(700, 212, "Lima"), p.user(1100, 213, "Mike")
    J = p.user(8215, 214, "November")      # 8208 rows before its turn checkpoint (the last 7 tokens: the reply's head)
    items = [("A", A, 400), ("B", B, 32), ("C", C, 64), ("D", D, 64), ("E1", E1, 160), ("F", F, 200),
             ("G", G, 200), ("H1", H1, 300), ("H3", H3, 300), ("H4", H4, 64), ("I1", I1, 256), ("I2", I2, 256),
             ("J", J, 128)]
    refs = run.ensure_refs(st, items)
    E2 = E1 + [{"role": "assistant", "content": refs["E1"]["text"]},
               {"role": "user", "content": f"Oscar follow-up.\n\n{p.text(215, 300)}\n\nHow does this relate to the "
                                           "text before? Answer in detail."}]
    refs.update(run.ensure_refs(st + "-turn2", [("E1", E1, 160), ("E2", E2, 160, "E1")]))
    data = {}
    with Server(run, "paths-b8", 8) as srv:
        srv.throwaway()

        def step(name):
            return name, srv.slog.mark(), srv.elog.mark(), now()

        def logs(mk):
            return srv.slog.since(mk[1]), srv.elog.since(mk[2])

        # 1. park + solo-again: A alone (solo, MTP), B arrives (A STOPped into a slot), B ends at 32, A back to solo
        mk = step("park")
        ra = Req(srv.url, A, 400, "A").start()
        ra.wait_tokens(20, 120)
        rb = Req(srv.url, B, 32, "B").start()
        a, b = ra.wait(), rb.wait()
        sl, el = logs(mk)
        run.check(st, "park + solo-again: answers equal their references",
                  run.same(refs["A"], a)["equal"] and run.same(refs["B"], b)["equal"],
                  {"A": run.same(refs["A"], a), "B": run.same(refs["B"], b)})
        stop_i = next((i for i, l in enumerate(sl) if "send> STOP" in l), None)
        bgen_i = next((i for i, l in enumerate(sl) if "send> BGEN" in l and i > (stop_i or 0)), None)
        back = any("back to the solo path" in l for l in sl)
        run.check(st, "park: the solo request was STOPped and continued in a slot (BGEN, its prefix reused)",
                  stop_i is not None and bgen_i is not None and any("slot" in l and "takes" in l for l in el),
                  {"stop": stop_i, "bgen": bgen_i})
        run.check(st, "solo-again: A, alone in its slot after B, went back to the solo path", back,
                  [l for l in sl if "back to the solo path" in l or "gave back" in l][:3] +
                  [l for l in el if "gave back" in l][:3])
        data["park"] = {"A": brief(a), "B": brief(b)}

        # 2. BYIELD: a 20K read gives way to a 50-token request at a piece boundary
        mk = step("byield")
        rc = Req(srv.url, C, 64, "C").start()
        srv.elog.wait_for(r"strata metal: prompt \d+ tokens in", mk[2], 60)    # its first piece is read
        rd = Req(srv.url, D, 64, "D").start()
        c, d = rc.wait(), rd.wait()
        sl, el = logs(mk)
        run.check(st, "BYIELD: answers equal their references",
                  run.same(refs["C"], c)["equal"] and run.same(refs["D"], d)["equal"],
                  {"C": run.same(refs["C"], c), "D": run.same(refs["D"], d)})
        gave = [l for l in el if "gives way" in l]
        run.check(st, "BYIELD: the 20K read gave way (YIELDED) and went on from its slot",
                  bool(gave) and any("YIELDED" in l for l in sl), gave[:2])
        data["byield"] = {"C": brief(c), "D": brief(d), "engine": gave[:3]}

        # 3. slot cache: E1 in a slot (beside F), then its second turn E2 continues from that slot (beside G)
        mk = step("slotcache")
        re1 = Req(srv.url, E1, 160, "E1").start()
        re1.wait_tokens(5, 120)
        rf = Req(srv.url, F, 200, "F").start()
        e1, f = re1.wait(), rf.wait()
        rg = Req(srv.url, G, 200, "G").start()
        rg.wait_tokens(5, 120)
        re2 = Req(srv.url, E2, 160, "E2").start()
        e2, g = re2.wait(), rg.wait()
        sl, el = logs(mk)
        okeq = all(run.same(refs[k], v)["equal"] for k, v in (("E1", e1), ("F", f), ("G", g), ("E2", e2)))
        run.check(st, "slot cache: every answer (E1, its second turn E2, F, G) equals its reference", okeq,
                  {k: run.same(refs[k], v) for k, v in (("E1", e1), ("F", f), ("G", g), ("E2", e2))})
        run.check(st, "slot cache: E2 read only its new part (reused as many tokens as alone after E1)",
                  (e2.get("cached_tokens") or 0) >= (e1.get("prompt_tokens") or 1) - 8 and
                  e2.get("cached_tokens") == refs["E2"].get("cached_tokens"),
                  {"E2_cached": e2.get("cached_tokens"), "ref_cached": refs["E2"].get("cached_tokens"),
                   "E1_prompt": e1.get("prompt_tokens"), "engine": [l for l in el if "gave back" in l][:3]})
        data["slotcache"] = {k: brief(v) for k, v in (("E1", e1), ("F", f), ("G", g), ("E2", e2))}

        # 4. cancel mid-decode: three in slots, the middle client leaves after 40 tokens; then a fourth request
        mk = step("cancel")
        rh1 = Req(srv.url, H1, 300, "H1").start()
        rh1.wait_tokens(3, 120)
        rh2 = Req(srv.url, H2, 300, "H2", cancel_after=40).start()
        time.sleep(0.2)
        rh3 = Req(srv.url, H3, 300, "H3").start()
        h2 = rh2.wait()
        left_at = srv.slog.mark()            # the client left: its slot is BSTOPped while H1 and H3 still decode
        bstop = srv.slog.wait_for(r"send> BSTOP", left_at, 15)
        others_busy = not rh1.done.is_set() and not rh3.done.is_set()
        h1, h3 = rh1.wait(), rh3.wait()
        h4 = Req(srv.url, H4, 64, "H4").start().wait()
        sl, el = logs(mk)
        run.check(st, "cancel: the others (and a request after it) equal their references",
                  all(run.same(refs[k], v)["equal"] for k, v in (("H1", h1), ("H3", h3), ("H4", h4))),
                  {k: run.same(refs[k], v) for k, v in (("H1", h1), ("H3", h3), ("H4", h4))})
        run.check(st, "cancel: the leaving client's slot was stopped (BSTOP) while the other two still decoded",
                  bool(h2.get("cancelled")) and bstop is not None and others_busy,
                  {"H2": brief(h2), "bstop": bstop, "others_busy": others_busy})
        data["cancel"] = {k: brief(v) for k, v in (("H1", h1), ("H2", h2), ("H3", h3), ("H4", h4))}

        # 5. a request arriving while slots decode: J (8208 = 4 x 2048 + 16) read in 4 pieces between batch windows
        mk = step("arrive")
        ri1 = Req(srv.url, I1, 256, "I1").start()
        ri1.wait_tokens(3, 120)
        ri2 = Req(srv.url, I2, 256, "I2").start()
        ri2.wait_tokens(20, 120)
        rj = Req(srv.url, J, 128, "J").start()
        i1, i2, j = ri1.wait(), ri2.wait(), rj.wait()
        sl, el = logs(mk)
        run.check(st, "arrival while slots decode: every answer equals its reference",
                  all(run.same(refs[k], v)["equal"] for k, v in (("I1", i1), ("I2", i2), ("J", j))),
                  {k: run.same(refs[k], v) for k, v in (("I1", i1), ("I2", i2), ("J", j))})
        parts = [l for l in el if "the prompt was read in" in l]
        pieces = [int(m.group(1)) for m in map(RX_PREAD.search, el) if m]
        run.check(st, "arrival: J's 8208 rows (8215 tokens) were read in 4 pieces (2048, 2048, 2048, 2064) between "
                  "batch windows",
                  any("read in 4 parts" in l for l in parts) and [x for x in pieces if x >= 1024][-4:] ==
                  [2048, 2048, 2048, 2064], {"engine": parts[-2:], "prompt pieces": pieces[-6:]})
        data["arrive"] = {k: brief(v) for k, v in (("I1", i1), ("I2", i2), ("J", j))}
        data["caps"] = slot_caps(srv.elog.since(0))
        data["mem"] = srv.mem_between(0, now())
    run.stage_result(st, data)


def stage_pictures(run: Run) -> None:
    st = "pictures"
    p = run.prompts
    K1, K2, K3 = p.user(900, 301, "Alpha"), p.user(1300, 302, "Bravo"), p.user(500, 303, "Charlie")
    L, M = p.user(20000, 304, "Delta"), p.user(50, 305, "Echo")
    N = p.user(900, 306, "Foxtrot")
    P1, P2, P3 = picture_message(p, 311, "Golf"), picture_message(p, 312, "Hotel"), picture_message(p, 313, "India")
    items = [("K1", K1, 300), ("K2", K2, 300), ("K3", K3, 77), ("P1", P1, 64), ("L", L, 64), ("M", M, 200),
             ("P2", P2, 64), ("N", N, 300), ("P3", P3, 64)]
    refs = run.ensure_refs(st, items, vision=True)
    data = {}
    with Server(run, "pictures-b8", 8, vision=True) as srv:
        srv.throwaway()
        # V1: two text requests in slots, a picture arrives (waits for them to drain, without the control lines),
        # a text request after it waits behind it
        sm, em = srv.slog.mark(), srv.elog.mark()
        rk1 = Req(srv.url, K1, 300, "K1").start()
        rk1.wait_tokens(3, 120)
        rk2 = Req(srv.url, K2, 300, "K2").start()
        rk2.wait_tokens(10, 120)
        rp1 = Req(srv.url, P1, 64, "P1").start()
        srv.slog.wait_for("pictures: waiting for the slots to drain", sm, 60)
        rk3 = Req(srv.url, K3, 77, "K3").start()
        res = {"K1": rk1.wait(), "K2": rk2.wait(), "P1": rp1.wait(), "K3": rk3.wait()}
        sl, el = srv.slog.since(sm), srv.elog.since(em)
        run.check(st, "slots drain, then the picture runs solo: every answer equals its reference",
                  all(run.same(refs[k], v)["equal"] for k, v in res.items()),
                  {k: run.same(refs[k], v) for k, v in res.items()})
        wait_i = next((i for i, l in enumerate(sl) if "pictures: waiting for the slots to drain" in l), None)
        geni_i = next((i for i, l in enumerate(sl) if "send> GENI" in l), None)
        k3_i = next((i for i, l in enumerate(sl) if re.search(r"send> (GEN|BGEN \d+) 77[ ,]", l)), None)
        run.check(st, "the picture waited for the slots (no BGENI), and the text request after it went after its GENI",
                  wait_i is not None and geni_i is not None and k3_i is not None and wait_i < geni_i < k3_i and
                  not any("BGENI" in l for l in sl + el),
                  {"wait": wait_i, "GENI": geni_i, "K3": k3_i, "BGENI": [l for l in sl + el if "BGENI" in l][:2]})
        data["drain"] = {k: brief(v) for k, v in res.items()}

        # V2: a 20K read BYIELDs to a 50-token request, then a picture arrives: no deadlock, all complete
        sm, em = srv.slog.mark(), srv.elog.mark()
        rl = Req(srv.url, L, 64, "L").start()
        srv.elog.wait_for(r"strata metal: prompt \d+ tokens in", em, 60)
        rm = Req(srv.url, M, 200, "M").start()
        gave = srv.elog.wait_for("gives way", em, 60)
        rp2 = Req(srv.url, P2, 64, "P2").start()
        t0 = now()
        res = {"L": rl.wait(400), "M": rm.wait(400), "P2": rp2.wait(400)}
        sl, el = srv.slog.since(sm), srv.elog.since(em)
        run.check(st, "BYIELD-parked read + picture: everything completes (no deadlock) and equals its reference",
                  all(r.done.is_set() for r in (rl, rm, rp2)) and all(run.same(refs[k], v)["equal"] for k, v in res.items()),
                  {"gave_way": gave, "s": round(now() - t0, 1), **{k: run.same(refs[k], v) for k, v in res.items()}})
        run.check(st, "BYIELD + picture: the picture ran solo (GENI) and nothing sent BGENI",
                  any("send> GENI" in l for l in sl) and not any("BGENI" in l for l in sl + el) and gave is not None,
                  {"waited": any("pictures: waiting" in l for l in sl)})
        data["byield_picture"] = {k: brief(v) for k, v in res.items()}

        # V3: a solo text answer is not STOPped (no BYIELD, no BGEN) for a picture; its GENI follows the text's DONE
        sm = srv.slog.mark()
        rn = Req(srv.url, N, 300, "N").start()
        rn.wait_tokens(20, 120)
        rp3 = Req(srv.url, P3, 64, "P3").start()
        res = {"N": rn.wait(), "P3": rp3.wait()}
        sl = srv.slog.since(sm)
        gen_i = next((i for i, l in enumerate(sl) if re.search(r"send> GEN 300[ ,]", l)), None)
        geni_i = next((i for i, l in enumerate(sl) if "send> GENI" in l), None)
        between = sl[gen_i + 1:geni_i] if gen_i is not None and geni_i is not None else sl
        run.check(st, "solo text + picture: both equal their references",
                  all(run.same(refs[k], v)["equal"] for k, v in res.items()),
                  {k: run.same(refs[k], v) for k, v in res.items()})
        run.check(st, "solo text + picture: no STOP, BYIELD or BGEN; the GENI follows the text's DONE",
                  gen_i is not None and geni_i is not None and gen_i < geni_i and
                  not any(re.search(r"send> (STOP|BYIELD|BGEN)", l) for l in between),
                  {"GEN": gen_i, "GENI": geni_i, "between": [l for l in between if "send>" in l][:5]})
        data["solo_text_picture"] = {k: brief(v) for k, v in res.items()}
        data["caps"] = slot_caps(srv.elog.since(0))

    # V4: the bounded wait
    with Server(run, "pictures-wait5", 8, vision=True, server_env={"STRATA_VISION_SOLO_WAIT_S": "5"}) as srv:
        srv.throwaway()
        q1 = Req(srv.url, p.user(900, 321, "Juliet"), 1500, "Q1").start()
        q1.wait_tokens(3, 120)
        q2 = Req(srv.url, p.user(700, 322, "Kilo"), 1500, "Q2").start()
        q2.wait_tokens(10, 120)
        t0 = now()
        p4 = Req(srv.url, picture_message(p, 323, "Lima"), 64, "P4 (not streamed)", stream=False).start().wait(120)
        t4 = now() - t0
        t0 = now()
        p5 = Req(srv.url, picture_message(p, 324, "Mike"), 64, "P5 (streamed)").start().wait(120)
        t5 = now() - t0
        busy = q1.n < 1500 and not q1.done.is_set()
        run.check(st, "bounded wait, not streamed: 503 with Retry-After 5 after ~5 s",
                  p4.get("status") == 503 and str(p4.get("retry_after_header")) == "5" and 4.0 <= t4 <= 30.0,
                  {"status": p4.get("status"), "retry_after": p4.get("retry_after_header"), "s": round(t4, 1),
                   "error": p4.get("error"), "slots_still_busy": busy})
        ev = p5.get("error_event") or {}
        run.check(st, "bounded wait, streamed: the error event carries retry_after 5",
                  ev.get("retry_after") == 5 and ev.get("code") == "server_busy" and 4.0 <= t5 <= 30.0,
                  {"status": p5.get("status"), "event": ev, "s": round(t5, 1)})
        for q in (q1, q2):
            q.cancel_after = 0       # leave: the slots are BSTOPped at their next token
        q1.wait(120)
        q2.wait(120)
        data["bounded_wait"] = {"P4": brief(p4), "P5": brief(p5), "t4": round(t4, 1), "t5": round(t5, 1)}
    run.stage_result(st, data)


def run_clients(srv: Server, reqs: list[tuple], stagger: float = 0.0) -> tuple[dict, float, dict, dict]:
    """reqs: (label, messages, max_tokens) all at once (stagger s apart) -> (answers, wall, engine figures, memory)."""
    em, t0 = srv.elog.mark(), now()
    rs = []
    for lab, msg, n in reqs:
        rs.append(Req(srv.url, msg, n, lab).start())
        if stagger:
            time.sleep(stagger)
    res = {r.label: r.wait() for r in rs}
    t1 = now()
    return res, t1 - t0, engine_figures(srv.elog.since(em)), srv.mem_between(t0, t1)


def tput_row(name: str, n: int, res: dict, wall: float, fig: dict, mem: dict) -> dict:
    toks = sum(r.get("completion_tokens") or 0 for r in res.values())
    per = [round((r.get("completion_tokens") or 0) / max(1e-6, r["t_end"] - (r.get("t_first") or 0)), 1)
           for r in res.values()]
    row = {"server": name, "clients": n, "wall_s": round(wall, 2), "tokens": toks, "total_tok_s": round(toks / wall, 1),
           "per_stream_tok_s": per, "prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in res.values()),
           "cached_tokens": sum(r.get("cached_tokens") or 0 for r in res.values()),
           "batch_decode_tok_s": fig["batch_decode_tok_s"], "batch_ms": fig["batch_ms"],
           "solo_decode_tok_s": fig["solo_decode_tok_s"], "prompt_read_s": round(fig["prompt_read_ms"] / 1000, 2),
           "prompt_read_tokens": fig["prompt_read_tokens"],
           "windows": {s: {k: w[k] for k in ("n", "ms_median", "gpu_ms_median", "agg_tok_s", "max_pos")}
                       for s, w in fig["batch_windows"].items()},
           "errors": [brief(r) for r in res.values() if not ok_answer(r)], "mem": mem}
    say(f"  {name} {n} clients: {toks} tokens in {wall:.1f} s = {row['total_tok_s']} tok/s total; batch windows "
        f"{fig['batch_decode_tok_s']} tok/s ({fig['batch_ms'] / 1000:.1f} s), solo {fig['solo_decode_tok_s']} tok/s, "
        f"prompt reads {row['prompt_read_tokens']} tokens in {row['prompt_read_s']} s; windows " +
        ", ".join(f"S={s} {w['ms_median']} ms" for s, w in sorted(fig["batch_windows"].items(), key=lambda x: int(x[0]))))
    return row


def short_set(p: Prompts, n: int, base: int) -> list:
    return [(f"s{n}-{i}", p.user(300 + (900 * i) // max(1, n - 1) if n > 1 else 700, base + i, OPENERS[i % 25]), 256)
            for i in range(n)]


def stage_tputshort(run: Run) -> None:
    """throughput's short-context part alone (for A/B runs of the window time)."""
    stage_throughput(run, short_only=True)


def stage_throughput(run: Run, short_only: bool = False) -> None:
    st = "tputshort" if short_only else "throughput"
    p = run.prompts
    rows = []
    data = {"rows": rows, "engine_env": run.a.engine_env}
    b8_answers = {}
    with Server(run, "tput-b8" if not short_only else f"tputshort-{len(run.results['stages'])}", 8) as srv:
        srv.throwaway()
        em0 = srv.elog.mark()
        for n in (1, 2, 4, 8):
            res, wall, fig, mem = run_clients(srv, short_set(p, n, 1000 + 10 * n))
            rows.append({"context": "short", **tput_row("b8", n, res, wall, fig, mem)})
            b8_answers[n] = res
        allw = engine_figures(srv.elog.since(em0))["batch_windows"]
        data["caps_short"] = slot_caps(srv.elog.since(0))
    # the windows of each S over the short runs (positions under 1.5K), against spec 1.7
    data["short_window_ms"] = {int(s): w["ms_median"] for s, w in allw.items()}
    data["short_windows"] = allw
    for s, target in SPEC_WINDOW_MS.items():
        got = data["short_window_ms"].get(s)
        run.check(st, f"short contexts: the S={s} window within +10% of spec 1.7 ({target} ms -> {target * 1.1:.1f})",
                  got is not None and got <= target * 1.1, {"median_ms": got, "agg_tok_s": round(s * 1000 / got, 1) if got else None})
    if short_only:
        run.results["stages"][f"{st}-{len(run.results['stages'])}"] = data
        run.save()
        return

    # long contexts: the first 20K prompt (footprint after it), then ~32K contexts sharing a 31.5K system prompt
    system = p.fit(31500, lambda k, pad: [{"role": "system", "content": "Papa reference.\n\n" + p.text(4000, k) + pad}])
    sys_msg = system[0]
    with Server(run, "tput-long-b8", 8) as srv:
        srv.throwaway()
        caps = slot_caps(srv.elog.since(0))
        r20 = Req(srv.url, p.user(20000, 4001, "Quebec"), 16, "first-20K").start().wait()
        fp20 = srv.footprint()
        data["first_20k"] = {"answer": brief(r20), "footprint_gb": round(fp20 or 0, 2), "caps": caps}
        cap = (caps.get("anonymous") or {}).get("cap")
        run.check(st, "the footprint after the first 20K prompt stays under the cap init_slots printed",
                  ok_answer(r20) and fp20 is not None and cap is not None and fp20 <= cap,
                  {"footprint_gb": round(fp20 or 0, 2), "anonymous_cap_gb": cap,
                   "rule_sum_gb": (caps.get("anonymous") or {}).get("sum"),
                   "prompt_buffers_before": caps.get("prompt_buffers_before")})
        for n in (1, 2, 4, 8):
            reqs = [(f"l{n}-{i}", [sys_msg, {"role": "user", "content":
                                             f"{OPENERS[i]} question.\n\n{p.text(4100 + 10 * n + i, 300)}\n\nHow does "
                                             "this passage relate to the reference above? Answer in detail."}], 256)
                    for i in range(n)]
            res, wall, fig, mem = run_clients(srv, reqs)
            rows.append({"context": "long", **tput_row("b8", n, res, wall, fig, mem)})
            if n == 8:
                busy_fp = mem.get("footprint_gb_max")
                run.check(st, "the footprint at 8 busy slots (~32K contexts) stays under the cap init_slots printed",
                          busy_fp is not None and cap is not None and busy_fp <= cap and
                          "8" in fig["batch_windows"],
                          {"footprint_gb_max": busy_fp, "anonymous_cap_gb": cap,
                           "rule_sum_gb": (caps.get("anonymous") or {}).get("sum"),
                           "S8_windows": (fig["batch_windows"].get("8") or {}).get("n")})
    with Server(run, "tput-b0", 0) as srv:
        srv.throwaway()
        for n in (1, 8):
            res, wall, fig, mem = run_clients(srv, short_set(p, n, 1000 + 10 * n))
            rows.append({"context": "short", **tput_row("b0", n, res, wall, fig, mem)})
            eq = {k: run.same(v, b8_answers[n][k]) for k, v in res.items()}
            run.check(st, f"{n} short clients: the --batch 8 answers equal --batch 0's",
                      all(e["equal"] for e in eq.values()),
                      {k: v for k, v in eq.items() if not v["equal"]} or f"{len(eq)} of {len(eq)} equal")
    run.stage_result(st, data)


def tail_rate(long_r: dict, short_end: float) -> float | None:
    """The long request's tokens per second after the short one ended (its chunks after that moment)."""
    ts = [t for t in long_r.get("chunk_times") or [] if t > short_end]
    if len(ts) < 10:
        return None
    return round((len(ts) - 1) / (ts[-1] - ts[0]), 1)


def stage_soloagain(run: Run) -> None:
    st = "soloagain"
    p = run.prompts
    reps = [(p.user(900, 500 + k, OPENERS[k]), p.user(600, 520 + k, OPENERS[k + 10])) for k in range(run.a.sa_reps)]
    data = {}
    for val in ("1", "0"):
        out = []
        with Server(run, f"soloagain-{val}", 8, engine_env={"STRATA_METAL_SOLO_AGAIN": val}) as srv:
            srv.throwaway()
            for k, (lm, sm) in enumerate(reps):
                em, sm0 = srv.elog.mark(), srv.slog.mark()
                rl = Req(srv.url, lm, 1024, f"long{k}").start()
                time.sleep(0.2)
                rs = Req(srv.url, sm, 32, f"short{k}").start()
                s, l_ = rs.wait(), rl.wait()
                short_end = s["t_end"] + (s["t_start"] - l_["t_start"])
                fig = engine_figures(srv.elog.since(em))
                back = any("back to the solo path" in x for x in srv.slog.since(sm0))
                out.append({"tail_tok_s": tail_rate(l_, short_end), "long": brief(l_), "short": brief(s),
                            "went_solo": back, "solo_legs": [x for x in fig["legs"] if x["generated"] > 1],
                            "batch_decode_tok_s": fig["batch_decode_tok_s"], "text": l_.get("text")})
                say(f"  SOLO_AGAIN={val} rep {k}: tail {out[-1]['tail_tok_s']} tok/s, back to solo {back}, "
                    f"long {l_.get('completion_tokens')} tokens in {l_['t_end']:.1f} s")
        data[val] = out
    t1 = [x["tail_tok_s"] for x in data["1"] if x["tail_tok_s"]]
    t0 = [x["tail_tok_s"] for x in data["0"] if x["tail_tok_s"]]
    data["tail_mean"] = {"1": round(stats.mean(t1), 1) if t1 else None, "0": round(stats.mean(t0), 1) if t0 else None}
    data["default"] = "1" if t1 and t0 and stats.mean(t1) >= stats.mean(t0) else "0"
    run.check(st, "solo-again vs stay-in-slot measured (the faster one is the default)", bool(t1 and t0),
              {"tail_tok_s": data["tail_mean"], "default": data["default"],
               "went_solo_with_1": [x["went_solo"] for x in data["1"]], "went_solo_with_0": [x["went_solo"] for x in data["0"]]})
    run.check(st, "solo-again and stay-in-slot give the same long answers",
              all(a["text"] == b["text"] for a, b in zip(data["1"], data["0"])), None)
    for v in ("1", "0"):
        for x in data[v]:
            x.pop("text", None)
    run.stage_result(st, data)


def agent_system(p: Prompts) -> dict:
    """The agent stage's shared 2.6K-token system prompt."""
    return p.fit(2600, lambda k, pad: [{"role": "system", "content": "Romeo agent. You are a coding agent working "
                                        "in a repository. Read what the tools return and plan the next step.\n\n" +
                                        p.text(6000, k) + pad}])[0]


def agent_messages(p: Prompts, system: dict, client: int, turn: int, history: list) -> list:
    task = (f"{OPENERS[client]} task, step {turn + 1}. Below is the output of a tool call (a file of this repository). "
            "Read it, say what matters for the task, and what you would do next.")
    msg = {"role": "user", "content": f"{task}\n\n{p.text(7000 + 97 * client + turn, 1500)}"}
    return [system] + history + [msg]


def completed(r: dict) -> bool:
    """A request that ended normally: text, tool calls (the agent prompts draw some) or an empty greedy answer (the
    parity check says if it is right)."""
    return (r.get("status") == 200 and not r.get("exception") and not r.get("error_event") and not r.get("error")
            and r.get("finish") in ("stop", "length", "tool_calls"))


def conversation_refs(run: Run, stage: str, convs: list) -> dict:
    """convs: lists of (name, messages, max_tokens), each one conversation's turns in order.  Returns name -> ref, each
    conversation replayed alone on a --batch 0 server (a throwaway first, then its turns in order, one conversation after
    another).  A conversation with any turn missing from the refs file is replayed whole: a turn's answer depends on
    where its prompt read starts (the turn before it in the cache)."""
    keys: dict = {}
    todo = []
    for conv in convs:
        prev = ""
        for name, msgs, mt in conv:
            prev = keys[name] = run.ref_key(msgs, mt, False, "conversation:" + prev)
        if any(keys[name] not in run.refs for name, _, _ in conv):
            todo.append(conv)
    if todo:
        with Server(run, f"{stage}-alone", 0) as srv:
            srv.throwaway()
            for conv in todo:
                for name, msgs, mt in conv:
                    r = Req(srv.url, msgs, mt, name).start().wait()
                    if not completed(r):
                        raise RuntimeError(f"reference {name} failed: {brief(r)}")
                    run.refs[keys[name]] = {k: r.get(k) for k in ("text", "tool_calls", "completion_tokens",
                                                                   "prompt_tokens", "cached_tokens", "finish")}
                say(f"  alone: {conv[0][0].rsplit('t', 1)[0]} replayed ({len(conv)} turns)")
            run.save()
    return {name: run.refs[keys[name]] for conv in convs for name, _, _ in conv}


def stage_agent(run: Run) -> None:
    st = "agent"
    p = run.prompts
    system = agent_system(p)
    data = {}
    answers = {}
    sent: dict = {}
    for n in run.a.agent_n:
        name = f"agent-b{n}"
        with Server(run, name, n) as srv:
            srv.throwaway()
            em, t0 = srv.elog.mark(), now()
            res: dict = {}
            msgs_of: dict = {}

            def client(c):
                time.sleep(c * run.a.agent_stagger)
                hist = []
                for t in range(4):
                    msgs = agent_messages(p, system, c, t, hist)
                    msgs_of[(c, t)] = msgs
                    r = Req(srv.url, msgs, 300, f"c{c}t{t}").start().wait()
                    res[(c, t)] = r
                    if not completed(r):
                        return
                    hist = msgs[1:] + [{"role": "assistant", "content": r["text"]}]
            th = [threading.Thread(target=client, args=(c,), daemon=True) for c in range(8)]
            for x in th:
                x.start()
            for x in th:
                x.join(1500)
            wall = now() - t0
            fig = engine_figures(srv.elog.since(em))
            vals = list(res.values())
            prompt = sum(r.get("prompt_tokens") or 0 for r in vals)
            cached = sum(r.get("cached_tokens") or 0 for r in vals)
            toks = sum(r.get("completion_tokens") or 0 for r in vals)
            fails = [brief(r) for r in vals if not completed(r)]
            data[name] = {"wall_s": round(wall, 1), "requests": len(vals), "tokens": toks,
                          "finish": dict(collections.Counter(r.get("finish") for r in vals)),
                          "total_tok_s": round(toks / wall, 1), "prompt_tokens": prompt, "reused_tokens": cached,
                          "read_tokens": prompt - cached, "engine_prompt_read_s": round(fig["prompt_read_ms"] / 1000, 1),
                          "batch_decode_tok_s": fig["batch_decode_tok_s"], "batch_s": round(fig["batch_ms"] / 1000, 1),
                          "solo_decode_tok_s": fig["solo_decode_tok_s"], "failures": fails,
                          "ttft_s_median": round(stats.median(r.get("t_first") or 0 for r in vals), 2) if vals else None,
                          "windows": {s: {k: w[k] for k in ("n", "ms_median", "agg_tok_s")}
                                      for s, w in fig["batch_windows"].items()},
                          "mem": srv.mem_between(t0, now())}
            answers[n] = {f"c{c}t{t}": [r.get("text"), r.get("tool_calls")] for (c, t), r in res.items()}
            sent[n] = (dict(msgs_of), dict(res))
            say(f"  {name}: {len(vals)} requests, {toks} tokens in {wall:.1f} s = {toks / wall:.1f} tok/s; prompt "
                f"{prompt} tokens: {cached} reused, {prompt - cached} read ({fig['prompt_read_ms'] / 1000:.1f} s)")
            run.check(st, f"--batch {n}: all 32 turns completed (200, no error)", len(vals) == 32 and not fails,
                      fails[:3] or None)
    if len(answers) > 1:
        base = answers.get(0) or next(iter(answers.values()))
        data["same_answers_as_b0"] = {f"b{n}": sum(1 for k, v in a.items() if base.get(k) == v)
                                      for n, a in answers.items()}
    # every conversation as each server saw it, replayed alone on --batch 0 (its turns in order).  A turn's greedy
    # answer depends on where its prompt read started, even on --batch 0 alone: the reuse point (a turn checkpoint)
    # sets the read's chunk boundaries and so the rounding of what is read.  So a turn is compared when its read and
    # every earlier read of its conversation started at the same point under load as in the replay ("comparable"); the
    # others are counted (the --batch 0 load is the baseline: the same engine path with other reuse points).
    for n, (msgs_of, res) in sent.items():
        convs = [[(f"b{n}-c{c}t{t}", msgs_of[(c, t)], 300) for t in range(4) if (c, t) in res] for c in range(8)]
        refs = conversation_refs(run, st, [cv for cv in convs if cv])
        turns = {}
        for c in range(8):
            same_so_far = True
            for t in range(4):
                if (c, t) not in res:
                    continue
                ref, r = refs[f"b{n}-c{c}t{t}"], res[(c, t)]
                e = run.same(ref, r, allow_empty=True)
                reuse = [ref.get("cached_tokens"), r.get("cached_tokens")]
                same_so_far = same_so_far and reuse[0] == reuse[1]
                turns[f"c{c}t{t}"] = {"equal": e["equal"], "reuse_alone_load": reuse, "comparable": same_so_far,
                                      "tokens": e["tokens"], "finish": [ref.get("finish"), r.get("finish")],
                                      **({k: e[k] for k in ("parts_at_char", "ref_at", "got_at")} if not e["equal"] else {})}
        comp = {k: v for k, v in turns.items() if v["comparable"]}
        comp_bad = {k: v for k, v in comp.items() if not v["equal"]}
        other = {k: v for k, v in turns.items() if not v["comparable"]}
        summary = {"equal": sum(v["equal"] for v in turns.values()), "of": len(turns),
                   "comparable_equal": len(comp) - len(comp_bad), "comparable": len(comp),
                   "other_equal": sum(v["equal"] for v in other.values()), "other": len(other)}
        data[f"agent-b{n}"]["alone"] = {**summary, "turns": turns}
        say(f"  agent-b{n}: {summary['equal']} of {summary['of']} turns equal the conversation replayed alone on "
            f"--batch 0; comparable (same reuse points): {summary['comparable_equal']} of {summary['comparable']}; "
            f"the others: {summary['other_equal']} of {summary['other']}")
        who = f"--batch {n}" if n > 0 else "--batch 0 under load (the method's baseline)"
        run.check(st, f"{who}: every turn read from the same points as its replay alone on --batch 0 equals it "
                      "(at least 4 such turns)", len(turns) == 32 and len(comp) >= 4 and not comp_bad,
                  {"summary": summary, "differ": dict(list(comp_bad.items())[:3])})
    run.stage_result(st, data)


def stage_soak(run: Run, seconds: int) -> None:
    st = "soak"
    p = run.prompts
    lens = [50, 300, 900, 2100, 4100, 8208]
    plan = [2, 8, 1, 4, 8, 3, 6, 8, 2, 5]
    data = {"seconds": seconds}
    with Server(run, "soak-b8", 8) as srv:
        srv.throwaway()
        sm, em, t0 = srv.slog.mark(), srv.elog.mark(), now()
        done: list = []
        lock = threading.Lock()
        target = [plan[0]]
        stop_at = t0 + seconds

        def worker(w):
            rnd = random.Random(9000 + w)
            hist = None
            k = 0
            while now() < stop_at and not STOP.is_set():
                if w >= target[0]:
                    time.sleep(0.5)
                    continue
                k += 1
                if hist and rnd.random() < 0.2:
                    msgs = hist + [{"role": "user", "content": f"{OPENERS[w]} next.\n\n{p.text(rnd.randrange(10 ** 6), 400)}"
                                                               "\n\nAnd this?"}]
                else:
                    msgs = p.user(rnd.choice(lens), rnd.randrange(10 ** 6), OPENERS[(w * 3 + k) % 25])
                cancel = rnd.randrange(5, 60) if rnd.random() < 0.1 else None
                r = Req(srv.url, msgs, rnd.randrange(16, 384), f"w{w}-{k}", cancel_after=cancel).start().wait()
                with lock:
                    done.append(r)
                if ok_answer(r) and not r.get("cancelled"):
                    hist = msgs + [{"role": "assistant", "content": r["text"]}]
                    if p.count(hist) > 12000:
                        hist = None
        th = [threading.Thread(target=worker, args=(w,), daemon=True) for w in range(8)]
        for x in th:
            x.start()
        i = 0
        while now() < stop_at and not STOP.is_set():
            target[0] = plan[i % len(plan)]
            i += 1
            time.sleep(min(30, max(0.1, stop_at - now())))
        for x in th:
            x.join(600)
        t1 = now()
        sl, el = srv.slog.since(sm), srv.elog.since(em)
        bad = [brief(r) for r in done if not r.get("cancelled") and not ok_answer(r)]
        errs = [l for l in el + sl if re.search(r"(^|\s)ERR\b|Traceback|non-finite|failed", l) and
                "PCIe probe failed" not in l]
        mem = [m for m in srv.mem if t0 <= m[0] <= t1]
        first = [m[1] for m in mem if m[0] <= t0 + 60]
        last = [m[1] for m in mem if m[0] >= t1 - 60]
        caps = slot_caps(srv.elog.since(0))
        cap = (caps.get("anonymous") or {}).get("cap")
        data.update({"requests": len(done), "cancelled": sum(1 for r in done if r.get("cancelled")),
                     "tokens": sum(r.get("completion_tokens") or 0 for r in done), "failed": bad[:10],
                     "err_lines": errs[:10], "footprint_first_min_gb": round(max(first), 2) if first else None,
                     "footprint_last_min_gb": round(max(last), 2) if last else None,
                     "footprint_max_gb": round(max(m[1] for m in mem), 2) if mem else None, "caps": caps,
                     "engine": {k: v for k, v in engine_figures(el).items() if k != "legs"}})
        run.check(st, f"{seconds} s soak: every request answered (or cancelled by its client), no ERR lines",
                  not bad and not errs and len(done) > 0, {"requests": len(done), "failed": bad[:3], "err": errs[:3]})
        run.check(st, "soak: no footprint growth (the last minute's peak within 0.5 GB of the first's), under the cap",
                  bool(first and last) and max(last) <= max(first) + 0.5 and (cap is None or max(m[1] for m in mem) <= cap),
                  {k: data[k] for k in ("footprint_first_min_gb", "footprint_last_min_gb", "footprint_max_gb")})
    run.stage_result(st, data)


def stage_solospeed(run: Run) -> None:
    """Solo speed (spec 5.3 paths, last item): one request at a time on --batch 8 (no slot active) and on --batch 0,
    the same prompts, the servers interleaved: the engine's decode tok/s of each answer and the wall time."""
    st = "solospeed"
    p = run.prompts
    prompts = [p.user(n, 600 + i, OPENERS[i]) for i, n in enumerate((300, 900, 2100))]
    data = {"0": [], "8": []}
    texts: dict = {}
    for rep in range(run.a.solo_reps):
        for n in (0, 8):
            with Server(run, f"solo-b{n}-{rep}", n) as srv:
                srv.throwaway()
                for i, m in enumerate(prompts):
                    em = srv.elog.mark()
                    r = Req(srv.url, m, 256, f"solo{i}").start().wait()
                    legs = [x for x in engine_figures(srv.elog.since(em))["legs"] if x["generated"] > 1]
                    gen = sum(x["generated"] for x in legs)
                    ms = sum(x["gen_ms"] for x in legs)
                    data[str(n)].append({"prompt": i, "rep": rep, "decode_tok_s": round(gen * 1000 / ms, 2) if ms else None,
                                         "wall_s": round(r["t_end"], 2), "tokens": r.get("completion_tokens"),
                                         "legs": len(legs)})
                    texts.setdefault(i, set()).add(r.get("text"))
    mean = {k: round(stats.mean(x["decode_tok_s"] for x in v if x["decode_tok_s"]), 2) for k, v in data.items()}
    data["mean_decode_tok_s"] = mean
    data["ratio"] = round(mean["8"] / mean["0"], 4)
    run.check(st, "solo with --batch 8 (no slot active) within 2% of --batch 0, and the same answers",
              data["ratio"] >= 0.98 and all(len(v) == 1 for v in texts.values()),
              {"mean_decode_tok_s": mean, "ratio": data["ratio"], "same_answers": all(len(v) == 1 for v in texts.values())})
    run.stage_result(st, data)


def stage_drafts(run: Run) -> None:
    """The solo path's answer must not depend on its drafts (MTP verify windows that keep a prefix).  The agent stage's
    conversation 7 (two turns; the second reads from 4444 and its verify windows reject drafts across QSA block
    boundaries: E1 found the indexer-tail bug with it, fixed in 48858ef) on --batch 0 with MTP, against the same turns
    decoded in a --batch 8 slot (STRATA_METAL_SOLO_AGAIN=0, a companion decoding beside them: one-token rows, no
    drafts).  Both turns must read from the same points and give the same answers."""
    st = "drafts"
    p = run.prompts
    system = agent_system(p)
    t0m = agent_messages(p, system, 7, 0, [])
    data: dict = {}
    with Server(run, "drafts-b0", 0) as srv:
        srv.throwaway()
        em = srv.elog.mark()
        r0 = Req(srv.url, t0m, 300, "c7t0").start().wait()
        t1m = agent_messages(p, system, 7, 1, t0m[1:] + [{"role": "assistant", "content": r0.get("text") or ""}])
        r1 = Req(srv.url, t1m, 300, "c7t1").start().wait()
        f = engine_figures(srv.elog.since(em))
        data["b0"] = {"legs": f["legs"], "drafts": f["drafts"]}
    with Server(run, "drafts-b8", 8, engine_env={"STRATA_METAL_SOLO_AGAIN": "0"}) as srv:
        srv.throwaway()
        comp = Req(srv.url, p.user(3000, 4242, "Golf"), 1200, "companion").start()
        comp.wait_tokens(5, 120)
        em = srv.elog.mark()
        s0 = Req(srv.url, t0m, 300, "c7t0").start().wait()
        s1 = Req(srv.url, t1m, 300, "c7t1").start().wait()
        f = engine_figures(srv.elog.since(em))
        companion_on = not comp.done.is_set()
        rc = comp.wait()
        turn_prompts = {s0.get("prompt_tokens"), s1.get("prompt_tokens")}
        data["b8"] = {"batch_rows": f["batch_rows"], "companion_on": companion_on, "companion_tokens": rc.get("completion_tokens"),
                      "turn_solo_legs": [x for x in f["legs"] if x["generated"] > 1 and x["prompt"] in turn_prompts]}
    turns = {"c7t0": (r0, s0), "c7t1": (r1, s1)}
    data["turns"] = {k: {"cached": [a.get("cached_tokens"), b.get("cached_tokens")], **run.same(a, b)}
                     for k, (a, b) in turns.items()}
    run.check(st, "the --batch 8 turns decoded in slots (no solo leg of theirs; the companion decoded until they ended)",
              not data["b8"]["turn_solo_legs"] and companion_on and data["b8"]["batch_rows"] >= 600, data["b8"])
    run.check(st, "the --batch 0 turns (MTP drafts, some rejected) equal the same turns in a slot, read from the same "
              "points", all(completed(a) and completed(b) and v["equal"] and v["cached"][0] == v["cached"][1]
                            for (a, b), v in zip(turns.values(), data["turns"].values())),
              {"turns": data["turns"], "b0_drafts": data["b0"]["drafts"]})
    run.stage_result(st, data)


CC_ARGS = ["--conversation-cache-mib", "8192", "--conversation-cache-slots", "4"]
CC_CONVS = (11, 13)        # Lima, November: two conversations whose first content tokens differ
CC_TOKENS = 200
RX_CC_PARK = re.compile(r"conversation cache: parked (\d+) tokens in ([0-9.]+) ms; .*snapshot_bytes=(\d+) "
                        r"reused_kv_bytes=(\d+)")
RX_CC_RESTORE = re.compile(r"conversation cache: restored (\d+) tokens \((live|checkpoint)\) in ([0-9.]+) ms")
RX_CC_BAD = re.compile(r"conversation cache: (skipped|discard|allocation failed|skip parking \((?!\d+ tokens, below))"
                       r"|ERR |restoring slot \d+ failed")


def cc_messages(p: Prompts, conv: int, turn: int, history: list) -> list:
    """The convcache stage's conversation `conv`, turn `turn`: no system prompt, each turn a user message of ~1,500 new
    tokens that starts with the conversation's opener (so two conversations share only the chat header)."""
    msg = {"role": "user", "content": f"{OPENERS[conv]} file, part {turn + 1}. Below is the next part of a document: "
           "say what it adds to the parts before it, and what you would ask its author.\n\n"
           f"{p.text(8100 + 31 * conv + turn, 1500)}"}
    return history + [msg]


def cc_log(lines: list[str]) -> dict:
    """The conversation cache's lines in a span of the engine log: parks, restores, SNAPSHOT_VERIFY, failures."""
    parks = [{"tokens": int(m.group(1)), "ms": float(m.group(2)), "snapshot_bytes": int(m.group(3)),
              "reused_kv_bytes": int(m.group(4))} for m in map(RX_CC_PARK.search, lines) if m]
    restores = [{"tokens": int(m.group(1)), "from": m.group(2), "ms": float(m.group(3))}
                for m in map(RX_CC_RESTORE.search, lines) if m]
    return {"parked": parks, "restored": restores, "verify": sum("SNAPSHOT_VERIFY draft=" in ln for ln in lines),
            "bad": [ln for ln in lines if RX_CC_BAD.search(ln)][:10]}


def cc_variant(run: Run, name: str, args: list) -> dict:
    """One run of the convcache stage with engine arguments `args` added to every server (the cache's to the two that
    use it): the turns as each server saw them, compared with the same conversations replayed alone without the cache."""
    p = run.prompts
    tag = {c: OPENERS[c][0] for c in CC_CONVS}
    env = {"STRATA_SNAPSHOT_VERIFY": "1"}
    data: dict = {"args": args}
    sent: dict = {}         # phase -> {(conv, turn): [messages, result, solo legs of the request(, cache log)]}

    def note(got, c, t, m, r, legs=None, log=None):
        got[(c, t)] = [m, r, legs, log]
        if not completed(r):
            raise RuntimeError(f"{name}: {tag[c]}{t + 1} failed: {brief(r)}")
        return m + [{"role": "assistant", "content": r.get("text") or ""}]

    # 1. --batch 0 (the solo path, MTP), the cache on: A1 B1 A2 B2 A3 B3, one at a time.  Each start parks the
    # conversation the session holds and every turn after the first restores its own.
    with Server(run, f"{name}-solo", 0, engine_env=env, extra_args=args + CC_ARGS) as srv:
        srv.throwaway()
        em0 = srv.elog.mark()
        hist = {c: [] for c in CC_CONVS}
        got: dict = {}
        for t in range(3):
            for c in CC_CONVS:
                m = cc_messages(p, c, t, hist[c])
                em = srv.elog.mark()
                r = Req(srv.url, m, CC_TOKENS, f"{tag[c]}{t + 1}").start().wait()
                lines = srv.elog.since(em)
                hist[c] = note(got, c, t, m, r, [x for x in engine_figures(lines)["legs"] if x["generated"] > 1],
                               cc_log(lines))
        data["solo"] = {"log": cc_log(srv.elog.since(em0))}
        sent["solo"] = got

    # 2. --batch 8, the cache on: A1 and B1 alone (the solo path; B1's start parks A), a long companion (its start
    # parks B), then A2 + B2 together - each restored from the cache on sequence 0, read, and decoded in a slot beside
    # the companion - then A3 + B3 together (their slots hold their last turn: the slot cache, after a restore).
    with Server(run, f"{name}-b8", 8, engine_env=env, extra_args=args + CC_ARGS) as srv:
        srv.throwaway()
        em0 = srv.elog.mark()
        hist = {c: [] for c in CC_CONVS}
        got = {}
        for c in CC_CONVS:
            m = cc_messages(p, c, 0, [])
            hist[c] = note(got, c, 0, m, Req(srv.url, m, CC_TOKENS, f"{tag[c]}1").start().wait())
        comp = Req(srv.url, p.user(3000, 4242, "Golf"), 2400, "companion").start()
        comp.wait_tokens(5, 120)
        on, marks = [], {}
        for t in (1, 2):
            reqs = {}
            marks[t] = srv.elog.mark()
            for c in CC_CONVS:
                m = cc_messages(p, c, t, hist[c])
                reqs[c] = (m, Req(srv.url, m, CC_TOKENS, f"{tag[c]}{t + 1}").start())
                time.sleep(0.3)
            for c, (m, q) in reqs.items():
                hist[c] = note(got, c, t, m, q.wait())
            on.append(not comp.done.is_set())
        rc = comp.wait()
        lines = srv.elog.since(em0)
        legs = engine_figures(lines)["legs"]
        for v in got.values():
            v[2] = [x for x in legs if x["generated"] > 1 and x["prompt"] == v[1].get("prompt_tokens")]
        fig = engine_figures(srv.elog.since(marks[1]))
        data["b8"] = {"log": cc_log(lines), "turn2_log": cc_log(srv.elog.since(marks[1], marks[2])),
                      "companion_on_after": {"turn 2": on[0], "turn 3": on[1]},
                      "companion_tokens": rc.get("completion_tokens"), "batch_rows": fig["batch_rows"],
                      "batch_windows": {s: w["n"] for s, w in fig["batch_windows"].items()}}
        sent["b8"] = got

    # 3. each distinct conversation replayed alone on --batch 0 without the cache (a throwaway first, its turns in
    # order): the same turns computed fresh, from the reuse points the session itself gives them
    chains: dict = {}
    for got in sent.values():
        for c in CC_CONVS:
            chain = [got[(c, t)][0] for t in range(3)]
            chains.setdefault(json.dumps(chain[-1], sort_keys=True), chain)
    refs: dict = {}
    with Server(run, f"{name}-alone", 0, extra_args=args) as srv:
        srv.throwaway()
        for chain in chains.values():
            for t, m in enumerate(chain):
                em = srv.elog.mark()
                r = Req(srv.url, m, CC_TOKENS, f"alone{t + 1}").start().wait()
                if not completed(r):
                    raise RuntimeError(f"{name}: replay turn {t + 1} failed: {brief(r)}")
                refs[json.dumps(m, sort_keys=True)] = (r, [x for x in engine_figures(srv.elog.since(em))["legs"]
                                                           if x["generated"] > 1])
    data["replayed_conversations"] = len(chains)

    # a turn is comparable when it and every earlier turn of its conversation read from the same point as in the
    # replay (E1: the reuse point sets the read's chunk boundaries, so a read from elsewhere may round differently)
    for phase, got in sent.items():
        turns = {}
        for c in CC_CONVS:
            same_so_far = True
            for t in range(3):
                m, r, legs, log = got[(c, t)]
                ref, ref_legs = refs[json.dumps(m, sort_keys=True)]
                e = run.same(ref, r, allow_empty=True)
                reuse = [ref.get("cached_tokens"), r.get("cached_tokens")]
                same_so_far = same_so_far and reuse[0] == reuse[1]
                turns[f"{tag[c]}{t + 1}"] = {
                    "equal": e["equal"], "comparable": same_so_far, "reuse_fresh_cache": reuse,
                    "prompt_tokens": r.get("prompt_tokens"), "tokens": e["tokens"],
                    "finish": [ref.get("finish"), r.get("finish")],
                    "drafts_fresh_cache": [[x["drafts"] for x in ref_legs], [x["drafts"] for x in legs or []]],
                    "solo_legs": len(legs or []), "restored": (log or {}).get("restored"),
                    **({k: e[k] for k in ("parts_at_char", "ref_at", "got_at")} if not e["equal"] else {})}
        data[phase]["turns"] = turns
    return data


def stage_convcache(run: Run) -> None:
    """The conversation cache on Metal (#2502 CC, spec 3.11): a conversation parked when another one starts and
    restored for its next turn (its running state, checkpoints, the window's K/V and the draft layer's K/V) must answer
    as the same turn computed without the cache, solo with MTP and in batch slots.  Run it with the config LocalLane
    runs.  Two variants, each its three servers:
      lane    the config's arguments + CC_ARGS.  The draft policy (MTP or a prompt-lookup window) learns from the
              process's history and timings, and a verify window's accepted drafts past max_tokens stay in the session,
              so after a turn that ends at max_tokens the next one may read from its turn checkpoint instead of the
              live end: such a turn is not comparable (E1) and is counted, not judged.
      mtp     + --suffix-draft 0 (MTP drafts only: the drafts depend on the state alone), so every turn reads from the
              same point as its replay, and every turn's drafts (accepted of drafted) must equal the replay's - the
              draft layer's K/V restored with the conversation is its own.
    STRATA_SNAPSHOT_VERIFY=1 on the cache servers: each restore reads the draft layer's K/V back against the image."""
    st = "convcache"
    data = {"cache_args": CC_ARGS, "config_args": run.cfg["args"]}
    for name, args in (("lane", []), ("mtp", ["--suffix-draft", "0"])):
        d = data[name] = cc_variant(run, f"cc-{name}", args)
        run.stage_result(st, data)
        solo, b8, lg = d["solo"], d["b8"], d["solo"]["log"]
        later = {k: v for k, v in solo["turns"].items() if not k.endswith("1")}
        run.check(st, f"{name}: --batch 0: each turn after the first restored its conversation from the cache, at the "
                      "point the server reported (cached_tokens > 0); every switch parked; the draft K/V read back "
                      "equal; no failed park or restore",
                  all(v["restored"] and len(v["restored"]) == 1 and v["reuse_fresh_cache"][1] and
                      v["restored"][0]["tokens"] == v["reuse_fresh_cache"][1] for v in later.values()) and
                  len(lg["restored"]) == 4 and len(lg["parked"]) >= 5 and lg["verify"] == len(lg["restored"]) and
                  not lg["bad"],
                  {"restored": lg["restored"], "parked": lg["parked"], "verify": lg["verify"], "bad": lg["bad"],
                   "cached": {k: v["reuse_fresh_cache"] for k, v in solo["turns"].items()}})
        run.check(st, f"{name}: --batch 0: a park after a restore reused the K/V it had restored (reused_kv_bytes > 0)",
                  any(x["reused_kv_bytes"] > 0 for x in lg["parked"]), [x["reused_kv_bytes"] for x in lg["parked"]])
        t2 = {k: v for k, v in b8["turns"].items() if k.endswith("2")}
        run.check(st, f"{name}: --batch 8: the second turns (two conversations at once) restored from the cache at the "
                      "reported point and decoded in batch slots (no solo leg) beside the companion; no failed park or "
                      "restore",
                  sorted(x["tokens"] for x in b8["turn2_log"]["restored"]) ==
                  sorted(v["reuse_fresh_cache"][1] for v in t2.values()) and
                  all(v["reuse_fresh_cache"][1] and v["solo_legs"] == 0 for v in t2.values()) and
                  b8["companion_on_after"]["turn 2"] and not b8["log"]["bad"] and b8["batch_rows"] > 0,
                  {"restored": b8["turn2_log"]["restored"], "cached": {k: v["reuse_fresh_cache"] for k, v in t2.items()},
                   "solo_legs": {k: v["solo_legs"] for k, v in b8["turns"].items()},
                   **{k: b8[k] for k in ("companion_on_after", "companion_tokens", "batch_rows", "batch_windows")},
                   "bad": b8["log"]["bad"]})
        for phase, who in (("solo", "--batch 0 (MTP)"), ("b8", "--batch 8")):
            turns = d[phase]["turns"]
            comp = {k: v for k, v in turns.items() if v["comparable"]}
            restored_comp = [k for k in comp if not k.endswith("1")]
            summary = {k: {x: v[x] for x in ("equal", "comparable", "reuse_fresh_cache", "tokens", "finish")}
                       for k, v in turns.items()}
            if name == "mtp":
                run.check(st, f"{name}: {who} with the cache: every turn reads from the same point as the same turn "
                              "computed fresh (the conversation alone, no cache) and equals it",
                          len(comp) == len(turns) and all(v["equal"] for v in turns.values()), summary)
            else:
                run.check(st, f"{name}: {who} with the cache: every turn that reads from the same points as the same "
                              "turn computed fresh (the conversation alone, no cache) equals it; at least 2 of the "
                              "restored turns do",
                          all(v["equal"] for v in comp.values()) and len(restored_comp) >= 2,
                          {"comparable_restored": restored_comp, "turns": summary})
        if name == "mtp":
            run.check(st, f"{name}: --batch 0: every turn's MTP drafts (accepted of drafted) equal the fresh turn's: "
                          "the draft layer's K/V restored with a conversation is its own",
                      all(v["drafts_fresh_cache"][0] == v["drafts_fresh_cache"][1] and v["drafts_fresh_cache"][0]
                          for v in solo["turns"].values()),
                      {k: v["drafts_fresh_cache"] for k, v in solo["turns"].items()})
    run.stage_result(st, data)


# ---- B2: elastic slots (docs/METAL_ELASTIC_B_SPEC.md) ---------------------------------------------------------------

EL_VM_GB = 17.0          # the UTM VM: the simulated keep is raised by this much when it "starts"
EL_RETIRE = 4            # the idle slots the VM's arrival is to retire (the room before it is set for that)
EL_LONG_ASK = ("\n\nNow leave the text above aside and count from 1 to 1500, one number per line, each number followed by "
               "one word that rhymes with it.")
D1_KEYS = ("max", "present", "busy", "free", "waiting", "admitting")
EL_CACHE = ["--conversation-cache-mib", "4096", "--conversation-cache-slots", "16"]   # the night candidate's cache
RX_SLOTS = re.compile(r"\[batch-trace\] \d+ ([0-9.]+) SLOTS (.*)")


def slots_trace(lines: list[str], t0: float) -> list[dict]:
    """The server's trace of the engine's SLOTS lines (STRATA_BATCH_TRACE=1): t (s after t0) and the numbers."""
    out = []
    for x in lines:
        m = RX_SLOTS.search(x)
        if m:
            d = {k: int(v) for k, v in (kv.split("=", 1) for kv in m.group(2).split()) if v.lstrip("-").isdigit()}
            d["t"] = round(float(m.group(1)) - t0, 2)
            out.append(d)
    return out


def get_json(url: str, path: str, timeout: float = 3.0) -> dict:
    host, port = url.split("//", 1)[1].split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        c.request("GET", path)
        return json.loads(c.getresponse().read())
    finally:
        c.close()


class SimFile:
    """STRATA_METAL_SLOTS_SIM: written whole and renamed in (a new inode: the engine reads it at its next tick)."""

    def __init__(self, path: Path):
        self.path = path
        self.keep: float | None = None
        path.unlink(missing_ok=True)

    def _write(self, body: str) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(body)
        os.replace(tmp, self.path)

    def _keep_line(self) -> str:
        return f"keep_gb {self.keep:.3f}\n" if self.keep is not None else "keep_gb -1\n"

    def set_keep(self, gb: float | None) -> None:
        self.keep = gb
        self._write(self._keep_line())   # no event line: a keep change injects nothing (B5)
        say(f"  sim file: keep_gb {'%.2f' % gb if gb is not None else 'unset'}")

    def inject(self, level: int) -> float:
        """B5: one macOS memory-pressure event of this level (1 normal, 2 warn, 4 critical), through the source's own
        handler (the engine's injector reads the file on the source's queue every 100 ms).  The keep stays.  Returns
        the time of the write."""
        self._write(self._keep_line() + f"event {level}\n")
        t = now()
        say(f"  sim file: event {level} injected")
        return t


class HealthLog:
    """/health every 0.25 s on its own thread: (t, slots, conversation_cache)."""

    def __init__(self, srv: Server):
        self.srv, self.rows = srv, []
        self._stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self) -> None:
        while not self._stop.is_set() and not STOP.is_set():
            try:
                h = get_json(self.srv.url, "/health")
                self.rows.append((now(), h.get("slots") or {}, h.get("conversation_cache") or {}))
            except (OSError, ValueError, http.client.HTTPException):
                pass
            self._stop.wait(0.25)

    def last(self) -> dict:
        return self.rows[-1][1] if self.rows else {}

    def wait(self, cond, timeout: float) -> bool:
        end = now() + timeout
        while now() < end and not STOP.is_set():
            if cond(self.last()):
                return True
            time.sleep(0.1)
        return False

    def settle(self, key: str, start: int, quiet: float, timeout: float) -> int:
        """Wait until `key` rose above `start` and then stayed put for `quiet` s (at most `timeout` s): its last value."""
        end, seen, t_seen = now() + timeout, start, now()
        while now() < end and not STOP.is_set():
            v = self.last().get(key, start)
            if v != seen:
                seen, t_seen = v, now()
            elif seen > start and now() - t_seen >= quiet:
                break
            time.sleep(0.1)
        return seen

    def rises(self, key: str, t0: float, t1: float | None = None) -> list[float]:
        """The moments `key` went up between t0 and t1 (one per step)."""
        out, prev = [], None
        for t, sl, _ in self.rows:
            v = sl.get(key)
            if v is None:
                continue
            if prev is not None and v > prev and t >= t0 and (t1 is None or t <= t1):
                out += [round(t, 2)] * (v - prev)
            prev = v
        return out

    def max_of(self, key: str, t0: float, t1: float) -> int:
        return max((sl.get(key) or 0 for t, sl, _ in self.rows if t0 <= t <= t1), default=0)

    def stop(self) -> None:
        self._stop.set()
        self.th.join(5)


def room_gb(sl: dict) -> float | None:
    m = sl.get("room_mib")
    return None if m is None else m * 2 ** 20 / GB


def keep_default(run: "Run", phys: float) -> float:
    """The engine's keep when the sim file sets none: STRATA_METAL_KEEP_FREE_GB from the config's env (or this
    process's), else arena_keep's default max(7 GB, 15% of the RAM)."""
    e = (run.cfg.get("env") or {}).get("STRATA_METAL_KEEP_FREE_GB", os.environ.get("STRATA_METAL_KEEP_FREE_GB"))
    try:
        if e is not None and float(e) >= 0:
            return float(e)
    except ValueError:
        pass
    return max(7.0, 0.15 * phys)


def el_converge(srv: Server, sim: SimFile, target: float, k0: float, tries: int = 6) -> float | None:
    """The sim file's keep set so /health's room is `target` GB (within 0.4): the memory other programs took before the
    VM.  /health's room comes from the engine's SLOTS lines (one at each move of 256 MiB, at most one a second)."""
    keep = sim.keep if sim.keep is not None else k0
    room = None
    for _ in range(tries):
        time.sleep(1.6)
        room = room_gb(get_json(srv.url, "/health")["slots"])
        if room is None or abs(room - target) < 0.4:
            break
        keep = max(0.0, keep + room - target)
        sim.set_keep(keep)
    return room


def max_gap(r: dict) -> float:
    ts = r.get("chunk_times") or []
    return round(max((b - a for a, b in zip(ts, ts[1:])), default=0.0), 3)


def stage_elastic(run: Run) -> None:
    """B2 on the real weights: --batch 8 with STRATA_METAL_SLOTS_ELASTIC=1 and the sim file's keep (spec 7), against the
    same requests on a --batch 8 server without the switch (the references, temperature 0)."""
    st = "elastic"
    p = run.prompts
    per = seq_bytes(run.max_context) / GB
    phys = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GB
    k0 = keep_default(run, phys)   # the engine's keep: the config's, else arena_keep's default
    target = EL_VM_GB - (1.0 + (EL_RETIRE - 0.5) * per)       # the room before the VM: after it the deficit asks for 4
    A = [(f"a{i}", p.user(300 + 120 * i, 700 + i, OPENERS[i]), 256) for i in range(8)]
    L = [(f"l{i}", p.user(600, 720 + i, OPENERS[8 + i], EL_LONG_ASK), 2048) for i in range(3)]
    Q = [(f"q{i}", p.user(400, 730 + i, OPENERS[11 + i]), 256) for i in range(4)]
    B = [(f"b{i}", p.user(300 + 120 * i, 740 + i, OPENERS[15 + i]), 256) for i in range(8)]
    S = ("s0", p.user(900, 760, OPENERS[24], EL_LONG_ASK), 4096)   # about 40 s alone (MTP)
    common = {"STRATA_METAL_CC_YIELD": "1", "STRATA_METAL_SLOTS_IDLE_S": "3600"}   # pressure retires only
    senv = {"STRATA_PARALLEL_FIFO": "1"}
    data: dict = {"per_slot_gb": round(per, 3), "keep_default_gb": round(k0, 2), "room_target_gb": round(target, 2)}

    def schedule(srv: Server, hook=None) -> dict:
        """A (8 at once); L (3 long) with Q (4, 0.4 s apart) arriving while they run; B (8 at once); S alone.  hook(name,
        reqs) runs at each named point (the elastic run moves the keep there)."""
        hook = hook or (lambda *a: None)
        out = {}
        res, *_ = run_clients(srv, A, 0.1)
        out.update(res)
        hook("after-A", [])
        ls = [Req(srv.url, m, n, lab).start() for lab, m, n in L]
        for r in ls:
            r.wait_tokens(20, 120)
        hook("L-running", ls)
        qs = []
        for lab, m, n in Q:
            qs.append(Req(srv.url, m, n, lab).start())
            time.sleep(0.4)
        for r in ls + qs:
            out[r.label] = r.wait()
        hook("after-LQ", ls + qs)
        res, *_ = run_clients(srv, B, 0.1)
        out.update(res)
        hook("after-B", [])
        sr = Req(srv.url, S[1], S[2], S[0]).start()
        sr.wait_tokens(40, 120)
        hook("S-running", [sr])
        out[S[0]] = sr.wait()
        hook("after-S", [sr])
        return out

    # the references: the same schedule, the switch off, the same slot count
    with Server(run, "elastic-ref", 8, engine_env=common, server_env=senv, extra_args=EL_CACHE) as srv:
        srv.throwaway()
        t0 = now()
        refs = schedule(srv)
        data["ref_wall_s"] = round(now() - t0, 1)
    bad = {k: brief(v) for k, v in refs.items() if not ok_answer(v)}
    if bad:
        raise RuntimeError(f"elastic references failed: {bad}")

    sim = SimFile(run.out / "elastic-sim.txt")
    env = {**common, "STRATA_METAL_SLOTS_ELASTIC": "1", "STRATA_METAL_SLOTS_SIM": str(sim.path)}
    marks: dict = {}
    with Server(run, "elastic-on", 8, engine_env=env, server_env=senv, extra_args=EL_CACHE) as srv:
        hl = HealthLog(srv)
        try:
            srv.throwaway()
            srv.fill_slots(8)
            hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
            s0 = hl.last()
            run.check(st, "start: /health says elastic, 8 of 8 present, D1's keys kept, room and pressure shown",
                      s0.get("elastic") is True and s0.get("present") == 8 and s0.get("absent") == 0 and
                      all(k in s0 for k in D1_KEYS) and isinstance(s0.get("room_mib"), int) and "pressure" in s0, s0)

            def hook(name: str, reqs: list) -> None:
                t = now()
                if name == "after-A":   # the keep is set once the long answers run: the RAM term moves by tens of
                    marks["a_end"] = t  # GB between an idle engine and a busy one (its mapped experts' pages)
                elif name == "L-running":
                    while now() - marks["a_end"] < 6.5:   # the idle slots past RETIRE_MIN_IDLE_S (5 s)
                        time.sleep(0.1)
                    r00 = hl.last().get("retired", 0)
                    room = el_converge(srv, sim, target, k0)
                    time.sleep(1.2)
                    sl = hl.last()
                    marks["others"] = {"keep_gb": round(sim.keep or k0, 2), "room_gb": room, "health": sl}
                    run.check(st, f"memory taken with 3 answers running (keep {sim.keep or k0:.1f} GB): room {room} GB, "
                              "still positive - nothing retired, 8 present", room is not None and room > 0 and
                              sl.get("retired", 0) == r00 and sl.get("present") == 8,
                              {"room_gb": room, "target_gb": round(target, 2), "slots": sl})
                    r0, a0 = sl.get("retired", 0), sl.get("added", 0)
                    f0, em = srv.footprint(), srv.elog.mark()
                    t_vm = now()
                    sim.set_keep((sim.keep or k0) + EL_VM_GB)
                    hl.settle("retired", r0, 6.0, 35)
                    h = get_json(srv.url, "/health")
                    f1 = srv.footprint()
                    k = h["slots"].get("retired", r0) - r0
                    lines = srv.elog.since(em)
                    ret = [x for x in lines if re.search(r"strata batch: slot \d+ retired \(pressure", x)]
                    purged = [x for x in lines if "retired (" in x and "pages purged first" in x]
                    wd = next((i for i, x in enumerate(lines) if "budget withdrawn" in x), None)
                    r_first = next((i for i, x in enumerate(lines) if re.search(r"strata batch: slot \d+ retired", x)), None)
                    times = hl.rises("retired", t_vm)
                    sl = h["slots"]
                    running = [r.label for r in reqs if not r.done.is_set()]
                    marks["vm"] = {"room_before_gb": room, "keep_gb": round(sim.keep, 2), "retired": k,
                                   "retire_after_s": [round(x - t_vm, 2) for x in times],
                                   "footprint_gb": [round(f0 or 0, 2), round(f1 or 0, 2)],
                                   "returned_gb": round((f0 or 0) - (f1 or 0), 2), "health": h, "retire_lines": ret,
                                   "running_after": running}
                    marks["t_vm"], marks["a0"], marks["k"] = t_vm, a0, k
                    run.check(st, f"the VM ({EL_VM_GB:.0f} GB more keep) with 3 conversations running: idle slots retire "
                              "one a tick, purged, their memory returned; the running ones keep running",
                              1 <= k <= 5 and len(ret) == k and len(purged) == k and running == [r.label for r in reqs] and
                              (f0 or 0) - (f1 or 0) >= 0.8 * k * per,
                              {"retired": k, "expected": EL_RETIRE, "retire_after_s": marks["vm"]["retire_after_s"],
                               "returned_gb": marks["vm"]["returned_gb"], "per_slot_gb": round(per, 3),
                               "running_after": running, "purged_lines": len(purged)})
                    run.check(st, "the cache's unfilled budget withdrawn before the first retire",
                              wd is not None and r_first is not None and wd < r_first,
                              {"withdraw_line": lines[wd] if wd is not None else None,
                               "budget": h.get("conversation_cache")})
                    run.check(st, "/health: the live slots and room after the retires",
                              sl.get("present") == 8 - k and sl.get("absent") == k and sl.get("retired") == r0 + k and
                              sl.get("addable") == 0 and isinstance(sl.get("room_mib"), int) and
                              sl["room_mib"] * 2 ** 20 < (per + 1.0) * GB and
                              (h.get("conversation_cache") or {}).get("budget_mib", 1 << 30) <
                              (h.get("conversation_cache") or {}).get("configured_mib", 0), h)
                    marks["q_t0"] = now()
                elif name == "after-LQ":
                    q = [r for r in reqs if r.label.startswith("q")]
                    firsts = [(r.label, round(r.r["t_start"] + (r.r.get("t_first") or 1e9), 2)) for r in q]
                    order = [lab for lab, _ in sorted(firsts, key=lambda x: x[1])]
                    sl = hl.last()
                    waited = hl.max_of("admitting", marks["q_t0"], t)
                    marks["queue"] = {"first_token_at": firsts, "admitting_max": waited, "added": sl.get("added"),
                                      "statuses": [r.r.get("status") for r in q]}
                    run.check(st, "under the pressure the waiting requests queue in arrival order (FIFO), none refused, "
                              "no slot added", order == [r.label for r in q] and waited >= 2 and
                              all(r.r.get("status") == 200 for r in q) and sl.get("added") == marks["a0"],
                              marks["queue"])
                    marks["k_total"] = sl.get("absent", 0)   # absent now (a start below 8 had slots added by fill_slots)
                    marks["a_b"] = sl.get("added", 0)
                    marks["elog_b"] = os.path.getsize(srv.elog.path)
                    sim.set_keep(None)
                    ok = hl.wait(lambda s: (s.get("addable") or 0) >= 8 - (s.get("present") or 0) > 0, 10)
                    marks["lowered"] = {"health": hl.last(), "addable_back": ok}
                    marks["b_t0"] = now()
                elif name == "after-B":
                    sl = hl.last()
                    adds = [x for x in srv.elog.since(marks["elog_b"]) if re.search(r"strata batch: slot \d+ added at its", x)]
                    marks["back"] = {"health": sl, "add_lines": adds}
                    marks["b_end"] = now()
                    run.check(st, "the keep lowered: slots come back as requests are admitted (8 present again)",
                              marks["lowered"]["addable_back"] and sl.get("present") == 8 and
                              sl.get("added", 0) - marks["a_b"] == marks["k_total"] and len(adds) == marks["k_total"] and
                              room_gb(sl) is not None and room_gb(sl) > 0,
                              {"added": sl.get("added", 0) - marks["a_b"], "absent_before": marks["k_total"],
                               "add_lines": adds, "slots": sl})
                elif name == "S-running":
                    r00 = hl.last().get("retired", 0)
                    room = el_converge(srv, sim, target, k0, tries=4)
                    while now() - marks["b_end"] < 6.5:   # past RETIRE_MIN_IDLE_S
                        time.sleep(0.1)
                    sl = hl.last()
                    r0 = sl.get("retired", 0)
                    f0, em = srv.footprint(), srv.elog.mark()
                    t_vm = now()
                    sim.set_keep((sim.keep or k0) + EL_VM_GB)
                    hl.settle("retired", r0, 4.0, 25)
                    r1 = get_json(srv.url, "/health")["slots"].get("retired", r0)
                    f1 = srv.footprint()
                    lines = srv.elog.since(em)
                    marks["solo"] = {"room_before_gb": room, "keep_gb": round(sim.keep, 2), "retired": r1 - r0,
                                     "retired_while_set": r0 - r00,
                                     "t_vm": t_vm, "retire_at": hl.rises("retired", t_vm),
                                     "returned_gb": round((f0 or 0) - (f1 or 0), 2),
                                     "retire_lines": [x for x in lines if re.search(r"strata batch: slot \d+ retired", x)],
                                     "s_running_after": not reqs[0].done.is_set()}
                elif name == "after-S":
                    r = reqs[0].r
                    end = r["t_start"] + r["t_end"]
                    ms = marks["solo"]
                    k2 = ms["retired"]
                    site_d = [x for x in ms["retire_lines"] if "site d;" in x]
                    ms.update({"s_end": round(end, 2), "retire_before_end_s": [round(end - x, 2) for x in ms["retire_at"]],
                               "max_gap_s": max_gap(r), "completion_tokens": r.get("completion_tokens"),
                               "site_d_lines": len(site_d)})
                    run.check(st, "a long solo decode: the raised keep retires idle slots before its DONE (at the solo "
                              "round's tick), memory returned, no gap over 2 s in its tokens",
                              k2 >= 1 and ms["retired_while_set"] == 0 and ms["s_running_after"] and
                              all(x < end for x in ms["retire_at"]) and
                              len(site_d) == k2 and max_gap(r) < 2.0 and ms["returned_gb"] >= 0.8 * k2 * per,
                              {k: v for k, v in ms.items() if k != "retire_lines"})
                    sim.set_keep(None)

            t0 = now()
            got = schedule(srv, hook)
            data["on_wall_s"] = round(now() - t0, 1)
            gaps = {lab: max_gap(got[lab]) for lab in ("l0", "l1", "l2")}
            data["long_max_gap_s"] = gaps
            data["slots_trace"] = slots_trace(srv.slog.since(0), t0)
            data["health_rows"] = [[round(t - t0, 2), sl.get("present"), sl.get("retired"), sl.get("added"),
                                    sl.get("room_mib"), sl.get("admitting")] for t, sl, _ in hl.rows]
        finally:
            hl.stop()
    eq = {k: run.same(refs[k], v) for k, v in got.items()}
    run.check(st, f"every answer ({len(eq)}) equals the switch-off engine's at --batch 8 (temperature 0)",
              all(e["equal"] for e in eq.values()), {k: v for k, v in eq.items() if not v["equal"]} or f"{len(eq)} of {len(eq)} equal")
    data.update(marks)
    data["answers"] = {k: brief(v) for k, v in got.items()}
    data["refs"] = {k: brief(v) for k, v in refs.items()}
    run.stage_result(st, data)


def stage_elastic0(run: Run) -> None:
    """B2 review: elastic slots with none present and none addable (every idle slot retired under the sim file's keep:
    the 8-way fan-out under pressure).  Concurrent requests must not wait for a slot forever: each goes to the solo path
    in arrival order (no slot added, none admitting); with the keep lowered the slot path comes back (slots added at
    BGEN).  Every answer equals the same request alone on --batch 0 (temperature 0)."""
    st = "elastic0"
    p = run.prompts
    Z = [(f"z{i}", p.user(300 + 150 * i, 780 + i, OPENERS[i + 3]), 256) for i in range(5)]
    Y = [(f"y{i}", p.user(400 + 150 * i, 790 + i, OPENERS[i + 12]), 256) for i in range(3)]
    refs = run.ensure_refs(st, Z + Y)
    phys = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GB
    k0 = keep_default(run, phys)
    sim = SimFile(run.out / "elastic0-sim.txt")
    env = {"STRATA_METAL_CC_YIELD": "1", "STRATA_METAL_SLOTS_IDLE_S": "3600", "STRATA_METAL_SLOTS_ELASTIC": "1",
           "STRATA_METAL_SLOTS_SIM": str(sim.path)}
    data: dict = {}
    got: dict = {}
    with Server(run, "elastic0-on", 8, engine_env=env, server_env={"STRATA_PARALLEL_FIFO": "1"},
                extra_args=EL_CACHE) as srv:
        hl = HealthLog(srv)
        try:
            srv.throwaway()
            hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
            sim.set_keep(k0 + 400.0)            # far beyond the Mac: every idle slot retires, nothing may be added
            t_k = now()
            empty = hl.wait(lambda s: s.get("present") == 0 and s.get("addable") == 0, 45)
            sl = hl.last()
            data["empty"] = {"after_s": round(now() - t_k, 1), "slots": sl}
            run.check(st, "the keep beyond the Mac: every idle slot retired, none present, none addable",
                      empty and sl.get("present") == 0 and sl.get("absent") == 8 and sl.get("addable") == 0, data["empty"])
            if not empty:
                raise RuntimeError(f"the slots never all retired: {sl}")
            a0, t0, em = sl.get("added", 0), now(), srv.elog.mark()
            zs = []
            for lab, m, n in Z:
                zs.append(Req(srv.url, m, n, lab).start())
                time.sleep(0.3)
            for r in zs:
                got[r.label] = r.wait(150)
            t1 = now()
            done = [r.label for r in zs if r.done.is_set()]
            firsts = [(r.label, round(r.r["t_start"] + (r.r.get("t_first") or 1e9), 2)) for r in zs]
            order = [lab for lab, _ in sorted(firsts, key=lambda x: x[1])]
            sl = hl.last()
            data["solo"] = {"done": done, "first_token_at": firsts, "statuses": [r.r.get("status") for r in zs],
                            "present_max": hl.max_of("present", t0, t1), "admitting_max": hl.max_of("admitting", t0, t1),
                            "added": sl.get("added", 0) - a0, "wall_s": round(t1 - t0, 1),
                            "adds": [x for x in srv.elog.since(em) if re.search(r"slot \d+ added at its", x)]}
            run.check(st, "5 concurrent requests with no slot that can come: every one ends, on the solo path, in "
                      "arrival order; none refused, no slot added, none waiting for a slot",
                      done == [r.label for r in zs] and order == [r.label for r in zs] and
                      all(r.r.get("status") == 200 for r in zs) and data["solo"]["added"] == 0 and
                      data["solo"]["present_max"] == 0 and data["solo"]["admitting_max"] == 0 and not data["solo"]["adds"],
                      data["solo"])
            sim.set_keep(None)                  # the room back: the slot path comes back
            back = hl.wait(lambda s: (s.get("addable") or 0) >= 3, 15)
            a1, em = hl.last().get("added", 0), srv.elog.mark()
            res, *_ = run_clients(srv, Y, 0.1)
            got.update(res)
            sl = hl.last()
            data["back"] = {"addable_back": back, "added": sl.get("added", 0) - a1, "slots": sl,
                            "statuses": [res[k].get("status") for k in res],
                            "adds": [x for x in srv.elog.since(em) if re.search(r"slot \d+ added at its", x)]}
            run.check(st, "the keep lowered: 3 requests at once are admitted to slots added at their BGEN",
                      back and data["back"]["added"] >= 1 and len(data["back"]["adds"]) == data["back"]["added"] and
                      all(res[k].get("status") == 200 for k in res), data["back"])
        finally:
            hl.stop()
            data["health_rows"] = [[round(t - hl.rows[0][0], 2), s.get("present"), s.get("addable"), s.get("admitting"),
                                    s.get("waiting"), s.get("room_mib")] for t, s, _ in hl.rows] if hl.rows else []
    eq = {k: run.same(refs[k], v) for k, v in got.items()}
    run.check(st, f"every answer ({len(eq)}) equals the same request alone on --batch 0 (temperature 0)",
              len(eq) == len(Z) + len(Y) and all(e["equal"] for e in eq.values()),
              {k: v for k, v in eq.items() if not v["equal"]} or f"{len(eq)} of {len(eq)} equal")
    data["answers"] = {k: brief(v) for k, v in got.items()}
    run.stage_result(st, data)


RX_MOVED = re.compile(r"strata batch: slot (\d+)'s conversation \((\d+) tokens\) moved into sequence 0 in ([0-9.]+) ms "
                      r"\(the live one before it: (\d+) tokens, its park ([0-9.]+) ms")
RX_RETIRED = re.compile(r"strata batch: slot (\d+) retired \((\w+), site (\w); idle [0-9.]+ s, rank (\d): ([^)]*)\)")
RX_REUSED = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused")
RX_GAVE_BACK = re.compile(r"strata batch: slot (\d+) gave back (\d+) tokens of this conversation")


def two_turn_alone(run: Run, stage: str, convs: list, max_tokens: int) -> dict:
    """convs: (name, conv) pairs of cc_messages conversations.  Each one's two turns decoded alone on a --batch 0 server
    (turn 2's history holds turn 1's answer there), keyed as conversation_refs keys them.  Returns name + "t0"/"t1" ->
    ref, and name + "m1" -> turn 2's messages (the same for every server that replays it: built from the ref's answer)."""
    p = run.prompts

    def keys_for(conv):
        m0 = cc_messages(p, conv, 0, [])
        k0 = run.ref_key(m0, max_tokens, False, "conversation:")
        r0 = run.refs.get(k0)
        if r0 is None:
            return m0, k0, None, None
        m1 = cc_messages(p, conv, 1, m0 + [{"role": "assistant", "content": r0.get("text") or ""}])
        return m0, k0, m1, run.ref_key(m1, max_tokens, False, "conversation:" + k0)
    todo = [(name, conv) for name, conv in convs
            if (lambda k: k[3] is None or k[3] not in run.refs)(keys_for(conv))]
    if todo:
        with Server(run, f"{stage}-alone", 0) as srv:
            srv.throwaway()
            for name, conv in todo:
                m0, k0, _, _ = keys_for(conv)
                r0 = Req(srv.url, m0, max_tokens, name + "t0").start().wait()
                if not completed(r0):
                    raise RuntimeError(f"reference {name}t0 failed: {brief(r0)}")
                run.refs[k0] = {k: r0.get(k) for k in ("text", "tool_calls", "completion_tokens", "prompt_tokens",
                                                       "cached_tokens", "finish")}
                _, _, m1, k1 = keys_for(conv)
                r1 = Req(srv.url, m1, max_tokens, name + "t1").start().wait()
                if not completed(r1):
                    raise RuntimeError(f"reference {name}t1 failed: {brief(r1)}")
                run.refs[k1] = {k: r1.get(k) for k in ("text", "tool_calls", "completion_tokens", "prompt_tokens",
                                                       "cached_tokens", "finish")}
                say(f"  alone: {name} replayed (2 turns; turn 2 {r1.get('prompt_tokens')} prompt, "
                    f"{r1.get('cached_tokens')} cached)")
            run.save()
    out = {}
    for name, conv in convs:
        m0, k0, m1, k1 = keys_for(conv)
        out.update({name + "t0": run.refs[k0], name + "t1": run.refs[k1], name + "m0": m0, name + "m1": m1})
    return out


def stage_elastic3(run: Run) -> None:
    """B3 (docs/METAL_ELASTIC_B_SPEC.md 4.4, 13.3 part 4) on the real weights: two conversations (the convcache stage's
    Lima and November, about 1.5K tokens a turn) send their first turns at once on --batch 8 with
    STRATA_METAL_SLOTS_ELASTIC=1, so they decode in batch slots (one of them may end on the solo path: solo-again).
    The sim file's keep beyond the Mac then retires every idle slot, one a tick, the empty ones first; a slot whose
    conversation is held nowhere else (rank 3) has it moved into sequence 0 first, the live one before it parked.  Each
    second turn must then continue from its whole first turn: cached_tokens = the length moved, which is the first
    turn less its last token (a slot never reads its last sampled token).  The control is the same two turns on the
    same server settings with no retire: each second turn then continues from its slot by B2's slot_source path
    (copy_from_slot, the steps the move takes), from the same point, and the moved turn must equal it.  The turn's
    replay alone on --batch 0 reads from one token later (its live end has the last token), so it is not comparable
    (convcache's E1: a turn's answer depends on where its read starts): it is recorded, not judged.  The same on a
    server with STRATA_METAL_SLOTS_MOVE0=0 (B2: rank 3 retires as rank 4) shows what the move saves: there a second
    turn reads its prompt again."""
    st = "elastic3"
    mt = CC_TOKENS
    convs = [("c", CC_CONVS[0]), ("d", CC_CONVS[1])]
    refs = two_turn_alone(run, st, convs, mt)
    phys = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GB
    k0 = keep_default(run, phys)
    data: dict = {}

    def one(name: str, move: bool, retire: bool = True) -> dict:
        """retire False: the control - no keep raised, each second turn continues from its idle slot (slot_source)."""
        sim = SimFile(run.out / f"{name}-sim.txt")
        env = {"STRATA_METAL_CC_YIELD": "1", "STRATA_METAL_SLOTS_IDLE_S": "3600", "STRATA_METAL_SLOTS_ELASTIC": "1",
               "STRATA_METAL_SLOTS_SIM": str(sim.path), **({} if move else {"STRATA_METAL_SLOTS_MOVE0": "0"})}
        d: dict = {}
        with Server(run, name, 8, engine_env=env, server_env={"STRATA_PARALLEL_FIFO": "1"}, extra_args=EL_CACHE) as srv:
            hl = HealthLog(srv)
            try:
                srv.throwaway()
                hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
                em = srv.elog.mark()
                res, *_ = run_clients(srv, [(n + "t0", refs[n + "m0"], mt) for n, _ in convs], 0.1)
                d["turn1"] = {k: brief(v) for k, v in res.items()}
                d["turn1_same"] = {k: run.same(refs[k], v) for k, v in res.items()}
                srv.idle(20)
                d["present0"] = hl.last().get("present")
                if retire:
                    sim.set_keep(k0 + 400.0)    # far beyond the Mac: every idle slot retires
                    t_k = now()
                    empty = hl.wait(lambda s: s.get("present") == 0 and s.get("addable") == 0, 45)
                    time.sleep(0.5)             # (the last retire's line)
                    d["empty"] = {"after_s": round(now() - t_k, 1), "ok": empty, "slots": hl.last()}
                lines = srv.elog.since(em)
                d["moved"] = [{"slot": int(m.group(1)), "tokens": int(m.group(2)), "ms": float(m.group(3)),
                               "live_before": int(m.group(4)), "park_ms": float(m.group(5))}
                              for m in map(RX_MOVED.search, lines) if m]
                d["retired"] = [{"slot": int(m.group(1)), "why": m.group(2), "site": m.group(3), "rank": int(m.group(4)),
                                 "what": m.group(5)} for m in map(RX_RETIRED.search, lines) if m]
                em2 = srv.elog.mark()
                got = {}
                for n, _ in convs:              # one at a time: each alone on the solo path (solo-again)
                    got[n + "t1"] = Req(srv.url, refs[n + "m1"], mt, n + "t1").start().wait(150)
                lines2 = srv.elog.since(em2)
                d["turn2_got"] = got
                d["turn2"] = {k: brief(v) for k, v in got.items()}
                d["turn2_same"] = {k: run.same(refs[k], v) for k, v in got.items()}
                d["turn2_reads"] = [{"prompt": int(m.group(1)), "reused": int(m.group(2))}
                                    for m in map(RX_REUSED.search, lines2) if m]
                d["turn2_restores"] = [x for x in lines2 if "conversation cache: restored" in x]
                d["turn2_gave_back"] = [{"slot": int(m.group(1)), "tokens": int(m.group(2))}
                                        for m in map(RX_GAVE_BACK.search, lines2) if m]
                sim.set_keep(None)
            finally:
                hl.stop()
        return d

    on = one("elastic3-on", True)
    ctl = one("elastic3-slot", True, retire=False)
    got_on, got_ctl = on.pop("turn2_got"), ctl.pop("turn2_got")
    data["on"], data["slot"] = on, ctl
    full = {n: (refs[n + "t1"].get("cached_tokens") or 0) for n, _ in convs}
    t1_len = {n: (refs[n + "t0"].get("prompt_tokens") or 0) + (refs[n + "t0"].get("completion_tokens") or 0)
              for n, _ in convs}
    data["full"] = {"ref_cached": full, "turn1_prompt_plus_completion": t1_len}
    run.check(st, "turn 1 of both conversations equals its reference alone (decoded in batch slots)",
              all(v["equal"] for v in on["turn1_same"].values()), on["turn1_same"])
    rank3 = [r for r in on["retired"] if r["rank"] == 3]
    run.check(st, "the keep beyond the Mac: every idle slot retired; a slot holding a conversation held nowhere else "
              "(rank 3) had it moved into sequence 0 first",
              on["empty"]["ok"] and len(on["retired"]) == on["present0"] and len(rank3) >= 1 and len(on["moved"]) == len(rank3) and
              all("moved into sequence 0" in r["what"] for r in rank3) and
              {m["slot"] for m in on["moved"]} == {r["slot"] for r in rank3},
              {"moved": on["moved"], "retired": on["retired"], "empty": on["empty"]})
    moved_tokens = sorted(m["tokens"] for m in on["moved"])
    cached = {n: on["turn2"][n + "t1"].get("cached_tokens") for n, _ in convs}
    cached_ctl = {n: ctl["turn2"][n + "t1"].get("cached_tokens") for n, _ in convs}
    run.check(st, "each second turn continues from its whole first turn: cached_tokens = the length moved (the first "
              "turn less its last token), the point the control's second turn continues from its slot",
              all(cached[n] == t1_len[n] - 1 == cached_ctl[n] for n, _ in convs) and
              sorted(cached.values()) == moved_tokens,
              {"cached": cached, "control_cached": cached_ctl, "turn1_len": t1_len, "moved_tokens": moved_tokens,
               "reads": on["turn2_reads"], "restores": on["turn2_restores"]})
    run.check(st, "the control: turn 1 equals its reference alone, nothing retired, each second turn continued from "
              "its idle slot (slot_source: 'gave back' the whole conversation)",
              all(v["equal"] for v in ctl["turn1_same"].values()) and not ctl["retired"] and not ctl["moved"] and
              sorted(x["tokens"] for x in ctl["turn2_gave_back"]) == sorted(cached_ctl.values()),
              {"turn1_same": ctl["turn1_same"], "gave_back": ctl["turn2_gave_back"], "retired": ctl["retired"],
               "reads": ctl["turn2_reads"]})
    same_ctl = {n + "t1": run.same(got_ctl[n + "t1"], got_on[n + "t1"]) for n, _ in convs}
    data["vs_alone"] = {"moved": on["turn2_same"], "control": ctl["turn2_same"], "alone_cached": full,
                        "note": "the replay alone reads from one token later (not comparable, E1): recorded only"}
    run.check(st, "each moved second turn equals the same turn continued from its slot (the control, the same read "
              "point; temperature 0)", all(v["equal"] for v in same_ctl.values()),
              {"vs_control": same_ctl, "vs_alone": data["vs_alone"]})
    if run.left() > 150:
        off = one("elastic3-off", False)
        data["off"] = off
        cached_off = {n: off["turn2"][n + "t1"].get("cached_tokens") for n, _ in convs}
        run.check(st, "without the move (STRATA_METAL_SLOTS_MOVE0=0, B2): the rank-4 retire drops a conversation - its "
                  "second turn reads its prompt again (its answer against the replay alone is recorded: another read "
                  "point, E1)",
                  any(r["rank"] == 4 and "held only there" in r["what"] for r in off["retired"]) and not off["moved"] and
                  any((cached_off[n] or 0) < t1_len[n] - 64 for n, _ in convs),
                  {"cached": cached_off, "turn1_len": t1_len, "retired": off["retired"], "vs_alone": off["turn2_same"]})
        off.pop("turn2_got", None)
    run.stage_result(st, data)


RX_EVICTED = re.compile(r"strata batch: elastic: the conversation cache evicted (\d+) conversations, (\d+) MiB \(([^;]*); "
                        r"asked (\d+) MiB; held (\d+) -> (\d+) MiB, budget (\d+) -> (\d+) MiB, mapped (\d+) -> (\d+) MiB\): "
                        r"footprint ([0-9.]+) -> ([0-9.]+) GB, available ([0-9.-]+) -> ([0-9.-]+) GB")
RX_GROWN = re.compile(r"the conversation cache's budget grown back (\d+) -> (\d+) MiB")
RX_WITHDRAWN = re.compile(r"the conversation cache's budget withdrawn (\d+) -> (\d+) MiB")
EL4_CONVS = (11, 13, 15, 17, 19)   # Lima, November, Papa, Romeo, Tango: first content tokens differ
EL4_TOKENS = 64


def stage_elastic4(run: Run) -> None:
    """B4 (docs/METAL_ELASTIC_B_SPEC.md 5.3, 5.4, 6.2 step 2) on the real weights.  Two servers with the same settings
    and schedule, one with STRATA_METAL_CC_MMAP=1: --batch 8, STRATA_METAL_SLOTS_ELASTIC=1, the night candidate's cache
    (4096 MiB, 16) with its floor at 256 MiB (STRATA_METAL_CC_FLOOR_MIB) so that five short conversations fill it past
    the floor.  The five first turns go one at a time (each parks the one before it, about 250 MB each, mostly checkpoint
    state).  The sim file's keep beyond the Mac: the cache's unfilled budget is withdrawn, then (MMAP) parked ones are
    evicted down to the floor, oldest first, BEFORE any slot retires, and the footprint drops by what was evicted at
    once; every idle slot retires.  The keep lowered to 0: (MMAP) the budget grows back to 4096 MiB after CC_GROW_S of
    room and CC_GROW_QUIET_S after the last retire; without the switch it stays withdrawn.  Then three second turns one
    at a time: the newest parked conversation (restored from mmap'd memory), the last live one (parked, then restored)
    and the oldest (evicted with MMAP: it reads its prompt again; recorded, not judged - another read point, E1).
    Every first turn and the two restored second turns equal the control's (temperature 0, the same read points)."""
    st = "elastic4"
    p = run.prompts
    mt = EL4_TOKENS
    phys = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GB
    k0 = keep_default(run, phys)
    names = [f"c{i}" for i in range(len(EL4_CONVS))]
    m0 = {n: cc_messages(p, c, 0, []) for n, c in zip(names, EL4_CONVS)}
    m1: dict = {}
    data: dict = {}

    def one(name: str, mmap: bool) -> dict:
        sim = SimFile(run.out / f"{name}-sim.txt")
        env = {"STRATA_METAL_CC_YIELD": "1", "STRATA_METAL_SLOTS_IDLE_S": "3600", "STRATA_METAL_SLOTS_ELASTIC": "1",
               "STRATA_METAL_SLOTS_SIM": str(sim.path), "STRATA_METAL_CC_FLOOR_MIB": "256",
               **({"STRATA_METAL_CC_MMAP": "1"} if mmap else {})}
        d: dict = {}
        with Server(run, name, 8, engine_env=env, server_env={"STRATA_PARALLEL_FIFO": "1"}, extra_args=EL_CACHE) as srv:
            hl = HealthLog(srv)
            cc = lambda: hl.rows[-1][2] if hl.rows else {}
            try:
                srv.throwaway()
                hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
                em = srv.elog.mark()
                got0 = {}
                for n in names:                 # one at a time: each on the solo path, each parks the one before
                    got0[n] = Req(srv.url, m0[n], mt, n + "t0").start().wait(150)
                srv.idle(20)
                time.sleep(1.5)
                d["turn1_got"] = got0
                d["turn1"] = {k: brief(v) for k, v in got0.items()}
                d["present0"] = hl.last().get("present")
                d["cache0"] = dict(cc())
                sim.set_keep(k0 + 400.0)        # far beyond the Mac
                t_k = now()
                empty = hl.wait(lambda s: s.get("present") == 0 and s.get("addable") == 0, 45)
                time.sleep(1.5)
                d["empty"] = {"after_s": round(now() - t_k, 1), "ok": empty, "slots": hl.last(), "cache": dict(cc())}
                lines = srv.elog.since(em)
                d["evicted"] = [{"conversations": int(m.group(1)), "mib": int(m.group(2)), "why": m.group(3),
                                 "held": [int(m.group(5)), int(m.group(6))], "budget": [int(m.group(7)), int(m.group(8))],
                                 "mapped": [int(m.group(9)), int(m.group(10))],
                                 "footprint_gb": [float(m.group(11)), float(m.group(12))],
                                 "available_gb": [float(m.group(13)), float(m.group(14))], "line": i}
                                for i, m in enumerate(map(RX_EVICTED.search, lines)) if m]
                d["withdrawn"] = [{"from": int(m.group(1)), "to": int(m.group(2)), "line": i}
                                  for i, m in enumerate(map(RX_WITHDRAWN.search, lines)) if m]
                d["retired"] = [{"slot": int(m.group(1)), "why": m.group(2), "site": m.group(3), "rank": int(m.group(4)),
                                 "line": i} for i, m in enumerate(map(RX_RETIRED.search, lines)) if m]
                em2 = srv.elog.mark()
                sim.set_keep(0.0)               # the VM and every other program gone
                t_low = now()
                cfg = int(d["cache0"].get("configured_mib") or 4096)
                grow_wait = 10 + 30 + 20
                grown = hl.wait(lambda s: (cc().get("budget_mib") or 0) >= cfg, grow_wait if mmap else 50)
                d["grow"] = {"after_s": round(now() - t_low, 1), "ok": grown, "cache": dict(cc()),
                             "lines": [ln for ln in srv.elog.since(em2) if RX_GROWN.search(ln)]}
                em3 = srv.elog.mark()
                got1 = {}
                for n in (names[-2], names[-1], names[0]):   # the newest parked, the last live, the oldest
                    if n not in m1:
                        m1[n] = cc_messages(p, EL4_CONVS[names.index(n)], 1,
                                            m0[n] + [{"role": "assistant", "content": got0[n].get("text") or ""}])
                    got1[n] = Req(srv.url, m1[n], mt, n + "t1").start().wait(150)
                srv.idle(20)
                d["turn2_got"] = got1
                d["turn2"] = {k: brief(v) for k, v in got1.items()}
                d["cc"] = cc_log(srv.elog.since(em))
                d["cc_turn2"] = cc_log(srv.elog.since(em3))
                d["slots_end"] = hl.last()
                d["cache_end"] = dict(cc())
                sim.set_keep(None)
            finally:
                hl.stop()
        return d

    on = one("elastic4-on", True)
    off = one("elastic4-off", False)
    g1_on, g1_off = on.pop("turn1_got"), off.pop("turn1_got")
    g2_on, g2_off = on.pop("turn2_got"), off.pop("turn2_got")
    data["on"], data["off"] = on, off
    same1 = {n: run.same(g1_off[n], g1_on[n]) for n in names}
    run.check(st, "every first turn equals the control's (STRATA_METAL_CC_MMAP unset)", all(v["equal"] for v in same1.values()),
              same1)
    ev = on["evicted"]
    first_retire = min((r["line"] for r in on["retired"] if r["why"] == "pressure"), default=10 ** 9)
    freed = sum(e["mib"] for e in ev)
    drop_gb = sum(e["footprint_gb"][0] - e["footprint_gb"][1] for e in ev)
    run.check(st, "the keep beyond the Mac (MMAP): withdrawn, then parked conversations evicted down to the floor before "
              "the first retire, oldest first; the footprint drops by >= 90% of what was evicted, at once",
              bool(on["withdrawn"]) and bool(ev) and ev[0]["line"] < first_retire and
              sum(e["conversations"] for e in ev) >= 3 and ev[-1]["held"][1] <= 256 and
              drop_gb * 1e9 >= 0.9 * freed * 2 ** 20,
              {"withdrawn": on["withdrawn"], "evicted": ev, "freed_mib": freed, "footprint_drop_gb": round(drop_gb, 3),
               "first_retire_line": first_retire, "cache0": on["cache0"], "cache_empty": on["empty"]["cache"]})
    run.check(st, "every idle slot retired (MMAP and the control)",
              on["empty"]["ok"] and off["empty"]["ok"] and len(on["retired"]) == on["present0"] and
              len(off["retired"]) == off["present0"],
              {"on": on["retired"], "off": off["retired"]})
    run.check(st, "the control (no MMAP): nothing evicted, the budget withdrawn and not grown back",
              not off["evicted"] and bool(off["withdrawn"]) and not off["grow"]["ok"] and not off["grow"]["lines"],
              {"withdrawn": off["withdrawn"], "grow": off["grow"]})
    run.check(st, "the keep lowered (MMAP): the budget grows back to the size asked, after CC_GROW_S of room and "
              "CC_GROW_QUIET_S after the last retire",
              on["grow"]["ok"] and len(on["grow"]["lines"]) >= 1, on["grow"])
    restored = (names[-2], names[-1])
    same2 = {n: run.same(g2_off[n], g2_on[n]) for n in restored}
    cached = {n: [g2_on[n].get("cached_tokens"), g2_off[n].get("cached_tokens")] for n in names[-2:] + names[:1]}
    run.check(st, "the newest parked and the last live conversation: their second turns restored from the cache at the "
              "control's read point, and equal to the control's",
              all(cached[n][0] == cached[n][1] and (cached[n][0] or 0) > 1000 for n in restored) and
              all(v["equal"] for v in same2.values()),
              {"same": same2, "cached": cached, "restores_on": on["cc_turn2"]["restored"], "restores_off": off["cc_turn2"]["restored"]})
    data["evicted_turn2"] = {"cached": cached[names[0]], "same_as_control": run.same(g2_off[names[0]], g2_on[names[0]]),
                             "note": "evicted with MMAP: it reads its prompt again (another read point, E1): recorded only"}
    run.check(st, "no conversation cache failure line", not on["cc"]["bad"] and not off["cc"]["bad"],
              {"on": on["cc"]["bad"], "off": off["cc"]["bad"]})
    data["park_ms"] = {"on": [x["ms"] for x in on["cc"]["parked"]], "off": [x["ms"] for x in off["cc"]["parked"]]}
    data["restore_ms"] = {"on": [x["ms"] for x in on["cc"]["restored"]], "off": [x["ms"] for x in off["cc"]["restored"]]}
    run.stage_result(st, data)


RX_PEVENT = re.compile(r"strata batch: elastic: macOS memory-pressure event (\d+): level (\d); the tick ([0-9.]+) ms after it "
                       r"\(site (\w)\)")
B5_ENV = {"STRATA_METAL_CC_YIELD": "1", "STRATA_METAL_SLOTS_ELASTIC": "1", "STRATA_METAL_CC_MMAP": "1"}   # B2-B5 all in


def pevents(lines: list[str]) -> list[dict]:
    return [{"n": int(m.group(1)), "level": int(m.group(2)), "tick_ms": float(m.group(3)), "site": m.group(4)}
            for m in (RX_PEVENT.search(x) for x in lines) if m]


RX_RETIRED_IDLE = re.compile(r"strata batch: slot (\d+) retired \((\w+), site (\w); idle ([0-9.]+) s, rank (\d)")


def retires(lines: list[str]) -> list[dict]:
    return [{"slot": int(m.group(1)), "why": m.group(2), "site": m.group(3), "idle_s": float(m.group(4)), "rank": int(m.group(5))}
            for m in (RX_RETIRED_IDLE.search(x) for x in lines) if m]


def stage_elastic5(run: Run) -> None:
    """B5 on the real weights: macOS's memory-pressure events injected through the source's handler (the sim file's
    "event" lines, read on the source's private queue; never memory_pressure -S), with B2-B5 all in (--batch 8,
    STRATA_METAL_SLOTS_ELASTIC=1 STRATA_METAL_CC_YIELD=1 STRATA_METAL_CC_MMAP=1, FIFO).  An injected WARN with the engine
    idle (site b: the idle wait woken), and again with 3 long answers running (site a): the idle slots retire, one a
    tick, the running answers go on; an injected NORMAL: the level back, slots added again at the next admissions.
    Every answer equals the same request alone on --batch 0 (temperature 0)."""
    st = "elastic5"
    p = run.prompts
    per = seq_bytes(run.max_context) / GB
    A = [(f"e5a{i}", p.user(300 + 100 * i, 800 + i, OPENERS[i]), 192) for i in range(8)]
    L = [(f"e5l{i}", p.user(500, 820 + i, OPENERS[8 + i], EL_LONG_ASK), 1024) for i in range(3)]
    B = [(f"e5b{i}", p.user(300 + 100 * i, 840 + i, OPENERS[12 + i]), 192) for i in range(5)]
    refs = run.ensure_refs(st, A + L + B)
    sim = SimFile(run.out / "elastic5-sim.txt")
    env = {**B5_ENV, "STRATA_METAL_SLOTS_IDLE_S": "3600", "STRATA_METAL_SLOTS_SIM": str(sim.path)}
    data: dict = {"per_slot_gb": round(per, 3)}
    got: dict = {}
    with Server(run, "elastic5-on", 8, engine_env=env, server_env={"STRATA_PARALLEL_FIFO": "1"}, extra_args=EL_CACHE) as srv:
        hl = HealthLog(srv)
        try:
            srv.throwaway()
            srv.fill_slots(8)
            t_up = now()
            hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
            watched = [x for x in srv.elog.since(0) if "memory-pressure events watched" in x]
            s0 = hl.last()
            run.check(st, "start: the memory-pressure source registered (elastic only), 8 of 8 present, level normal",
                      len(watched) == 1 and s0.get("present") == 8 and s0.get("pressure") == "normal",
                      {"line": watched, "slots": s0})
            # (1) WARN with the engine idle: the idle wait is woken (site b), every idle slot retires, one a tick
            while now() - t_up < 6.5:   # the slots past RETIRE_MIN_IDLE_S
                time.sleep(0.1)
            r0, em = hl.last().get("retired", 0), srv.elog.mark()
            t_w = sim.inject(2)
            hl.settle("retired", r0, 3.0, 30)
            sl = hl.last()
            lines = srv.elog.since(em)
            ev, ret = pevents(lines), retires(lines)
            rise = hl.rises("retired", t_w)
            data["idle_warn"] = {"events": ev, "retired": ret, "retire_after_s": [round(x - t_w, 2) for x in rise],
                                 "slots": sl}
            run.check(st, "an injected WARN, the engine idle: the tick runs at once (site b, the idle wait woken), "
                      "every idle slot retires one a tick, none added; /health warn, addable 0",
                      len(ev) == 1 and ev[0]["level"] == 2 and ev[0]["site"] == "b" and ev[0]["tick_ms"] < 50 and
                      len(ret) == 8 and all(x["why"] == "pressure" for x in ret) and rise and rise[0] - t_w < 0.6 and
                      sl.get("present") == 0 and sl.get("addable") == 0 and sl.get("pressure") == "warn",
                      data["idle_warn"])
            em = srv.elog.mark()
            t_n = sim.inject(1)
            back = hl.wait(lambda s: s.get("pressure") == "normal" and (s.get("addable") or 0) >= 1, 5)
            t_b = now()
            ev = pevents(srv.elog.since(em))
            data["idle_normal"] = {"events": ev, "back_after_s": round(t_b - t_n, 2), "slots": hl.last()}
            run.check(st, "an injected NORMAL: the level back to normal and slots addable again within 1 s",
                      back and t_b - t_n < 1.0 and len(ev) == 1 and ev[0]["level"] == 1 and ev[0]["site"] == "b",
                      data["idle_normal"])
            # (2) the slots come back as requests are admitted
            a0, em = hl.last().get("added", 0), srv.elog.mark()
            res, *_ = run_clients(srv, A, 0.1)
            got.update(res)
            t_a = now()
            sl = hl.last()
            adds = [x for x in srv.elog.since(em) if re.search(r"strata batch: slot \d+ added at its", x)]
            data["back"] = {"added": sl.get("added", 0) - a0, "add_lines": len(adds), "slots": sl}
            run.check(st, "8 requests after the NORMAL: slots added at their admissions (one add line each)",
                      sl.get("added", 0) - a0 >= 6 and len(adds) == sl.get("added", 0) - a0 and
                      all(res[k].get("status") == 200 for k in res), data["back"])
            # (3) WARN with 3 long answers running (site a): the idle slots retire, the running ones go on
            ls = [Req(srv.url, m, n, lab).start() for lab, m, n in L]
            for r in ls:
                r.wait_tokens(20, 120)
            while now() - t_a < 6.5:
                time.sleep(0.1)
            sl = hl.last()
            r0, pres0, em = sl.get("retired", 0), sl.get("present", 0), srv.elog.mark()
            f0 = srv.footprint()
            t_w = sim.inject(2)
            hl.settle("retired", r0, 2.0, 30)
            f1 = srv.footprint()
            sl = hl.last()
            lines = srv.elog.since(em)
            ev, ret = pevents(lines), retires(lines)
            running = [r.label for r in ls if not r.done.is_set()]
            rise = hl.rises("retired", t_w)
            data["busy_warn"] = {"events": ev, "retired": ret, "retire_after_s": [round(x - t_w, 2) for x in rise],
                                 "present_before": pres0, "slots": sl, "running_after": running,
                                 "footprint_gb": [round(f0 or 0, 2), round(f1 or 0, 2)]}
            k = len(ret)
            run.check(st, "an injected WARN with 3 answers running: the tick at once (a window boundary), the idle slots "
                      "retire one a tick, the 3 go on; /health warn, addable 0",
                      len(ev) == 1 and ev[0]["level"] == 2 and ev[0]["tick_ms"] < 200 and k >= 4 and
                      all(x["why"] == "pressure" for x in ret) and running == [r.label for r in ls] and
                      sl.get("present") == pres0 - k and sl.get("addable") == 0 and sl.get("pressure") == "warn",
                      data["busy_warn"])
            em = srv.elog.mark()
            t_n = sim.inject(1)
            back = hl.wait(lambda s: s.get("pressure") == "normal" and (s.get("addable") or 0) >= k, 5)
            t_b = now()
            ev = pevents(srv.elog.since(em))
            a0 = hl.last().get("added", 0)
            bs = []
            for lab, m, n in B:
                bs.append(Req(srv.url, m, n, lab).start())
                time.sleep(0.2)
            for r in ls + bs:
                got[r.label] = r.wait()
            sl = hl.last()
            adds = [x for x in srv.elog.since(em) if re.search(r"strata batch: slot \d+ added at its", x)]
            gaps = {r.label: max_gap(r.r) for r in ls}
            data["busy_normal"] = {"events": ev, "back_after_s": round(t_b - t_n, 2), "added": sl.get("added", 0) - a0,
                                   "add_lines": len(adds), "slots": sl, "long_max_gap_s": gaps}
            run.check(st, "an injected NORMAL with the 3 still running: the level back within 1 s, the 5 next requests "
                      "admitted to slots added at their BGEN; the long answers' streams never stopped (gaps < 2 s)",
                      back and t_b - t_n < 1.0 and len(ev) == 1 and ev[0]["level"] == 1 and
                      sl.get("added", 0) - a0 >= 1 and len(adds) == sl.get("added", 0) - a0 and
                      all(g < 2.0 for g in gaps.values()) and all(got[r.label].get("status") == 200 for r in ls + bs),
                      data["busy_normal"])
            data["swap_pps"] = sorted({x.get("swap_pps") for x in slots_trace(srv.slog.since(0), 0) if "swap_pps" in x})
            data["events_total"] = max((x.get("events", 0) for x in slots_trace(srv.slog.since(0), 0)), default=0)
        finally:
            hl.stop()
            data["health_rows"] = [[round(t - hl.rows[0][0], 2), s.get("present"), s.get("addable"), s.get("pressure"),
                                    s.get("retired"), s.get("added")] for t, s, _ in hl.rows] if hl.rows else []
    eq = {k: run.same(refs[k], v) for k, v in got.items()}
    run.check(st, f"every answer ({len(eq)}) equals the same request alone on --batch 0 (temperature 0)",
              len(eq) == len(A) + len(L) + len(B) and all(e["equal"] for e in eq.values()),
              {k: v for k, v in eq.items() if not v["equal"]} or f"{len(eq)} of {len(eq)} equal")
    data["answers"] = {k: brief(v) for k, v in got.items()}
    run.stage_result(st, data)


def stage_elastic13(run: Run) -> None:
    """METAL_ELASTIC_B_SPEC.md 13.3 parts 5, 1, 2 and 6 on the real weights, with B2-B5 all in (STRATA_METAL_SLOTS_IDLE_S
    10).  5: no pressure, 10 s idle - the empty slots retire, the ones holding a conversation stay.  1: few fit (the
    sim file's keep leaves room for none more): 8 requests 0.25 s apart - present at most 3, addable 0, the rest wait in
    arrival order.  2: the keep lowered while they wait - slots added at the next admissions, none without one.  6:
    present 0 and addable 0 (the keep beyond the Mac), a long solo request running - a second waits, the first is not
    stopped (no gap over 2 s), no slot added.  Every answer equals the same request alone on --batch 0."""
    st = "elastic13"
    p = run.prompts
    per = seq_bytes(run.max_context) / GB
    phys = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GB
    k0 = keep_default(run, phys)
    C = [(f"e13c{i}", p.user(400 + 100 * i, 860 + i, OPENERS[i + 2]), 128) for i in range(3)]
    P = [(f"e13p{i}", p.user(300 + 80 * i, 870 + i, OPENERS[i + 6]), 160) for i in range(8)]
    S = [("e13s0", p.user(600, 880, OPENERS[16], EL_LONG_ASK), 768), ("e13s1", p.user(400, 881, OPENERS[17]), 128)]
    refs = run.ensure_refs(st, C + P + S)
    sim = SimFile(run.out / "elastic13-sim.txt")
    env = {**B5_ENV, "STRATA_METAL_SLOTS_IDLE_S": "10", "STRATA_METAL_SLOTS_SIM": str(sim.path)}
    data: dict = {"per_slot_gb": round(per, 3)}
    got: dict = {}
    with Server(run, "elastic13-on", 8, engine_env=env, server_env={"STRATA_PARALLEL_FIFO": "1"}, extra_args=EL_CACHE) as srv:
        hl = HealthLog(srv)
        try:
            srv.throwaway()
            hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
            # part 5: the idle retire
            em = srv.elog.mark()
            res, *_ = run_clients(srv, C, 0.05)
            got.update(res)
            t_c = now()
            hl.settle("retired", hl.last().get("retired", 0), 3.0, 30)
            lines = srv.elog.since(em)
            ret = retires(lines)
            rise = hl.rises("retired", t_c)
            sl = hl.last()
            k = sl.get("present", 0)
            data["part5"] = {"retired": ret, "retire_after_s": [round(x - t_c, 2) for x in rise], "slots": sl}
            run.check(st, "13.3 part 5: no pressure, 10 s idle - the empty slots retire (idle, rank 1 or 2, each idle >= "
                      "10 s), the ones holding a conversation stay",
                      len(ret) >= 4 and all(x["why"] == "idle" and x["rank"] <= 2 and x["idle_s"] >= 10.0 for x in ret) and
                      1 <= k <= 3 and k == 8 + sl.get("added", 0) - sl.get("retired", 0) and len(ret) == sl.get("retired", 0),
                      data["part5"])
            # part 1: few fit - the keep set so that no slot is addable and no deficit (room about -0.3 GB: a deficit
            # needs a drop of 0.7 GB more, an add a rise of 2.3 GB)
            room = el_converge(srv, sim, -0.3, k0)
            time.sleep(1.2)
            sl = hl.last()
            data["part1_set"] = {"room_gb": room, "keep_gb": round(sim.keep or k0, 2), "slots": sl}
            r0, a0, em = sl.get("retired", 0), sl.get("added", 0), srv.elog.mark()
            t0 = now()
            ps = []
            for lab, m, n in P:
                ps.append(Req(srv.url, m, n, lab).start())
                time.sleep(0.25)
            time.sleep(1.5)
            sl1 = hl.last()
            pres_max, add_max = hl.max_of("present", t0, now()), hl.max_of("addable", t0, now())
            data["part1"] = {"present_max": pres_max, "addable_max": add_max, "slots": sl1,
                             "added": sl1.get("added", 0) - a0, "retired": sl1.get("retired", 0) - r0}
            run.check(st, "13.3 part 1: few fit - 8 requests 0.25 s apart: present at most 3, addable 0, nothing added "
                      "or retired, the rest waiting", room is not None and pres_max <= 3 and add_max == 0 and
                      sl1.get("added", 0) == a0 and sl1.get("retired", 0) == r0 and (sl1.get("admitting") or 0) >= 1,
                      data["part1"])   # /health's "admitting": the requests waiting for a slot ("waiting": for the control lines)
            # part 2: the room returns while they wait
            t_l = now()
            sim.set_keep(None)
            for r in ps:
                got[r.label] = r.wait()
            t1 = now()
            sl = hl.last()
            adds = [x for x in srv.elog.since(em) if re.search(r"strata batch: slot \d+ added at its", x)]
            firsts = [(r.label, round(r.r["t_start"] + (r.r.get("t_first") or 1e9), 2)) for r in ps]
            order = [lab for lab, _ in sorted(firsts, key=lambda x: x[1])]
            rise = hl.rises("added", t_l, t1)
            data["part2"] = {"added": sl.get("added", 0) - a0, "add_lines": adds, "added_after_s": [round(x - t_l, 2) for x in rise],
                             "first_token_at": firsts, "statuses": [r.r.get("status") for r in ps], "slots": sl}
            run.check(st, "13.3 part 2: the keep lowered while they wait - slots added at the next admissions (an add "
                      "line, BGEN or BYIELD, for each), none before the keep came down; first tokens in arrival order",
                      sl.get("added", 0) - a0 >= 1 and len(adds) == sl.get("added", 0) - a0 and
                      sl.get("added", 0) - a0 <= 8 - k and order == [r.label for r in ps] and
                      all(r.r.get("status") == 200 for r in ps), data["part2"])
            # part 6: present 0 and addable 0; a long solo request; a second one waits, the first never stops
            time.sleep(6.0)   # past RETIRE_MIN_IDLE_S
            sim.set_keep(k0 + 400.0)
            empty = hl.wait(lambda s: s.get("present") == 0 and s.get("addable") == 0, 40)
            sl = hl.last()
            a0 = sl.get("added", 0)
            s0 = Req(srv.url, S[0][1], S[0][2], S[0][0]).start()
            s0.wait_tokens(20, 60)
            t_2 = now()
            s1 = Req(srv.url, S[1][1], S[1][2], S[1][0]).start()
            got[S[0][0]] = s0.wait()
            got[S[1][0]] = s1.wait()
            t_e = now()
            r0, r1 = s0.r, s1.r
            end0 = r0["t_start"] + r0["t_end"]
            first1 = r1["t_start"] + (r1.get("t_first") or 1e9)
            data["part6"] = {"empty": empty, "max_gap_s": max_gap(r0), "second_first_token_after_first_end_s": round(first1 - end0, 2),
                             "second_sent_after_s": round(t_2 - r0["t_start"], 2), "present_max": hl.max_of("present", t_2, t_e),
                             "added": hl.last().get("added", 0) - a0, "statuses": [r0.get("status"), r1.get("status")]}
            run.check(st, "13.3 part 6: present 0 and addable 0 - a long solo request runs, a second waits for it; the "
                      "first never stops (no gap over 2 s), no slot added",
                      empty and max_gap(r0) < 2.0 and first1 >= end0 - 0.05 and data["part6"]["present_max"] == 0 and
                      data["part6"]["added"] == 0 and r0.get("status") == 200 and r1.get("status") == 200, data["part6"])
            sim.set_keep(None)
        finally:
            hl.stop()
            data["health_rows"] = [[round(t - hl.rows[0][0], 2), s.get("present"), s.get("addable"), s.get("pressure"),
                                    s.get("waiting"), s.get("retired"), s.get("added"), s.get("room_mib")]
                                   for t, s, _ in hl.rows] if hl.rows else []
    eq = {k: run.same(refs[k], v) for k, v in got.items()}
    run.check(st, f"every answer ({len(eq)}) equals the same request alone on --batch 0 (temperature 0)",
              len(eq) == len(C) + len(P) + len(S) and all(e["equal"] for e in eq.values()),
              {k: v for k, v in eq.items() if not v["equal"]} or f"{len(eq)} of {len(eq)} equal")
    data["answers"] = {k: brief(v) for k, v in got.items()}
    run.stage_result(st, data)


RX_NOT_PARKED = re.compile(r"strata batch: elastic: slot (\d+)'s conversation not moved into sequence 0: the live one \((\d+) "
                           r"tokens, newer\) was not parked \(the park was skipped; the cache holds (-?\d+) of it\)")
RX_BASE = re.compile(r"strata metal: elastic: the reading's base .*: file-backed ([0-9.]+) GB, inactive \+ speculative "
                     r"([0-9.]+) GB")


def el8_run(run: Run, name: str, own: bool) -> dict:
    """elastic8's body (METAL_ELASTIC_B_SPEC.md 20.1): own False runs it with STRATA_METAL_SLOTS_OWN_FILE=0 (the
    reading as before the fix: arena_avail)."""
    p = run.prompts
    per = seq_bytes(run.max_context) / GB
    phys = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GB
    k0 = keep_default(run, phys)
    target = EL_VM_GB - (1.0 + (EL_RETIRE - 0.5) * per)       # elastic's: the VM's keep then asks for 4 retires
    W = [(f"e8w{i}", p.user(300 + 60 * i, 900 + i, OPENERS[i]), 192) for i in range(8)]
    A = [(f"e8a{i}", p.user(320 + 60 * i, 910 + i, OPENERS[8 + i]), 256) for i in range(8)]
    L = [(f"e8l{i}", p.user(500, 920 + i, OPENERS[16 + i], EL_LONG_ASK), 1536) for i in range(3)]
    sim = SimFile(run.out / f"{name}-sim.txt")
    env = {"STRATA_METAL_CC_YIELD": "1", "STRATA_METAL_SLOTS_IDLE_S": "3600", "STRATA_METAL_SLOTS_ELASTIC": "1",
           "STRATA_METAL_SLOTS_SIM": str(sim.path), **({} if own else {"STRATA_METAL_SLOTS_OWN_FILE": "0"})}
    d: dict = {"own_file": own, "per_slot_gb": round(per, 3), "room_target_gb": round(target, 2)}
    with Server(run, name, 8, engine_env=env, server_env={"STRATA_PARALLEL_FIFO": "1"}, extra_args=EL_CACHE) as srv:
        hl = HealthLog(srv)
        try:
            srv.throwaway()
            hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
            res, *_ = run_clients(srv, W, 0.05)   # the pack wired, then released once the wave is over
            d["warm_ok"] = all(ok_answer(v) for v in res.values())
            srv.idle(20)
            time.sleep(8.0)                       # Metal releases the pack's pages 1-6 s after the last command buffer
            room = el_converge(srv, sim, target, k0)
            time.sleep(1.5)
            s0 = hl.last()
            d["set"] = {"room_gb": room, "keep_gb": round(sim.keep or k0, 2), "slots": s0}
            r0, em, t0 = s0.get("retired", 0), srv.elog.mark(), now()
            res, wall, *_ = run_clients(srv, A, 0.05)
            t1 = now()
            d["wave_ok"] = all(ok_answer(v) for v in res.values())
            d["wave_s"] = round(wall, 1)
            rows = [(t, s) for t, s, _ in hl.rows if t0 <= t <= t1]
            rooms = [room_gb(s) for _, s in rows if room_gb(s) is not None]
            pres = sorted({str(s.get("pressure")) for _, s in rows})
            trace = [x for x in slots_trace(srv.slog.since(0), t0) if 0 <= x["t"] <= t1 - t0 + 0.5]
            lines = srv.elog.since(em)
            d["wave"] = {"rows": len(rows), "pressure": pres, "room_gb_min": round(min(rooms), 2) if rooms else None,
                         "room_gb_max": round(max(rooms), 2) if rooms else None,
                         "present_min": min((s.get("present", 0) for _, s in rows), default=None),
                         "retired": hl.last().get("retired", 0) - r0, "retire_lines": retires(lines),
                         "withdraw_lines": [x for x in lines if "budget withdrawn" in x],
                         "avail_mib": [x.get("avail_mib") for x in trace], "own_mib": [x.get("own_mib") for x in trace],
                         "busy": [x.get("busy") for x in trace], "deficit": [x.get("deficit") for x in trace]}
            srv.idle(20)
            time.sleep(8.0)
            time.sleep(1.6)                       # one more SLOTS line's time, idle with the pack released (the keep kept)
            s1 = hl.last()
            idle_trace = slots_trace(srv.slog.since(0), t0)
            d["after"] = {"room_gb": room_gb(s1), "slots": s1, "own_mib_max": max((x.get("own_mib") or 0 for x in idle_trace), default=0),
                          "bases": [{"file_gb": float(m.group(1)), "queue_gb": float(m.group(2))}
                                    for m in map(RX_BASE.search, srv.elog.since(0)) if m]}
            # the VM: the keep raised by 17 GB while 3 long answers run (elastic's), 5 slots idle
            ls = [Req(srv.url, m, n, lab).start() for lab, m, n in L]
            for r in ls:
                r.wait_tokens(20, 120)
            while now() - t1 < 6.5:              # the idle slots past RETIRE_MIN_IDLE_S
                time.sleep(0.1)
            sl = hl.last()
            r1, em2, t_vm = sl.get("retired", 0), srv.elog.mark(), now()
            sim.set_keep((sim.keep or k0) + EL_VM_GB)
            hl.settle("retired", r1, 6.0, 35)
            lines2 = srv.elog.since(em2)
            running = [r.label for r in ls if not r.done.is_set()]
            wd = next((i for i, x in enumerate(lines2) if "budget withdrawn" in x), None)
            rf = next((i for i, x in enumerate(lines2) if re.search(r"strata batch: slot \d+ retired", x)), None)
            d["vm"] = {"room_before_gb": room_gb(sl), "keep_gb": round(sim.keep, 2), "retired": hl.last().get("retired", 0) - r1,
                       "retire_after_s": [round(x - t_vm, 2) for x in hl.rises("retired", t_vm)], "running_after": running,
                       "withdraw_first": wd is not None and rf is not None and wd < rf, "retire_lines": retires(lines2)}
            sim.set_keep(None)
            got = {r.label: r.wait() for r in ls}
            d["long_ok"] = all(ok_answer(v) for v in got.values())
            d["long_max_gap_s"] = {k: max_gap(v) for k, v in got.items()}
            d["health_rows"] = [[round(t - t0, 2), s.get("present"), s.get("pressure"), s.get("retired"), s.get("room_mib")]
                                for t, s, _ in hl.rows]
        finally:
            hl.stop()
    return d


def stage_elastic8(run: Run) -> None:
    """METAL_ELASTIC_B_SPEC.md 20.1 on the real weights: the reading takes the wrapped pack's own pages out of the file
    cache.  An idle engine (the pack released onto the paging queues after a wave) has the sim file's keep set for
    elastic's room; then 8 requests at once: /health's pressure stays 'normal', nothing is retired, 8 stay present, and
    the room stays near the idle one (before the fix the requests' readings stood ~31 GB lower: a deficit, retires for
    nothing).  Then, with 3 long answers running, the keep raised by 17 GB (the VM) still withdraws the cache's budget
    and retires idle slots within seconds, the running answers untouched."""
    st = "elastic8"
    d = el8_run(run, "elastic8-on", True)
    w, vm = d["wave"], d["vm"]
    run.check(st, "the warm-up wave and the measured wave answered (8 + 8)", d["warm_ok"] and d["wave_ok"],
              {"warm_ok": d["warm_ok"], "wave_ok": d["wave_ok"]})
    run.check(st, "the keep set at an idle reading (the pack released): 8 requests at once - pressure 'normal' on every "
              "/health row, nothing retired or withdrawn, 8 present throughout, the room within 3 GB of the idle one",
              w["rows"] >= 8 and w["pressure"] == ["normal"] and w["retired"] == 0 and not w["retire_lines"] and
              not w["withdraw_lines"] and w["present_min"] == 8 and d["set"]["room_gb"] is not None and
              w["room_gb_min"] is not None and w["room_gb_min"] >= d["set"]["room_gb"] - 3.0 and
              all(x == 0 for x in w["deficit"]), {k: v for k, v in w.items() if k not in ("avail_mib", "own_mib", "busy")} |
              {"set": d["set"]})
    run.check(st, "idle after the wave: the engine's own pages taken out (own_mib above 30 GB on a SLOTS line or the "
              "room back within 3 GB of the setting), no retire",
              (d["after"]["own_mib_max"] > 30000 or (d["after"]["room_gb"] is not None and
                                                     abs(d["after"]["room_gb"] - d["set"]["room_gb"]) < 3.0)) and
              d["after"]["slots"].get("retired", 0) == d["set"]["slots"].get("retired", 0), d["after"])
    run.check(st, "the VM (17 GB more keep) with 3 answers running: the budget withdrawn first, then idle slots retire "
              "(1-5) within 5 s of the raise, the running answers untouched and answered (their gaps recorded)",
              1 <= vm["retired"] <= 5 and vm["withdraw_first"] and vm["retire_after_s"] and vm["retire_after_s"][0] <= 5.0 and
              len(vm["running_after"]) == 3 and d["long_ok"],
              {k: v for k, v in vm.items()} | {"long_max_gap_s": d["long_max_gap_s"]})
    run.stage_result(st, d)


def stage_elastic8off(run: Run) -> None:
    """elastic8 with STRATA_METAL_SLOTS_OWN_FILE=0 (the reading as before 20.1): recorded - its requests' readings are
    expected to fall below the idle setting by the pack's released pages (a deficit, retires)."""
    st = "elastic8off"
    d = el8_run(run, "elastic8-off", False)
    w = d["wave"]
    run.check(st, "the reading as before (OWN_FILE=0): the requests' readings fall far below the idle setting (pressure "
              "other than 'normal' or a retire)", w["pressure"] != ["normal"] or w["retired"] > 0,
              {k: v for k, v in w.items() if k not in ("avail_mib", "own_mib", "busy")} | {"set": d["set"]})
    run.stage_result(st, d)


def stage_elastic3s(run: Run) -> None:
    """METAL_ELASTIC_B_SPEC.md 20.2 on the real weights: the move into sequence 0 when the live conversation's park is
    skipped.  A cache of 64 MiB (a parked conversation does not fit: make_room fails, park_current skips and returns
    true); two first turns (November, Papa) run in batch slots, then Lima's first turn alone on the solo path (the live
    conversation, newer than both slots).  The keep beyond the Mac retires every idle slot; for the two holding a
    conversation the move's park of Lima is skipped, so the move must not go ahead (rank 4, "the move failed"), and
    Lima's second turn continues from sequence 0: cached_tokens and the answer equal its replay alone (elastic3's
    references).  Before the fix the move copied over Lima (its second turn read its prompt again)."""
    st = "elastic3s"
    mt = CC_TOKENS
    refs = two_turn_alone(run, st, [("c", CC_CONVS[0])], mt)
    p = run.prompts
    slots_m = [(f"s{c}t0", cc_messages(p, c, 0, []), mt) for c in (13, 15)]
    phys = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / GB
    k0 = keep_default(run, phys)
    sim = SimFile(run.out / "elastic3s-sim.txt")
    env = {"STRATA_METAL_CC_YIELD": "1", "STRATA_METAL_SLOTS_IDLE_S": "3600", "STRATA_METAL_SLOTS_ELASTIC": "1",
           "STRATA_METAL_SLOTS_SIM": str(sim.path)}
    d: dict = {}
    with Server(run, "elastic3s-on", 8, engine_env=env, server_env={"STRATA_PARALLEL_FIFO": "1"},
                extra_args=["--conversation-cache-mib", "64", "--conversation-cache-slots", "16"]) as srv:
        hl = HealthLog(srv)
        try:
            srv.throwaway()
            hl.wait(lambda s: s.get("elastic") is True and s.get("room_mib") is not None, 15)
            em = srv.elog.mark()
            res, *_ = run_clients(srv, slots_m, 0.1)
            d["slots_turn1"] = {k: brief(v) for k, v in res.items()}
            srv.idle(20)
            y0 = Req(srv.url, refs["cm0"], mt, "ct0").start().wait(150)   # Lima alone: the live conversation, newest
            d["y_turn1"] = brief(y0)
            d["y_turn1_same"] = run.same(refs["ct0"], y0)
            srv.idle(20)
            time.sleep(6.0)                       # past RETIRE_MIN_IDLE_S
            d["present0"] = hl.last().get("present")
            sim.set_keep(k0 + 400.0)              # far beyond the Mac: every idle slot retires
            t_k = now()
            empty = hl.wait(lambda s: s.get("present") == 0 and s.get("addable") == 0, 45)
            time.sleep(0.5)
            d["empty"] = {"after_s": round(now() - t_k, 1), "ok": empty, "slots": hl.last()}
            lines = srv.elog.since(em)
            d["moved"] = [{"slot": int(m.group(1)), "tokens": int(m.group(2))} for m in map(RX_MOVED.search, lines) if m]
            d["not_parked"] = [{"slot": int(m.group(1)), "live_tokens": int(m.group(2)), "cached": int(m.group(3))}
                               for m in map(RX_NOT_PARKED.search, lines) if m]
            d["retired"] = [{"slot": int(m.group(1)), "why": m.group(2), "site": m.group(3), "rank": int(m.group(4)),
                             "what": m.group(5)} for m in map(RX_RETIRED.search, lines) if m]
            d["skips"] = [x for x in lines if "skip parking" in x][:8]
            em2 = srv.elog.mark()
            y1 = Req(srv.url, refs["cm1"], mt, "ct1").start().wait(150)
            lines2 = srv.elog.since(em2)
            d["y_turn2"] = brief(y1)
            d["y_turn2_same"] = run.same(refs["ct1"], y1)
            d["y_turn2_reads"] = [{"prompt": int(m.group(1)), "reused": int(m.group(2))} for m in map(RX_REUSED.search, lines2) if m]
            sim.set_keep(None)
        finally:
            hl.stop()
    ref_cached = refs["ct1"].get("cached_tokens") or 0
    got_cached = (d["y_turn2"] or {}).get("cached_tokens") or 0
    d["ref_cached"] = ref_cached
    run.check(st, "Lima's first turn alone (the live conversation) equals its reference", d["y_turn1_same"]["equal"],
              d["y_turn1_same"])
    run.check(st, "the keep beyond the Mac: every idle slot retired; the two holding a conversation had the move refused "
              "(the live one's park skipped: a 'not parked' line each), retired as rank 4 'the move failed', nothing moved",
              d["empty"]["ok"] and len(d["retired"]) == d["present0"] and not d["moved"] and len(d["not_parked"]) >= 1 and
              all(x["cached"] < x["live_tokens"] - 1 for x in d["not_parked"]) and
              {x["slot"] for x in d["not_parked"]} == {r["slot"] for r in d["retired"] if r["rank"] == 3} and
              all("the move failed" in r["what"] or r["rank"] != 3 for r in d["retired"]),
              {"moved": d["moved"], "not_parked": d["not_parked"], "retired": d["retired"], "skips": d["skips"],
               "empty": d["empty"]})
    run.check(st, "Lima's second turn continues from sequence 0: cached_tokens and the answer equal its replay alone",
              got_cached == ref_cached and ref_cached > 1000 and d["y_turn2_same"]["equal"],
              {"cached": got_cached, "ref_cached": ref_cached, "same": d["y_turn2_same"], "reads": d["y_turn2_reads"]})
    run.stage_result(st, d)


STAGES = {"parity": stage_parity, "paths": stage_paths, "pictures": stage_pictures, "throughput": stage_throughput,
          "soloagain": stage_soloagain, "agent": stage_agent, "solospeed": stage_solospeed, "tputshort": stage_tputshort,
          "drafts": stage_drafts, "convcache": stage_convcache, "elastic": stage_elastic, "elastic0": stage_elastic0,
          "elastic3": stage_elastic3, "elastic4": stage_elastic4, "elastic5": stage_elastic5,
          "elastic13": stage_elastic13, "elastic8": stage_elastic8, "elastic8off": stage_elastic8off,
          "elastic3s": stage_elastic3s}
NEED_S = {"parity": 600, "paths": 420, "pictures": 480, "throughput": 600, "soloagain": 300, "agent": 1200,
          "solospeed": 240, "tputshort": 90, "drafts": 120, "convcache": 600, "elastic": 360, "elastic0": 200,
          "elastic3": 300, "elastic4": 420, "elastic5": 300, "elastic13": 240, "elastic8": 200,
          "elastic8off": 150, "elastic3s": 150}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stages", nargs="+", help="parity paths pictures throughput soloagain agent solospeed drafts convcache elastic elastic0 elastic3 elastic4 elastic5 elastic13 elastic8 elastic8off elastic3s soak[:SECONDS]")
    ap.add_argument("--config", default=str(ROOT / "strata-q2_0.json"))
    ap.add_argument("--exe", default=str(ROOT / "build-metal/strata"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", default="", help="the reference answers' file (default OUT/refs.json)")
    ap.add_argument("--ports", default="8040-8049")
    ap.add_argument("--live-port", type=int, default=8004, help="the live engine's port: refuse to run while it listens")
    ap.add_argument("--deadline", type=float, default=1500, help="seconds for this whole run")
    ap.add_argument("--anon-gb", type=float, default=16.0, help="the engine's own anonymous memory (GiB) the check counts")
    ap.add_argument("--parity-n", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--agent-n", type=int, nargs="+", default=[8, 4, 0])
    ap.add_argument("--agent-stagger", type=float, default=2.0)
    ap.add_argument("--sa-reps", type=int, default=2)
    ap.add_argument("--solo-reps", type=int, default=2)
    ap.add_argument("--engine-env", action="append", default=[], metavar="K=V", help="an engine setting for every server")
    a = ap.parse_args()
    run = Run(a)

    def on_signal(sig, frame):
        STOP.set()
        raise SystemExit(f"signal {sig}: stopping")
    for s in (signal.SIGALRM, signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, on_signal)
    try:
        for stage in a.stages:
            name, _, arg = stage.partition(":")
            need = int(arg or 300) + 120 if name == "soak" else NEED_S.get(name, 300)
            if run.left() < need:
                run.check(name, "run", False, f"skipped: {run.left():.0f} s left of the deadline, {need} s needed")
                continue
            say(f"== {stage} ({run.left():.0f} s left)")
            t0 = now()
            try:
                if name == "soak":
                    stage_soak(run, int(arg or 300))
                else:
                    STAGES[name](run)
            except (RuntimeError, OSError, ValueError, KeyError) as e:
                import traceback
                traceback.print_exc()
                run.check(name, "run", False, f"{type(e).__name__}: {e}")
            say(f"== {stage} done in {now() - t0:.0f} s")
    finally:
        for srv in list(Server.LIVE):
            srv.stop()
        run.save()
    checks = [c for c in run.results["checks"]]
    failed = [c for c in checks if not c["ok"]]
    say(f"{len(checks) - len(failed)} of {len(checks)} checks passed; results in {run.out / 'results.json'}")
    for c in failed:
        say(f"  FAIL {c['stage']}: {c['name']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
