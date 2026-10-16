"""D1 (docs/METAL_ELASTIC_SPEC.md): STRATA_PARALLEL_FIFO=1 - the requests waiting for the control lines or a batch slot
go in arrival order - and /health shows the slots (max, present, busy, free, waiting, admitting) and the conversation
cache's budget.  The fake engine of test_parallel.py (GEN / BGEN / BT / BDONE / BADM) behind the real StrataEngine
and Service, no GPU."""
import json
import os
import threading
import time
import unittest
import urllib.request
from unittest import mock

from serve import test_parallel as tp   # (the module, not the class: its tests are not collected again here)

LONG = list(b"LONGREPLY")


def text(k: int) -> str:
    """Request k's prompt: 200 more characters than k-1's, so the fake engine's GEN/BGEN lines (prompt length) name
    it; the first two decode long (LONGREPLY: 55 tokens), the rest short (10)."""
    return f"R{k} " + "x" * (200 * k) + (" LONGREPLY" if k < 2 else "")


class Fifo(unittest.TestCase):
    PS = tp.ParallelService
    start, tearDown, chat, get = PS.start, PS.tearDown, PS.chat, PS.get

    def admissions(self) -> list[int]:
        """The requests in the order the engine first saw them (a GEN or a BGEN line; a request moved from the solo
        path to a slot is named once), from the prompt lengths: request k's is the first one's + 200 k (a moved
        request's BGEN adds at most its 55 generated tokens)."""
        rows = [x.split() for x in self.log.read_text().splitlines() if x.startswith(("GEN ", "BGEN "))]
        n0 = int(rows[0][2])
        order = []
        for r in rows:
            k = (int(r[2]) - n0 + 100) // 200
            if k not in order:
                order.append(k)
        return order

    def wave(self, n: int, stagger: float = 0.05, watch=None) -> dict:
        out, errors = {}, []

        def go(k):
            try:
                out[k] = self.chat(text(k))
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=go, args=(k,)) for k in range(n)]
        for th in threads:
            th.start()
            time.sleep(stagger)
        while any(th.is_alive() for th in threads):
            if watch:
                watch()
            time.sleep(0.005)
        self.assertEqual(errors, [])
        for k in range(n):
            want = "ok, " + "la " * 15 + "done." if k < 2 else "ok, done."
            self.assertEqual(out[k]["choices"][0]["message"]["content"], want)
        return out

    def test_six_requests_on_two_slots_go_in_arrival_order(self):
        with mock.patch.dict(os.environ, {"STRATA_PARALLEL_FIFO": "1"}):
            self.start(2)
            seen = []
            self.wave(6, watch=lambda: seen.append(self.get("/health")))
            self.assertEqual(self.admissions(), [0, 1, 2, 3, 4, 5])
        # /health showed both slots busy with requests queued behind them, and shows them free now
        full = [h["slots"] for h in seen if h["slots"]["busy"] == 2]
        self.assertTrue(full, seen[:3])
        self.assertTrue(all(s["max"] == 2 and s["present"] == 2 and s["free"] == 0 for s in full), full[:3])
        self.assertGreaterEqual(max(s["waiting"] + s["admitting"] for s in full), 2, full)
        self.assertEqual(self.get("/health")["slots"],
                         {"max": 2, "present": 2, "busy": 0, "free": 2, "waiting": 0, "admitting": 0})
        self.assertEqual(self.engine.ctl_queue, [])
        self.assertEqual(self.engine.slot_queue, [])

    def test_without_the_switch_no_ticket_is_taken(self):
        """Off (the default): no request takes a ticket, so the queues stay empty and the waits are today's."""
        with mock.patch.dict(os.environ, {"STRATA_PARALLEL_FIFO": ""}):
            self.start(2)
            used = []
            self.wave(6, watch=lambda: used.append(bool(self.engine.ctl_queue or self.engine.slot_queue)))
            self.assertFalse(any(used))
            self.assertEqual(self.engine.fifo_next, 0)
            self.assertEqual(sorted(self.admissions()), [0, 1, 2, 3, 4, 5])

    def test_a_request_that_leaves_the_queue_does_not_hold_it(self):
        """A request waiting for a slot that is cancelled leaves the queue: the ones behind it go on, in order."""
        with mock.patch.dict(os.environ, {"STRATA_PARALLEL_FIFO": "1"}):
            self.start(2)
            eng, res, cancels = self.engine, {}, {}

            def go(k):
                cancels[k] = threading.Event()
                ids = list(text(k).encode())
                res[k] = bytes(t for t in eng.generate(ids, 64, {}, cancels[k]) if t is not None and t < 256)
            threads = []
            for k in range(5):
                threads.append(threading.Thread(target=go, args=(k,)))
                threads[-1].start()
                time.sleep(0.05)
            t0 = time.time()
            while 3 not in eng.slot_queue and time.time() - t0 < 10:   # request 2 (ticket 3) waits for a slot
                time.sleep(0.005)
            self.assertEqual(eng.slot_queue[:1], [3])
            cancels[2].set()
            for th in threads:
                th.join(30)
            self.assertEqual([res.get(k) for k in (3, 4)], [b"ok, done.", b"ok, done."])
            order = self.admissions()
            self.assertNotIn(2, order)
            self.assertEqual(order, [0, 1, 3, 4])
            self.assertEqual((eng.ctl_queue, eng.slot_queue, eng.waiting, eng.admitting), ([], [], 0, 0))

    def test_health_shows_the_cache_budget_the_engine_says(self):
        self.start(2)
        self.assertEqual(self.get("/health")["conversation_cache"], {"budget_mib": 0})
        self.engine.info["conversation_cache_mib"] = 3779     # INFO conversation_cache_mib (A2: what it was given)
        h = self.get("/health")
        self.assertEqual(h["conversation_cache"], {"budget_mib": 3779})
        self.assertEqual(h["status"], "ok")
        self.assertTrue(h["loaded"])


if __name__ == "__main__":
    unittest.main()
