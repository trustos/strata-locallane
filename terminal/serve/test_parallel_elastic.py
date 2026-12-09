"""B2 (docs/METAL_ELASTIC_B_SPEC.md 8): elastic slots on the server's side - an engine that says INFO slots_elastic=1
adds a slot when a request is admitted to an absent one and there is room, and retires idle ones; its SLOTS lines say
which are present and how many it may add.  The fake engine of test_parallel.py with the elastic lines added (SLOTS,
BROOM, "ERR BGEN: no room"), behind the real StrataEngine and Service, no GPU.  A control file stands in for the
memory: "addable N" sets the room, "retire B" retires slot B when it is idle (a running slot is never retired)."""
import json
import os
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from serve import test_parallel as tp   # (the module, not the class: its tests are not collected again here)
from serve.server import StrataEngine


def _patch(src: str, old: str, new: str) -> str:
    assert src.count(old) == 1, old
    return src.replace(old, new)


# the elastic lines over FAKE_BATCH: --elastic <present mask> --addable <n> --ctl <file> [--refuse-adds <k>]
FAKE_ELASTIC = tp.FAKE_BATCH
FAKE_ELASTIC = _patch(FAKE_ELASTIC, '''fail = "--fail-window" in args
''', '''fail = "--fail-window" in args
import os
present = int(args[args.index("--elastic") + 1])
addable = int(args[args.index("--addable") + 1]) if "--addable" in args else 0
ctl = args[args.index("--ctl") + 1] if "--ctl" in args else None
refuse_adds = int(args[args.index("--refuse-adds") + 1]) if "--refuse-adds" in args else 0
added = retired = 0
ctl_seen = None
hold = False   # the control file's "hold": no batch window runs (the slots' decodes wait; solo decodes and reads go on)
def slots_line(force_addable=None):
    a = addable if force_addable is None else force_addable
    print(f"SLOTS present={present} addable={a} room_mib={a * 2100} cache_mib=4096 held_mib=1000 level=1 pressure=0 "
          f"deficit=0 added={added} retired={retired} swapouts=0", flush=True)
def is_present(b):
    return bool(present >> b & 1)
def add(b, why):   # an admission to an absent slot (the engine's el_add); True: present now
    global present, addable, added, refuse_adds
    if addable >= 1 and refuse_adds == 0:
        present |= 1 << b
        addable -= 1
        added += 1
        logw(f"ADD {b} {why}")
        slots_line()
        return True
    if refuse_adds > 0:
        refuse_adds -= 1
    logw(f"NOROOM {b} {why}")
    slots_line(0)
    if why == "BGEN":
        print(f"ERR BGEN: no room for slot {b} (room 100 MiB, a slot needs 2030 MiB)", flush=True)
    return False
def poll_ctl():   # the test's stand-in for memory: "addable N", "retire B" (an idle slot only); "hold"
    global ctl_seen, present, addable, retired, hold
    if not ctl or not os.path.exists(ctl):
        return
    text = open(ctl).read()
    if text == ctl_seen:
        return
    ctl_seen = text
    hold = False
    for l in text.splitlines():
        f = l.split()
        if f[:1] == ["hold"]:
            hold = True
        elif f[:1] == ["addable"]:
            addable = int(f[1])
        elif f[:1] == ["retire"]:
            b = int(f[1])
            if b in active or not is_present(b):
                logw(f"KEEP {b}")
                continue
            present &= ~(1 << b)
            retired += 1
            logw(f"RETIRE {b}")
    slots_line()
''')
FAKE_ELASTIC = _patch(FAKE_ELASTIC, '''print("READY 4096 stop", flush=True)''',
                      '''print(f"INFO slots_elastic=1 slots_present={present} slots_cc_configured_mib=8192 slots_cc_floor_mib=2048", flush=True)
print("READY 4096 stop", flush=True)
slots_line()   # (the engine's first tick says it within a second of READY)''')
FAKE_ELASTIC = _patch(FAKE_ELASTIC, '''def window():        # one batch window: every active slot one token
''', '''def window():        # one batch window: every active slot one token
    if hold:
        return
''')
FAKE_ELASTIC = _patch(FAKE_ELASTIC, '''    for b in sorted(active):
        left, max_new, produced = active[b]''', '''    for b in sorted(active):
        if not is_present(b):
            logw(f"WINDOW-ABSENT {b}")
        left, max_new, produced = active[b]''')
FAKE_ELASTIC = _patch(FAKE_ELASTIC, '''        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break''', '''        line = lines.get(timeout=STEP)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    poll_ctl()
    if line == "BROOM":
        logw("BROOM")
        slots_line()
        continue''')
FAKE_ELASTIC = _patch(FAKE_ELASTIC, '''        logw(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}")''',
                      '''        if slot is not None and not is_present(slot) and not add(slot, "BGEN"):
            continue
        logw(f"{f[0]} {slot} {len(ids)} {max(len(active), 0)}")''')
FAKE_ELASTIC = _patch(FAKE_ELASTIC, '''                if l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None:
                        given = (ys, q)''', '''                if l2 == "BROOM":
                    logw("BROOM")
                    slots_line()
                elif l2 and l2.startswith("BYIELD "):
                    ys = int(l2.split()[1])
                    if len(ids) - 1 - q > CH and (slot is None or ys == slot) and given is None and (
                            is_present(ys) or add(ys, "BYIELD")):
                        given = (ys, q)''')


class ElasticService(unittest.TestCase):
    PS = tp.ParallelService
    chat, get = PS.chat, PS.get

    def start(self, slots, present, addable=0, refuse_adds=0, env=None):
        """The fake engine with `present` (a mask) present, room for `addable` adds, its control file in a directory
        of the test's own (the fake reads it at each line or each 20 ms)."""
        import tempfile
        self._ctl_dir = tempfile.TemporaryDirectory()
        self.ctl = Path(self._ctl_dir.name) / "ctl"
        # the env for the whole test, not only the start: the server reads STRATA_PARALLEL_FIFO when a request
        # arrives (parallel_fifo), so a 'with D1' test must keep it set while its requests come (the B2 review)
        env_patch = mock.patch.dict(os.environ, env or {})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        with mock.patch.object(tp, "FAKE_BATCH", FAKE_ELASTIC):
            more = ["--elastic", str(present), "--addable", str(addable), "--refuse-adds", str(refuse_adds),
                    "--ctl", str(self.ctl), "--log-stop"]
            self.PS.start(self, slots, slot_cache=True, more=more)

    def tearDown(self):
        self.PS.tearDown(self)
        if getattr(self, "_ctl_dir", None):
            self._ctl_dir.cleanup()

    def set_ctl(self, text: str):
        self.ctl.write_text(text)

    def log_rows(self, word: str) -> list[list[str]]:
        return [x.split() for x in self.log.read_text().splitlines() if x.startswith(word)]

    def wave(self, n: int, stagger: float = 0.05, long=True) -> dict:
        out, errors = {}, []

        def go(k):
            try:
                out[k] = self.chat(f"R{k} " + "x" * (200 * k) + (" LONGREPLY" if long else ""))
            except Exception as e:   # noqa: BLE001 - reported below
                errors.append(e)
        threads = [threading.Thread(target=go, args=(k,)) for k in range(n)]
        for th in threads:
            th.start()
            time.sleep(stagger)
        for th in threads:
            th.join(60)
        self.assertEqual(errors, [])
        want = "ok, " + "la " * 15 + "done." if long else "ok, done."
        for k in range(n):
            self.assertEqual(out[k]["choices"][0]["message"]["content"], want)
        return out

    def wait_for(self, cond, timeout=5.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.02)
        return False


class Elastic(ElasticService):
    def test_health_shows_the_elastic_slots(self):
        """/health: D1's keys (present: the slots present now) and the elastic ones; /metrics: absent slots."""
        self.start(4, present=0b0011, addable=0)
        self.assertTrue(self.engine.elastic)
        self.assertTrue(self.wait_for(lambda: self.get("/health")["slots"].get("absent") == 2))
        h = self.get("/health")
        s = h["slots"]
        for k in ("max", "present", "busy", "free", "waiting", "admitting"):   # D1's keys stay
            self.assertIn(k, s)
        self.assertEqual((s["max"], s["present"], s["free"], s["absent"], s["addable"], s["elastic"]), (4, 2, 2, 2, 0, True))
        self.assertEqual(s["pressure"], "normal")
        self.assertEqual(h["conversation_cache"], {"budget_mib": 4096, "configured_mib": 8192, "held_mib": 1000,
                                                   "floor_mib": 2048})
        states = {v["slot"]: v["state"] for v in self.get("/metrics")["slots"]} if "slots" in self.get("/metrics") else None
        if states is not None:
            self.assertEqual((states[2], states[3]), ("absent", "absent"))

    def test_slots_are_added_at_admission_when_there_is_room(self):
        """1 present, room for 3: four requests at once - the engine adds slots 1..3 as they are admitted, never
        a window over an absent slot; every answer is right."""
        self.start(4, present=0b0001, addable=3)
        self.wave(5)
        adds = self.log_rows("ADD ")
        self.assertEqual(len(adds), 3, self.log.read_text())
        self.assertEqual(self.log_rows("WINDOW-ABSENT"), [])
        self.assertEqual(self.log_rows("NOROOM"), [])
        s = self.get("/health")["slots"]
        self.assertEqual((s["present"], s["absent"], s["addable"], s["added"]), (4, 0, 0, 3))

    def test_no_room_is_not_a_refusal_the_request_waits_in_order(self):
        """The engine says addable=1 but has no room when the BGEN comes (the race of 8.2, or Metal refusing): SLOTS
        addable=0, then ERR BGEN: no room.  The request is not refused (no 503), the server sends BROOM and waits for
        a slot in its turn (FIFO); every answer is right."""
        self.start(3, present=0b0011, addable=1, refuse_adds=2, env={"STRATA_PARALLEL_FIFO": "1"})
        self.wave(5)
        self.assertEqual(self.engine.fifo_next, 5)      # D1 really on: every request took a ticket
        self.assertGreaterEqual(len(self.log_rows("NOROOM")), 1, self.log.read_text())
        self.assertGreaterEqual(len(self.log_rows("BROOM")), 1, self.log.read_text())
        self.assertEqual(self.log_rows("REFUSED"), [])
        self.assertEqual(self.log_rows("WINDOW-ABSENT"), [])
        self.assertEqual(self.engine.slot_queue, [])
        self.assertEqual(self.engine.ctl_queue, [])

    def test_retired_slot_goes_absent_and_comes_back_at_an_admission(self):
        """A slot retired while idle (the engine's tick) is absent in /health and holds nothing; a running one is
        never retired; with room back, an admission adds it again."""
        self.start(2, present=0b0011, addable=0)
        self.wave(2)
        self.assertTrue(self.engine.slot_held[1] or self.engine.slot_held[0])
        self.set_ctl("retire 1\n")
        self.assertTrue(self.wait_for(lambda: self.get("/health")["slots"]["present"] == 1))
        self.assertEqual(self.engine.slot_held[1], [])
        s = self.get("/health")["slots"]
        self.assertEqual((s["present"], s["absent"], s["retired"]), (1, 1, 1))
        self.set_ctl("retire 1\naddable 1\n")
        self.assertTrue(self.wait_for(lambda: self.get("/health")["slots"]["addable"] == 1))
        self.wave(3)
        self.assertEqual(len(self.log_rows("ADD 1")), 1, self.log.read_text())
        self.assertEqual(self.log_rows("WINDOW-ABSENT"), [])

    def test_a_solo_request_is_promoted_only_with_two_slots_of_capacity(self):
        """8.2: a request alone runs solo; one arriving meanwhile promotes it into a slot only when there is a slot
        for each (present free + addable >= 2).  Nothing present and room for one: the second waits its turn."""
        self.start(2, present=0, addable=1)
        self.wait_for(lambda: self.get("/health")["slots"].get("addable") == 1)
        out = {}
        ta = threading.Thread(target=lambda: out.setdefault("a", self.chat("LONGREPLY please")))
        ta.start()
        time.sleep(0.15)
        tb = threading.Thread(target=lambda: out.setdefault("b", self.chat("hello")))
        tb.start()
        ta.join(30)
        tb.join(30)
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "ok, done.")
        # never stopped into a slot it could not get: both ran on the solo path, one after the other (each GEN's STOP
        # in the log is the server's at the reply's end, before its DONE)
        self.assertEqual(self.log_rows("BGEN"), [], self.log.read_text())
        self.assertEqual(len(self.log_rows("GEN ")), 2, self.log.read_text())

    def test_a_solo_request_is_promoted_when_there_is_room_for_two(self):
        self.start(2, present=0, addable=2)
        self.wait_for(lambda: self.get("/health")["slots"].get("addable") == 2)
        out = {}
        ta = threading.Thread(target=lambda: out.setdefault("a", self.chat("LONGREPLY please")))
        ta.start()
        time.sleep(0.15)
        tb = threading.Thread(target=lambda: out.setdefault("b", self.chat("hello")))
        tb.start()
        ta.join(30)
        tb.join(30)
        self.assertEqual(out["a"]["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
        self.assertEqual(out["b"]["choices"][0]["message"]["content"], "ok, done.")
        self.assertGreaterEqual(len(self.log_rows("BGEN")), 1, self.log.read_text())   # promoted into a slot
        self.assertGreaterEqual(len(self.log_rows("ADD ")), 1, self.log.read_text())


class NoSlotCanCome(ElasticService):
    """B2 review (blocking): elastic slots with none present and none addable (idle retires with KEEP_PRESENT=0, then
    a deficit or WARN reading: the 8-way local fan-out under pressure).  Concurrent requests must not park in the wait
    for a slot forever: the oldest goes to the solo path, the ones behind follow in their turn."""

    def requests(self, n: int, stagger: float, during=None) -> list[int]:
        """n LONGREPLY requests `stagger` s apart; every answer right, none refused; the order they ended in.
        `during`: called once the first runs and the others wait."""
        done, errors, lock = [], [], threading.Lock()

        def go(k):
            try:
                r = self.chat(f"R{k} LONGREPLY please")
                self.assertEqual(r["choices"][0]["message"]["content"], "ok, " + "la " * 15 + "done.")
                with lock:
                    done.append(k)
            except Exception as e:   # noqa: BLE001 - reported below (a 503, a timeout, a wrong answer)
                errors.append((k, e))
        threads = [threading.Thread(target=go, args=(k,), daemon=True) for k in range(n)]
        for th in threads:
            th.start()
            time.sleep(stagger)
        if during:
            during()
        for th in threads:
            th.join(30)
        self.assertEqual(errors, [])
        self.assertEqual(sorted(done), list(range(n)), self.log.read_text())
        s = self.get("/health")["slots"]
        self.assertEqual((s["waiting"], s["admitting"]), (0, 0))
        self.assertEqual((self.engine.slot_queue, self.engine.ctl_queue), ([], []))
        self.assertEqual(self.engine.fifo_next, n if self.fifo else 0)   # D1 on (or off) for the whole test
        return done

    def start_none(self, fifo=True):
        self.fifo = fifo
        self.start(2, present=0, addable=0, env={"STRATA_PARALLEL_FIFO": "1"} if fifo else {})
        self.assertTrue(self.wait_for(lambda: self.get("/health")["slots"].get("absent") == 2))

    def test_three_requests_go_solo_in_order(self):
        self.start_none()
        self.assertEqual(self.requests(3, 0.1), [0, 1, 2])
        self.assertEqual(len(self.log_rows("GEN ")), 3, self.log.read_text())
        self.assertEqual(self.log_rows("BGEN"), [], self.log.read_text())

    def test_five_requests_go_solo_in_order(self):
        self.start_none()
        self.assertEqual(self.requests(5, 0.05), [0, 1, 2, 3, 4])
        self.assertEqual(len(self.log_rows("GEN ")), 5, self.log.read_text())
        self.assertEqual(self.log_rows("BGEN"), [], self.log.read_text())

    def test_five_requests_end_without_d1s_order_too(self):
        self.start_none(fifo=False)
        self.requests(5, 0.05)
        self.assertEqual(self.log_rows("BGEN"), [], self.log.read_text())

    def test_room_back_mid_wait_brings_the_slot_path_back(self):
        """addable 0 -> 1 while the requests wait (the fake says it after the running GEN): a later one is admitted
        to a slot the engine adds; every answer right, none refused."""
        self.start_none()
        self.requests(4, 0.08, during=lambda: (self.wait_for(lambda: self.engine.waiting >= 3),
                                                self.set_ctl("addable 1\n")))
        self.assertGreaterEqual(len(self.log_rows("ADD ")), 1, self.log.read_text())
        self.assertGreaterEqual(len(self.log_rows("BGEN")), 1, self.log.read_text())
        self.assertEqual(self.log_rows("NOROOM"), [])
        self.assertEqual(self.log_rows("WINDOW-ABSENT"), [])


class D1AloneOrder(ElasticService):
    """B2 review follow-up (b), D1 on: a request that arrives while an earlier one waits for a slot must not go to
    the solo path ahead of it.  The window: the earlier request gave the control lines back to wait for a slot; the
    slots free (their requests end) and, before it comes back for the lines, a later one takes them, sees no slot busy
    and nobody waiting for the lines - alone - and reads its prompt first.  The test widens that window: the earlier
    request's return to the lines is held back (1 s once every slot is free), as a descheduled thread would be."""

    def test_a_later_request_does_not_go_solo_ahead_of_one_waiting_for_a_slot(self):
        self.start(2, present=0b11, addable=0, env={"STRATA_PARALLEL_FIFO": "1", "STRATA_PARALLEL_SOLO": "0"})
        e = self.engine
        self.set_ctl("hold\n")                     # the slots' windows wait: X and Y stay busy until released
        out, errors = {}, []

        def go(k, text):
            try:
                out[k] = self.chat(text)["choices"][0]["message"]["content"]
            except Exception as ex:   # noqa: BLE001 - reported below
                errors.append((k, ex))
        orig, held = e._take_control, {"done": False}
        a_ticket = 3                                # X 1, Y 2, A 3, B 4 (they arrive one after the other)

        def slow(cancel, plen, after_epoch=None, vision=False, ticket=None):
            if ticket == a_ticket and not held["done"] and e.admitting and not all(e.slot_busy):
                held["done"] = True                 # A's first return for the lines after a slot freed: late
                t0 = time.monotonic()
                while any(e.slot_busy) and time.monotonic() - t0 < 10:
                    time.sleep(0.01)
                time.sleep(1.0)
            return (yield from orig(cancel, plen, after_epoch=after_epoch, vision=vision, ticket=ticket))
        e._take_control = slow
        ths = [threading.Thread(target=go, args=("x", "LONGREPLY X"), daemon=True)]
        ths[0].start()
        self.assertTrue(self.wait_for(lambda: len(self.log_rows("GEN ")) == 1))
        ths.append(threading.Thread(target=go, args=("y", "LONGREPLY Y"), daemon=True))
        ths[1].start()                              # X is STOPped into a slot, Y takes the other
        self.assertTrue(self.wait_for(lambda: all(e.slot_busy) and len(self.log_rows("BGEN")) == 2), self.log.read_text())
        ths.append(threading.Thread(target=go, args=("a", "A " + "a" * 40), daemon=True))
        ths[2].start()                              # A: no slot free - it waits for one (D1's slot queue)
        self.assertTrue(self.wait_for(lambda: e.slot_queue == [a_ticket]), (e.slot_queue, self.log.read_text()))
        self.set_ctl("")                            # X and Y decode to their ends
        self.assertTrue(self.wait_for(lambda: held["done"] and not any(e.slot_busy)), self.log.read_text())
        ths.append(threading.Thread(target=go, args=("b", "B hi"), daemon=True))
        ths[3].start()                              # B arrives while A is still on its way back to the lines
        for th in ths:
            th.join(30)
        self.assertEqual(errors, [])
        long_, short = "ok, " + "la " * 15 + "done.", "ok, done."
        self.assertEqual(out, {"x": long_, "y": long_, "a": short, "b": short})
        self.assertEqual(e.fifo_next, 4)
        reads = [r for r in self.log_rows("") if r[:1] in (["GEN"], ["BGEN"])]
        self.assertEqual(len([r for r in reads if r[0] == "GEN"]), 1, self.log.read_text())   # X's only: B not solo
        la, lb = int(reads[-2][2]), int(reads[-1][2])
        self.assertGreater(la, lb, self.log.read_text())    # A's prompt read before B's (A's prompt is the longer)
        self.assertEqual((e.slot_queue, e.ctl_queue), ([], []))


class PickSlotElastic(unittest.TestCase):
    def engine(self, n, present, addable):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_order = list(range(n))
        e.slot_busy = [False] * n
        e.slot_held = [[] for _ in range(n)]
        e.slot_used = [0.0] * n
        e.slot_live = [None] * n
        e.slot_group = [0] * n
        e.elastic = True
        e.slot_present = [bool(present >> b & 1) for b in range(n)]
        e.slot_addable = addable
        return e

    def test_the_order_of_8_2(self):
        e = self.engine(4, 0b0011, 1)
        e.slot_held = [[1, 2, 3], [7], [], []]
        e.slot_used = [5.0, 1.0, 0.0, 0.0]
        self.assertEqual(e.pick_slot([1, 2, 3, 4]), 0)     # 1. a present free slot holding a start of the prompt
        e.slot_held[1] = []
        self.assertEqual(e.pick_slot([9, 9]), 1)           # 2. a present free empty slot
        e.slot_held[1] = [7]
        self.assertEqual(e.pick_slot([9, 9]), 2)           # 3. an absent one while the engine may add
        e.slot_busy[2] = True                              # ... claimed: off addable
        self.assertEqual(e._addable_now(), 0)
        self.assertEqual(e.pick_slot([9, 9]), 1)           # 4. the present free one used longest ago
        e.slot_busy = [True, True, True, False]
        self.assertIsNone(e.pick_slot([9, 9]))             # 5. none: the absent slot 3 needs room
        e.slot_addable = 2
        self.assertEqual(e.pick_slot([9, 9]), 3)

    def test_health_without_the_switch_keeps_d1s_keys(self):
        e = self.engine(2, 0b11, 0)
        e.elastic = False
        e.batch_asked = 2
        e.waiting = e.admitting = 0
        e.info = {"conversation_cache_mib": 4096}
        self.assertEqual(e.slots_health(), {"slots": {"max": 2, "present": 2, "busy": 0, "free": 2, "waiting": 0,
                                                      "admitting": 0},
                                            "conversation_cache": {"budget_mib": 4096}})


if __name__ == "__main__":
    unittest.main()
