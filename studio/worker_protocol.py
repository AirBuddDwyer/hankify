"""The protocol between the web server and its persistent GPU workers (standard library only; both venvs use it).

One JSON object per line. Requests on the worker's stdin:
    {"id": "r1", "op": "separate", ...args}        run something
    {"op": "cancel", "id": "r1"}                    ask a running request to stop at its next checkpoint
Replies on the worker's stdout:
    {"id": "r1", "event": "progress", "value": 0.42, "message": "..."}
    {"id": "r1", "event": "done", "result": {...}}
    {"id": "r1", "event": "error", "error": "...", "oom": false, "cancelled": false}
    {"event": "ready", "pid": 123, "kind": "separation", "device": "..."}     once, at start
Logs go to stderr. A worker runs one request at a time (the server never sends a second before the first ends,
except "cancel"), so its models stay resident between requests and nothing fights over the GPU.
"""
import json
import os
import sys
import threading
import traceback


class Cancelled(Exception):
    pass


class WorkerLoop:
    def __init__(self, kind, handlers, ready_info=None):
        self.kind = kind
        self.handlers = handlers                 # op -> fn(request, ctx) -> result dict
        self.ready_info = ready_info or {}
        self._out = threading.Lock()
        self._proto = None
        self._cancel = set()
        self._current = None
        self._queue = []
        self._have = threading.Condition()

    def send(self, obj):
        line = json.dumps(obj, separators=(",", ":"))
        out = self._proto or sys.__stdout__
        with self._out:
            out.write(line + "\n")
            out.flush()

    def _reader(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError:
                print(f"worker: bad request line {line[:200]!r}", file=sys.stderr, flush=True)
                continue
            if req.get("op") == "cancel":
                self._cancel.add(req.get("id"))
                continue
            with self._have:
                self._queue.append(req)
                self._have.notify()
        with self._have:                          # stdin closed: the server is gone
            self._queue.append(None)
            self._have.notify()

    def run(self):
        # keep both Python and C-library writes to stdout off the protocol channel
        real_stdout = sys.stdout
        proto_fd = os.dup(1)
        os.dup2(2, 1)
        self._proto = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr
        try:
            threading.Thread(target=self._reader, daemon=True).start()
            self.send(dict({"event": "ready", "kind": self.kind}, **self.ready_info))
            while True:
                with self._have:
                    while not self._queue:
                        self._have.wait()
                    req = self._queue.pop(0)
                if req is None:
                    break
                rid = req.get("id")
                ctx = Context(self, rid)
                fn = self.handlers.get(req.get("op"))
                if fn is None:
                    self.send({"id": rid, "event": "error", "error": f"unknown op {req.get('op')!r}"})
                    continue
                try:
                    result = fn(req, ctx)
                    self.send({"id": rid, "event": "done", "result": result or {}})
                except Cancelled:
                    self.send({"id": rid, "event": "error", "error": "cancelled", "cancelled": True})
                except Exception as e:  # noqa: BLE001 - report, stay alive
                    text = f"{type(e).__name__}: {e}"
                    oom = "out of memory" in text.lower() or type(e).__name__ == "OutOfMemoryError"
                    print(traceback.format_exc(), file=sys.stderr, flush=True)
                    self.send({"id": rid, "event": "error", "error": text, "oom": oom})
                finally:
                    self._cancel.discard(rid)
        finally:
            sys.stdout = real_stdout
            if self._proto is not None:
                try:
                    self._proto.flush()
                    os.dup2(self._proto.fileno(), 1)
                    self._proto.close()
                except OSError:
                    pass
                self._proto = None


class Context:
    def __init__(self, loop, rid):
        self.loop = loop
        self.rid = rid

    def cancelled(self):
        return self.rid in self.loop._cancel

    def check(self):
        if self.cancelled():
            raise Cancelled()

    def progress(self, value, message=None):
        msg = {"id": self.rid, "event": "progress", "value": round(float(value), 4)}
        if message:
            msg["message"] = message
        self.loop.send(msg)

    def log(self, message):
        print(message, file=sys.stderr, flush=True)
