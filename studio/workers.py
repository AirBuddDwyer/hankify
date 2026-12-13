"""Server side of the persistent GPU workers (standard library only).

A WorkerProcess is one long-lived worker (separation or RVC) pinned to one GPU with CUDA_VISIBLE_DEVICES. It is
started on first use, keeps its models loaded between requests, is stopped after `idle_stop` seconds without work
(so the VRAM goes back to whatever else shares the card, such as other services or a desktop), and is restarted
transparently if it dies. One request at a time per worker; the scheduler in the web server makes sure of that.
"""
import itertools
import json
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


class WorkerError(Exception):
    def __init__(self, message, oom=False, cancelled=False):
        super().__init__(message)
        self.oom = oom
        self.cancelled = cancelled


class WorkerProcess:
    _ids = itertools.count(1)

    def __init__(self, kind, python, script, gpu, log_path, env=None, idle_stop=600, start_timeout=180):
        self.kind, self.python, self.script, self.gpu = kind, python, script, gpu
        self.log_path = log_path
        self.env = env or {}
        self.idle_stop = idle_stop
        self.start_timeout = start_timeout
        self.proc = None
        self.lock = threading.Lock()          # one request at a time
        self.state = threading.Lock()
        self.pending = {}                     # id -> {"event": Event, "reply": dict, "progress": fn}
        self.ready = threading.Event()
        self.last_used = time.time()
        self.busy = False
        self.started_at = None

    # -- lifecycle
    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self):
        if self.alive():
            return
        env = dict(os.environ, PYTHONUNBUFFERED="1", **self.env)
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        log = open(self.log_path, "a")
        log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} starting {self.kind} worker on GPU {self.gpu}\n")
        log.flush()
        self.ready.clear()
        self.proc = subprocess.Popen([self.python, self.script], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=log, text=True, bufsize=1, env=env, cwd=REPO, start_new_session=True)
        log.close()
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        if not self.ready.wait(self.start_timeout):
            self.stop()
            raise WorkerError(f"{self.kind} worker on GPU {self.gpu} did not start (see {self.log_path})")
        self.started_at = time.time()

    def stop(self):
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
        self._fail_pending("worker stopped")

    def _fail_pending(self, why):
        with self.state:
            items = list(self.pending.values())
            self.pending.clear()
        for item in items:
            item["reply"] = {"event": "error", "error": why}
            item["event"].set()

    def _reader(self, proc):
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get("event") == "ready":
                self.ready.set()
                continue
            with self.state:
                item = self.pending.get(msg.get("id"))
            if item is None:
                continue
            if msg.get("event") == "progress":
                if item["progress"]:
                    try:
                        item["progress"](msg.get("value", 0), msg.get("message"))
                    except Exception:  # noqa: BLE001
                        pass
                continue
            item["reply"] = msg
            item["event"].set()
        if proc is self.proc or self.proc is None:
            try:
                code = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                code = None
            how = f"was killed by signal {-code}" if code is not None and code < 0 else f"exited (code {code})"
            self._fail_pending(f"the {self.kind} worker on GPU {self.gpu} {how}; it restarts on the next step (log: {self.log_path})")

    # -- requests
    def request(self, op, args=None, progress=None, cancel=None, timeout=None):
        """Run one request. `cancel` is a threading.Event; setting it asks the worker to stop."""
        with self.lock:
            self.start()
            rid = f"r{next(self._ids)}"
            item = {"event": threading.Event(), "reply": None, "progress": progress}
            with self.state:
                self.pending[rid] = item
            self.busy = True
            try:
                msg = dict(args or {}, id=rid, op=op)
                try:
                    self.proc.stdin.write(json.dumps(msg) + "\n")
                    self.proc.stdin.flush()
                except (OSError, AttributeError):
                    raise WorkerError(f"{self.kind} worker is not running")
                sent_cancel = False
                t0 = time.time()
                while not item["event"].wait(0.25):
                    if cancel is not None and cancel.is_set() and not sent_cancel:
                        try:
                            self.proc.stdin.write(json.dumps({"op": "cancel", "id": rid}) + "\n")
                            self.proc.stdin.flush()
                        except OSError:
                            pass
                        sent_cancel = True
                    if timeout and time.time() - t0 > timeout:
                        self.stop()
                        raise WorkerError(f"{op} timed out after {timeout}s")
                reply = item["reply"]
            finally:
                with self.state:
                    self.pending.pop(rid, None)
                self.busy = False
                self.last_used = time.time()
            if reply.get("event") == "done":
                return reply.get("result", {})
            raise WorkerError(reply.get("error", "failed"), oom=reply.get("oom", False), cancelled=reply.get("cancelled", False))

    def maybe_idle_stop(self):
        if self.alive() and not self.busy and self.idle_stop and time.time() - self.last_used > self.idle_stop:
            if self.lock.acquire(blocking=False):
                try:
                    self.stop()
                finally:
                    self.lock.release()
                return True
        return False


def python_for(kind):
    sys.path.insert(0, os.path.join(REPO, "song-pipeline"))
    import hankify_config as cfg
    if kind == "rvc":
        return cfg.RVC_PYTHON, os.path.join(HERE, "rvc_worker.py")
    studio_py = os.path.expanduser(cfg.get("studio_python", os.path.join(REPO, ".venv-studio", "bin", "python")))
    return studio_py, os.path.join(HERE, "sep_worker.py")
