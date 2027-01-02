"""Talking to rustyui-backend: start it on demand for loopback URLs, queue a graph, follow it to
the end, fetch what it made and place it where ComfyUI looks for outputs. Standard library only,
so it is tested without ComfyUI (tests/test_client.py)."""

import ipaddress
import json
import logging
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid

START_TIMEOUT = 30
IDLE_SECONDS = 90
EXIT_IDLE_SECONDS = 120

_PACK_DIR = os.path.dirname(os.path.abspath(__file__))
_START_LOCKS_GUARD = threading.Lock()
_START_LOCKS = {}


class RustyError(Exception):
    """Something rustyui-backend refused or reported, worded for the person who queued the graph."""


class _Unreachable(RustyError):
    """Backend could not be reached at the transport level (not an HTTP status reply)."""

    def __init__(self, message, reason, timed_out=False, refused=False):
        super().__init__(message)
        self.reason = reason
        self.timed_out = timed_out
        self.refused = refused


def _message(raw):
    """The error a rustyui (or ComfyUI) JSON reply carries, node errors included, or None."""
    try:
        body = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(body, dict):
        return None
    lines = []
    error = body.get("error")
    if isinstance(error, dict):
        msg = error.get("message") or error.get("type")
        details = error.get("details")
        lines.append(f"{msg}: {details}" if details and details != msg else str(msg))
    elif error:
        lines.append(str(error))
    for node, info in (body.get("node_errors") or {}).items():
        for e in (info or {}).get("errors", []):
            text = e.get("message", "")
            if e.get("details") and e.get("details") != text:
                text += f": {e['details']}"
            lines.append(f"node {node} ({info.get('class_type', '?')}): {text}")
    return "\n".join(lines) or None


def normalize_url(url):
    """Normalize a backend base URL so portless loopback URLs use :8190 consistently."""
    listen = loopback_listen(url)
    if listen is not None:
        return f"http://{listen}"
    return (url or "").strip().rstrip("/")


def _call(url, path, body=None, timeout=30):
    base = normalize_url(url)
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        raw = e.read()
        raise RustyError(_message(raw) or f"rustyui-backend answered HTTP {e.code} to {path}") from None
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        timed_out = isinstance(e, TimeoutError) or isinstance(reason, TimeoutError)
        refused = isinstance(e, ConnectionRefusedError) or isinstance(reason, ConnectionRefusedError)
        raise _Unreachable(
            f"rustyui-backend is not answering at {base} ({reason})",
            reason=reason,
            timed_out=timed_out,
            refused=refused,
        ) from None


def _json(url, path, body=None, timeout=30):
    raw = _call(url, path, body, timeout)
    return json.loads(raw) if raw else {}


def loopback_listen(url):
    """If url is an HTTP loopback URL, returns its host:port string for --listen; else None."""
    try:
        parsed = urllib.parse.urlsplit((url or "").strip())
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme.lower() != "http" or not parsed.hostname:
        return None
    if parsed.username or parsed.password or parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        return None
    if port is None:
        port = 8190
    elif not (1 <= port <= 65535):
        return None
    host = parsed.hostname
    if host.lower() == "localhost":
        return f"localhost:{port}"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if not ip.is_loopback:
        return None
    return f"[{ip}]:{port}" if ip.version == 6 else f"{ip}:{port}"


def _is_executable(path):
    return bool(path) and os.path.isfile(path) and os.access(path, os.X_OK)


def _expand_home(path, home):
    if home and (path == "~" or path.startswith("~/")):
        return os.path.join(home, path[2:]) if path.startswith("~/") else home
    return os.path.expanduser(path)


def find_backend(env=None, home=None, pack_dir=None):
    """Finds the rustyui-backend executable. Returns (path_or_None, checked_locations).

    Search order:
    1. RUSTYUI_BACKEND environment variable
    2. PATH (rustyui-backend)
    3. ~/.local/bin/rustyui-backend
    4. Repo-relative build paths when the pack is in or symlinked into a rustyui checkout:
       target/release/rustyui-backend, target-dev/release/rustyui-backend
    """
    use_env = os.environ if env is None else env
    checked = []

    resolved_home = home
    if resolved_home is None:
        if "HOME" in use_env:
            resolved_home = use_env["HOME"]
        elif env is None:
            resolved_home = os.path.expanduser("~")

    configured = (use_env.get("RUSTYUI_BACKEND") or "").strip()
    if configured:
        candidate = _expand_home(configured, resolved_home)
        if _is_executable(candidate):
            return candidate, [f"RUSTYUI_BACKEND ({candidate})"]
        if os.path.sep not in configured and (not os.path.altsep or os.path.altsep not in configured):
            found = shutil.which(configured, path=use_env.get("PATH", ""))
            if found and _is_executable(found):
                return found, [f"RUSTYUI_BACKEND ({found})"]
        checked.append(f"RUSTYUI_BACKEND={configured}")
        return None, checked
    checked.append("RUSTYUI_BACKEND (unset)")

    path_env = use_env.get("PATH", "")
    checked.append("PATH")
    found = shutil.which("rustyui-backend", path=path_env)
    if found and _is_executable(found):
        return found, checked

    if resolved_home and resolved_home != "~":
        local_bin = os.path.join(resolved_home, ".local", "bin", "rustyui-backend")
        checked.append(local_bin)
        if _is_executable(local_bin):
            return local_bin, checked

    raw_pack = os.path.abspath(pack_dir if pack_dir is not None else _PACK_DIR)
    real_pack = os.path.realpath(raw_pack)
    repo_dir = os.path.dirname(real_pack)
    in_checkout = (
        os.path.islink(raw_pack)
        or os.path.isfile(os.path.join(repo_dir, "Cargo.toml"))
        or os.path.isdir(os.path.join(repo_dir, "target"))
        or os.path.isdir(os.path.join(repo_dir, "target-dev"))
    )
    if in_checkout:
        for rel in (("target", "release", "rustyui-backend"), ("target-dev", "release", "rustyui-backend")):
            candidate = os.path.join(repo_dir, *rel)
            checked.append(candidate)
            if _is_executable(candidate):
                return candidate, checked

    return None, checked


def _answering(url, timeout=2.0):
    """True if an HTTP server is already answering at url."""
    req = urllib.request.Request(normalize_url(url) + "/progress")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()
        return True
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError):
        return False


def _listen_host_port(listen):
    """Split a --listen value into host and port."""
    if listen.startswith("["):
        host, _, rest = listen[1:].partition("]")
        return host, int(rest[1:])
    host, port = listen.rsplit(":", 1)
    return host, int(port)


def _tcp_open(url, timeout=0.5):
    """True if something is already accepting TCP connections at this loopback URL.

    systemd socket activation holds 127.0.0.1:8190 before the backend is up, so a refused
    HTTP probe is not enough to decide that nothing is there."""
    listen = loopback_listen(url)
    if listen is None:
        return False
    host, port = _listen_host_port(listen)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_until_answering(url, deadline, poll, interrupted, timeout):
    """Wait until url answers HTTP, or raise. Used when the port is already held."""
    while True:
        remaining = deadline - time.monotonic()
        if _answering(url, timeout=min(2.0, max(0.2, remaining))):
            return
        if interrupted():
            raise RustyError("interrupted while starting rustyui-backend")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RustyError(f"rustyui-backend did not answer at {url} within {timeout:g} s")
        time.sleep(min(poll, remaining))


def _lock_for(listen):
    with _START_LOCKS_GUARD:
        lock = _START_LOCKS.get(listen)
        if lock is None:
            lock = threading.Lock()
            _START_LOCKS[listen] = lock
        return lock


def _non_loopback_error(url, reason=None):
    why = f" ({reason})" if reason else ""
    return (
        f"rustyui-backend is not answering at {url}{why}. "
        "Auto-start only applies to loopback URLs (127.0.0.1, localhost, or [::1]); "
        "check that the remote backend is running or update the node's url."
    )


def _build_serve_cmd(binary, listen, models_dir=None, output_dir=None):
    cmd = [
        binary,
        "serve",
        "--listen", listen,
        "--idle", str(IDLE_SECONDS),
        "--exit-idle", str(EXIT_IDLE_SECONDS),
    ]
    if models_dir:
        cmd.extend(["--models", str(models_dir)])
    if output_dir:
        cmd.extend(["--out", str(output_dir)])
    return cmd


def _read_tail(fh, limit=1000):
    try:
        fh.flush()
        fh.seek(0)
        text = fh.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return ""
    if len(text) > limit:
        text = "..." + text[-limit:]
    return text


def _terminate_unready(proc):
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
            proc.wait(timeout=2)
        except OSError:
            pass
    except OSError:
        pass


def ensure_running(
    url,
    models_dir=None,
    output_dir=None,
    timeout=START_TIMEOUT,
    poll=0.1,
    reason=None,
    interrupted=lambda: False,
):
    """Makes sure rustyui-backend is answering at url; starts it if url is loopback and down.

    Returns True if this call started a backend process, False if one was already answering.
    Raises RustyError if url is not loopback, the binary is missing, or startup fails/times out.
    """
    url = normalize_url(url)
    if _answering(url):
        return False

    listen = loopback_listen(url)
    if listen is None:
        raise RustyError(_non_loopback_error(url, reason))

    deadline = time.monotonic() + timeout
    lock = _lock_for(listen)
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RustyError(f"rustyui-backend did not answer at {url} within {timeout:g} s")
        if lock.acquire(timeout=min(poll, remaining)):
            break
        if interrupted():
            raise RustyError("interrupted while starting rustyui-backend")

    try:
        # Another queued call may have finished starting it while we waited on the lock.
        if _answering(url, timeout=min(5.0, max(0.5, deadline - time.monotonic()))):
            return False
        if time.monotonic() >= deadline:
            raise RustyError(f"rustyui-backend did not answer at {url} within {timeout:g} s")
        # systemd (or a backend that is still coming up) may already hold the port.
        if _tcp_open(url):
            _wait_until_answering(url, deadline, poll, interrupted, timeout)
            return False

        binary, checked = find_backend()
        if not binary:
            places = ", ".join(checked)
            raise RustyError(
                f"rustyui-backend is not answering at {url} and the rustyui-backend binary was not found "
                f"(checked: {places}). Build rustyui-backend and put it on PATH or in ~/.local/bin, "
                "or set RUSTYUI_BACKEND."
            )

        cmd = _build_serve_cmd(binary, listen, models_dir=models_dir, output_dir=output_dir)
        logging.info("[rustyui] starting backend: %s", " ".join(cmd))
        err_file = tempfile.TemporaryFile()
        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=err_file,
                    start_new_session=True,
                )
            except OSError as e:
                raise RustyError(f"failed to start rustyui-backend ({binary}): {e}") from None

            while True:
                remaining = deadline - time.monotonic()
                if _answering(url, timeout=min(2.0, max(0.2, remaining))):
                    # Leave the started backend running (idle-exit handles GPU), and reap it when it exits.
                    threading.Thread(target=proc.wait, daemon=True, name="rustyui-backend-reaper").start()
                    return True
                rc = proc.poll()
                if rc is not None:
                    # Another process, or systemd, may have taken the port while ours was starting.
                    if _answering(url, timeout=1.0) or _tcp_open(url):
                        _wait_until_answering(url, deadline, poll, interrupted, timeout)
                        return False
                    detail = _read_tail(err_file)
                    msg = f"rustyui-backend ({binary}) exited with status {rc} before answering at {url}"
                    if detail:
                        msg += f": {detail}"
                    raise RustyError(msg)
                if interrupted():
                    _terminate_unready(proc)
                    raise RustyError("interrupted while starting rustyui-backend")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    detail = _read_tail(err_file)
                    _terminate_unready(proc)
                    msg = f"rustyui-backend ({binary}) did not answer at {url} within {timeout:g} s"
                    if detail:
                        msg += f": {detail}"
                    raise RustyError(msg)
                time.sleep(min(poll, remaining))
        finally:
            err_file.close()
    finally:
        lock.release()


def queue(url, graph, extra_pnginfo=None, models_dir=None, output_dir=None, interrupted=lambda: False):
    """Sends an API graph; returns its prompt id. The mark tells the backend this comes from
    inside a ComfyUI job, so it does not wait for ComfyUI's queue (which holds that job).

    If nothing is answering at a loopback url, starts rustyui-backend on demand and retries."""
    url = normalize_url(url)
    extra = {"rustyui_from_comfyui": True}
    if extra_pnginfo:
        extra["extra_pnginfo"] = extra_pnginfo
    body = {"prompt": graph, "client_id": f"comfyui-rustyui-{uuid.uuid4().hex[:12]}", "extra_data": extra}
    try:
        answer = _json(url, "/prompt", body)
    except _Unreachable as e:
        if not e.refused:
            raise
        if loopback_listen(url) is None:
            raise RustyError(_non_loopback_error(url, e.reason)) from None
        ensure_running(url, models_dir=models_dir, output_dir=output_dir, reason=e.reason, interrupted=interrupted)
        answer = _json(url, "/prompt", body)
    if answer.get("node_errors"):
        raise RustyError(_message(json.dumps(answer)) or "rustyui-backend refused the graph")
    pid = answer.get("prompt_id")
    if not pid:
        raise RustyError(f"rustyui-backend gave no prompt id: {answer}")
    return pid


def cancel(url, pid):
    """Takes the prompt off rustyui's queue, or stops it if it has started."""
    for path, body in (("/queue", {"delete": [pid]}), ("/interrupt", {"prompt_id": pid})):
        try:
            _call(url, path, body, timeout=5)
        except RustyError:
            pass


def wait(url, pid, timeout, interrupted=lambda: False, progress=lambda value, total: None, poll=0.5):
    """Follows the prompt until rustyui records it. Returns its history entry, or None when
    `interrupted()` turned true (the prompt is cancelled on rustyui's side too)."""
    deadline = time.monotonic() + timeout
    while True:
        entry = _json(url, f"/history/{urllib.parse.quote(pid)}").get(pid)
        if entry:
            return entry
        if interrupted():
            cancel(url, pid)
            return None
        if time.monotonic() > deadline:
            cancel(url, pid)
            raise RustyError(f"rustyui-backend did not finish within {timeout} s; the prompt was cancelled")
        try:
            now = _json(url, "/progress", timeout=5).get("executing") or {}
        except RustyError:
            now = {}
        if now.get("prompt_id") == pid and now.get("max"):
            progress(now.get("value", 0), now["max"])
        time.sleep(poll)


def outputs(entry):
    """The files of a finished history entry as ComfyUI lists them, and whether they are video.
    Raises RustyError with the backend's own message when the prompt failed."""
    status = entry.get("status") or {}
    if status.get("status_str") != "success":
        for name, data in status.get("messages") or []:
            if name == "execution_error":
                msg = str(data.get("exception_message") or "no message").strip()
                if data.get("node_id"):
                    raise RustyError(f"rustyui-backend failed at node {data['node_id']} ({data.get('node_type')}): {msg}")
                raise RustyError(f"rustyui-backend failed before running a node: {msg}")
        raise RustyError(f"rustyui-backend did not finish the prompt: {status.get('status_str') or 'no status'}")
    files, animated = [], False
    for out in (entry.get("outputs") or {}).values():
        files.extend(i for i in out.get("images", []) if isinstance(i, dict) and i.get("filename"))
        animated = animated or any(out.get("animated", []))
    return files, animated


def fetch(url, item):
    query = urllib.parse.urlencode(
        {"filename": item["filename"], "subfolder": item.get("subfolder", ""), "type": item.get("type", "output")}
    )
    return _call(url, f"/view?{query}", timeout=120)


def _inside(base, subfolder, filename):
    """base/subfolder/filename, or None if that would leave base"""
    if not filename or "/" in filename or "\\" in filename or filename in (".", ".."):
        return None
    parts = [p for p in subfolder.replace("\\", "/").split("/") if p not in ("", ".")]
    if subfolder.startswith(("/", "\\")) or ".." in parts:
        return None
    return os.path.join(base, *parts, filename)


def place(data, item, output_dir, temp_dir):
    """Puts a file rustyui made where ComfyUI's /view finds it; returns the entry for ComfyUI's UI.

    When rustyui writes into this ComfyUI's output folder (the usual setup), the file is already
    there and is left as it is. Otherwise it is written there under the same name, unless another
    file has that name, in which case it goes to the temp folder. A preview (PreviewImage, type
    "temp") always goes to the temp folder, under rustyui/, as ComfyUI keeps its own previews."""
    sub = item.get("subfolder", "")
    if item.get("type") == "temp":
        sub = os.path.join("rustyui", sub) if sub else "rustyui"
        target = _inside(temp_dir, sub, item["filename"])
        if target is None:
            raise RustyError(f"rustyui-backend named a file outside its folder: {sub!r} / {item['filename']!r}")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as f:
            f.write(data)
        return {"filename": item["filename"], "subfolder": sub, "type": "temp"}
    target = _inside(output_dir, sub, item["filename"])
    if target is None:
        raise RustyError(f"rustyui-backend named a file outside its folder: {sub!r} / {item['filename']!r}")
    if os.path.isfile(target):
        with open(target, "rb") as f:
            if f.read() == data:
                return {"filename": item["filename"], "subfolder": sub, "type": "output"}
        sub = os.path.join("rustyui", sub) if sub else "rustyui"
        target, kind = _inside(temp_dir, sub, item["filename"]), "temp"
    else:
        kind = "output"
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "wb") as f:
        f.write(data)
    return {"filename": item["filename"], "subfolder": sub, "type": kind}
