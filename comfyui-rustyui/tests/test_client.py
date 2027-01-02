"""client.py against a stand-in rustyui-backend. No ComfyUI, GPU or network needed:
python3 -m unittest discover -s comfyui-rustyui/tests"""

import importlib.util
import json
import os
import signal
import socket
import stat
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock
import urllib.error
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PACK_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PACK_DIR)
import client  # noqa: E402

PNG = b"\x89PNG\r\n\x1a\n-not-a-real-picture-"


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_executable(path, content="#!/bin/sh\nexit 0\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _shebang():
    if sys.executable and " " not in sys.executable and len(sys.executable) < 120:
        return f"#!{sys.executable}\n"
    return "#!/usr/bin/env python3\n"


def _stub_backend_script(log_path, delay=0.0):
    return (
        _shebang()
        + f"""import json, os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG_PATH = {log_path!r}
DELAY = {delay!r}

with open(LOG_PATH, "a", encoding="utf-8") as f:
    f.write(json.dumps({{"pid": os.getpid(), "argv": sys.argv[1:]}}) + "\\n")

if DELAY:
    time.sleep(DELAY)

listen = "127.0.0.1:8190"
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--listen" and i + 1 < len(args):
        listen = args[i + 1]
host, port_s = listen.rsplit(":", 1)
host = host.strip("[]")
port = int(port_s)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def reply(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.path.split("?", 1)[0] == "/progress":
            return self.reply(200, {{"executing": {{}}}})
        self.reply(404, {{"error": "no route"}})
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        if n:
            self.rfile.read(n)
        if self.path == "/prompt":
            return self.reply(200, {{"prompt_id": "started-1", "number": 0, "node_errors": {{}}}})
        self.reply(200, {{}})

ThreadingHTTPServer.allow_reuse_address = True
srv = ThreadingHTTPServer((host, port), H)
signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
threading.Timer(20.0, lambda: os._exit(0)).start()
srv.serve_forever()
"""
    )


def _kill_logged_pids(log_path):
    if not os.path.isfile(log_path):
        return
    with open(log_path, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    pids = []
    for line in lines:
        try:
            pid = json.loads(line).get("pid")
            if isinstance(pid, int):
                pids.append(pid)
        except ValueError:
            pass
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 3.0
    for pid in pids:
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.02)


class Fake(BaseHTTPRequestHandler):
    """Answers as rustyui does: /prompt, /history/<id>, /progress, /view, /queue, /interrupt."""

    def log_message(self, *a):
        pass

    def reply(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        st = self.server.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        st["posts"].append((self.path, body))
        if self.path == "/prompt":
            if st["refuse"]:
                return self.reply(400, {"error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation"},
                                        "node_errors": {"4": {"class_type": "FancyNode", "errors": [{"message": "node not ported yet", "details": "FancyNode"}]}}})
            return self.reply(200, {"prompt_id": "p1", "number": 0, "node_errors": {}})
        self.reply(200, b"", "text/plain")

    def do_GET(self):
        st = self.server.state
        path, _, query = self.path.partition("?")
        if path == "/history/p1":
            st["polls"] += 1
            return self.reply(200, {"p1": st["entry"]} if st["polls"] > st["after"] else {})
        if path == "/progress":
            return self.reply(200, {"executing": {"prompt_id": "p1", "node": "3", "class_type": "KSampler", "value": 4, "max": 8}})
        if path == "/view":
            q = urllib.parse.parse_qs(query)
            st["views"].append(q)
            return self.reply(200, PNG, "image/png")
        self.reply(404, {"error": "no route"})


def done(images, animated=False):
    out = {"images": images}
    if animated:
        out["animated"] = [True]
    return {"status": {"status_str": "success", "completed": True, "messages": []}, "outputs": {"9": out}}


class ClientTest(unittest.TestCase):
    def setUp(self):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        self.srv.state = {"posts": [], "views": [], "polls": 0, "after": 2, "refuse": False,
                          "entry": done([{"filename": "rustyui_00001_.png", "subfolder": "sub", "type": "output"}])}
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.dir = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.dir.name, "output")
        self.tmp = os.path.join(self.dir.name, "temp")

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.dir.cleanup()

    def test_a_graph_goes_there_and_its_pictures_come_back(self):
        pid = client.queue(self.url, {"9": {"class_type": "SaveImage"}}, {"workflow": {"nodes": []}})
        path, body = self.srv.state["posts"][0]
        self.assertEqual((pid, path), ("p1", "/prompt"))
        self.assertTrue(body["extra_data"]["rustyui_from_comfyui"])
        self.assertEqual(body["extra_data"]["extra_pnginfo"], {"workflow": {"nodes": []}})
        seen = []
        entry = client.wait(self.url, pid, 30, progress=lambda v, m: seen.append((v, m)), poll=0.01)
        self.assertIn((4, 8), seen)
        files, animated = client.outputs(entry)
        self.assertFalse(animated)
        shown = client.place(client.fetch(self.url, files[0]), files[0], self.out, self.tmp)
        self.assertEqual(shown, {"filename": "rustyui_00001_.png", "subfolder": "sub", "type": "output"})
        with open(os.path.join(self.out, "sub", "rustyui_00001_.png"), "rb") as f:
            self.assertEqual(f.read(), PNG)
        self.assertEqual(self.srv.state["views"][0]["subfolder"], ["sub"])

    def test_a_shared_output_folder_is_left_alone(self):
        os.makedirs(os.path.join(self.out, "sub"))
        with open(os.path.join(self.out, "sub", "a.png"), "wb") as f:
            f.write(PNG)
        item = {"filename": "a.png", "subfolder": "sub", "type": "output"}
        self.assertEqual(client.place(PNG, item, self.out, self.tmp)["type"], "output")
        self.assertFalse(os.path.exists(self.tmp))

    def test_another_file_of_that_name_is_not_overwritten(self):
        os.makedirs(self.out)
        with open(os.path.join(self.out, "a.png"), "wb") as f:
            f.write(b"someone else's")
        shown = client.place(PNG, {"filename": "a.png", "subfolder": ""}, self.out, self.tmp)
        self.assertEqual(shown, {"filename": "a.png", "subfolder": "rustyui", "type": "temp"})
        with open(os.path.join(self.out, "a.png"), "rb") as f:
            self.assertEqual(f.read(), b"someone else's")

    def test_a_preview_goes_to_the_temp_folder(self):
        item = {"filename": "ComfyUI_temp_abcde_00001_.png", "subfolder": "", "type": "temp"}
        shown = client.place(PNG, item, self.out, self.tmp)
        self.assertEqual(shown, {"filename": item["filename"], "subfolder": "rustyui", "type": "temp"})
        with open(os.path.join(self.tmp, "rustyui", item["filename"]), "rb") as f:
            self.assertEqual(f.read(), PNG)
        self.assertFalse(os.path.exists(self.out))
        client.fetch(self.url, item)
        self.assertEqual(self.srv.state["views"][-1]["type"], ["temp"])

    def test_names_that_leave_the_folder_are_refused(self):
        for sub, name in [("..", "a.png"), ("/etc", "a.png"), ("a/../..", "x.png"), ("", "../a.png"), ("", "")]:
            with self.assertRaises(client.RustyError, msg=(sub, name)):
                client.place(PNG, {"filename": name, "subfolder": sub}, self.out, self.tmp)

    def test_videos_keep_their_flag(self):
        files, animated = client.outputs(done([{"filename": "v_00001_.mp4", "subfolder": "", "type": "output"}], True))
        self.assertTrue(animated)
        self.assertEqual(files[0]["filename"], "v_00001_.mp4")

    def test_refusals_name_the_node(self):
        self.srv.state["refuse"] = True
        with self.assertRaises(client.RustyError) as e:
            client.queue(self.url, {}, None)
        self.assertIn("node 4 (FancyNode): node not ported yet: FancyNode", str(e.exception))

    def test_failures_carry_the_backends_message(self):
        entry = {"status": {"status_str": "error", "completed": False, "messages": [
            ["execution_start", {}], ["execution_error", {"node_id": "3", "node_type": "KSampler", "exception_message": "out of memory"}]]}}
        with self.assertRaises(client.RustyError) as e:
            client.outputs(entry)
        self.assertEqual(str(e.exception), "rustyui-backend failed at node 3 (KSampler): out of memory")

    def test_a_failure_before_any_node_says_so(self):
        entry = {"status": {"status_str": "error", "messages": [["execution_error", {"node_id": "", "node_type": "", "exception_message": "no CUDA driver\n"}]]}}
        with self.assertRaises(client.RustyError) as e:
            client.outputs(entry)
        self.assertEqual(str(e.exception), "rustyui-backend failed before running a node: no CUDA driver")

    def test_an_interrupt_cancels_it_there_too(self):
        self.srv.state["after"] = 10**9
        self.assertIsNone(client.wait(self.url, "p1", 30, interrupted=lambda: True, poll=0.01))
        self.assertEqual([p for p, _ in self.srv.state["posts"]], ["/queue", "/interrupt"])
        self.assertEqual(self.srv.state["posts"][0][1], {"delete": ["p1"]})

    def test_a_backend_that_is_not_running_without_a_binary_says_where_it_looked(self):
        fake_home = os.path.join(self.dir.name, "home")
        fake_repo = os.path.join(self.dir.name, "repo")
        fake_pack = os.path.join(fake_repo, "comfyui-rustyui")
        link_pack = os.path.join(self.dir.name, "custom_nodes", "comfyui-rustyui")
        os.makedirs(fake_home)
        os.makedirs(fake_pack)
        os.makedirs(os.path.dirname(link_pack))
        os.symlink(fake_pack, link_pack)
        with mock.patch.dict(os.environ, {"PATH": "", "HOME": fake_home}, clear=True), \
                mock.patch.object(client, "_PACK_DIR", link_pack):
            with self.assertRaises(client.RustyError) as e:
                client.queue("http://127.0.0.1:9", {}, None)
        msg = str(e.exception)
        self.assertIn("was not found", msg)
        self.assertIn("RUSTYUI_BACKEND", msg)
        self.assertIn("PATH", msg)
        self.assertIn(os.path.join(fake_home, ".local", "bin", "rustyui-backend"), msg)
        self.assertIn(os.path.join(os.path.realpath(fake_repo), "target", "release", "rustyui-backend"), msg)
        self.assertIn(os.path.join(os.path.realpath(fake_repo), "target-dev", "release", "rustyui-backend"), msg)
        self.assertNotIn("rustyui-backend serve", msg)


class AutoStartTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.dir.cleanup()

    def test_find_backend_search_order(self):
        root = self.dir.name
        env_bin = _make_executable(os.path.join(root, "custom", "rustyui-backend"))
        path_dir = os.path.join(root, "pathbin")
        path_bin = _make_executable(os.path.join(path_dir, "rustyui-backend"))
        home_dir = os.path.join(root, "home")
        local_bin = _make_executable(os.path.join(home_dir, ".local", "bin", "rustyui-backend"))
        repo_dir = os.path.join(root, "repo")
        real_pack = os.path.join(repo_dir, "comfyui-rustyui")
        os.makedirs(real_pack)
        target_bin = _make_executable(os.path.join(repo_dir, "target", "release", "rustyui-backend"))
        target_dev_bin = _make_executable(os.path.join(repo_dir, "target-dev", "release", "rustyui-backend"))
        link_pack = os.path.join(root, "ComfyUI", "custom_nodes", "comfyui-rustyui")
        os.makedirs(os.path.dirname(link_pack))
        os.symlink(real_pack, link_pack)

        # 1. RUSTYUI_BACKEND wins over everything else
        found, _ = client.find_backend(
            env={"RUSTYUI_BACKEND": env_bin, "PATH": path_dir, "HOME": home_dir},
            pack_dir=link_pack,
        )
        self.assertEqual(found, env_bin)

        # Invalid explicit RUSTYUI_BACKEND does not silently fall back to PATH
        missing = os.path.join(root, "no-such-binary")
        found, checked = client.find_backend(
            env={"RUSTYUI_BACKEND": missing, "PATH": path_dir, "HOME": home_dir},
            pack_dir=link_pack,
        )
        self.assertIsNone(found)
        self.assertIn(f"RUSTYUI_BACKEND={missing}", checked)

        # 2. PATH wins over ~/.local/bin and repo paths
        found, _ = client.find_backend(env={"PATH": path_dir, "HOME": home_dir}, pack_dir=link_pack)
        self.assertEqual(found, path_bin)

        # 3. ~/.local/bin wins over repo paths when not on PATH
        found, _ = client.find_backend(env={"PATH": "", "HOME": home_dir}, pack_dir=link_pack)
        self.assertEqual(found, local_bin)

        # Non-executable ~/.local/bin is skipped
        os.chmod(local_bin, 0o644)
        found, _ = client.find_backend(env={"PATH": "", "HOME": home_dir}, pack_dir=link_pack)
        self.assertEqual(found, os.path.realpath(target_bin))

        # 4. target/release wins over target-dev/release when symlinked into a checkout
        os.unlink(local_bin)
        found, _ = client.find_backend(env={"PATH": "", "HOME": home_dir}, pack_dir=link_pack)
        self.assertEqual(found, os.path.realpath(target_bin))

        # 5. target-dev/release is found when target/release is absent
        os.unlink(target_bin)
        found, _ = client.find_backend(env={"PATH": "", "HOME": home_dir}, pack_dir=link_pack)
        self.assertEqual(found, os.path.realpath(target_dev_bin))

        # 6. Nothing found reports every place searched
        os.unlink(target_dev_bin)
        found, checked = client.find_backend(env={"PATH": "", "HOME": home_dir}, pack_dir=link_pack)
        self.assertIsNone(found)
        self.assertEqual(
            checked,
            [
                "RUSTYUI_BACKEND (unset)",
                "PATH",
                local_bin,
                os.path.realpath(target_bin),
                os.path.realpath(target_dev_bin),
            ],
        )

        # Copied pack (not a symlink, not a checkout) does not list custom_nodes/target/...
        copied_pack = os.path.join(root, "copied", "custom_nodes", "comfyui-rustyui")
        os.makedirs(copied_pack)
        found, checked = client.find_backend(env={"PATH": "", "HOME": home_dir}, pack_dir=copied_pack)
        self.assertIsNone(found)
        self.assertEqual(checked, ["RUSTYUI_BACKEND (unset)", "PATH", local_bin])

    def test_loopback_listen_accepts_only_http_loopback(self):
        self.assertEqual(client.loopback_listen("http://127.0.0.1:8190"), "127.0.0.1:8190")
        self.assertEqual(client.loopback_listen("http://127.0.0.1:8190/"), "127.0.0.1:8190")
        self.assertEqual(client.loopback_listen("http://localhost:8190"), "localhost:8190")
        self.assertEqual(client.loopback_listen("http://LOCALHOST:9001"), "localhost:9001")
        self.assertEqual(client.loopback_listen("http://[::1]:8190"), "[::1]:8190")
        self.assertEqual(client.loopback_listen("http://127.0.1.1:8190"), "127.0.1.1:8190")
        self.assertEqual(client.loopback_listen("http://127.0.0.1"), "127.0.0.1:8190")
        for bad in (
            "http://192.168.1.5:8190",
            "http://0.0.0.0:8190",
            "http://[::]:8190",
            "http://example.com:8190",
            "https://127.0.0.1:8190",
            "http://127.0.0.1:8190/sub",
            "http://127.0.0.1:0",
            "",
            "not-a-url",
        ):
            self.assertIsNone(client.loopback_listen(bad), msg=bad)

    def test_waits_when_the_port_is_held_before_http_answers(self):
        # systemd socket activation accepts TCP before the backend answers HTTP.
        held = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        held.bind(("127.0.0.1", 0))
        held.listen(8)
        held.settimeout(0.05)
        port = held.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        stop_hold = threading.Event()

        def hold():
            while not stop_hold.is_set():
                try:
                    conn, _ = held.accept()
                    conn.close()
                except socket.timeout:
                    continue
                except OSError:
                    break

        holder = threading.Thread(target=hold, daemon=True)
        holder.start()

        def serve_later():
            time.sleep(0.35)
            stop_hold.set()
            holder.join(timeout=1)
            held.close()
            srv = ThreadingHTTPServer(("127.0.0.1", port), Fake)
            srv.state = {"posts": [], "views": [], "polls": 0, "after": 0, "refuse": False, "entry": done([])}
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            threading.Thread(target=srv.serve_forever, daemon=True).start()

        threading.Thread(target=serve_later, daemon=True).start()
        with mock.patch.object(client.subprocess, "Popen") as popen:
            self.assertFalse(client.ensure_running(url, timeout=5, poll=0.05))
        popen.assert_not_called()

    def test_does_not_start_when_url_already_answers(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        srv.state = {"posts": [], "views": [], "polls": 0, "after": 0, "refuse": False, "entry": done([])}
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with mock.patch.object(client.subprocess, "Popen") as popen:
            self.assertFalse(client.ensure_running(url))
            pid = client.queue(url, {"9": {"class_type": "SaveImage"}}, None)
        self.assertEqual(pid, "p1")
        popen.assert_not_called()

    def test_does_not_auto_start_non_loopback_url(self):
        refused = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        with mock.patch.object(client.urllib.request, "urlopen", side_effect=refused), \
                mock.patch.object(client.subprocess, "Popen") as popen:
            with self.assertRaises(client.RustyError) as e:
                client.queue("http://192.0.2.1:8190", {}, None)
            self.assertIn("loopback", str(e.exception).lower())
            self.assertNotIn("rustyui-backend serve", str(e.exception))
            with self.assertRaises(client.RustyError) as e2:
                client.ensure_running("http://example.com:8190")
            self.assertIn("loopback", str(e2.exception).lower())
        popen.assert_not_called()

    def test_auto_starts_loopback_backend_with_comfy_folders_and_reuses_it(self):
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        log_path = os.path.join(self.dir.name, "launches.jsonl")
        self.addCleanup(_kill_logged_pids, log_path)
        stub = _make_executable(os.path.join(self.dir.name, "fake-backend"), _stub_backend_script(log_path))
        models_dir = os.path.join(self.dir.name, "ComfyUI", "models")
        output_dir = os.path.join(self.dir.name, "ComfyUI", "output")

        with mock.patch.dict(os.environ, {"RUSTYUI_BACKEND": stub}):
            pid1 = client.queue(url, {"1": {"class_type": "SaveImage"}}, None, models_dir=models_dir, output_dir=output_dir)
            pid2 = client.queue(url, {"1": {"class_type": "SaveImage"}}, None, models_dir=models_dir, output_dir=output_dir)
            started_again = client.ensure_running(url, models_dir=models_dir, output_dir=output_dir)

        self.assertEqual((pid1, pid2, started_again), ("started-1", "started-1", False))
        with open(log_path, encoding="utf-8") as f:
            launches = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(launches), 1)
        self.assertEqual(
            launches[0]["argv"],
            [
                "serve",
                "--listen", f"127.0.0.1:{port}",
                "--idle", "90",
                "--exit-idle", "120",
                "--models", models_dir,
                "--out", output_dir,
            ],
        )

    def test_two_concurrent_queues_start_backend_only_once(self):
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        log_path = os.path.join(self.dir.name, "race-launches.jsonl")
        self.addCleanup(_kill_logged_pids, log_path)
        stub = _make_executable(
            os.path.join(self.dir.name, "slow-backend"),
            _stub_backend_script(log_path, delay=0.25),
        )
        models_dir = os.path.join(self.dir.name, "models")
        output_dir = os.path.join(self.dir.name, "output")

        barrier = threading.Barrier(2)
        results, errors = [], []

        def worker():
            try:
                barrier.wait(timeout=5)
                results.append(client.queue(url, {}, None, models_dir=models_dir, output_dir=output_dir))
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        with mock.patch.dict(os.environ, {"RUSTYUI_BACKEND": stub}):
            threads = [threading.Thread(target=worker) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15)

        self.assertEqual(errors, [])
        self.assertEqual(results, ["started-1", "started-1"])
        with open(log_path, encoding="utf-8") as f:
            launches = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(launches), 1)

    def test_startup_exit_failure_reports_stderr_fast(self):
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        stub = _make_executable(
            os.path.join(self.dir.name, "failing-backend"),
            _shebang() + 'import sys\nsys.stderr.write("cannot bind port: boom\\n")\nsys.exit(2)\n',
        )
        t0 = time.monotonic()
        with mock.patch.dict(os.environ, {"RUSTYUI_BACKEND": stub}):
            with self.assertRaises(client.RustyError) as e:
                client.ensure_running(url, timeout=10, poll=0.05)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 3.0)
        self.assertIn("exited with status 2", str(e.exception))
        self.assertIn("cannot bind port: boom", str(e.exception))

    def test_startup_timeout_fails_and_cleans_up(self):
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        pid_file = os.path.join(self.dir.name, "hung.pid")
        stub = _make_executable(
            os.path.join(self.dir.name, "hung-backend"),
            _shebang()
            + f"import os, time\n"
            + f"tmp = {pid_file + '.tmp'!r}\n"
            + f"with open(tmp, 'w') as f: f.write(str(os.getpid()))\n"
            + f"os.replace(tmp, {pid_file!r})\n"
            + "time.sleep(30)\n",
        )
        with mock.patch.dict(os.environ, {"RUSTYUI_BACKEND": stub}):
            with self.assertRaises(client.RustyError) as e:
                client.ensure_running(url, timeout=0.6, poll=0.05)
        self.assertIn("did not answer", str(e.exception))
        self.assertTrue(os.path.isfile(pid_file))
        with open(pid_file, encoding="utf-8") as f:
            pid = int(f.read().strip())
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)

    def test_rustyui_run_passes_folder_paths_to_client_queue(self):
        # Load rustyui_nodes.py with minimal fake ComfyUI modules so the wiring is tested without ComfyUI.
        pkg_name = "_test_rustyui_pkg"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [PACK_DIR]
        pkg.client = client

        comfy_mod = types.ModuleType("comfy")
        mm_mod = types.ModuleType("comfy.model_management")
        unloaded = []
        mm_mod.unload_all_models = lambda: unloaded.append("unload")
        mm_mod.soft_empty_cache = lambda: unloaded.append("cache")
        mm_mod.processing_interrupted = lambda: False
        mm_mod.throw_exception_if_processing_interrupted = lambda: None
        utils_mod = types.ModuleType("comfy.utils")
        utils_mod.ProgressBar = lambda total: types.SimpleNamespace(update_absolute=lambda v, m: None)
        comfy_mod.model_management = mm_mod
        comfy_mod.utils = utils_mod

        models_dir = os.path.join(self.dir.name, "comfy", "models")
        out_dir = os.path.join(self.dir.name, "comfy", "output")
        tmp_dir = os.path.join(self.dir.name, "comfy", "temp")
        fp_mod = types.ModuleType("folder_paths")
        fp_mod.models_dir = models_dir
        fp_mod.get_output_directory = lambda: out_dir
        fp_mod.get_temp_directory = lambda: tmp_dir

        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.rustyui_nodes",
            os.path.join(PACK_DIR, "rustyui_nodes.py"),
        )
        nodes_mod = importlib.util.module_from_spec(spec)
        fake_modules = {
            pkg_name: pkg,
            f"{pkg_name}.client": client,
            "comfy": comfy_mod,
            "comfy.model_management": mm_mod,
            "comfy.utils": utils_mod,
            "folder_paths": fp_mod,
        }
        with mock.patch.dict(sys.modules, fake_modules):
            spec.loader.exec_module(nodes_mod)
            captured = {}

            def fake_queue(url, graph, extra_pnginfo=None, models_dir=None, output_dir=None, interrupted=None):
                captured["url"] = url
                captured["models_dir"] = models_dir
                captured["output_dir"] = output_dir
                return "p-run"

            with mock.patch.object(client, "queue", side_effect=fake_queue), \
                    mock.patch.object(client, "wait", return_value=done([])), \
                    mock.patch.object(client, "outputs", return_value=([], False)):
                res = nodes_mod.RustyUIRun().run("http://127.0.0.1:8190", "{}", 60)

        self.assertEqual(unloaded, ["unload", "cache"])
        self.assertEqual(captured, {"url": "http://127.0.0.1:8190", "models_dir": models_dir, "output_dir": out_dir})
        self.assertEqual(res, {"ui": {"images": []}})

    def test_dropped_http_response_does_not_retry_prompt(self):
        """A dropped reply after TCP connect must not re-POST /prompt and trigger a duplicate render."""
        seen = []

        class DroppingHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"executing":null}')

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                if n:
                    self.rfile.read(n)
                seen.append(self.path)
                # Accept the POST then drop the socket without replying
                self.close_connection = True

            def log_message(self, *args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), DroppingHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        url = f"http://127.0.0.1:{srv.server_address[1]}"

        with self.assertRaises(client.RustyError):
            client.queue(url, {"1": {"class_type": "SaveImage"}}, None)
        self.assertEqual(seen, ["/prompt"])

    def test_portless_loopback_url_normalizes_to_8190_for_requests(self):
        self.assertEqual(client.normalize_url("http://127.0.0.1"), "http://127.0.0.1:8190")
        self.assertEqual(client.normalize_url("http://localhost/"), "http://localhost:8190")
        self.assertEqual(client.normalize_url("http://[::1]"), "http://[::1]:8190")
        self.assertEqual(client.normalize_url("http://127.0.0.1:9999/"), "http://127.0.0.1:9999")
        self.assertEqual(client.normalize_url("http://192.168.1.10/"), "http://192.168.1.10")

        seen_urls = []

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"prompt_id":"p-norm"}'

        def fake_urlopen(req, timeout=30):
            seen_urls.append(req.full_url)
            return FakeResp()

        with mock.patch.object(client.urllib.request, "urlopen", side_effect=fake_urlopen):
            pid = client.queue("http://127.0.0.1", {}, None)
            answering = client._answering("http://localhost/")

        self.assertEqual(pid, "p-norm")
        self.assertTrue(answering)
        self.assertEqual(seen_urls, ["http://127.0.0.1:8190/prompt", "http://localhost:8190/progress"])


if __name__ == "__main__":
    unittest.main()
