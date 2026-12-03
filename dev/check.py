#!/usr/bin/env python3
"""Does rustyui still give ComfyUI's output for a graph, and how do the two compare in time?

  dev/check.py --comfy ~/ComfyUI [GRAPH.json ...] [options]

Run it with a Python that has aiohttp, numpy and Pillow (ComfyUI's own does; PyAV too, for videos):

  ~/ComfyUI/.venv/bin/python dev/check.py --comfy ~/ComfyUI --set ckpt_name=my_sdxl.safetensors

For each graph (ComfyUI API format; examples/sdxl_txt2img_api.json when none is given) the two
engines take turns on the card, one at a time, in the order C R R C C R. A turn starts the engine,
runs the graph (the cold run), runs it with every seed changed (warm, new seed) and with the prompt
changed (warm, new prompt), and stops the engine. Both get the same graphs, so their outputs pair up:
every picture, and every frame and sound sample of a video, is compared value for value.

The table at the end gives, per graph, how many values differ (the goal is 0), the time ratio
rustyui / ComfyUI of each measurement (below 1: rustyui is faster) and the peak VRAM of each engine
over what was in use before it started. The exit status is 1 when a value differs or a run failed.

Options:
  --comfy DIR          the ComfyUI checkout to compare against (required)
  --comfy-python PY    the Python ComfyUI runs with (default: DIR/.venv/bin/python, DIR/venv/bin/python, else this one)
  --comfy-args "..."   more arguments for ComfyUI's main.py
  --comfy-hashseed N   PYTHONHASHSEED for ComfyUI (default 0; "random" leaves it as it is)
  --rustyui "CMD"     how rustyui-backend is started (default: target/release/rustyui-backend); a
                       wrapper works too: --rustyui "dev/run.sh target-dev/release/rustyui-backend"
  --models DIR         rustyui's models folder (default: DIR/models); LoadImage reads DIR/../input
  --set NAME=VALUE     give every input called NAME this value (ckpt_name, lora_name, model_name, ...)
  --cycles N           turns per engine and graph (default 3)
  --no-prewarm         skip the uncounted first turn that fills the page cache and compile caches
  --no-read-first      do not read the graph's model files into the page cache before each turn
  --out DIR            where logs, outputs and results.jsonl go (default: check-out/)
  --report DIR         print the table of an earlier run again

Before each turn the model files the graph names are read once, so both engines start with them in
the page cache: an engine that keeps a 40 GB model in its own memory pushes the file's pages out,
and the next turn would pay for reading it from the disk again.

ComfyUI runs a graph's output nodes in the order of a Python set of their ids, which changes with
every start unless PYTHONHASHSEED is fixed, so the check fixes it. A cold run can still differ by
that order: the first sampler to run on a model takes its sigmas on the CPU, the later ones on the
card, and with the normal and sgm_uniform schedules the two are an ulp apart at some steps. When
the engines ran their samplers in different orders and every output that differs in a cold run
comes after a sampler on one of those schedules that was first on its model in one engine only,
the table counts it apart, as the sampler order, and it does not fail the check. Warm runs must
match either way.

Leave the card alone while it runs: a run during which another program's memory on the card moved
by more than 200 MiB is marked, and the table says it is not a valid measurement. rustyui asks a
ComfyUI listening on 127.0.0.1:8188 to unload its models before each job (see the README), so stop
that one first if it must keep them.
"""
import asyncio, copy, json, os, shlex, signal, statistics, subprocess, sys, time, uuid

PORT = {"comfy": 8199, "rusty": 8198}
ORDER = ["comfy", "rusty", "rusty", "comfy", "comfy", "rusty"]
CHANGES = [", at dusk", ", in winter", ", under a stormy sky", ", in fog"]
# the nodes whose progress is sampling steps
SAMPLERS = {"KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced", "SamplerCustom"}
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def card():
    """VRAM in use, in MiB (0 without nvidia-smi)"""
    out = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").splitlines()
    return int(out[0]) if out and out[0].strip().isdigit() else 0


def apps():
    """{pid: (name, MiB)} of every compute process on the card"""
    out = {}
    for line in sh("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits").splitlines():
        p = [x.strip() for x in line.rsplit(",", 1)]
        try:
            pid, name = p[0].split(",", 1)
            out[int(pid)] = (name.strip()[:80], int(p[1]))
        except ValueError:
            continue
    return out


def prepare(path, sets):
    """the graph with --set applied and its outputs under check/NAME; its seed inputs; its prompt input"""
    name = os.path.splitext(os.path.basename(path))[0]
    g = json.load(open(path))
    for n in g.values():
        for k, v in sets.items():
            if k in n["inputs"] and not isinstance(n["inputs"][k], list):
                n["inputs"][k] = type(n["inputs"][k])(v) if isinstance(n["inputs"][k], (int, float)) else v
        if "filename_prefix" in n["inputs"]:
            n["inputs"]["filename_prefix"] = "check/" + name
    seeds = [(k, f) for k, n in g.items() for f in ("seed", "noise_seed") if isinstance(n["inputs"].get(f), int)]
    # the positive prompt: from any input called "positive", back along the links to a node with a text
    todo, seen, prompt = [n["inputs"]["positive"][0] for n in g.values() if isinstance(n["inputs"].get("positive"), list)], set(), None
    while todo and not prompt:
        k = todo.pop(0)
        if k in seen or k not in g:
            continue
        seen.add(k)
        if isinstance(g[k]["inputs"].get("text"), str):
            prompt = (k, "text")
        todo += [v[0] for f, v in g[k]["inputs"].items() if isinstance(v, list) and f in ("positive", "conditioning", "conditioning_1")]
    return name, g, seeds, prompt


def sampler_map(g):
    """each sampler's [scheduler, model], the model named by the loader its model input comes from,
    and for each node the samplers it comes after"""
    def root(k):  # back along the model (and guider) inputs to the loader
        seen = set()
        while k in g and k not in seen:
            seen.add(k)
            up = [v[0] for f, v in g[k]["inputs"].items() if f in ("model", "guider") and isinstance(v, list)]
            if not up:
                break
            k = str(up[0])
        return k

    info = {}
    for k, n in g.items():
        if n.get("class_type") in SAMPLERS:
            sch = n["inputs"].get("scheduler")
            if not isinstance(sch, str) and isinstance(n["inputs"].get("sigmas"), list):  # SamplerCustom: BasicScheduler
                sch = g.get(str(n["inputs"]["sigmas"][0]), {}).get("inputs", {}).get("scheduler")
            loader = g.get(root(k), {}).get("inputs", {})
            info[k] = [sch if isinstance(sch, str) else None, str(loader.get("ckpt_name") or loader.get("unet_name") or root(k))]
    after = {}
    for k in g:
        todo, seen = [k], set()
        while todo:
            x = todo.pop()
            if x in seen or x not in g:
                continue
            seen.add(x)
            todo += [str(v[0]) for v in g[x]["inputs"].values() if isinstance(v, list) and len(v) == 2]
        after[k] = sorted(s for s in seen if s in info)
    return info, after


def order_effect(c, r, nodes):
    """for a cold run whose outputs `nodes` differ: the two engines' sampler orders when they explain
    every difference (see above), else None"""
    info, after = c.get("samplers"), c.get("after")
    if not info or c.get("sampler_order") is None or r.get("sampler_order") is None:
        return None

    def cpu(order):  # the samplers that were first on their model, so took their sigmas on the CPU
        models, first = set(), set()
        for s in order:
            if s in info and info[s][1] not in models:
                models.add(info[s][1])
                first.add(s)
        return first

    moved = {s for s in cpu(c["sampler_order"]) ^ cpu(r["sampler_order"]) if info[s][0] in ("normal", "sgm_uniform")}
    if moved and nodes and all(moved & set(after.get(n, [])) for n in nodes):
        return "ComfyUI ran %s, rustyui %s" % (" ".join(c["sampler_order"]), " ".join(r["sampler_order"]))
    return None


def model_files(g, folders):
    """the files a graph's inputs name, found in any subfolder of the models folders"""
    names = {v for n in g.values() for v in n["inputs"].values() if isinstance(v, str) and "." in v and "\n" not in v}
    found = set()
    for top in folders:
        for sub in (os.listdir(top) if os.path.isdir(top) else []):
            found |= {os.path.realpath(os.path.join(top, sub, n)) for n in names if os.path.isfile(os.path.join(top, sub, n))}
    return sorted(found)


def start(engine, a, logf):
    out = os.path.abspath(a.out)
    if engine == "comfy":
        cmd = [a.comfy_python, "main.py", "--listen", "127.0.0.1", "--port", str(PORT["comfy"]),
               "--output-directory", out + "/comfy_out", "--temp-directory", out + "/comfy_temp"] + shlex.split(a.comfy_args)
        cwd, env = a.comfy, dict(os.environ)
        if a.comfy_hashseed != "random":
            env["PYTHONHASHSEED"] = a.comfy_hashseed
    else:
        cmd = shlex.split(a.rustyui) + ["serve", "--listen", "127.0.0.1:%d" % PORT["rusty"], "--models", a.models, "--out", out + "/rusty_out"]
        cwd, env = REPO, None
    return subprocess.Popen(cmd, cwd=cwd, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)


def stop(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(40)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(10)


async def run_graph(aiohttp, sess, base, g, label, cid, limit):
    """queues g and follows it on the websocket: when it finished, each node's time, the sampler's steps"""
    ws = await sess.ws_connect(base.replace("http", "ws") + "/ws?clientId=" + cid, max_msg_size=0)
    t_sub = time.time()
    async with sess.post(base + "/prompt", json={"prompt": g, "client_id": cid}) as r:
        txt = await r.text()
        if r.status != 200:
            await ws.close()
            return {"label": label, "status": "refused", "error": txt[:2000]}
        pid = json.loads(txt)["prompt_id"]
    ev, done, failed = [], None, None
    while time.time() - t_sub < limit and done is None:
        try:
            m = await ws.receive(timeout=0.25)
        except asyncio.TimeoutError:
            async with sess.get(base + "/history/" + pid) as r:
                h = await r.json(content_type=None)
            if pid in h and h[pid].get("status", {}).get("completed") is not None:
                done = time.time()
            continue
        if m.type != aiohttp.WSMsgType.TEXT:
            if m.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                break
            continue
        now, d = time.time(), json.loads(m.data)
        ty, dd = d.get("type"), d.get("data") or {}
        if dd.get("prompt_id") not in (None, pid):
            continue
        if ty == "executing":
            ev.append((now, "exec", dd.get("node")))
            if dd.get("node") is None:
                done = now
        elif ty == "progress":
            ev.append((now, "prog", (dd.get("node"), dd.get("value"), dd.get("max"))))
        elif ty in ("execution_success", "execution_error"):
            done = now
            failed = dd.get("exception_message") if ty == "execution_error" else None
    await ws.close()
    out = None
    for _ in range(100):
        async with sess.get(base + "/history/" + pid) as r:
            h = await r.json(content_type=None)
        if pid in h and h[pid].get("status", {}).get("completed") is not None:
            out = h[pid]
            break
        await asyncio.sleep(0.05)
    done = done or time.time()
    steps = {}
    for t, k, v in ev:
        # the samplers' progress only: ComfyUI's ImageUpscaleWithModel reports its tiles too
        if k == "prog" and g.get(str(v[0]), {}).get("class_type") in SAMPLERS:
            steps.setdefault(str(v[0]), {"max": v[2], "t": {}})["t"].setdefault(v[1], t)
    # a sampler's steps alone: the time from its first step's end to its last, scaled to all its steps
    alone = sum((s["t"][s["max"]] - s["t"][1]) / (s["max"] - 1) * s["max"] for s in steps.values() if s["max"] and s["max"] > 1 and 1 in s["t"] and s["max"] in s["t"])
    order = []  # the samplers in the order they started
    for t, k, v in ev:
        if k == "exec" and g.get(str(v), {}).get("class_type") in SAMPLERS and str(v) not in order:
            order.append(str(v))
    return {"label": label, "graph_s": round(done - t_sub, 3), "t_done": done, "steps_s": round(alone, 3) if alone else None, "sampler_order": order,
            "status": out.get("status", {}).get("status_str") if out else "no history", "error": failed, "outputs": out.get("outputs") if out else None}


async def turn(a, path, engine, cyc, measured=True):
    import aiohttp
    name, g0, seeds, prompt = prepare(path, a.sets)
    for port in PORT.values():
        if sh("ss -ltnH 'sport = :%d'" % port):
            sys.exit("something already listens on port %d" % port)
    base, tag = "http://127.0.0.1:%d" % PORT[engine], "%s_%s_%d" % (name, engine, cyc)
    logp = "%s/logs/%s.log" % (a.out, tag)
    logf = open(logp, "w")
    if not a.no_read_first:
        files, t = model_files(g0, [a.models, a.comfy + "/models"]), time.time()
        subprocess.run(["cat"] + files, stdout=subprocess.DEVNULL)
        if time.time() - t > 2:
            print("  %d model files read in %.1f s" % (len(files), time.time() - t), flush=True)
    vram0, apps0 = card(), apps()
    smi = None
    if vram0:
        smi = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"], stdout=open("%s/logs/%s.smi" % (a.out, tag), "w"))
    runs, t0 = [], time.time()
    p = start(engine, a, logf)
    try:
        async with aiohttp.ClientSession() as sess:
            while True:  # until the server answers
                if p.poll() is not None:
                    sys.exit("%s exited with status %s before it answered, see %s" % (engine, p.returncode, logp))
                if time.time() - t0 > 300:
                    sys.exit("%s did not answer within 300 s, see %s" % (engine, logp))
                try:
                    async with sess.get(base + "/queue", timeout=aiohttp.ClientTimeout(total=1)) as r:
                        if r.status == 200:
                            break
                except Exception:
                    pass
                await asyncio.sleep(0.05)
            cid = uuid.uuid4().hex

            async def run(g, label):
                r = await run_graph(aiohttp, sess, base, g, label, cid, a.limit)
                # ComfyUI failing on its own gets one more try, and the table says so; rustyui failing ends the check
                if r["status"] != "success" and engine == "comfy":
                    print("  ComfyUI failed %s %s (%s), once more" % (name, label, (r.get("error") or r["status"])[:120]), flush=True)
                    r = dict(await run_graph(aiohttp, sess, base, g, label, cid, a.limit), retried=1)
                # a PreviewImage's pictures live in the engine's temp folder, which ComfyUI empties
                # when it stops: each is fetched through /view now and compared from that copy
                for o in (r.get("outputs") or {}).values():
                    for x in [x for v in o.values() if isinstance(v, list) for x in v if isinstance(x, dict) and x.get("type") == "temp"]:
                        kept = "%s/previews/%s_%d_%s_%s" % (a.out, engine, cyc, label, x["filename"])
                        os.makedirs(os.path.dirname(kept), exist_ok=True)
                        async with sess.get(base + "/view", params={"filename": x["filename"], "subfolder": x.get("subfolder", ""), "type": "temp"}) as v:
                            if v.status == 200:
                                open(kept, "wb").write(await v.read())
                                x["kept"] = kept
                return r

            r = await run(copy.deepcopy(g0), "cold")
            r["start_to_output_s"] = round(r.get("t_done", time.time()) - t0, 3)
            runs.append(r)
            if measured:
                g = copy.deepcopy(g0)
                for k, f in seeds:
                    g[k]["inputs"][f] += 1 + cyc * 10
                runs.append(await run(g, "warm_seed"))
                if prompt:
                    g = copy.deepcopy(g0)
                    g[prompt[0]]["inputs"][prompt[1]] += CHANGES[cyc % len(CHANGES)]
                    runs.append(await run(g, "warm_prompt"))
            apps1 = apps()
    finally:
        stop(p)
        if smi:
            smi.terminate()
            smi.wait()
        logf.close()
    for _ in range(120):  # the card back to where it was before the next engine starts
        if card() <= vram0 + 150:
            break
        time.sleep(0.5)
    moved = [[pid, (apps0.get(pid) or apps1.get(pid))[0]] for pid in set(apps0) | set(apps1)
             if pid in apps0 and pid in apps1 and abs(apps1[pid][1] - apps0[pid][1]) > 200]
    peak = max([int(l) for l in open("%s/logs/%s.smi" % (a.out, tag)) if l.strip().isdigit()] or [0]) if smi else 0
    samplers, after = sampler_map(g0)
    for r in runs:
        r.pop("t_done", None)
        print("  %-6s %s %-11s %s %.2f s%s%s" % (engine, name, r["label"], r["status"], r.get("graph_s", -1),
                                                "  DISTURBED by %s" % moved if moved else "", ("  " + str(r["error"])[:300]) if r.get("error") else ""), flush=True)
        if measured:
            with open(a.out + "/results.jsonl", "a") as f:
                f.write(json.dumps(dict(r, graph=name, engine=engine, cycle=cyc, vram_over_base=max(0, peak - vram0), disturbed=moved,
                                        samplers=samplers, after=after)) + "\n")
    if any(r["status"] != "success" for r in runs):
        sys.exit("a run failed, see " + logp)


def values(path):
    """a picture's RGB values, or a video's decoded frames and its sound samples"""
    import numpy as np
    from PIL import Image
    if not path.endswith((".mp4", ".webm", ".mkv", ".mov")):
        return [np.asarray(Image.open(path).convert("RGB"))]
    import av
    with av.open(path) as c:
        out = [np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])]
    with av.open(path) as c:
        out.append(np.concatenate([f.to_ndarray().ravel() for f in c.decode(audio=0)]) if c.streams.audio else np.zeros(0))
    return out


ROWS = [("process start to first output", "cold", "start_to_output_s"), ("server up, first graph", "cold", "graph_s"),
        ("warm, new seed", "warm_seed", "graph_s"), ("warm, new prompt", "warm_prompt", "graph_s"), ("sampling steps alone (warm)", "warm", "steps_s")]


def report(out):
    rows = [json.loads(l) for l in open(out + "/results.jsonl")]

    def files(r):
        d = out + ("/rusty_out" if r["engine"] == "rusty" else "/comfy_out")
        # (node, file) for each node's files in the node ids' order, so the two engines' lists pair
        # up; a preview is the copy `turn` kept of it
        return [(node, x.get("kept") or "%s/%s/%s" % (d, x.get("subfolder", ""), x["filename"]))
                for node, o in sorted((r.get("outputs") or {}).items())
                for v in o.values() if isinstance(v, list) for x in v if isinstance(x, dict) and "filename" in x]

    def by_key(engine):
        return {(r["graph"], r["cycle"], r["label"]): r for r in rows if r["engine"] == engine}

    ref, candidate = by_key("comfy"), by_key("rusty")
    diff = {}
    for key in sorted(ref.keys() | candidate.keys()):
        d = diff.setdefault(key[0], {"pairs": 0, "same": 0, "values": 0, "of": 0, "missing": 0, "order": []})
        c, r = ref.get(key), candidate.get(key)
        if not c or not r or c["status"] != "success" or r["status"] != "success":
            d["missing"] += 1
            continue
        fa, fb = (files(c) if c else []), files(r)
        if not fa or len(fa) != len(fb) or not all(os.path.exists(p) for _, p in fa + fb):
            d["missing"] += 1
            continue
        n = size = 0
        nodes = set()
        for (node, pa), (_, pb) in zip(fa, fb):
            for x, y in zip(values(pa), values(pb)):
                m = int((x != y).sum()) if x.shape == y.shape else max(x.size, y.size)
                n, size = n + m, size + max(x.size, y.size)
                if m:
                    nodes.add(node)
        why = order_effect(c, r, nodes) if n and key[2] == "cold" else None
        if why:
            d["order"].append((key[1], n, ", ".join(sorted(nodes)), why))
            n = 0
        d["pairs"], d["same"], d["values"], d["of"] = d["pairs"] + 1, d["same"] + (n == 0 and not why), d["values"] + n, d["of"] + size

    def medians(graph, engine):
        res = []
        for _, label, key in ROWS:
            xs = [r.get(key) for r in rows if r["graph"] == graph and r["engine"] == engine and r["label"].startswith(label) and r.get(key)]
            res.append((statistics.median(xs) if xs else None, xs))
        return res

    if any(r.get("disturbed") for r in rows):
        print("\nNOT A VALID MEASUREMENT: another program's memory on the card moved during %d runs" % sum(bool(r.get("disturbed")) for r in rows))
    again = ["%s turn %d %s" % (r["graph"], r["cycle"], r["label"]) for r in rows if r.get("retried")]
    if again:
        print("\nComfyUI failed on its own and ran again: " + ", ".join(again))
    print("\n| graph | differing values | pairs identical | worst ratio | peak VRAM over base, ComfyUI | rustyui |\n|---|---|---|---|---|---|")
    bad = False
    for graph, d in diff.items():
        mc, mr = medians(graph, "comfy"), medians(graph, "rusty")
        ratios = [b[0] / a[0] for a, b in zip(mc, mr) if a[0] and b[0]]
        peak = lambda e: max([r["vram_over_base"] for r in rows if r["graph"] == graph and r["engine"] == e] or [0])
        bad = bad or d["values"] > 0 or d["missing"] > 0 or d["pairs"] == 0
        print("| %s | %d of %d%s%s | %d of %d | %s | %d MiB | %d MiB |" % (
            graph, d["values"], d["of"], (" (%d pairs missing)" % d["missing"]) if d["missing"] else "",
            (" (cold runs by sampler order: %d)" % len(d["order"])) if d["order"] else "", d["same"], d["pairs"],
            ("%.2f" % max(ratios)) if ratios else "-", peak("comfy"), peak("rusty")))
    for graph, d in diff.items():
        for cyc, n, nodes, why in d["order"]:
            print("\n%s turn %d, cold: %d values differ in %s, all after a normal or sgm_uniform sampler that ran first on its "
                  "model in one engine only (%s); not counted as a difference" % (graph, cyc, n, nodes, why))
    fmt = lambda m: "-" if m[0] is None else "%.3f (%s)" % (m[0], ", ".join("%.2f" % x for x in m[1]))
    for graph in diff:
        mc, mr = medians(graph, "comfy"), medians(graph, "rusty")
        print("\n## %s (seconds: the median, then every run)\n\n| measurement | ComfyUI | rustyui | ratio |\n|---|---|---|---|" % graph)
        for (what, _, _), x, y in zip(ROWS, mc, mr):
            print("| %s | %s | %s | %s |" % (what, fmt(x), fmt(y), ("%.3f" % (y[0] / x[0])) if x[0] and y[0] else "-"))
    return 1 if bad or not diff else 0


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog="\n\n".join(__doc__.split("\n\n")[1:]))
    ap.add_argument("graphs", nargs="*")
    ap.add_argument("--comfy")
    ap.add_argument("--comfy-python")
    ap.add_argument("--comfy-args", default="")
    ap.add_argument("--comfy-hashseed", default="0")
    ap.add_argument("--rustyui", default="target/release/rustyui-backend")
    ap.add_argument("--models")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--no-prewarm", action="store_true")
    ap.add_argument("--no-read-first", action="store_true")
    ap.add_argument("--limit", type=int, default=1800, help="seconds a run may take (default 1800)")
    ap.add_argument("--out", default="check-out")
    ap.add_argument("--report", metavar="DIR")
    a = ap.parse_args()
    if a.report:
        sys.exit(report(a.report))
    if not a.comfy:
        ap.error("--comfy DIR is required")
    a.comfy = os.path.abspath(os.path.expanduser(a.comfy))
    a.out = os.path.abspath(a.out)
    a.models = a.models or a.comfy + "/models"
    a.comfy_python = a.comfy_python or next((p for p in (a.comfy + "/.venv/bin/python", a.comfy + "/venv/bin/python") if os.path.exists(p)), sys.executable)
    a.sets = dict(s.split("=", 1) for s in a.set)
    graphs = [os.path.abspath(p) for p in a.graphs] or [REPO + "/examples/sdxl_txt2img_api.json"]
    if os.path.exists(a.out + "/results.jsonl"):
        sys.exit("%s holds an earlier run: remove it, or give another --out (or --report %s to see it again)" % (a.out, a.out))
    os.makedirs(a.out + "/logs", exist_ok=True)
    if not a.no_prewarm:
        for engine in ("comfy", "rusty"):
            for path in graphs:
                asyncio.run(turn(a, path, engine, 0, measured=False))
    for path in graphs:
        n = {"comfy": 0, "rusty": 0}
        for engine in (ORDER * ((a.cycles + 2) // 3))[: 2 * a.cycles]:
            n[engine] += 1
            asyncio.run(turn(a, path, engine, n[engine]))
    sys.exit(report(a.out))


if __name__ == "__main__":
    main()
