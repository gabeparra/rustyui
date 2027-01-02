//! `rustyui-backend serve`: rustyui's server, as ComfyUI's is. One process on 127.0.0.1:8190 that
//! runs the graphs, answers ComfyUI's HTTP API for any ComfyUI client and serves rustyui's editor
//! (frontend/: a form with the prompt writer that also lays out on a phone, and a node graph at
//! /#graph) at /. It is compiled in; `--frontend DIR` serves the files of a folder there instead.
//!
//!   POST /prompt          {"prompt": graph, "extra_data": {"extra_pnginfo": {...}}, "client_id"}
//!                                                    -> {"prompt_id", "number", "node_errors"}
//!   GET  /history[/<id>], /jobs[/<id>]               -> ComfyUI's history entries, its jobs
//!   GET  /queue, /prompt, /system_stats, /embeddings, /object_info[/<Node>], /view?filename=...
//!   GET  /progress                                   -> the node running now and its step
//!   POST /free, /interrupt, /queue, /history, /jobs/<id>/cancel, /upload/image
//!   POST /rustyui/cancel {"ids"}                     -> stops or unqueues a prompt, whichever it needs
//!   POST /rustyui/offload                            -> end GPU session, keep cached raw files until idle
//!   GET  /ws                                         -> ComfyUI's websocket events
//!
//! Each of those answers under /api/ too, as in ComfyUI, and so do the routes ComfyUI's own
//! editor uses for its settings, user files and model lists (server_user.rs, server_jobs.rs,
//! server_files.rs). rustyui's editor's own routes are /rustyui/status and /rustyui/history
//! (every prompt run here, kept in a file, with the graph it ran).
//!
//! A worker thread runs the graphs in order and keeps models loaded between them. Before a job
//! it waits for ComfyUI on the same card to be idle and asks it to unload, so the two never hold
//! the card at once. After `--idle` seconds with nothing to do, or on /free, the worker ends and
//! takes its models, workspaces and handles with it, which gives the card back to the desktop
//! apart from the CUDA context (about 220 MiB, as ComfyUI keeps its own); the server stays up and
//! starts a worker again for the next prompt.
//!
//! Under systemd (`rustyui-backend.socket`) it starts on demand: systemd holds 127.0.0.1:8190 and
//! starts the backend on the first connection, and the backend exits after `--exit-idle` seconds
//! with no request and nothing to run, so it costs nothing at all until it is used again. An open
//! editor polls every few seconds; that keeps it up only while it holds no finished session's
//! CUDA context (see `done_for_now`).
//!
//! It answers this box only. It refuses to listen anywhere but loopback, and refuses what a web
//! page elsewhere could send: a Host that is not a loopback name (DNS rebinding puts the page's
//! own name on 127.0.0.1), an Origin that is not the editor's own, or a request the browser marks
//! as coming from another site (Sec-Fetch-Site). The one exception is opening the editor from a
//! link, a top-level navigation to "/", which reads and changes nothing. Python tools and curl
//! send none of these headers.

use crate::graph::{self, Engine};
use crate::progress::Interrupted;
use crate::validate;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const COMFY: &str = "http://127.0.0.1:8188";

// ComfyUI's routes for the editor's own state, its jobs API and its files
#[path = "server_files.rs"]
mod files;
#[path = "server_jobs.rs"]
mod jobs;
#[path = "server_user.rs"]
mod user_routes;

/// the editor, compiled in (build.rs): EDITOR from ../frontend/dist
mod editor {
    include!(concat!(env!("OUT_DIR"), "/editor.rs"));
}

/// what the editor's page says when the backend was built without it
const NO_EDITOR: &str = "<!doctype html><meta charset=utf-8><title>rustyui</title>\
<p>This rustyui-backend was built without its editor. Build it \
(<code>cd frontend &amp;&amp; bun install --frozen-lockfile &amp;&amp; bun run build</code> in the repository), then build \
and install the backend again. ComfyUI's API answers here either way.</p>";

/// the editor's history entries kept; the oldest go first (the pictures stay where they are)
const KEEP: usize = 300;
const COMFY_WAIT: Duration = Duration::from_secs(1800);
// The wait for ComfyUI, and ten minutes for the writing itself. One deadline also bounds the time
// spent behind other jobs in the queue.
const WRITE_TIMEOUT: Duration = Duration::from_secs(COMFY_WAIT.as_secs() + 600);

#[derive(Clone)]
struct Job {
    sdxl: crate::sdxl::Options,
    id: String,
    /// ComfyUI's number: the queue runs the lowest first (a prompt queued at the front takes
    /// minus the next number)
    number: f64,
    graph: Value,
    /// PNG text chunks from extra_data.extra_pnginfo, already ASCII JSON
    extra: Vec<(String, String)>,
    /// ComfyUI's extra_data as its queue and history show it: client_id, extra_pnginfo,
    /// create_time (ms) and the rest of what the client sent, less the sensitive keys
    extra_data: Value,
    /// the output nodes to run (ComfyUI's outputs_to_execute)
    outputs: Vec<String>,
}

impl Job {
    /// ComfyUI's queue item: [number, prompt_id, prompt, extra_data, outputs_to_execute]
    fn item(&self) -> Value {
        json!([number_json(self.number), self.id, self.graph, self.extra_data, self.outputs])
    }

    /// The websocket client its events go to
    fn client(&self) -> Option<&str> {
        self.extra_data["client_id"].as_str().filter(|c| !c.is_empty())
    }

    /// Sent by the ComfyUI node pack from inside a running ComfyUI job (`extra_data.rustyui_from_comfyui`):
    /// ComfyUI's queue stays busy until this prompt is done, so waiting for it would wait for itself.
    /// The node unloads ComfyUI's models before it sends the prompt.
    fn sent_by_comfyui(&self) -> bool {
        truthy(&self.extra_data["rustyui_from_comfyui"])
    }
}

/// A number as Python's json writes it: a whole one stays an int
fn number_json(n: f64) -> Value {
    if n.fract() == 0.0 && n.abs() < 9.0e15 {
        json!(n as i64)
    } else {
        json!(n)
    }
}

/// Python's truth of a JSON value ("clear": true, 1, "yes", ...)
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A request for the prompt writer, answered on `reply` by the worker.
struct WriteJob {
    id: String,
    deadline: Instant,
    idea: String,
    current: String,
    reply: std::sync::mpsc::Sender<std::result::Result<crate::writer::Written, String>>,
}

impl WriteJob {
    fn check_deadline(&self) -> Result<()> {
        anyhow::ensure!(Instant::now() < self.deadline, "prompt writer request expired");
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Release {
    Gpu,
    All,
}

#[derive(Default, PartialEq, Eq)]
enum Phase {
    #[default]
    Stopped,
    Active,
    Offloaded,
}

/// The worker can wait without a GPU session while holding only the raw
/// files requested by /rustyui/offload. All transitions hold the state lock.
#[derive(Default)]
struct Worker {
    phase: Phase,
    release: Option<Release>,
    checkpoint_bytes: usize,
}

impl Worker {
    fn request_offload(&mut self, busy: bool) -> Option<usize> {
        if busy || self.release == Some(Release::All) || self.checkpoint_bytes == 0 {
            return None;
        }
        match self.phase {
            Phase::Stopped => return None,
            Phase::Active => self.release = Some(Release::Gpu),
            Phase::Offloaded => {}
        }
        Some(self.checkpoint_bytes)
    }

    /// Keep a full release visible until cleanup has finished. Otherwise
    /// a simultaneous offload could promise to keep a cache being dropped.
    fn keep_checkpoints(&mut self, idle: bool) -> bool {
        if idle {
            self.release = Some(Release::All);
        }
        self.release == Some(Release::Gpu)
    }
}

struct State {
    queue: VecDeque<Job>,
    /// prompt-writer requests, served before the next render (they are short and someone waits)
    writes: VecDeque<WriteJob>,
    running: Option<Job>,
    /// ComfyUI's history, for the tools and the editor: the last 500, in memory, `order` oldest first
    history: HashMap<String, Value>,
    order: VecDeque<String>,
    /// ComfyUI's prompt counter (the next number)
    number: u64,
    last: Instant,
    worker: Worker,
    /// the editor's history: every prompt run here, oldest first, kept in a file
    /// {id, number, title, queued, status, outputs, error, seconds, finished, graph, workflow}
    ui: Vec<Value>,
    /// bumped after persisting a change to `ui`, so the editor refetches only then
    ui_version: u64,
    /// whether a worker has run in this process: its CUDA context stays until the process exits
    cuda: bool,
}

impl State {
    fn new(ui: Vec<Value>) -> Self {
        Self {
            queue: VecDeque::new(),
            writes: VecDeque::new(),
            running: None,
            history: HashMap::new(),
            order: VecDeque::new(),
            number: 0,
            last: Instant::now(),
            worker: Worker::default(),
            ui,
            // from the clock, so an open editor sees a restart as a change
            ui_version: (now() * 1000.0) as u64,
            cuda: false,
        }
    }

    fn next_job(&mut self) -> Option<Next> {
        // A /free ends this session before either queue can claim the card. An offload only
        // offers an idle card, so work that came after it goes first.
        if self.worker.release == Some(Release::All) {
            return None;
        }
        let next = match self.writes.pop_front() {
            Some(w) => Next::Write(w),
            None => Next::Render(self.queue.pop_front()?),
        };
        self.worker.release = None;
        Some(next)
    }

    fn cancel_write(&mut self, id: &str) {
        self.writes.retain(|w| w.id != id);
    }
}

struct Server {
    sdxl: crate::sdxl::Options,
    st: Mutex<State>,
    cv: Condvar,
    /// when the last request came in, and how many are being answered (for --exit-idle)
    last_request: Mutex<Instant>,
    /// the same, leaving out an open editor's polling (status, history, progress, queue)
    last_use: Mutex<Instant>,
    in_flight: std::sync::atomic::AtomicUsize,
    out: PathBuf,
    models: PathBuf,
    idle: u64,
    frontend: Option<PathBuf>,
    ui_file: PathBuf,
    /// the SaveImage prefix the editor starts from (a machine that mirrors its renders to another
    /// can give its own, so the two never write the same name)
    prefix: String,
    /// `HOST:DIR`: every render is also copied there, below the same subfolder (`--mirror`)
    mirror: Option<String>,
    /// the prompt writer's model and tokenizer files (`--writer`), when this backend has one
    writer: Option<(PathBuf, PathBuf)>,
    /// `--no-video`: no LTX nodes here
    no_video: bool,
}

/// `rustyui-backend serve`'s flags.
pub struct Options {
    pub sdxl: crate::sdxl::Options,
    pub listen: String,
    pub out: PathBuf,
    pub idle: u64,
    /// seconds with no request and nothing queued, running or loaded before the process exits
    /// (only when systemd started it, unless given)
    pub exit_idle: Option<u64>,
    pub frontend: Option<PathBuf>,
    pub prefix: String,
    pub mirror: Option<String>,
    pub writer: Option<(PathBuf, PathBuf)>,
    /// neither list nor run the video nodes (`--no-video`, for a machine whose card should only do
    /// images), apart from those an image graph uses too
    pub no_video: bool,
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// A random (version 4) UUID, as ComfyUI's uuid.uuid4() makes a prompt's id
fn new_id() -> String {
    let mut b = [0u8; 16];
    if let Ok(mut f) = fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut b);
    }
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &h[0..8], &h[8..12], &h[12..16], &h[16..20], &h[20..32])
}

fn outputs_of(graph: &Value) -> Vec<String> {
    graph
        .as_object()
        .map(|m| m.iter().filter(|(_, n)| graph::OUTPUT_NODES.iter().any(|o| n["class_type"] == *o)).map(|(k, _)| k.clone()).collect())
        .unwrap_or_default()
}

/// A name for a prompt the editor did not title: its SaveImage prefix
fn title_of(graph: &Value) -> Value {
    graph
        .as_object()
        .into_iter()
        .flatten()
        .find(|(_, n)| graph::OUTPUT_NODES.iter().any(|o| n["class_type"] == *o))
        .and_then(|(_, n)| n["inputs"]["filename_prefix"].as_str())
        .map(|p| json!(p))
        .unwrap_or(Value::Null)
}

// ── the editor's history ─────────────────────────────────────────────────────

fn unfinished(e: &Value) -> bool {
    matches!(e["status"].as_str(), Some("queued") | Some("running"))
}

/// The history the last run left; what was still queued or running then is lost. A file that
/// cannot be read is set aside, not written over with an empty one by the next prompt.
fn load_ui(file: &Path) -> Vec<Value> {
    let bytes = match fs::read(file) {
        Ok(b) => b,
        Err(e) => {
            if e.kind() != std::io::ErrorKind::NotFound {
                eprintln!("[rustyui] could not read the history in {}: {e}", file.display());
            }
            return vec![];
        }
    };
    let mut ui: Vec<Value> = serde_json::from_slice(&bytes).unwrap_or_else(|e| {
        let aside = file.with_extension(format!("json.unreadable-{}", now() as u64));
        let kept =
            fs::rename(file, &aside).map_or_else(|e| format!("could not be set aside: {e}"), |_| format!("is now {}", aside.display()));
        eprintln!("[rustyui] the history in {} is not readable ({e}); it {kept}, and a new one starts", file.display());
        vec![]
    });
    for e in ui.iter_mut().filter(|e| unfinished(e)) {
        e["status"] = json!("lost");
        e["error"] = json!("the backend stopped before this prompt finished; its picture, if any, is in the output folder");
    }
    ui
}

fn save_ui(srv: &Server, s: &mut State) {
    // the oldest go first, but never one still to run: its picture would have no entry to go in
    let mut excess = s.ui.len().saturating_sub(KEEP);
    s.ui.retain(|e| {
        let drop = excess > 0 && !unfinished(e);
        excess -= drop as usize;
        !drop
    });
    let tmp = srv.ui_file.with_extension("json.tmp");
    let persist = || -> std::io::Result<()> {
        if let Some(dir) = srv.ui_file.parent() {
            fs::create_dir_all(dir)?;
        }
        let mut file = fs::File::create(&tmp)?;
        file.write_all(&serde_json::to_vec(&s.ui)?)?;
        file.sync_all()?; // else a power cut can leave the new name on an empty file
        fs::rename(&tmp, &srv.ui_file)
    };
    match persist() {
        Ok(()) => s.ui_version += 1,
        Err(err) => {
            let _ = fs::remove_file(tmp);
            eprintln!("[rustyui] could not save history to {}: {err}", srv.ui_file.display());
        }
    }
}

/// Changes an entry; the caller saves. False when it is no longer listed.
fn ui_set(s: &mut State, id: &str, fields: Value) -> bool {
    let Some(e) = s.ui.iter_mut().find(|e| e["id"] == id) else { return false };
    for (k, v) in fields.as_object().into_iter().flatten() {
        e[k] = v.clone();
    }
    true
}

fn ui_update(srv: &Server, s: &mut State, id: &str, fields: Value) {
    if ui_set(s, id, fields) {
        save_ui(srv, s);
    }
}

/// Ends a prompt that did not run to its end: an entry in both histories, whether it waited too
/// long for the card, was stopped or taken off the queue, or its worker went down. One that was
/// stopped is an "error" too, as in ComfyUI (clients wait for success or error, and know no third),
/// and says `cancelled` besides.
fn end_unfinished(srv: &Server, s: &mut State, job: &Job, e: &anyhow::Error) {
    let cancelled = e.chain().any(|c| c.is::<Interrupted>());
    let reason = if cancelled { Interrupted.to_string() } else { format!("{e:#}") };
    let (event, mut data) =
        if cancelled { ("execution_interrupted", json!({})) } else { ("execution_error", json!({"exception_message": reason})) };
    data["prompt_id"] = json!(job.id);
    data["node_id"] = Value::Null;
    data["node_type"] = Value::Null;
    data["executed"] = json!([]);
    data["timestamp"] = json!((now() * 1000.0) as u64);
    record(s, job, json!({}), json!({}), false, vec![json!([event, data])]);
    let ui =
        json!({"status": "error", "outputs": [], "error": reason, "cancelled": cancelled, "node": null, "seconds": 0.0, "finished": now()});
    ui_update(srv, s, &job.id, ui);
    s.last = Instant::now();
}

/// The running prompt's end when it never got as far as its graph, or its worker went down.
fn abort_render(srv: &Server, s: &mut State, reason: &anyhow::Error) {
    if let Some(job) = s.running.take() {
        crate::progress::forget_stop(&job.id);
        end_unfinished(srv, s, &job, reason);
        emit_status(s.queue.len());
    }
}

/// Takes the prompts `ids` off the queue, and stops the one running if it is among them (it gets
/// its history entry when the worker lets go of it). Answers how many that was.
fn cancel(srv: &Server, s: &mut State, ids: &[String]) -> usize {
    let wanted = |id: &str| ids.iter().any(|i| i == id);
    let (gone, kept): (Vec<Job>, Vec<Job>) = s.queue.drain(..).partition(|j| wanted(&j.id));
    s.queue = kept.into();
    for j in &gone {
        end_unfinished(srv, s, j, &Interrupted.into());
    }
    let running = s.running.as_ref().map(|j| j.id.clone()).filter(|id| wanted(id));
    if let Some(id) = &running {
        stop_running(id);
    }
    if !gone.is_empty() {
        emit_status(s.queue.len() + usize::from(s.running.is_some()));
    }
    gone.len() + usize::from(running.is_some())
}

/// The strings of a list in a request's body.
fn strings(v: &Value) -> Vec<String> {
    v.as_array().into_iter().flatten().filter_map(|v| v.as_str().map(str::to_string)).collect()
}

// ── the worker ───────────────────────────────────────────────────────────────

/// Waits for ComfyUI on this card to finish what it is doing, then asks it to unload.
fn comfy_yield(current: &dyn Fn() -> Result<()>) -> Result<()> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(5)).build();
    let deadline = Instant::now() + COMFY_WAIT;
    loop {
        current()?;
        match agent.get(&format!("{COMFY}/queue")).call().ok().and_then(|r| r.into_json::<Value>().ok()) {
            Some(q) => {
                let busy = q["queue_running"].as_array().map_or(0, Vec::len) + q["queue_pending"].as_array().map_or(0, Vec::len);
                if busy == 0 {
                    break;
                }
                anyhow::ensure!(Instant::now() < deadline, "ComfyUI is still using the card");
                eprintln!("[rustyui] ComfyUI is busy with {busy} job(s); waiting");
                thread::sleep(Duration::from_secs(3));
            }
            None => return Ok(()), // not running: nothing to wait for or free
        }
    }
    current()?;
    let _ = agent.post(&format!("{COMFY}/free")).send_json(json!({"unload_models": true, "free_memory": true}));
    Ok(())
}

/// Starts a worker when there is work and none is up. Call with the state locked.
fn wake(srv: &Arc<Server>, s: &mut State) {
    srv.cv.notify_all();
    if s.worker.phase == Phase::Stopped && (!s.queue.is_empty() || !s.writes.is_empty()) {
        s.worker.phase = Phase::Active;
        s.cuda = true;
        let srv = srv.clone();
        thread::spawn(move || worker(srv));
    }
}

/// The engine recurses along a graph's links (Engine::signature, under a KiB a node), as deep as
/// validate.rs lets a graph be: more than a thread's usual 2 MiB holds. Only what is used takes
/// memory.
const SESSION_STACK: usize = 64 << 20;

struct SessionEnd {
    why: String,
    ending: Instant,
    checkpoints: Vec<crate::model::File>,
}

/// Each GPU session runs on an inner thread, so its thread-locals (cuBLAS, cuBLASLt and
/// cuDNN handles and their workspaces) are gone when it ends, then candle's cached kernel
/// parameters. What stays is the CUDA context itself, about 220 MiB: cuBLAS and cuDNN keep
/// their own (static) CUDA runtime, which holds it until the process exits, as ComfyUI's does.
/// The worker is marked down only after all that, and a prompt that came meanwhile starts the
/// next session.
fn worker(srv: Arc<Server>) {
    let mut files = vec![];
    'sessions: loop {
        let SessionEnd { why, ending, checkpoints } = {
            let srv = srv.clone();
            let session = thread::Builder::new().name("session".into()).stack_size(SESSION_STACK);
            session.spawn(move || run_jobs(&srv, files)).expect("starting a session").join().unwrap_or_else(|_| SessionEnd {
                why: "a job panicked".into(),
                ending: Instant::now(),
                checkpoints: vec![],
            })
        };
        candle_core::cuda_backend::clear_param_cache();
        eprintln!("[rustyui] {why}: models released, session ended in {:.1} ms", ending.elapsed().as_secs_f64() * 1e3);
        let mut s = srv.st.lock().unwrap_or_else(|poisoned| {
            srv.st.clear_poison();
            poisoned.into_inner()
        });
        close_session(&srv, &mut s, &why);
        if !checkpoints.is_empty() {
            s.worker.checkpoint_bytes = checkpoints.iter().map(|f| f.cached_bytes()).sum();
            s.worker.phase = Phase::Offloaded;
            // The same idle deadline still applies. A full release wins
            // even if it arrived while the CUDA thread was shutting down.
            while s.worker.release != Some(Release::All) && s.last.elapsed() < Duration::from_secs(srv.idle) {
                if !s.queue.is_empty() || !s.writes.is_empty() {
                    s.worker.phase = Phase::Active;
                    s.worker.release = None;
                    files = checkpoints;
                    continue 'sessions;
                }
                s = srv.cv.wait_timeout(s, Duration::from_secs(1)).unwrap().0;
            }
            s.worker.release = Some(Release::All);
            drop(s);
            drop(checkpoints);
            s = srv.st.lock().unwrap();
        }
        s.worker = Worker::default();
        // A prompt may have arrived during cleanup.
        wake(&srv, &mut s);
        return;
    }
}

/// What a session leaves behind when its job panicked: the prompt it was running ends as failed
fn close_session(srv: &Server, s: &mut State, why: &str) {
    if s.running.is_some() {
        crate::progress::done();
        abort_render(srv, s, &anyhow::anyhow!("{why}"));
    }
}

enum Next {
    Render(Job),
    Write(WriteJob),
}

/// Runs the queue until `idle` seconds pass without work or a /free, and says which and when it
/// decided to stop.
fn run_jobs(srv: &Arc<Server>, mut checkpoints: Vec<crate::model::File>) -> SessionEnd {
    let mut engine: Option<Engine> = None;
    let mut writer: Option<crate::writer::Writer> = None;
    loop {
        let next = {
            let mut s = srv.st.lock().unwrap();
            loop {
                match s.next_job() {
                    Some(Next::Write(w)) => {
                        s.worker.checkpoint_bytes = 0;
                        break Next::Write(w);
                    }
                    Some(Next::Render(j)) => {
                        emit_status(s.queue.len() + 1);
                        s.running = Some(j.clone());
                        ui_update(srv, &mut s, &j.id, json!({"status": "running", "started": now()}));
                        break Next::Render(j);
                    }
                    None => {}
                }
                let idle = s.last.elapsed() > Duration::from_secs(srv.idle);
                if idle || s.worker.release.is_some() {
                    let ending = Instant::now();
                    let keep = s.worker.keep_checkpoints(idle);
                    drop(s);
                    let checkpoints = if keep { engine.as_mut().map(Engine::take_checkpoints).unwrap_or_default() } else { vec![] };
                    drop(engine);
                    drop(writer);
                    let why = if idle {
                        format!("idle for {}s", srv.idle)
                    } else if keep {
                        "asked to offload".into()
                    } else {
                        "asked to free".into()
                    };
                    return SessionEnd { why, ending, checkpoints };
                }
                s = srv.cv.wait_timeout(s, Duration::from_secs(1)).unwrap().0;
            }
        };
        // A writer may time out after dequeue, while it waits for ComfyUI, and a render may be
        // stopped there.
        let current = || match &next {
            Next::Write(w) => w.check_deadline(),
            Next::Render(j) => crate::progress::check_waiting(&j.id),
        };
        let yielded = if matches!(&next, Next::Render(j) if j.sent_by_comfyui()) { Ok(()) } else { comfy_yield(&current) };
        let ready = yielded.and_then(|_| current());
        let job = match next {
            Next::Write(w) => {
                let answer = ready.and_then(|_| {
                    let (model, tokenizer) = srv.writer.clone().ok_or_else(|| anyhow::anyhow!("this backend has no prompt writer"))?;
                    // the writer and a render take turns on the card: the 12B holds about 14 GB
                    checkpoints.clear();
                    engine = None;
                    if writer.is_none() {
                        writer = Some(crate::writer::Writer::load(&model, &tokenizer, &candle_core::Device::new_cuda(0)?)?);
                    }
                    w.check_deadline()?;
                    let seed = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
                    writer.as_mut().unwrap().write(&w.idea, &w.current, seed)
                });
                if let Ok(r) = &answer {
                    eprintln!("[rustyui] wrote a prompt: {} tokens in {:.1}s", r.tokens, r.seconds);
                }
                let _ = w.reply.send(answer.map_err(|e| format!("{e:#}")));
                srv.st.lock().unwrap().last = Instant::now();
                continue;
            }
            Next::Render(job) => job,
        };
        if let Err(e) = ready {
            // stopped while it waited, or ComfyUI never let the card go
            eprintln!("[rustyui] {} not rendered: {e:#}", job.id);
            abort_render(srv, &mut srv.st.lock().unwrap(), &e);
            continue;
        }
        use crate::progress::Outcome;
        // a render does not share the card with the writer (reloaded in a few seconds when asked)
        writer = None;
        crate::progress::start(&job.id, job.client());
        let t = Instant::now();
        let out_dir = srv.out.clone();
        let temp_dir = srv.models.parent().unwrap_or(&srv.models).join("temp");
        // each output node's files go out as it finishes, as ComfyUI's executed messages do
        let each = |node: &str, files: &[PathBuf]| {
            if !files.is_empty() {
                crate::progress::executed(node, &output_of(files, &out_dir, &temp_dir));
            }
        };
        let result = (|| {
            // Keep weights across replay toggles. Precision, scheduling and
            // residency changes still start a clean session.
            if engine.as_mut().is_some_and(|e| !e.reconfigure(job.sdxl)) {
                engine = None;
            }
            if engine.is_none() {
                let mut fresh = Engine::new(&srv.out, job.sdxl)?;
                fresh.resume_checkpoints(std::mem::take(&mut checkpoints));
                engine = Some(fresh);
            }
            let e = engine.as_mut().unwrap();
            e.pnginfo = job.extra.clone();
            let result = e.run_outputs(job.graph.clone(), Some(&job.outputs), each);
            crate::profile::report();
            result
        })();
        let (node, class) = crate::progress::last_node().unwrap_or_default();
        let secs = t.elapsed().as_secs_f64();
        let (mut outputs, mut meta) = (serde_json::Map::new(), serde_json::Map::new());
        let (success, messages, ui) = match result {
            Ok(files) => {
                let mut ui_outputs = vec![];
                for (node, paths) in files.iter().filter(|(_, p)| !p.is_empty()) {
                    let output = output_of(paths, &srv.out, &temp_dir);
                    // rustyui's own history lists what was saved, not the previews
                    for img in output["images"].as_array().into_iter().flatten().filter(|i| i["type"] == "output") {
                        ui_outputs.push(json!({"node": node, "filename": img["filename"], "subfolder": img["subfolder"]}));
                    }
                    meta.insert(node.clone(), json!({"node_id": node, "display_node": node, "parent_node": null, "real_node_id": node}));
                    outputs.insert(node.clone(), output);
                }
                let messages = crate::progress::finished(Outcome::Success);
                if let Some(e) = engine.as_ref() {
                    let parts: Vec<String> = e.timings.iter().map(|(w, s)| format!("{w} {s:.2}s")).collect();
                    eprintln!("[rustyui] {} done in {secs:.1}s: {}", job.id, parts.join(", "));
                }
                if let Some(dest) = srv.mirror.clone() {
                    let (out, files): (PathBuf, Vec<PathBuf>) = (srv.out.clone(), files_of(&outputs, &srv.out));
                    thread::spawn(move || mirror(&dest, &out, &files));
                }
                (true, messages, json!({"status": "success", "outputs": ui_outputs, "error": null, "seconds": secs, "finished": now()}))
            }
            Err(e) => {
                let msg = format!("{e:#}");
                let cancelled = e.chain().any(|c| c.is::<Interrupted>());
                let messages = if cancelled {
                    eprintln!("[rustyui] {} interrupted after {secs:.1}s, in node {node} ({class})", job.id);
                    crate::progress::finished(Outcome::Interrupted(&node, &class))
                } else {
                    eprintln!("[rustyui] {} failed after {secs:.1}s: {msg}", job.id);
                    crate::progress::finished(Outcome::Error(&node, &class, &msg))
                };
                let at = (!node.is_empty()).then_some(&node);
                (
                    false,
                    messages,
                    json!({"status": "error", "outputs": [], "error": msg, "cancelled": cancelled, "node": at, "seconds": secs, "finished": now()}),
                )
            }
        };
        // ComfyUI's order: the history entry, then the queue's status to everyone, then the client
        // is told the prompt is done
        let mut s = srv.st.lock().unwrap();
        s.running = None;
        s.worker.checkpoint_bytes = engine.as_ref().map_or(0, Engine::checkpoint_bytes);
        record(&mut s, &job, Value::Object(outputs), Value::Object(meta), success, messages);
        emit_status(s.queue.len());
        ui_update(srv, &mut s, &job.id, ui);
        s.last = Instant::now();
        drop(s);
        crate::progress::done();
    }
}

/// A finished prompt's history entry, as ComfyUI's task_done writes it; the newest 500 are kept
fn record(s: &mut State, job: &Job, outputs: Value, meta: Value, success: bool, messages: Vec<Value>) {
    let status = json!({"status_str": if success { "success" } else { "error" }, "completed": success, "messages": messages});
    s.history.insert(job.id.clone(), json!({"prompt": job.item(), "outputs": outputs, "status": status, "meta": meta}));
    s.order.retain(|o| o != &job.id);
    s.order.push_back(job.id.clone());
    while s.order.len() > 500 {
        if let Some(old) = s.order.pop_front() {
            s.history.remove(&old);
        }
    }
}

/// An output node's files as ComfyUI's history and executed messages list them; a video goes
/// under "images" too, flagged as ComfyUI's SaveVideo flags it
fn output_of(files: &[PathBuf], out: &Path, temp: &Path) -> Value {
    let images: Vec<Value> = files
        .iter()
        .map(|p| {
            // a PreviewImage's pictures are in the temp folder, and say so
            let (ty, base) = if p.starts_with(out) || !p.starts_with(temp) { ("output", out) } else { ("temp", temp) };
            let sub = p.parent().and_then(|d| d.strip_prefix(base).ok()).map(|d| d.to_string_lossy().to_string()).unwrap_or_default();
            json!({"filename": p.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default(), "subfolder": sub, "type": ty})
        })
        .collect();
    if files.iter().any(|p| p.extension().is_some_and(|e| e == "mp4")) {
        json!({"images": images, "animated": [true]})
    } else {
        json!({"images": images})
    }
}

/// Stops the prompt the worker has: at its next step or node once it has started, else as soon
/// as it starts (it may still be waiting for ComfyUI or the card)
fn stop_running(id: &str) {
    crate::progress::stop(id);
}

/// GET /history: ComfyUI's get_history, oldest first; with max_items and no offset, the newest
/// max_items
fn history_page(s: &State, max_items: Option<usize>, offset: Option<i64>) -> Value {
    let mut offset = offset.unwrap_or(-1);
    if offset < 0 {
        if let Some(m) = max_items {
            offset = s.order.len() as i64 - m as i64;
        }
    }
    let mut out = serde_json::Map::new();
    for (i, id) in s.order.iter().enumerate() {
        if i as i64 >= offset {
            if let Some(e) = s.history.get(id) {
                out.insert(id.clone(), e.clone());
            }
            if max_items.is_some_and(|m| out.len() >= m) {
                break;
            }
        }
    }
    Value::Object(out)
}

/// The files a job's ComfyUI outputs name, below `out`.
fn files_of(outputs: &serde_json::Map<String, Value>, out: &Path) -> Vec<PathBuf> {
    outputs
        .values()
        .flat_map(|o| o["images"].as_array().cloned().unwrap_or_default())
        .filter(|i| i["type"] == "output")
        .filter_map(|i| Some(out.join(i["subfolder"].as_str()?).join(i["filename"].as_str()?)))
        .collect()
}

/// rsync's arguments for copying `rel` (below the output folder) to the same place below `dest`
/// (`HOST:DIR`). Never overwrites: a name already there stays as it is. -i says what it did.
fn mirror_args(dest: &str, file: &Path, rel: &Path) -> Vec<String> {
    let target = format!("{}/{}", dest.trim_end_matches('/'), rel.to_string_lossy());
    vec![
        "-i".into(),
        "--ignore-existing".into(),
        "--mkpath".into(),
        "--chmod=F644".into(),
        "--timeout=60".into(),
        "-e".into(),
        "ssh -o BatchMode=yes -o ConnectTimeout=10".into(),
        file.to_string_lossy().into(),
        target,
    ]
}

/// Copies finished renders to another machine's output folder (`--mirror host:ComfyUI/output`),
/// so a render made here also shows up there. Never
/// fatal, never overwrites, and says what happened to each file.
fn mirror(dest: &str, out: &Path, files: &[PathBuf]) {
    for file in files {
        let Ok(rel) = file.strip_prefix(out) else { continue };
        match std::process::Command::new("rsync").args(mirror_args(dest, file, rel)).output() {
            Ok(o) if o.status.success() && o.stdout.is_empty() => {
                eprintln!("[rustyui] {} is already in {dest}; that one was left as it is", rel.display())
            }
            Ok(o) if o.status.success() => eprintln!("[rustyui] {} copied to {dest}", rel.display()),
            Ok(o) => eprintln!("[rustyui] {} not copied to {dest}: {}", rel.display(), String::from_utf8_lossy(&o.stderr).trim()),
            Err(e) => eprintln!("[rustyui] {} not copied to {dest}: rsync: {e}", rel.display()),
        }
    }
}

/// A PNG of the output folder made `width` wide (never wider than it was); other pictures as they are.
fn thumbnail(file: &Path, width: usize) -> Result<(&'static str, Vec<u8>)> {
    let ext = file.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
    if ext == "mp4" || ext == "webm" {
        // a video's first frame, `width` wide (never wider than the video), as a PNG
        let out = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(file)
            .args(["-frames:v", "1", "-vf", &format!("scale='min({width},iw)':-2"), "-f", "image2pipe", "-vcodec", "png", "-"])
            .output()?;
        anyhow::ensure!(out.status.success() && !out.stdout.is_empty(), "ffmpeg could not read {}", file.display());
        return Ok(("image/png", out.stdout));
    }
    if ext != "png" {
        let ctype = if ext == "webp" { "image/webp" } else { "image/jpeg" };
        return Ok((ctype, fs::read(file)?));
    }
    let img = crate::image::read_png(file)?;
    let (w, h) = (img.width as usize, img.height as usize);
    if w <= width {
        return Ok(("image/png", fs::read(file)?));
    }
    let height = ((h * width) as f64 / w as f64).round().max(1.0) as usize;
    let small = crate::resample::resize_lanczos(&img.rgb, w, h, width, height);
    Ok(("image/png", crate::image::encode_png(&small, width as u32, height as u32)?))
}

// ── what the API lists ───────────────────────────────────────────────────────

/// Files under `dir` (following symlinks) with one of the extensions, as ComfyUI lists them:
/// relative paths with forward slashes, sorted.
fn list(dir: &Path, exts: &[&str]) -> Vec<String> {
    fn walk(base: &Path, d: &Path, exts: &[&str], out: &mut Vec<String>, depth: usize) {
        let Ok(rd) = fs::read_dir(d) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                if depth < 8 {
                    walk(base, &p, exts, out, depth + 1);
                }
            } else if p.is_file() {
                let name = p.file_name().map(|f| f.to_string_lossy().to_lowercase()).unwrap_or_default();
                if exts.iter().any(|x| name.ends_with(x)) {
                    if let Ok(rel) = p.strip_prefix(base) {
                        out.push(rel.to_string_lossy().replace('\\', "/"));
                    }
                }
            }
        }
    }
    let mut out = vec![];
    walk(dir, dir, exts, &mut out, 0);
    out.sort();
    out
}

/// ComfyUI's /object_info for the nodes the backend implements: each input's type, default and
/// range, combos of what is installed (or of what the backend supports, for samplers and the
/// like), the outputs, and input_order (serde_json sorts object keys, so order travels apart).
/// `prefix` is the SaveImage prefix the editor starts from (`--prefix`).
fn object_info(models: &Path, node: Option<&str>, prefix: &str, no_video: bool) -> Value {
    let files = |dir: &str, exts: &[&str]| json!([list(&models.join(dir), exts)]);
    let ty = |t: &str| json!([t]);
    let int = |d: i64, min: i64, max: i64| json!(["INT", {"default": d, "min": min, "max": max, "step": 1}]);
    let float =
        |d: f64, min: f64, max: f64, step: f64| json!(["FLOAT", {"default": d, "min": min, "max": max, "step": step, "round": 0.01}]);
    let strength = || float(1.0, -100.0, 100.0, 0.01);
    let size = |d: i64, step: i64| json!(["INT", {"default": d, "min": 16, "max": 16384, "step": step}]);
    // (class, display name, category, description, inputs in order, outputs)
    let nodes: Vec<(&str, &str, &str, &str, Vec<(&str, Value)>, Vec<&str>)> = vec![
        (
            "CheckpointLoaderSimple",
            "Load Checkpoint",
            "loaders",
            "An SDXL checkpoint: its model, text encoders and VAE.",
            vec![("ckpt_name", files("checkpoints", &[".safetensors", ".ckpt"]))],
            vec!["MODEL", "CLIP", "VAE"],
        ),
        (
            "LoraLoader",
            "Load LoRA",
            "loaders",
            "A LoRA folded into the model and the text encoders.",
            vec![
                ("model", ty("MODEL")),
                ("clip", ty("CLIP")),
                ("lora_name", files("loras", &[".safetensors"])),
                ("strength_model", strength()),
                ("strength_clip", strength()),
            ],
            vec!["MODEL", "CLIP"],
        ),
        (
            "LoraLoaderModelOnly",
            "Load LoRA (model only)",
            "loaders",
            "A LoRA folded into the model only.",
            vec![("model", ty("MODEL")), ("lora_name", files("loras", &[".safetensors"])), ("strength_model", strength())],
            vec!["MODEL"],
        ),
        (
            "CLIPSetLastLayer",
            "CLIP Set Last Layer",
            "conditioning",
            "Which text-encoder layer the prompt is read from (-2 is SDXL's usual).",
            vec![("clip", ty("CLIP")), ("stop_at_clip_layer", int(-1, -24, -1))],
            vec!["CLIP"],
        ),
        (
            "CLIPTextEncode",
            "CLIP Text Encode (Prompt)",
            "conditioning",
            "A prompt, with ComfyUI's (word:1.2) weights and embedding:name.",
            vec![("text", json!(["STRING", {"multiline": true, "dynamicPrompts": true}])), ("clip", ty("CLIP"))],
            vec!["CONDITIONING"],
        ),
        (
            "CLIPTextEncodeSDXL",
            "CLIP Text Encode (SDXL)",
            "conditioning",
            "A prompt for each of SDXL's text encoders, and the size and crop SDXL is conditioned on.",
            vec![
                ("clip", ty("CLIP")),
                ("width", json!(["INT", {"default": 1024, "min": 0, "max": 16384}])),
                ("height", json!(["INT", {"default": 1024, "min": 0, "max": 16384}])),
                ("crop_w", json!(["INT", {"default": 0, "min": 0, "max": 16384, "advanced": true}])),
                ("crop_h", json!(["INT", {"default": 0, "min": 0, "max": 16384, "advanced": true}])),
                ("target_width", json!(["INT", {"default": 1024, "min": 0, "max": 16384}])),
                ("target_height", json!(["INT", {"default": 1024, "min": 0, "max": 16384}])),
                ("text_g", json!(["STRING", {"multiline": true, "dynamicPrompts": true}])),
                ("text_l", json!(["STRING", {"multiline": true, "dynamicPrompts": true}])),
            ],
            vec!["CONDITIONING"],
        ),
        (
            "ConditioningConcat",
            "Conditioning (Concat)",
            "conditioning",
            "Two prompts joined end to end (what A1111's BREAK does).",
            vec![("conditioning_to", ty("CONDITIONING")), ("conditioning_from", ty("CONDITIONING"))],
            vec!["CONDITIONING"],
        ),
        (
            "EmptyLatentImage",
            "Empty Latent Image",
            "latent",
            "A blank latent of this size to sample into.",
            vec![("width", size(1024, 8)), ("height", size(1024, 8)), ("batch_size", int(1, 1, 4096))],
            vec!["LATENT"],
        ),
        (
            "KSampler",
            "KSampler",
            "sampling",
            "Denoises the latent with the model, guided by the prompts.",
            vec![
                ("model", ty("MODEL")),
                ("seed", json!(["INT", {"default": 0, "min": 0, "max": u64::MAX, "control_after_generate": true}])),
                ("steps", int(20, 1, 10000)),
                ("cfg", float(8.0, 0.0, 100.0, 0.1)),
                (
                    "sampler_name",
                    json!([[
                        "euler",
                        "euler_ancestral",
                        "euler_ancestral_cfg_pp",
                        "dpmpp_2m",
                        "dpmpp_2m_sde",
                        "dpmpp_2m_sde_gpu",
                        "er_sde"
                    ]]),
                ),
                ("scheduler", json!([["normal", "karras", "sgm_uniform", "simple", "beta"]])),
                ("positive", ty("CONDITIONING")),
                ("negative", ty("CONDITIONING")),
                ("latent_image", ty("LATENT")),
                ("denoise", float(1.0, 0.0, 1.0, 0.01)),
            ],
            vec!["LATENT"],
        ),
        (
            "KSamplerAdvanced",
            "KSampler (Advanced)",
            "sampling",
            "KSampler with the noise optional and the schedule cut to a range of its steps, for passes that hand a latent on.",
            vec![
                ("model", ty("MODEL")),
                ("add_noise", json!([["enable", "disable"], {"advanced": true}])),
                ("noise_seed", json!(["INT", {"default": 0, "min": 0, "max": u64::MAX, "control_after_generate": true}])),
                ("steps", int(20, 1, 10000)),
                ("cfg", float(8.0, 0.0, 100.0, 0.1)),
                (
                    "sampler_name",
                    json!([[
                        "euler",
                        "euler_ancestral",
                        "euler_ancestral_cfg_pp",
                        "dpmpp_2m",
                        "dpmpp_2m_sde",
                        "dpmpp_2m_sde_gpu",
                        "er_sde"
                    ]]),
                ),
                ("scheduler", json!([["normal", "karras", "sgm_uniform", "simple", "beta"]])),
                ("positive", ty("CONDITIONING")),
                ("negative", ty("CONDITIONING")),
                ("latent_image", ty("LATENT")),
                ("start_at_step", json!(["INT", {"default": 0, "min": 0, "max": 10000, "advanced": true}])),
                ("end_at_step", json!(["INT", {"default": 10000, "min": 0, "max": 10000, "advanced": true}])),
                ("return_with_leftover_noise", json!([["disable", "enable"], {"advanced": true}])),
            ],
            vec!["LATENT"],
        ),
        ("VAEDecode", "VAE Decode", "latent", "Latent to pixels.", vec![("samples", ty("LATENT")), ("vae", ty("VAE"))], vec!["IMAGE"]),
        (
            "VAEEncode",
            "VAE Encode",
            "latent",
            "Pixels to latent (for a second pass).",
            vec![("pixels", ty("IMAGE")), ("vae", ty("VAE"))],
            vec!["LATENT"],
        ),
        (
            "UpscaleModelLoader",
            "Load Upscale Model",
            "loaders",
            "An ESRGAN-family upscaler such as Remacri.",
            vec![("model_name", files("upscale_models", &[".pth", ".safetensors"]))],
            vec!["UPSCALE_MODEL"],
        ),
        (
            "ImageUpscaleWithModel",
            "Upscale Image (using Model)",
            "image/upscaling",
            "Upscales with the model, tiled 512/32 like ComfyUI.",
            vec![("upscale_model", ty("UPSCALE_MODEL")), ("image", ty("IMAGE"))],
            vec!["IMAGE"],
        ),
        (
            "ImageScale",
            "Upscale Image",
            "image/upscaling",
            "Resizes to an exact size (lanczos, as Pillow does it).",
            vec![
                ("image", ty("IMAGE")),
                ("upscale_method", json!([["lanczos", "nearest-exact", "bilinear", "bicubic"]])),
                ("width", json!(["INT", {"default": 512, "min": 0, "max": 16384, "step": 1}])),
                ("height", json!(["INT", {"default": 512, "min": 0, "max": 16384, "step": 1}])),
                ("crop", json!([["disabled", "center"]])),
            ],
            vec!["IMAGE"],
        ),
        (
            "ImageScaleToTotalPixels",
            "Scale Image to Total Pixels",
            "image/upscaling",
            "Resizes to about this many megapixels at the picture's aspect.",
            vec![
                ("image", ty("IMAGE")),
                ("upscale_method", json!([["lanczos", "nearest-exact", "bilinear", "bicubic"]])),
                ("megapixels", json!(["FLOAT", {"default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01}])),
                ("resolution_steps", json!(["INT", {"default": 1, "min": 1, "max": 256, "advanced": true}])),
            ],
            vec!["IMAGE"],
        ),
        (
            "SaveImage",
            "Save Image",
            "image",
            "Writes PNGs to the output folder, the graph inside each.",
            vec![("images", ty("IMAGE")), ("filename_prefix", json!(["STRING", {"default": prefix}]))],
            vec![],
        ),
    ];
    debug_assert!(nodes.iter().all(|n| graph::NODES.contains(&n.0)) && nodes.len() == graph::NODES.len());
    let mut all = serde_json::Map::new();
    for (class, display, category, description, inputs, outputs) in nodes {
        if node.is_some_and(|want| want != class) {
            continue;
        }
        let order: Vec<&str> = inputs.iter().map(|(n, _)| *n).collect();
        let required: serde_json::Map<String, Value> = inputs.into_iter().map(|(n, v)| (n.to_string(), v)).collect();
        let mut entry = json!({
            "input": {"required": required},
            "input_order": {"required": order},
            "output": outputs, "output_is_list": vec![false; outputs.len()], "output_name": outputs,
            "name": class, "display_name": display, "description": description, "category": category,
            "output_node": class == "SaveImage", "python_module": "rustyui-backend",
        });
        if class == "SaveImage" {
            entry["input"]["hidden"] = json!({"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"});
        }
        all.insert(class.to_string(), entry);
    }
    // the LTX and utility nodes: ComfyUI's own definitions (assets/comfy_object_info.json, taken
    // from its /object_info, choices cut to what rustyui runs and no file names kept), with the
    // file lists filled from this machine's folders
    let mut ltx: serde_json::Map<String, Value> = serde_json::from_str(COMFY_OBJECT_INFO).unwrap_or_default();
    let input_dir = models.parent().unwrap_or(models).join("input");
    // RIFE VFI's checkpoints sit in the custom node's own folder; the ones rife.rs runs
    let rife: Vec<String> = list(&models.parent().unwrap_or(models).join("custom_nodes/ComfyUI-Frame-Interpolation/ckpts/rife"), &[".pth"])
        .into_iter()
        .filter(|n| n == "rife47.pth" || n == "rife49.pth")
        .collect();
    // Depth Anything V2's checkpoints wherever depth_anything::checkpoint finds them (not the
    // Giant: its blocks are not ported)
    let depth: Vec<String> = ["depth_anything_v2_vitl.pth", "depth_anything_v2_vitb.pth", "depth_anything_v2_vits.pth"]
        .into_iter()
        .filter(|n| crate::depth_anything::checkpoint(models, n).is_ok())
        .map(String::from)
        .collect();
    // CLIPLoader: the text encoders rustyui loads through it, Qwen3-0.6B (Anima's), by their keys
    let qwen3: Vec<String> = list(&models.join("text_encoders"), &[".safetensors"])
        .into_iter()
        .filter(|n| {
            let Ok(st) = (unsafe { candle_core::safetensors::MmapedSafetensors::new(models.join("text_encoders").join(n)) }) else {
                return false;
            };
            st.get("model.layers.27.self_attn.q_norm.weight").is_ok()
                && st.get("model.layers.28.self_attn.q_norm.weight").is_err()
                && st.get("model.embed_tokens.weight").is_ok_and(|t| t.shape() == [151936, 1024])
        })
        .collect();
    let fill: [(&str, &str, Vec<String>); 15] = [
        ("CLIPLoader", "clip_name", qwen3),
        ("ControlNetLoader", "control_net_name", list(&models.join("controlnet"), &[".safetensors"])),
        ("CreateHookLora", "lora_name", list(&models.join("loras"), &[".safetensors"])),
        ("CreateHookLoraModelOnly", "lora_name", list(&models.join("loras"), &[".safetensors"])),
        ("LTXAVTextEncoderLoader", "text_encoder", list(&models.join("text_encoders"), &[".safetensors"])),
        ("LTXAVTextEncoderLoader", "ckpt_name", list(&models.join("checkpoints"), &[".safetensors", ".ckpt"])),
        (
            "UNETLoader",
            "unet_name",
            [list(&models.join("diffusion_models"), &[".safetensors"]), list(&models.join("unet"), &[".safetensors"])].concat(),
        ),
        ("VAELoader", "vae_name", list(&models.join("vae"), &[".safetensors"])),
        ("LTXVAudioVAELoader", "ckpt_name", list(&models.join("checkpoints"), &[".safetensors"])),
        ("LoadImage", "image", list(&input_dir, &[".png"])),
        ("LoadImageMask", "image", list(&input_dir, &[".png"])),
        ("LatentUpscaleModelLoader", "model_name", list(&models.join("latent_upscale_models"), &[".safetensors"])),
        ("KSamplerSelect", "sampler_name", vec!["euler".to_string(), "euler_ancestral".to_string()]),
        ("RIFE VFI", "ckpt_name", rife),
        ("DepthAnythingV2Preprocessor", "ckpt_name", depth),
    ];
    for (class, input, mut names) in fill {
        names.sort();
        names.dedup();
        let Some(inputs) = ltx.get_mut(class).and_then(|d| d.get_mut("input")) else { continue };
        let part = if inputs.get("required").and_then(|r| r.get(input)).is_some() { "required" } else { "optional" };
        if let Some(spec) = inputs.get_mut(part).and_then(|r| r.get_mut(input)) {
            set_choices(spec, names);
        }
    }
    let video = graph::LTX_NODES.iter().filter(|c| !no_video || graph::SHARED_NODES.contains(c));
    for class in video
        .chain(graph::UTIL_NODES.iter())
        .chain(graph::COND_NODES.iter())
        .chain(graph::IMPACT_NODES.iter())
        .chain(graph::TAC_NODES.iter())
        .chain(graph::IMAGE_NODES.iter())
        .chain(graph::ANIMA_NODES.iter())
    {
        if node.is_none_or(|want| want == *class) {
            if let Some(entry) = ltx.remove(*class) {
                all.insert(class.to_string(), entry);
            }
        }
    }
    Value::Object(all)
}

const COMFY_OBJECT_INFO: &str = include_str!("../assets/comfy_object_info.json");

/// A combo's choices, in either of ComfyUI's forms: `[[...], {..}]` or `["COMBO", {"options": [...]}]`
fn set_choices(spec: &mut Value, names: Vec<String>) {
    if spec[0].is_array() {
        spec[0] = json!(names);
    } else if spec[0] == "COMBO" {
        spec[1]["options"] = json!(names);
    }
}

/// Checks the nodes `ids` of a graph against what each takes, putting its numbers right
/// (validate.rs); answers ComfyUI's node_errors. The specs are /object_info's, without listing the
/// models folder: a file is looked up by its name.
fn check_inputs(graph: &mut Value, ids: &[String], models: &Path) -> serde_json::Map<String, Value> {
    static SPECS: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    let specs = SPECS.get_or_init(|| object_info(Path::new("/nonexistent"), None, "", false));
    graph.as_object_mut().map(|g| validate::inputs(g, ids, specs, models)).unwrap_or_default()
}

/// Every file name in the graph (an output prefix, a model) that would leave its folder, so a
/// graph is refused when it arrives rather than after it has rendered.
fn escaping_names(graph: &Value) -> Vec<String> {
    let mut bad = vec![];
    for (id, node) in graph.as_object().into_iter().flatten() {
        for key in
            ["filename_prefix", "ckpt_name", "lora_name", "model_name", "vae_name", "unet_name", "clip_name", "text_encoder", "image"]
        {
            if let Some(name) = node["inputs"].get(key).and_then(Value::as_str) {
                if crate::paths::contained(name).is_none() {
                    bad.push(format!("node {id} {key} {name:?}"));
                }
            }
        }
    }
    bad
}

// ── who may connect ──────────────────────────────────────────────────────────

/// `listen` resolved, and refused unless every address it names is loopback.
pub fn loopback_addr(listen: &str) -> Result<SocketAddr> {
    let addrs: Vec<SocketAddr> = listen.to_socket_addrs().with_context(|| format!("cannot resolve {listen}"))?.collect();
    match addrs.first() {
        Some(a) if addrs.iter().all(|a| a.ip().is_loopback()) => Ok(*a),
        _ => bail!("refusing to listen on {listen}: rustyui serves this box only (127.0.0.1 or [::1])"),
    }
}

fn header<'a>(req: &'a tiny_http::Request, name: &'static str) -> Option<&'a str> {
    req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str())
}

/// "127.0.0.1:8190", "[::1]:8190", "localhost" -> the name, without port or brackets.
fn host_name(host: &str) -> &str {
    match host.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => host.rsplit_once(':').map_or(host, |(name, _)| name),
    }
}

fn loopback_name(name: &str) -> bool {
    name.eq_ignore_ascii_case("localhost") || name.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Why this request is turned away, or None. `h` reads a header.
fn refusal(method: &str, path: &str, h: &dyn Fn(&'static str) -> Option<String>) -> Option<String> {
    let host = h("Host");
    if let Some(host) = &host {
        if !loopback_name(host_name(host)) {
            return Some(format!("Host {host} is not this box"));
        }
    }
    let open_editor = method == "GET"
        && matches!(path, "/" | "/index.html" | "/simple" | "/simple/" | "/simple/index.html")
        && h("Sec-Fetch-Mode").as_deref() == Some("navigate")
        && h("Sec-Fetch-Dest").is_none_or(|d| d == "document");
    if let Some(origin) = h("Origin") {
        let own = host.as_ref().map(|hh| format!("http://{hh}"));
        if Some(&origin) != own.as_ref() && !open_editor {
            return Some(format!("Origin {origin} is another site"));
        }
    }
    if let Some(site) = h("Sec-Fetch-Site") {
        if site != "same-origin" && site != "none" && !open_editor {
            return Some(format!("a {site} request"));
        }
    }
    None
}

// ── files below the output folder ────────────────────────────────────────────

/// `name` as a path that stays below the folder it is joined to: relative, no `..`, no root.
fn contained(name: &str) -> Option<PathBuf> {
    let p = Path::new(name);
    let plain = p.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    (plain && p.components().any(|c| matches!(c, Component::Normal(_)))).then(|| p.to_path_buf())
}

/// A picture /view may hand out: below its folder (output, input or temp) once symlinks are
/// followed, and an image or video by its extension.
fn picture(out: &Path, filename: &str, subfolder: &str) -> Option<PathBuf> {
    let rel = match (contained(filename), subfolder.is_empty()) {
        (Some(f), true) => f,
        (Some(f), false) => contained(subfolder)?.join(f),
        (None, _) => return None,
    };
    let real = fs::canonicalize(out.join(rel)).ok()?;
    let base = fs::canonicalize(out).ok()?;
    let ext = real.extension()?.to_str()?.to_ascii_lowercase();
    (real.starts_with(base) && real.is_file() && ["png", "jpg", "jpeg", "webp", "gif", "mp4", "webm"].contains(&ext.as_str()))
        .then_some(real)
}

fn query(q: &str, key: &str) -> String {
    q.split('&').find_map(|kv| kv.strip_prefix(&format!("{key}="))).map(percent_decode).unwrap_or_default()
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => match u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16) {
                Ok(v) => {
                    out.push(v);
                    i += 3;
                }
                Err(_) => {
                    out.push(b'%');
                    i += 1;
                }
            },
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).to_string()
}

// ── replies ──────────────────────────────────────────────────────────────────

/// ComfyUI's "status" websocket message: how many prompts are queued or running
fn emit_status(queue_remaining: usize) {
    crate::progress::emit("status", json!({"status": {"exec_info": {"queue_remaining": queue_remaining}}}));
}

/// GET /ws: ComfyUI's websocket. The connection is handed to a thread that greets the client with
/// its sid and the queue, and the server's feature flags (ComfyUI sends those in answer to the
/// client's, the one message a client sends, which this server does not read), then forwards
/// every event progress sends it (and pings while idle); a client that has gone is dropped at
/// the next write.
fn serve_ws(srv: &Arc<Server>, req: tiny_http::Request, q: &str) {
    let key = req.headers().iter().find(|h| h.field.equiv("Sec-WebSocket-Key")).map(|h| h.value.as_str().to_string());
    let Some(key) = key else { return reply(req, 400, "text/plain", b"not a websocket request".to_vec()) };
    let accept = tungstenite::handshake::derive_accept_key(key.as_bytes());
    let h = |k: &str, v: &str| tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap();
    let resp = tiny_http::Response::empty(tiny_http::StatusCode(101))
        .with_header(h("Upgrade", "websocket"))
        .with_header(h("Connection", "Upgrade"))
        .with_header(h("Sec-WebSocket-Accept", &accept));
    let stream = req.upgrade("websocket", resp);
    let sid = match query(q, "clientId") {
        id if !id.is_empty() => id,
        _ => new_id().replace('-', ""),
    };
    let remaining = {
        let s = srv.st.lock().unwrap();
        s.queue.len() + usize::from(s.running.is_some())
    };
    thread::spawn(move || {
        use tungstenite::{protocol::Role, Message, WebSocket};
        let mut ws = WebSocket::from_raw_socket(stream, Role::Server, None);
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let hello = json!({"type": "status", "data": {"status": {"exec_info": {"queue_remaining": remaining}}, "sid": sid}});
        let flags = json!({"type": "feature_flags", "data": user_routes::features()});
        if ws.send(Message::text(hello.to_string())).is_err() || ws.send(Message::text(flags.to_string())).is_err() {
            return;
        }
        crate::progress::subscribe(&sid, tx);
        loop {
            let sent = match rx.recv_timeout(Duration::from_secs(20)) {
                Ok(msg) => ws.send(Message::text(msg)),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => ws.send(Message::Ping(Vec::new())),
                Err(_) => break,
            };
            if sent.is_err() {
                break;
            }
        }
    });
}

fn reply(req: tiny_http::Request, code: u16, ctype: &str, body: Vec<u8>) {
    reply_cached(req, code, ctype, body, "no-store")
}

fn reply_cached(req: tiny_http::Request, code: u16, ctype: &str, body: Vec<u8>, cache: &str) {
    let h = |k: &str, v: &str| tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap();
    let resp = tiny_http::Response::from_data(body)
        .with_status_code(code)
        .with_header(h("Content-Type", ctype))
        .with_header(h("Cache-Control", cache))
        .with_header(h("X-Content-Type-Options", "nosniff"))
        .with_header(h("X-Frame-Options", "DENY"));
    let _ = req.respond(resp);
}

fn json_reply(req: tiny_http::Request, code: u16, v: Value) {
    reply(req, code, "application/json", v.to_string().into_bytes());
}

fn refuse_prompt(req: tiny_http::Request, kind: &str, msg: &str) {
    json_reply(req, 400, json!({"error": {"type": kind, "message": msg, "details": msg}, "node_errors": {}}));
}

fn content_type(name: &str) -> &'static str {
    match name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).as_deref() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") | Some("mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json") | Some("map") => "application/json",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("woff") => "font/woff",
        Some("txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// Where an address of the editor's former home goes: it was at /simple/ while another editor
/// had /. The Location is relative, which also holds behind a proxy's prefix.
fn moved_editor(path: &str) -> Option<&'static str> {
    match path {
        "/simple" => Some("./"),
        "/simple/" | "/simple/index.html" => Some("../"),
        _ => None,
    }
}

/// A file of the editor ("" is index.html): from `--frontend DIR` when given, else compiled in.
fn editor_file(dir: Option<&Path>, path: &str) -> Option<(&'static str, Vec<u8>)> {
    let rel = match path.trim_start_matches('/') {
        "" => "index.html",
        p => p,
    };
    let body = match dir {
        Some(d) => fs::read(d.join(contained(rel)?)).ok(),
        None => editor::EDITOR.iter().find(|(p, _)| *p == rel).map(|(_, b)| b.to_vec()),
    };
    match body {
        Some(b) => Some((content_type(rel), b)),
        None if rel == "index.html" => Some((content_type(rel), NO_EDITOR.as_bytes().to_vec())),
        None => None,
    }
}

// ── routes ───────────────────────────────────────────────────────────────────

/// POST /prompt: checked, queued, and entered in the editor's history, as ComfyUI's post_prompt:
/// the client's own prompt id if it sent one, its client_id kept for its events, a number from
/// the counter (negative at the front of the queue) unless one is given, and only the output
/// nodes partial_execution_targets names, when it does.
fn queue_prompt(srv: &Arc<Server>, req: tiny_http::Request, body: &[u8]) {
    let parsed: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => return json_reply(req, 400, json!({"error": {"type": "invalid_json", "message": e.to_string()}, "node_errors": {}})),
    };
    let Some(mut g) = parsed.get("prompt").cloned() else {
        let error = json!({"type": "no_prompt", "message": "No prompt provided", "details": "No prompt provided", "extra_info": {}});
        return json_reply(req, 400, json!({"error": error, "node_errors": {}}));
    };
    let sdxl = match srv.sdxl.request(&parsed["extra_data"]) {
        Ok(options) => options,
        Err(e) => return refuse_prompt(req, "invalid_sdxl_options", &format!("{e:#}")),
    };
    let asked_id = match parsed.get("prompt_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(p)) if jobs::valid_job_id(p) => Some(p.clone()),
        Some(_) => {
            let error = json!({"type": "invalid_prompt_id", "message": "prompt_id must be a valid UUID",
                               "details": "prompt_id must be a UUID string in canonical lowercase hyphenated form; omit it to let the server generate one",
                               "extra_info": {}});
            return json_reply(req, 400, json!({"error": error, "node_errors": {}}));
        }
    };
    let names = escaping_names(&g);
    if !names.is_empty() {
        return refuse_prompt(req, "prompt_outputs_failed_validation", &format!("names that leave their folder: {}", names.join(", ")));
    }
    let mut extra = vec![];
    for (k, v) in parsed["extra_data"]["extra_pnginfo"].as_object().into_iter().flatten() {
        let ok = (1..=79).contains(&k.len()) && k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-');
        if !ok || k == "prompt" || k == "generator" {
            let msg = format!("extra_pnginfo key {k:?}: a PNG text keyword is 1-79 of A-Z a-z 0-9 _ -, and not prompt or generator");
            return refuse_prompt(req, "invalid_extra_pnginfo", &msg);
        }
        extra.push((k.clone(), crate::image::ascii_json(v)));
    }
    let bad = graph::unsupported(&g);
    let video: Vec<&str> = if srv.no_video {
        let mut v: Vec<&str> = g
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(_, n)| n["class_type"].as_str())
            .filter(|c| graph::LTX_NODES.contains(c) && !graph::SHARED_NODES.contains(c))
            .collect();
        v.sort();
        v.dedup();
        v
    } else {
        vec![]
    };
    if !g.is_object() {
        return refuse_prompt(req, "invalid_prompt", "the prompt is not an object of nodes");
    }
    if let Some((nid, node)) = g
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(_, n)| n["class_type"].as_str().is_some_and(|c| bad.iter().any(|b| b == c)))
        .min_by_key(|(k, _)| (k.parse::<u64>().unwrap_or(u64::MAX), k.to_string()))
    {
        // ComfyUI's answer for a node type it does not have, naming the first such node
        let class = node["class_type"].as_str().unwrap_or("");
        let title = node["_meta"]["title"].as_str().unwrap_or(class);
        let error = json!({"type": "missing_node_type", "message": format!("Node '{title}' not found. rustyui does not run {} yet.", bad.join(", ")),
                           "details": format!("Node ID '#{nid}'"), "extra_info": {"node_id": nid, "class_type": class, "node_title": title}});
        return json_reply(req, 400, json!({"error": error, "node_errors": {}}));
    }
    if !video.is_empty() {
        let msg = format!("this backend runs no video nodes (--no-video): {}", video.join(", "));
        return refuse_prompt(req, "prompt_outputs_failed_validation", &msg);
    }
    // the output nodes to run: every one, or those partial_execution_targets names
    let targets: Option<Vec<String>> = parsed
        .get("partial_execution_targets")
        .and_then(Value::as_array)
        .map(|a| a.iter().map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).collect());
    let mut outputs = outputs_of(&g);
    if let Some(t) = &targets {
        outputs.retain(|o| t.contains(o));
    }
    outputs.sort_by_key(|id| (id.parse::<u64>().unwrap_or(u64::MAX), id.clone()));
    if outputs.is_empty() {
        let error = json!({"type": "prompt_no_outputs", "message": "Prompt has no outputs",
                           "details": "the graph has no SaveImage or SaveVideo node to run", "extra_info": {}});
        return json_reply(req, 400, json!({"error": error, "node_errors": {}}));
    }
    let needed = match g.as_object().map(|nodes| validate::dependencies(nodes, &outputs)) {
        Some(Ok(ids)) => ids,
        Some(Err(err)) => return refuse_prompt(req, "prompt_outputs_failed_validation", &err.to_string()),
        None => vec![],
    };
    let errors = check_inputs(&mut g, &needed, &srv.models);
    if !errors.is_empty() {
        let msg = validate::summary(&errors);
        return json_reply(
            req,
            400,
            json!({"error": {"type": "prompt_outputs_failed_validation", "message": msg, "details": msg, "extra_info": {}}, "node_errors": errors}),
        );
    }
    // ComfyUI's extra_data: the client's, its client_id, where it came from, less the sensitive
    // keys (rustyui keeps none of them), and when it was queued
    let mut extra_data = match parsed.get("extra_data") {
        Some(Value::Object(m)) => Value::Object(m.clone()),
        _ => json!({}),
    };
    if let Some(c) = parsed.get("client_id") {
        extra_data["client_id"] = c.clone();
    }
    if extra_data.get("comfy_usage_source").is_none() {
        if let Some(source) = header(&req, "Comfy-Usage-Source") {
            extra_data["comfy_usage_source"] = json!(source);
        }
    }
    if let Some(m) = extra_data.as_object_mut() {
        m.remove("auth_token_comfy_org");
        m.remove("api_key_comfy_org");
    }
    extra_data["create_time"] = json!((now() * 1000.0) as u64);
    let mut s = srv.st.lock().unwrap();
    let number = match parsed.get("number").and_then(Value::as_f64) {
        Some(n) => n,
        None => {
            let n = s.number as f64;
            s.number += 1;
            if truthy(&parsed["front"]) {
                -n
            } else {
                n
            }
        }
    };
    let id = asked_id.unwrap_or_else(new_id);
    let title = match parsed.get("title") {
        Some(Value::String(t)) if !t.is_empty() => json!(t),
        _ => title_of(&g),
    };
    // the editor's own graph, in ComfyUI's workflow format as ComfyUI's frontend sends it (the
    // first editor sent its own format under "rustyui")
    let pnginfo = &parsed["extra_data"]["extra_pnginfo"];
    let workflow = if pnginfo["workflow"].is_object() { &pnginfo["workflow"] } else { &pnginfo["rustyui"] };
    s.ui.push(json!({
        "id": id, "number": number_json(number), "title": title, "queued": now(), "status": "queued", "outputs": [],
        "error": null, "seconds": null, "graph": g, "workflow": workflow,
    }));
    save_ui(srv, &mut s);
    // ComfyUI's queue is a heap on the number: the lowest runs first (equal ones in turn here)
    let at = s.queue.iter().position(|j| j.number > number).unwrap_or(s.queue.len());
    s.queue.insert(at, Job { sdxl, id: id.clone(), number, graph: g, extra, extra_data, outputs });
    emit_status(s.queue.len() + usize::from(s.running.is_some()));
    s.last = Instant::now();
    wake(srv, &mut s);
    drop(s);
    json_reply(req, 200, json!({"prompt_id": id, "number": number_json(number), "node_errors": {}}));
}

/// POST /rustyui/write {"idea", "prompt"}: the prompt writer's answer {"prompt", "tokens", "seconds"},
/// once the worker gets to it (writes go before renders). The idea, or the current prompt to work
/// from, may be empty but not both.
fn write_prompt(srv: &Arc<Server>, req: tiny_http::Request, body: &[u8]) {
    if srv.writer.is_none() {
        return json_reply(req, 404, json!({"error": {"message": "this backend has no prompt writer (rustyui-backend serve --writer)"}}));
    }
    let v: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let idea = v["idea"].as_str().unwrap_or("").chars().take(2000).collect::<String>();
    let current = v["prompt"].as_str().unwrap_or("").chars().take(4000).collect::<String>();
    if idea.trim().is_empty() && current.trim().is_empty() {
        return json_reply(req, 400, json!({"error": {"message": "nothing to write from: give an idea, or a prompt to work on"}}));
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let id = new_id();
    let deadline = Instant::now() + WRITE_TIMEOUT;
    {
        let mut s = srv.st.lock().unwrap();
        s.writes.push_back(WriteJob { id: id.clone(), deadline, idea, current, reply: tx });
        s.last = Instant::now();
        wake(srv, &mut s);
    }
    match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
        Ok(Ok(w)) => json_reply(req, 200, json!({"prompt": w.prompt, "tokens": w.tokens, "seconds": w.seconds})),
        Ok(Err(e)) => json_reply(req, 500, json!({"error": {"message": e}})),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            srv.st.lock().unwrap().cancel_write(&id);
            let msg = format!("the writer did not answer within {} minutes", WRITE_TIMEOUT.as_secs() / 60);
            json_reply(req, 504, json!({"error": {"message": msg}}))
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            json_reply(req, 500, json!({"error": {"message": "the writer worker stopped before replying"}}))
        }
    }
}

/// Counts a request in flight from when it arrives until it is answered, and notes when the last
/// one came, and the last that was more than an open editor polling.
struct InFlight<'a> {
    srv: &'a Server,
    used: bool,
}

impl<'a> InFlight<'a> {
    fn new(srv: &'a Server) -> Self {
        srv.in_flight.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        *srv.last_request.lock().unwrap() = Instant::now();
        Self { srv, used: false }
    }

    fn used(&mut self) {
        self.used = true;
        *self.srv.last_use.lock().unwrap() = Instant::now();
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        *self.srv.last_request.lock().unwrap() = Instant::now();
        if self.used {
            *self.srv.last_use.lock().unwrap() = Instant::now();
        }
        self.srv.in_flight.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// The requests an open editor (or a tool waiting) repeats every few seconds whether or not
/// anyone is doing anything.
fn polling(method: &str, api: &str) -> bool {
    method == "GET"
        && matches!(api, "/rustyui/status" | "/rustyui/history" | "/progress" | "/queue" | "/system_stats" | "/jobs" | "/prompt")
}

fn handle(srv: &Arc<Server>, mut req: tiny_http::Request) {
    let mut counted = InFlight::new(srv);
    // a HEAD is answered as its GET (tiny_http leaves the body out), as aiohttp answers it for ComfyUI
    let method = match req.method().to_string().to_uppercase() {
        m if m == "HEAD" => "GET".to_string(),
        m => m,
    };
    let url = req.url().to_string();
    let (path, q) = url.split_once('?').unwrap_or((url.as_str(), ""));
    let (path, q) = (path.to_string(), q.to_string());
    let why = {
        let r = &req;
        refusal(&method, &path, &|name| header(r, name).map(str::to_string))
    };
    if let Some(why) = why {
        eprintln!("[rustyui] refused {method} {path}: {why}");
        return reply(req, 403, "text/plain; charset=utf-8", format!("rustyui answers this box only: {why}\n").into_bytes());
    }
    // ComfyUI's websocket (progress, the queue, finished outputs), before any body is read: an
    // upgrade request has none, and reading would wait on the open connection
    let upgrade = req.headers().iter().any(|h| h.field.equiv("Upgrade") && h.value.as_str().eq_ignore_ascii_case("websocket"));
    if upgrade && method == "GET" && matches!(path.as_str(), "/ws" | "/api/ws") {
        return serve_ws(srv, req, &q);
    }
    // as much as ComfyUI's default --max-upload-size (100 MB) and the form around it
    let mut body = vec![];
    let _ = req.as_reader().take(101 << 20).read_to_end(&mut body);
    // ComfyUI answers its API under /api/ as well
    let api = match path.strip_prefix("/api") {
        Some(rest) if rest.starts_with('/') => rest,
        _ => path.as_str(),
    };
    let api = if api.len() > 1 { api.trim_end_matches('/') } else { api };
    if !polling(&method, api) {
        counted.used();
    }
    // the editor's own state (settings, user files, extension scripts and the like), the jobs
    // API, and files (views, uploads, model folders)
    let req = match user_routes::route(srv, req, &method, api, &q, &body) {
        Ok(()) => return,
        Err(req) => req,
    };
    let req = match jobs::route(srv, req, &method, api, &q, &body) {
        Ok(()) => return,
        Err(req) => req,
    };
    let req = match files::route(srv, req, &method, api, &q, &body) {
        Ok(()) => return,
        Err(req) => req,
    };
    match (method.as_str(), api) {
        // ComfyUI's API
        ("GET", "/queue") => {
            let s = srv.st.lock().unwrap();
            let running: Vec<Value> = s.running.iter().map(Job::item).collect();
            let pending: Vec<Value> = s.queue.iter().map(Job::item).collect();
            drop(s);
            json_reply(req, 200, json!({"queue_running": running, "queue_pending": pending}));
        }
        ("POST", "/queue") => {
            // {"clear": true} empties the queue, {"delete": [ids]} takes those off it
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let mut s = srv.st.lock().unwrap();
            let mut ids = strings(&v["delete"]);
            if truthy(&v["clear"]) {
                ids.extend(s.queue.iter().map(|j| j.id.clone()));
            }
            // only what still waits: the running prompt is /interrupt's
            ids.retain(|id| s.queue.iter().any(|j| j.id == *id));
            cancel(srv, &mut s, &ids);
            drop(s);
            reply(req, 200, "text/plain", vec![]);
        }
        ("GET", "/prompt") => {
            let s = srv.st.lock().unwrap();
            let remaining = s.queue.len() + usize::from(s.running.is_some());
            drop(s);
            json_reply(req, 200, json!({"exec_info": {"queue_remaining": remaining}}));
        }
        ("POST", "/prompt") => queue_prompt(srv, req, &body),
        ("GET", p) if p == "/history" || p.starts_with("/history/") => {
            let s = srv.st.lock().unwrap();
            let v = match p.strip_prefix("/history/") {
                Some(id) => s.history.get(id).map(|e| json!({ id: e })).unwrap_or(json!({})),
                None => history_page(&s, query(&q, "max_items").parse().ok(), query(&q, "offset").parse().ok()),
            };
            drop(s);
            json_reply(req, 200, v);
        }
        ("POST", "/history") => {
            // {"clear": true} forgets the history, {"delete": [ids]} those entries (the files stay)
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let mut s = srv.st.lock().unwrap();
            if truthy(&v["clear"]) {
                s.history.clear();
                s.order.clear();
            }
            for id in v["delete"].as_array().into_iter().flatten().filter_map(Value::as_str) {
                s.history.remove(id);
                s.order.retain(|o| o != id);
            }
            drop(s);
            reply(req, 200, "text/plain", vec![]);
        }
        ("GET", "/embeddings") => {
            let names: Vec<String> = list(&srv.models.join("embeddings"), &[".safetensors", ".pt", ".bin"])
                .into_iter()
                .map(|n| n.rsplit_once('.').map(|(a, _)| a.to_string()).unwrap_or(n))
                .collect();
            json_reply(req, 200, json!(names));
        }
        ("GET", "/object_info") => json_reply(req, 200, object_info(&srv.models, None, &srv.prefix, srv.no_video)),
        // the class percent-decoded, as aiohttp's route gives it ("RIFE%20VFI")
        ("GET", p) if p.starts_with("/object_info/") => {
            json_reply(req, 200, object_info(&srv.models, Some(&percent_decode(&p["/object_info/".len()..])), &srv.prefix, srv.no_video))
        }
        ("GET", "/progress") => json_reply(req, 200, json!({"executing": crate::progress::json()})),
        ("POST", "/free") => {
            let mut s = srv.st.lock().unwrap();
            let loaded = s.worker.phase == Phase::Active;
            // with no session up there is nothing to release, and the next one need not stop for it
            if s.worker.phase != Phase::Stopped {
                s.worker.release = Some(Release::All);
            }
            srv.cv.notify_all();
            drop(s);
            json_reply(req, 200, json!({"loaded": loaded}));
        }
        ("POST", "/rustyui/offload") => {
            let mut s = srv.st.lock().unwrap();
            let busy = s.running.is_some() || !s.queue.is_empty() || !s.writes.is_empty();
            let Some(bytes) = s.worker.request_offload(busy) else {
                drop(s);
                return json_reply(
                    req,
                    409,
                    json!({"error": {"message": "Offload needs an idle worker with a cached checkpoint. Use /free to release everything."}}),
                );
            };
            srv.cv.notify_all();
            drop(s);
            json_reply(req, 200, json!({"checkpoint_cache_bytes": bytes}));
        }
        ("POST", "/interrupt") => {
            // the prompt running stops at its next step or node; with a prompt_id, only if that
            // one is running
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let target = v["prompt_id"].as_str().filter(|p| !p.is_empty()).map(str::to_string);
            let s = srv.st.lock().unwrap();
            match (target, s.running.as_ref().map(|j| j.id.clone())) {
                (Some(t), Some(r)) if t == r => stop_running(&r),
                (Some(t), _) => eprintln!("[rustyui] {t} is not running; not interrupted"),
                (None, Some(r)) => stop_running(&r),
                (None, None) => {
                    crate::progress::interrupt(None);
                }
            }
            drop(s);
            reply(req, 200, "text/plain", vec![]);
        }

        // the editor's own
        ("POST", "/rustyui/write") => write_prompt(srv, req, &body),
        ("POST", "/rustyui/cancel") => {
            let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
            let cancelled = cancel(srv, &mut srv.st.lock().unwrap(), &strings(&v["ids"]));
            json_reply(req, 200, json!({"cancelled": cancelled}));
        }
        ("GET", "/rustyui/thumb") => match picture(&srv.out, &query(&q, "filename"), &query(&q, "subfolder")) {
            // a small copy for lists on a phone (the same pictures /view hands out, no others)
            Some(file) => match thumbnail(&file, query(&q, "w").parse::<usize>().unwrap_or(320).clamp(32, 1024)) {
                Ok((ctype, body)) => reply_cached(req, 200, ctype, body, "private, max-age=86400"),
                Err(e) => json_reply(req, 500, json!({"error": {"message": format!("{e:#}")}})),
            },
            None => json_reply(req, 404, json!({"error": "not a picture in the output folder"})),
        },
        ("GET", "/rustyui/status") => {
            let s = srv.st.lock().unwrap();
            let v = json!({
                "engine": "up", "loaded": s.worker.phase == Phase::Active, "running": s.running.is_some() as u8, "pending": s.queue.len(),
                "checkpoint_cache_bytes": s.worker.checkpoint_bytes,
                "writer": srv.writer.is_some(),
                "executing": crate::progress::json(), "history_version": s.ui_version,
            });
            drop(s);
            json_reply(req, 200, v);
        }
        ("GET", "/rustyui/history") => {
            // newest first, without the graphs (GET /rustyui/history/<id> has them)
            let s = srv.st.lock().unwrap();
            let items: Vec<Value> =
                s.ui.iter()
                    .rev()
                    .map(|e| {
                        let mut e = e.clone();
                        if let Some(m) = e.as_object_mut() {
                            m.remove("graph");
                            m.remove("workflow");
                        }
                        e
                    })
                    .collect();
            let v = json!({"items": items, "version": s.ui_version});
            drop(s);
            json_reply(req, 200, v);
        }
        ("POST", "/rustyui/history/forget") => {
            // takes entries off the list; the pictures are not touched
            let ids: Vec<String> = serde_json::from_slice::<Value>(&body)
                .ok()
                .and_then(|v| v["ids"].as_array().cloned())
                .unwrap_or_default()
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            let mut s = srv.st.lock().unwrap();
            s.ui.retain(|e| {
                !ids.iter().any(|id| e["id"] == id.as_str()) || matches!(e["status"].as_str(), Some("queued") | Some("running"))
            });
            save_ui(srv, &mut s);
            drop(s);
            json_reply(req, 200, json!({"ok": true}));
        }
        ("GET", p) if p.starts_with("/rustyui/history/") => {
            let id = &p["/rustyui/history/".len()..];
            let found = srv.st.lock().unwrap().ui.iter().find(|e| e["id"] == id).cloned();
            match found {
                Some(e) => json_reply(req, 200, e),
                None => json_reply(req, 404, json!({"error": {"message": "no such prompt in the history"}})),
            }
        }

        // old links and bookmarks to the editor go on to / (a browser keeps their #graph)
        ("GET", _) if moved_editor(&path).is_some() => {
            let to = moved_editor(&path).unwrap_or("/");
            let to = tiny_http::Header::from_bytes(&b"Location"[..], to.as_bytes()).unwrap();
            let _ = req.respond(tiny_http::Response::empty(307).with_header(to));
        }
        // the editor: anything else a GET asks for is one of its files (a bundle's file names
        // change with its content, so those are kept)
        ("GET", _) => match editor_file(srv.frontend.as_deref(), &path) {
            Some((ctype, body)) if path.contains("/assets/") => reply_cached(req, 200, ctype, body, "private, max-age=31536000, immutable"),
            Some((ctype, body)) => reply(req, 200, ctype, body),
            None => json_reply(req, 404, json!({"error": format!("no route {method} {path}")})),
        },
        _ => json_reply(req, 404, json!({"error": format!("no route {method} {path}")})),
    }
}

/// The listening socket systemd passes (socket activation: LISTEN_FDS=1 for this process, fd 3),
/// refused unless it is on loopback.
fn activated_listener() -> Result<Option<std::net::TcpListener>> {
    let ours = std::env::var("LISTEN_PID").ok().and_then(|p| p.parse::<u32>().ok()) == Some(std::process::id());
    let fds = std::env::var("LISTEN_FDS").ok().and_then(|n| n.parse::<i32>().ok()).unwrap_or(0);
    if !ours || fds < 1 {
        return Ok(None);
    }
    use std::os::fd::FromRawFd;
    let listener = unsafe { std::net::TcpListener::from_raw_fd(3) };
    let addr = listener.local_addr().context("the socket systemd passed")?;
    if !addr.ip().is_loopback() {
        bail!("systemd passed a socket on {addr}: rustyui serves this box only (127.0.0.1 or [::1])");
    }
    Ok(Some(listener))
}

pub fn serve(o: Options) -> Result<()> {
    let Options { sdxl, listen, out, idle, exit_idle, frontend, prefix, mirror, writer, no_video } = o;
    let activated = activated_listener()?;
    let exit_idle = exit_idle.or(activated.as_ref().map(|_| 120));
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_default());
    let models = crate::paths::models_dir();
    let state_dir = std::env::var_os("XDG_STATE_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/state")).join("rustyui");
    let ui_file = state_dir.join("history.json");
    // the editor's history from the last run; what was still queued or running then is lost
    let ui = load_ui(&ui_file);
    let srv = Arc::new(Server {
        sdxl,
        st: Mutex::new(State::new(ui)),
        cv: Condvar::new(),
        last_request: Mutex::new(Instant::now()),
        last_use: Mutex::new(Instant::now()),
        in_flight: std::sync::atomic::AtomicUsize::new(0),
        out,
        models,
        idle,
        frontend,
        ui_file,
        prefix,
        mirror,
        writer,
        no_video,
    });
    let (server, addr) = match activated {
        Some(listener) => {
            let addr = listener.local_addr()?;
            (tiny_http::Server::from_listener(listener, None).map_err(|e| anyhow::anyhow!("systemd's socket: {e}"))?, addr)
        }
        None => {
            let addr = loopback_addr(&listen)?;
            (tiny_http::Server::http(addr).map_err(|e| anyhow::anyhow!("cannot listen on {addr}: {e}"))?, addr)
        }
    };
    eprintln!(
        "[rustyui] http://{addr}/ (the editor and ComfyUI's API), writing {}_NNNNN_.png to {}{}, models released after {idle}s idle{}{}",
        srv.prefix,
        srv.out.display(),
        srv.mirror.as_ref().map(|m| format!(" and copying each to {m}")).unwrap_or_default(),
        exit_idle.map(|e| format!(", exits after {e}s with nothing to do")).unwrap_or_default(),
        srv.frontend.as_ref().map(|d| format!(", frontend from {}", d.display())).unwrap_or_default()
    );
    // the exit is decided here, between requests, so none is taken in and then dropped
    let exit_idle = exit_idle.map(Duration::from_secs);
    loop {
        match server.recv_timeout(Duration::from_secs(2)) {
            Ok(Some(req)) => {
                let srv = srv.clone();
                thread::spawn(move || handle(&srv, req));
            }
            Ok(None) => {
                if let Some(after) = exit_idle {
                    if done_for_now(&srv, after) {
                        eprintln!("[rustyui] nothing to do for {}s; exiting (the next request starts it again)", after.as_secs());
                        std::process::exit(0);
                    }
                }
            }
            Err(e) => bail!("accepting connections: {e}"),
        }
    }
}

/// Whether the process can go: nothing queued, running, loaded or being answered, and either no
/// requests at all for `after`, or only an open editor polling while the CUDA context of a
/// finished session (about 220 MiB of the card) is held for nothing. Exiting gives that back; the
/// editor's next poll starts a fresh process, which has none until it runs something.
fn done_for_now(srv: &Server, after: Duration) -> bool {
    let s = srv.st.lock().unwrap();
    let quiet = s.worker.phase == Phase::Stopped
        && s.queue.is_empty()
        && s.writes.is_empty()
        && s.running.is_none()
        && srv.in_flight.load(std::sync::atomic::Ordering::SeqCst) == 0;
    let unasked = srv.last_request.lock().unwrap().elapsed() > after;
    let unused = s.cuda && srv.last_use.lock().unwrap().elapsed() > after;
    quiet && (unasked || unused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_offload_requires_an_idle_cache_and_yields_to_full_release() {
        let mut worker = Worker::default();
        assert_eq!(worker.request_offload(false), None);
        worker.phase = Phase::Active;
        assert_eq!(worker.request_offload(false), None);
        worker.checkpoint_bytes = 4096;
        assert_eq!(worker.request_offload(true), None);
        assert!(worker.release.is_none());
        assert_eq!(worker.request_offload(false), Some(4096));
        assert!(worker.keep_checkpoints(false));
        assert!(!worker.keep_checkpoints(true));
        assert_eq!(worker.request_offload(false), None);
        worker.phase = Phase::Offloaded;
        worker.release = None;
        assert_eq!(worker.request_offload(false), Some(4096));
        assert!(worker.release.is_none());
        worker.release = Some(Release::All);
        assert!(!worker.keep_checkpoints(false));
        assert_eq!(worker.request_offload(false), None);
    }

    fn headers<'a>(pairs: &'a [(&'static str, &'a str)]) -> impl Fn(&'static str) -> Option<String> + 'a {
        move |name| pairs.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.to_string())
    }

    #[test]
    fn listens_on_loopback_only() {
        assert!(loopback_addr("127.0.0.1:8190").is_ok());
        assert!(loopback_addr("[::1]:8190").is_ok());
        for bad in ["0.0.0.0:8190", "[::]:8190", "10.0.0.5:8190", "192.168.0.10:8190"] {
            assert!(loopback_addr(bad).is_err(), "{bad} should be refused");
        }
    }

    #[test]
    fn tools_and_the_editor_are_allowed() {
        // Python tools and curl: a loopback Host, nothing else
        assert_eq!(refusal("POST", "/prompt", &headers(&[("Host", "127.0.0.1:8190")])), None);
        assert_eq!(refusal("GET", "/history/x", &headers(&[])), None);
        // the editor's own requests
        let own = [("Host", "127.0.0.1:8190"), ("Origin", "http://127.0.0.1:8190"), ("Sec-Fetch-Site", "same-origin")];
        assert_eq!(refusal("POST", "/api/prompt", &headers(&own)), None);
        assert_eq!(refusal("GET", "/", &headers(&[("Host", "localhost:8190"), ("Sec-Fetch-Site", "none")])), None);
        // opening the editor from a link elsewhere
        let nav =
            [("Host", "127.0.0.1:8190"), ("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Mode", "navigate"), ("Sec-Fetch-Dest", "document")];
        assert_eq!(refusal("GET", "/", &headers(&nav)), None);
    }

    #[test]
    fn web_pages_are_refused() {
        let cases: Vec<(&str, &str, Vec<(&'static str, &str)>)> = vec![
            ("POST", "/prompt", vec![("Host", "127.0.0.1:8190"), ("Origin", "https://evil.example")]),
            ("POST", "/api/prompt", vec![("Host", "127.0.0.1:8190"), ("Origin", "http://127.0.0.1:8188")]),
            ("POST", "/prompt", vec![("Host", "127.0.0.1:8190"), ("Origin", "null")]),
            ("GET", "/queue", vec![("Host", "evil.example:8190")]),
            ("GET", "/view", vec![("Host", "127.0.0.1:8190"), ("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Mode", "no-cors")]),
            ("GET", "/rustyui/history", vec![("Host", "127.0.0.1:8190"), ("Sec-Fetch-Site", "same-site")]),
            ("GET", "/assets/index.js", vec![("Host", "127.0.0.1:8190"), ("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Mode", "no-cors")]),
            ("GET", "/assets/index.js", vec![("Host", "127.0.0.1:8190"), ("Sec-Fetch-Site", "cross-site"), ("Sec-Fetch-Mode", "navigate")]),
        ];
        for (m, p, hs) in cases {
            assert!(refusal(m, p, &headers(&hs)).is_some(), "{m} {p} {hs:?}");
        }
    }

    #[test]
    fn host_names() {
        assert!(loopback_name(host_name("127.0.0.1:8190")));
        assert!(loopback_name(host_name("localhost:8190")));
        assert!(loopback_name(host_name("[::1]:8190")));
        assert!(loopback_name(host_name("127.0.0.1")));
        for bad in ["evil.example:8190", "myhost:8190", "10.0.0.5:8190", "2130706433:8190", "[fe80::1]:8190"] {
            assert!(!loopback_name(host_name(bad)), "{bad} should not count as loopback");
        }
    }

    #[test]
    fn graphs_that_write_or_read_outside_are_refused() {
        let ok = json!({"9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "portraits/x", "images": ["8", 0]}},
                        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}}});
        assert!(escaping_names(&ok).is_empty());
        let bad = json!({"9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "/home/user/Pictures/x", "images": ["8", 0]}},
                         "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "../../../.ssh/id_ed25519"}},
                         "5": {"class_type": "LoraLoader", "inputs": {"lora_name": "ok.safetensors"}}});
        assert_eq!(escaping_names(&bad).len(), 2);
    }

    #[test]
    fn pictures_stay_in_the_output_folder() {
        let root = std::env::temp_dir().join(format!("rustyui-test-{}", std::process::id()));
        let (out, elsewhere) = (root.join("out"), root.join("elsewhere"));
        fs::create_dir_all(out.join("sub")).unwrap();
        fs::create_dir_all(&elsewhere).unwrap();
        fs::write(out.join("a.png"), b"x").unwrap();
        fs::write(out.join("sub/b.png"), b"x").unwrap();
        fs::write(out.join("notes.txt"), b"x").unwrap();
        fs::write(elsewhere.join("c.png"), b"x").unwrap();
        std::os::unix::fs::symlink(&elsewhere, out.join("link")).unwrap();
        assert!(picture(&out, "a.png", "").is_some());
        assert!(picture(&out, "b.png", "sub").is_some());
        for (f, s) in
            [("notes.txt", ""), ("c.png", "link"), ("../elsewhere/c.png", ""), ("/etc/passwd", ""), ("c.png", "/tmp"), ("missing.png", "")]
        {
            assert!(picture(&out, f, s).is_none(), "{f} {s}");
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn query_strings() {
        assert_eq!(query("filename=rustyui_00001_.png&subfolder=", "filename"), "rustyui_00001_.png");
        assert_eq!(query("filename=a%20b.png&subfolder=x%2Fy", "subfolder"), "x/y");
        assert_eq!(query("filename=a%20b.png", "filename"), "a b.png");
        assert_eq!(query("fresh=1", "filename"), "");
    }

    #[test]
    fn editor_files_stay_in_their_folder() {
        let dir = std::env::temp_dir().join(format!("rustyui-editor-test-{}", std::process::id()));
        fs::create_dir_all(dir.join("assets")).unwrap();
        fs::write(dir.join("index.html"), b"<!doctype html>").unwrap();
        fs::write(dir.join("assets/index-abc.js"), b"x").unwrap();
        fs::write(dir.parent().unwrap().join(format!("rustyui-secret-{}", std::process::id())), b"s").unwrap();
        assert_eq!(editor_file(Some(&dir), "/").unwrap(), ("text/html; charset=utf-8", b"<!doctype html>".to_vec()));
        assert_eq!(editor_file(Some(&dir), "/assets/index-abc.js").unwrap().0, "text/javascript; charset=utf-8");
        let secret = format!("/../rustyui-secret-{}", std::process::id());
        for bad in [secret.as_str(), "/assets/missing.js", "//etc/passwd", "/assets/../../x"] {
            assert!(editor_file(Some(&dir), bad).is_none(), "{bad}");
        }
        // without the editor, "/" still answers, saying how to build it
        let empty = dir.join("empty");
        fs::create_dir_all(&empty).unwrap();
        assert!(String::from_utf8(editor_file(Some(&empty), "/").unwrap().1).unwrap().contains("bun run build"));
        fs::remove_file(dir.parent().unwrap().join(format!("rustyui-secret-{}", std::process::id()))).unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_editors_former_address_leads_to_the_root() {
        // each Location, resolved against the address that sent it, is /
        assert_eq!(moved_editor("/simple"), Some("./"));
        for p in ["/simple/", "/simple/index.html"] {
            assert_eq!(moved_editor(p), Some("../"), "{p}");
        }
        for p in ["/", "/index.html", "/simpler", "/simple/assets/index-abc.js", "/api/simple"] {
            assert_eq!(moved_editor(p), None, "{p}");
        }
    }

    #[test]
    fn only_real_use_keeps_a_used_process() {
        for p in ["/rustyui/status", "/rustyui/history", "/progress", "/queue", "/system_stats"] {
            assert!(polling("GET", p), "{p}");
        }
        for (m, p) in
            [("POST", "/prompt"), ("GET", "/view"), ("GET", "/history/x"), ("GET", "/rustyui/history/x"), ("GET", "/"), ("POST", "/free")]
        {
            assert!(!polling(m, p), "{m} {p}");
        }
    }

    #[test]
    fn renders_are_copied_without_overwriting() {
        let args = mirror_args("host:ComfyUI/output/", Path::new("/o/sub/a_00001_.png"), Path::new("sub/a_00001_.png"));
        assert!(args.contains(&"--ignore-existing".to_string()) && args.contains(&"--mkpath".to_string()));
        assert_eq!(args.last().unwrap(), "host:ComfyUI/output/sub/a_00001_.png");
        let outputs = json!({"16": {"images": [{"filename": "a_00001_.png", "subfolder": "sub", "type": "output"},
                                               {"filename": "b_00001_.png", "subfolder": "", "type": "output"}]}});
        let files = files_of(outputs.as_object().unwrap(), Path::new("/o"));
        assert_eq!(files, vec![PathBuf::from("/o/sub/a_00001_.png"), PathBuf::from("/o/b_00001_.png")]);
    }

    #[test]
    fn thumbnails_shrink_and_never_grow() {
        let dir = std::env::temp_dir().join(format!("rustyui-thumb-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let (w, h) = (64usize, 32usize);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        let file = dir.join("p.png");
        fs::write(&file, crate::image::encode_png(&rgb, w as u32, h as u32).unwrap()).unwrap();
        let (ctype, small) = thumbnail(&file, 16).unwrap();
        fs::write(dir.join("t.png"), &small).unwrap();
        let t = crate::image::read_png(&dir.join("t.png")).unwrap();
        assert_eq!((ctype, t.width, t.height), ("image/png", 16, 8));
        // asked for more than it has: the file as it is
        assert_eq!(thumbnail(&file, 512).unwrap().1, fs::read(&file).unwrap());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prompts_from_inside_comfyui_skip_the_wait() {
        let job = |extra: Value| Job {
            sdxl: Default::default(),
            id: "x".into(),
            number: 0.0,
            graph: json!({}),
            extra: vec![],
            extra_data: extra,
            outputs: vec![],
        };
        assert!(job(json!({"rustyui_from_comfyui": true})).sent_by_comfyui());
        for extra in [json!({}), json!({"rustyui_from_comfyui": false}), json!({"client_id": "abc"})] {
            assert!(!job(extra.clone()).sent_by_comfyui(), "{extra}");
        }
    }

    #[test]
    fn untitled_prompts_take_their_save_prefix() {
        let g = json!({"9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "portraits/lighthouse", "images": ["8", 0]}}});
        assert_eq!(title_of(&g), json!("portraits/lighthouse"));
        assert_eq!(title_of(&json!({})), Value::Null);
    }

    fn test_server() -> Server {
        Server {
            st: Mutex::new(State::new(vec![json!({"id": "job", "status": "running"})])),
            cv: Condvar::new(),
            last_request: Mutex::new(Instant::now() - Duration::from_secs(5)),
            last_use: Mutex::new(Instant::now()),
            in_flight: std::sync::atomic::AtomicUsize::new(0),
            out: PathBuf::new(),
            models: PathBuf::new(),
            idle: 60,
            frontend: None,
            ui_file: std::env::temp_dir().join(format!("rustyui-{}.json", new_id())),
            prefix: String::new(),
            mirror: None,
            writer: None,
            no_video: false,
            sdxl: Default::default(),
        }
    }

    fn test_write(id: &str) -> WriteJob {
        WriteJob {
            id: id.to_owned(),
            deadline: Instant::now() + WRITE_TIMEOUT,
            idea: String::new(),
            current: String::new(),
            reply: std::sync::mpsc::channel().0,
        }
    }

    #[test]
    fn history_version_requires_a_successful_rename() {
        let srv = test_server();
        let mut s = srv.st.lock().unwrap();
        let before = s.ui_version;
        fs::create_dir(&srv.ui_file).unwrap(); // only the final rename fails
        save_ui(&srv, &mut s);
        assert_eq!(s.ui_version, before);
        assert!(!srv.ui_file.with_extension("json.tmp").exists());
        fs::remove_dir(&srv.ui_file).unwrap();
        save_ui(&srv, &mut s);
        assert_eq!(s.ui_version, before + 1);
        assert_eq!(serde_json::from_slice::<Vec<Value>>(&fs::read(&srv.ui_file).unwrap()).unwrap(), s.ui);
        fs::remove_file(&srv.ui_file).unwrap();
    }

    #[test]
    fn an_aborted_render_ends_in_both_histories() {
        let srv = test_server();
        let mut s = srv.st.lock().unwrap();
        s.running = Some(test_job("job", 7));
        abort_render(&srv, &mut s, &anyhow::anyhow!("card busy"));
        assert!(s.running.is_none());
        assert_eq!(s.ui[0]["status"], "error");
        assert_eq!(s.order[0], "job");
        let entry = &s.history["job"];
        assert_eq!(entry["prompt"][0], 7);
        assert_eq!(entry["prompt"][4], json!(["9"]));
        assert_eq!(entry["status"]["status_str"], "error");
        assert_eq!(entry["status"]["messages"][0][1]["exception_message"], "card busy");
        fs::remove_file(&srv.ui_file).unwrap();
    }

    #[test]
    fn panic_recovery_leaves_no_running_prompt_and_allows_idle_exit() {
        let _turn = crate::progress::TEST_TURN.lock().unwrap_or_else(|p| p.into_inner());
        let srv = test_server();
        {
            let mut s = srv.st.lock().unwrap();
            s.running = Some(test_job("job", 1));
            crate::progress::start("job", None);
            close_session(&srv, &mut s, "a job panicked");
            assert!(crate::progress::json().is_null());
            assert_eq!(s.ui[0]["error"], "a job panicked");
            assert_eq!(s.history["job"]["status"]["status_str"], "error");
        }
        assert!(done_for_now(&srv, Duration::from_secs(1)));
        fs::remove_file(&srv.ui_file).unwrap();
    }

    #[test]
    fn free_precedes_both_queues_and_preserves_work_for_next_session() {
        let srv = test_server();
        let mut s = srv.st.lock().unwrap();
        s.worker.release = Some(Release::All);
        s.writes.push_back(test_write("writer"));
        s.queue.push_back(test_job("job", 7));
        assert!(s.next_job().is_none());
        s.worker = Worker::default(); // the session has ended
        assert!(matches!(s.next_job(), Some(Next::Write(_))));
        // an offload only offers an idle card: work that came after it goes first
        s.worker.release = Some(Release::Gpu);
        assert!(matches!(s.next_job(), Some(Next::Render(_))));
        assert!(s.worker.release.is_none());
    }

    #[test]
    fn a_writer_timeout_cancels_only_its_request() {
        let mut s = State::new(vec![]);
        let mut expired = test_write("expired");
        expired.deadline = Instant::now();
        assert!(expired.check_deadline().is_err());
        s.writes.push_back(expired);
        s.writes.push_back(test_write("other"));
        s.cancel_write("expired");
        assert_eq!(s.writes.len(), 1);
        assert_eq!(s.writes[0].id, "other");
        assert!(s.writes[0].check_deadline().is_ok());
        assert!(WRITE_TIMEOUT > COMFY_WAIT);
    }

    fn test_job(id: &str, number: u64) -> Job {
        Job {
            sdxl: Default::default(),
            id: id.into(),
            number: number as f64,
            graph: json!({"9": {"class_type": "SaveImage"}}),
            extra: vec![],
            extra_data: json!({}),
            outputs: vec!["9".into()],
        }
    }

    #[test]
    fn cancel_takes_off_the_queue_and_stops_the_running_prompt() {
        let _turn = crate::progress::TEST_TURN.lock().unwrap_or_else(|p| p.into_inner());
        let srv = test_server();
        let mut s = srv.st.lock().unwrap();
        s.ui = ["run", "a", "b"].iter().map(|id| json!({"id": id, "status": "queued"})).collect();
        s.running = Some(test_job("run", 1));
        s.queue.extend([test_job("a", 2), test_job("b", 3)]);
        let version = s.ui_version;

        assert_eq!(cancel(&srv, &mut s, &["a".into(), "gone".into()]), 1);
        assert_eq!(s.queue.iter().map(|j| j.id.as_str()).collect::<Vec<_>>(), ["b"]);
        // a tool waiting for it on /history/<id> sees it end, as an error and as stopped
        assert_eq!(s.history["a"]["status"]["status_str"], "error");
        assert_eq!(s.history["a"]["status"]["messages"][0][0], "execution_interrupted");
        assert_eq!((&s.ui[1]["status"], &s.ui[1]["cancelled"]), (&json!("error"), &json!(true)));
        assert_eq!(s.ui_version, version + 1);
        crate::progress::check_waiting("run").unwrap();

        // the running one is the worker's to finish
        assert_eq!(cancel(&srv, &mut s, &["run".into()]), 1);
        let stopped = crate::progress::check_waiting("run").unwrap_err();
        assert!(s.running.is_some());
        abort_render(&srv, &mut s, &stopped);
        assert_eq!((&s.ui[0]["cancelled"], &s.ui[0]["error"]), (&json!(true), &json!("Processing interrupted")));
        // and the stop went with it
        crate::progress::check_waiting("run").unwrap();
        fs::remove_file(&srv.ui_file).unwrap();
    }

    #[test]
    fn a_full_history_lets_finished_prompts_go_before_waiting_ones() {
        let srv = test_server();
        let mut s = srv.st.lock().unwrap();
        // two waiting at the front, behind them more finished ones than the list keeps
        s.ui = vec![json!({"id": "w1", "status": "running"}), json!({"id": "w2", "status": "queued"})];
        s.ui.extend((0..KEEP).map(|i| json!({"id": format!("d{i}"), "status": "success"})));
        save_ui(&srv, &mut s);
        assert_eq!(s.ui.len(), KEEP);
        assert_eq!((&s.ui[0]["id"], &s.ui[1]["id"], &s.ui[2]["id"]), (&json!("w1"), &json!("w2"), &json!("d2")));
        fs::remove_file(&srv.ui_file).unwrap();
    }

    #[test]
    fn an_unreadable_history_is_set_aside_not_written_over() {
        let dir = std::env::temp_dir().join(format!("rustyui-history-{}", new_id()));
        fs::create_dir(&dir).unwrap();
        let file = dir.join("history.json");
        assert!(load_ui(&file).is_empty());
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
        fs::write(&file, br#"[{"id": "a", "status": "success"}, {"id": "b", "sta"#).unwrap();
        assert!(load_ui(&file).is_empty());
        let left: Vec<PathBuf> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        assert_eq!(left.len(), 1);
        assert!(left[0].to_string_lossy().contains("history.json.unreadable-"), "{left:?}");
        assert!(fs::read_to_string(&left[0]).unwrap().contains("\"a\""));
        // a good one: what was under way is lost, the rest as it was
        fs::write(&file, br#"[{"id": "a", "status": "success"}, {"id": "b", "status": "running"}]"#).unwrap();
        let ui = load_ui(&file);
        assert_eq!((&ui[0]["status"], &ui[1]["status"]), (&json!("success"), &json!("lost")));
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The editor's default graph with a LoRA and an upscale, its models made up.
    fn text_to_image(models: &Path) -> Value {
        for (dir, name) in
            [("checkpoints", "m.safetensors"), ("loras", "sub/l.safetensors"), ("upscale_models", "u.pth"), ("upscale_models", "notes.txt")]
        {
            let file = models.join(dir).join(name);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, b"x").unwrap();
        }
        json!({
            "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
            "10": {"class_type": "LoraLoader", "inputs": {"model": ["4", 0], "clip": ["4", 1], "lora_name": "sub/l.safetensors", "strength_model": 1, "strength_clip": 0.5}},
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a wolf", "clip": ["10", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": [10, 1]}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
            "3": {"class_type": "KSampler", "inputs": {"model": ["10", 0], "seed": u64::MAX, "steps": 28, "cfg": 5, "sampler_name": "euler_ancestral",
                  "scheduler": "karras", "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0], "denoise": 1}},
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
            "11": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": "u.pth"}},
            "12": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["11", 0], "image": ["8", 0]}},
            "13": {"class_type": "ImageScale", "inputs": {"image": ["12", 0], "upscale_method": "lanczos", "width": 1248, "height": 1824, "crop": "disabled"}},
            "9": {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": "x/y"}},
        })
    }

    fn checked(g: &mut Value, models: &Path) -> serde_json::Map<String, Value> {
        let ids = validate::dependencies(g.as_object().unwrap(), &outputs_of(g)).unwrap();
        check_inputs(g, &ids, models)
    }

    #[test]
    fn a_graph_is_checked_before_it_is_queued() {
        let models = std::env::temp_dir().join(format!("rustyui-models-{}", new_id()));
        let good = text_to_image(&models);
        let mut same = good.clone();
        assert!(checked(&mut same, &models).is_empty());
        assert_eq!(same, good, "a graph that can run is queued as it came");

        for (node, input, v, kind) in [
            ("13", "upscale_method", json!("area"), "value_not_in_list"), // found only after the render before
            ("13", "width", json!(-8), "value_smaller_than_min"),
            ("3", "steps", json!(0), "value_smaller_than_min"),
            ("3", "denoise", json!(1.5), "value_bigger_than_max"),
            ("3", "sampler_name", json!("heun"), "value_not_in_list"),
            ("3", "cfg", json!("high"), "invalid_input_type"),
            ("3", "positive", json!(["5", 0]), "return_type_mismatch"),
            ("3", "model", json!(["4", 7]), "bad_linked_input"),
            ("3", "model", json!(["77", 0]), "bad_linked_input"), // no such node: the one holding the link is named
            ("3", "model", json!("m.safetensors"), "required_input_missing"),
            ("6", "text", json!(["5", 0]), "return_type_mismatch"), // was an empty prompt
            ("6", "text", Value::Null, "required_input_missing"),
            ("10", "lora_name", json!("gone.safetensors"), "value_not_in_list"),
            ("11", "model_name", json!("sub"), "value_not_in_list"),
            ("11", "model_name", json!("notes.txt"), "value_not_in_list"), // there, but not a model
        ] {
            let mut g = good.clone();
            g[node]["inputs"][input] = v.clone();
            let errors = checked(&mut g, &models);
            assert_eq!(errors.keys().collect::<Vec<_>>(), [node], "{input} {v}");
            let e = &errors[node]["errors"][0];
            assert_eq!((&e["type"], &e["extra_info"]["input_name"]), (&json!(kind), &json!(input)), "{v}");
            assert!(
                validate::summary(&errors).starts_with(&format!("{} (node {node}): {input}: ", good[node]["class_type"].as_str().unwrap()))
            );
        }

        // what no output needs does not run, and is not held against the graph
        let mut g = good.clone();
        g["99"] = json!({"class_type": "KSampler", "inputs": {}});
        assert!(checked(&mut g, &models).is_empty());
        fs::remove_dir_all(&models).unwrap();
    }

    #[test]
    fn numbers_written_another_way_mean_what_they_say() {
        let models = std::env::temp_dir().join(format!("rustyui-models-{}", new_id()));
        let mut g = text_to_image(&models);
        // the engine read each of these as "not a whole number" or "not a number" and failed mid-render
        g["5"]["inputs"]["width"] = json!(832.0);
        g["5"]["inputs"]["height"] = json!("1216");
        g["10"]["inputs"]["strength_model"] = json!("0.25");
        assert!(checked(&mut g, &models).is_empty());
        assert_eq!((&g["5"]["inputs"]["width"], &g["5"]["inputs"]["height"]), (&json!(832), &json!(1216)));
        assert_eq!(g["10"]["inputs"]["strength_model"], json!(0.25));
        assert_eq!(g["3"]["inputs"]["seed"], json!(u64::MAX));
        fs::remove_dir_all(&models).unwrap();
    }

    #[test]
    fn what_the_engine_takes_more_widely_than_its_definitions_is_not_refused() {
        let models = std::env::temp_dir().join(format!("rustyui-models-{}", new_id()));
        let mut g = text_to_image(&models);
        for (dir, name) in [("text_encoders", "qwen.safetensors"), ("vae", "wan.safetensors")] {
            fs::create_dir_all(models.join(dir)).unwrap();
            fs::write(models.join(dir).join(name), b"x").unwrap();
        }
        // what tools leave out and the engine has a default for
        g["3"]["inputs"].as_object_mut().unwrap().remove("denoise");
        g["8"] =
            json!({"class_type": "VAEDecodeTiled", "inputs": {"samples": ["20", 0], "vae": ["4", 2], "tile_size": 512, "overlap": 64}});
        g["20"] = json!({"class_type": "LatentUpscaleBy", "inputs": {"samples": ["3", 0], "upscale_method": "bicubic", "scale_by": 1.5}});
        // numbers among the choices, as JavaScript and the editor write them
        for factor in [json!(1), json!(1.0), json!("1")] {
            g["12"] = json!({"class_type": "RIFE VFI", "inputs": {"frames": ["8", 0], "ckpt_name": "rife47.pth", "clear_cache_after_n_frames": 10,
                "multiplier": 2, "fast_mode": true, "ensemble": true, "scale_factor": factor}});
            let errors = checked(&mut g.clone(), &models);
            assert!(errors.is_empty(), "{}", validate::summary(&errors));
        }
        let mut anima = json!({
            "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen.safetensors", "type": "qwen_image"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a fox", "clip": ["1", 0]}},
            "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "x", "images": ["3", 0], "extra": [true, 0]}},
            "3": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["4", 0]}},
            "4": {"class_type": "VAELoader", "inputs": {"vae_name": "wan.safetensors"}},
            "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
            "true": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["2", 0]}},
        });
        let errors = checked(&mut anima, &models);
        assert!(errors.is_empty(), "{}", validate::summary(&errors));
        fs::remove_dir_all(&models).unwrap();
    }

    #[test]
    fn the_graphs_that_come_with_rustyui_pass_as_they_are() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let models = std::env::temp_dir().join(format!("rustyui-models-{}", new_id()));
        let mut seen = 0;
        let examples = fs::read_dir(root.join("../examples")).unwrap().map(|e| e.unwrap().path());
        for file in examples.chain([root.join("refs/fixtures/readme-graph.json")]).filter(|f| f.extension().is_some_and(|e| e == "json")) {
            let g: Value = serde_json::from_slice(&fs::read(&file).unwrap()).unwrap();
            for node in g.as_object().unwrap().values() {
                for (input, dir) in [("ckpt_name", "checkpoints"), ("lora_name", "loras"), ("model_name", "upscale_models")] {
                    if let Some(name) = node["inputs"][input].as_str() {
                        let made = models.join(dir).join(name);
                        fs::create_dir_all(made.parent().unwrap()).unwrap();
                        fs::write(made, b"x").unwrap();
                    }
                }
            }
            let mut same = g.clone();
            let errors = checked(&mut same, &models);
            assert!(errors.is_empty(), "{}: {}", file.display(), validate::summary(&errors));
            assert_eq!(same, g, "{}", file.display());
            seen += 1;
        }
        assert!(seen >= 4);
        fs::remove_dir_all(&models).unwrap();
    }
}
