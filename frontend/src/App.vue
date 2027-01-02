<script setup lang="ts">
// rustyui's editor: LiteGraph's canvas with the backend's nodes, a top bar, and the queue.
import { computed, onBeforeUnmount, onMounted, reactive, ref } from 'vue'
import { LGraph, LGraphCanvas, LiteGraph, type LGraphNode } from '@comfyorg/litegraph'
import { api, ApiError, isVideo, ui, viewUrl, type HistoryItem, type ObjectInfo, type Status } from './api'
import { comboValues, previews, registerNodes } from './graph/registry'
import { attachTextareas } from './graph/textarea'
import { graphToPrompt, titleOf } from './graph/prompt'
import { advanceSeeds, defaultGraph, isWorkflow, loadApiGraph, loadWorkflow, openFile, type Opened } from './graph/load'
import { Undo } from './graph/undo'
import { Jobs } from './jobs'
import { Poller } from './poller'
import QueuePanel from './components/QueuePanel.vue'

type Picture = { filename: string; subfolder: string }

const SAVED = 'rustyui.workflow'
const PANEL = 'rustyui.panel'

// the brand icon, beside the editor's own files wherever it is served
const icon = import.meta.env.BASE_URL + 'favicon.svg'
const stage = ref<HTMLElement>()
const canvasEl = ref<HTMLCanvasElement>()
const layerEl = ref<HTMLElement>()
const fileEl = ref<HTMLInputElement>()
const status = ref<Status | null>(null)
const history = ref<HistoryItem[]>([])
const batch = ref(1)
// open unless it was closed; on a phone it covers half the graph, so there it waits to be asked
const panelOpen = ref((read(PANEL) ?? (innerWidth > 760 ? '1' : '0')) !== '0')
const viewing = ref<Picture | null>(null)
const stopping = reactive(new Set<string>())
const canUndo = ref(false)
const queueing = ref(false)
const toasts = reactive<{ id: number; text: string; kind: string }[]>([])

let graph: LGraph
let canvas: LGraphCanvas
let historyVersion = -1
let saveTimer = 0
let lastSaved = ''
let failures = 0
/** whether the backend's nodes are known, and with them the graph is up */
let ready = false
/** the graph open now; another one opened is another sheet (see jobs.ts) */
let sheet = 0
let sheets = 0
const jobs = new Jobs()
const undo = new Undo()
const poller = new Poller(poll)

function read(key: string): string | null {
  try {
    return localStorage.getItem(key)
  } catch {
    return null
  }
}

function write(key: string, value: string) {
  try {
    localStorage.setItem(key, value)
  } catch {
    // a private window or full storage: the graph is just not remembered
  }
}

let toastId = 0
function toast(text: string, kind = 'info', ms = 4500) {
  const id = ++toastId
  toasts.push({ id, text, kind })
  setTimeout(() => {
    const i = toasts.findIndex((t) => t.id === id)
    if (i >= 0) toasts.splice(i, 1)
  }, ms)
}

// ── status, progress and the queue ───────────────────────────────────────────

const statusText = computed(() => {
  const st = status.value
  if (!st) return 'the backend is not answering'
  if (st.running) return st.executing ? `rendering · ${st.executing.class_type}` : 'rendering'
  return st.loaded ? 'ready · models loaded' : 'ready'
})
const statusClass = computed(() => (!status.value ? 'gone' : status.value.running ? 'busy' : 'up'))
const queued = computed(() => (status.value ? status.value.running + status.value.pending : 0))
const progress = computed(() => {
  const ex = status.value?.executing
  return ex && ex.max > 0 ? Math.round((100 * ex.value) / ex.max) : 0
})

/** a prompt's pictures, drawn in the nodes that saved them */
function showPictures(item: HistoryItem) {
  const byNode = new Map<string, HTMLImageElement[]>()
  for (const o of item.outputs) {
    const img = new Image()
    img.onload = () => graph.setDirtyCanvas(true, false)
    img.src = viewUrl(o)
    byNode.set(o.node, [...(byNode.get(o.node) ?? []), img])
  }
  for (const [node, imgs] of byNode) previews.set(node, imgs)
}

async function loadHistory() {
  try {
    const h = await ui('/history')
    if (!Array.isArray(h?.items) || !Number.isFinite(h.version)) return
    history.value = h.items
    historyVersion = h.version
  } catch {
    return // the backend went away; the status pill says so
  }
  for (const it of history.value) if (it.status !== 'queued' && it.status !== 'running') stopping.delete(it.id)
  for (const { item: it, here } of jobs.ended(history.value, sheet)) {
    const secs = typeof it.seconds === 'number' ? it.seconds.toFixed(1) : '?'
    if (it.status === 'success') {
      if (here) showPictures(it)
      toast(`#${it.number} done in ${secs} s`, 'ok', 2500)
    } else if (it.cancelled) {
      toast(`#${it.number} stopped`, 'info', 2500)
    } else {
      if (here && it.node) markFaulty([it.node])
      toast(`#${it.number} ${it.status === 'lost' ? 'lost' : 'failed'}: ${it.error ?? ''}`, 'error', 15000)
    }
  }
}

async function poll(): Promise<number | null> {
  try {
    status.value = await ui('/status')
    failures = 0
  } catch {
    // one miss is the backend restarting (it starts on demand); two, and it is gone
    if (++failures > 1) status.value = null
  }
  const st = status.value
  // the backend was away when the page opened
  if (st && !ready) await start(true)
  if (st && st.history_version !== historyVersion) {
    await loadHistory()
  }
  graph?.setDirtyCanvas(true, false)
  if (st && (st.running || st.pending)) return 600
  // nobody is looking: let an idle backend go rather than start it again every few seconds
  return document.hidden && st ? null : 2500
}

/** the nodes an error is about, outlined red until the next Queue */
function markFaulty(ids: string[]) {
  for (const n of graph._nodes as LGraphNode[]) n.has_errors = ids.includes(String(n.id))
  graph.setDirtyCanvas(true, true)
}

/** the node running now, outlined, when the prompt came from this editor */
function drawRunning(ctx: CanvasRenderingContext2D) {
  const ex = status.value?.executing
  if (!ex || !jobs.on(ex.prompt_id, sheet)) return
  const node = graph.getNodeById(Number(ex.node)) as LGraphNode | null
  if (!node) return
  const t = LiteGraph.NODE_TITLE_HEIGHT
  ctx.save()
  ctx.strokeStyle = '#7bc47f'
  ctx.lineWidth = 3
  ctx.strokeRect(node.pos[0] - 5, node.pos[1] - t - 5, node.size[0] + 10, node.size[1] + t + 10)
  ctx.restore()
}

// ── the graph ────────────────────────────────────────────────────────────────

function told(r: Opened, what: string) {
  if (r.missing.length) toast(`${what}: the red nodes are not something rustyui runs yet (${r.missing.join(', ')})`, 'error', 12000)
  else toast(`${what} opened`, 'ok', 2500)
}

/** Runs `load`, which puts another graph on the canvas, as one undoable step. */
function replaceGraph<T>(load: () => T): T {
  if (!ready) throw new Error('the backend is not answering yet')
  remember()
  let r: T
  try {
    r = load()
  } catch (e) {
    loadWorkflow(graph, JSON.parse(lastSaved)) // a broken file leaves the open graph as it was
    throw e
  }
  sheet = ++sheets
  previews.clear()
  remember()
  return r
}

async function loadInfo(): Promise<ObjectInfo> {
  const objectInfo: ObjectInfo = await api('/object_info')
  registerNodes(objectInfo)
  return objectInfo
}

async function refreshModels() {
  try {
    const objectInfo = await loadInfo()
    // the combos of nodes already on the canvas take the new lists (models added since)
    for (const node of graph._nodes as LGraphNode[]) {
      const def = objectInfo[node.type ?? '']
      if (!def) continue
      const all = { ...(def.input.required ?? {}), ...(def.input.optional ?? {}) }
      for (const w of (node.widgets ?? []) as any[]) {
        const spec = all[w.name]
        const values = comboValues(spec)
        if (w.type === 'combo' && values) w.options.values = values
      }
    }
    graph.setDirtyCanvas(true, true)
    toast('models and nodes read again', 'ok', 2500)
  } catch (e: any) {
    toast(`cannot read what the backend runs: ${e.message}`, 'error', 12000)
  }
}

async function queue() {
  if (queueing.value) return
  queueing.value = true
  try {
    await queueTimes()
  } finally {
    queueing.value = false
  }
}

async function queueTimes() {
  const times = Math.max(1, Math.min(64, Math.floor(batch.value) || 1))
  let sent = 0
  try {
    for (let i = 0; i < times; i++) {
      // built again each time: the seeds move after each one, as ComfyUI's do
      const from = sheet
      const { prompt, problems, faulty } = graphToPrompt(graph)
      markFaulty(faulty)
      if (problems.length) return toast(problems.join('\n'), 'error', 15000)
      try {
        const r = await api('/prompt', {
          method: 'POST',
          body: { prompt, title: titleOf(prompt), extra_data: { extra_pnginfo: { workflow: graph.serialize() } } },
        })
        jobs.add(r.prompt_id, from)
        sent++
        if (sheet !== from) break // another graph was opened meanwhile: its seeds are not ours to move
        remember()
        advanceSeeds(graph)
        undo.amend({ json: JSON.stringify(graph.serialize()), sheet })
      } catch (e: any) {
        if (e instanceof ApiError && sheet === from) markFaulty(e.nodes)
        return toast(e.message, 'error', 15000)
      }
    }
    toast(sent > 1 ? `${sent} queued` : 'queued', 'ok', 2000)
  } finally {
    if (sent) poller.kick()
  }
}

async function cancel(ids: string[]) {
  for (const id of ids) stopping.add(id)
  try {
    await ui('/cancel', { method: 'POST', body: { ids } })
  } catch (e: any) {
    for (const id of ids) stopping.delete(id)
    toast(e.message, 'error')
  }
  poller.kick()
}

/** the prompt rendering now, whoever queued it */
const runningId = computed(() => history.value.find((it) => it.status === 'running')?.id)

function saveWorkflow() {
  const blob = new Blob([JSON.stringify(graph.serialize(), null, 2)], { type: 'application/json' })
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = 'rustyui-workflow.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 2000)
}

async function open(file: File) {
  try {
    const load = await openFile(file)
    told(replaceGraph(() => load(graph)), file.name)
  } catch (e: any) {
    toast(`${file.name}: ${e.message}`, 'error', 10000)
  }
}

function onPick(e: Event) {
  const input = e.target as HTMLInputElement
  const f = input.files?.[0]
  if (f) open(f)
  input.value = ''
}

function onDrop(e: DragEvent) {
  const f = e.dataTransfer?.files?.[0]
  if (f) open(f)
}

function resetGraph() {
  if (!ready) return
  replaceGraph(() => defaultGraph(graph))
  toast('the default graph (Undo brings yours back)', 'ok', 3000)
}

async function openHistory(id: string) {
  try {
    const e = await ui(`/history/${encodeURIComponent(id)}`)
    // the editor's workflow when it sent one, else the graph that ran (tools send only that)
    const r = replaceGraph(() => (isWorkflow(e.workflow) ? loadWorkflow(graph, e.workflow) : loadApiGraph(graph, e.graph)))
    showPictures(e)
    if (e.status === 'error' && !e.cancelled && e.node) markFaulty([e.node])
    if (e.status === 'queued' || e.status === 'running') jobs.add(e.id, sheet)
    told(r, `#${e.number}`)
  } catch (err: any) {
    toast(err.message, 'error')
  }
}

/** a picture's own graph, as dropping the PNG would open it */
async function openPicture(o: Picture) {
  viewing.value = null
  try {
    const r = await fetch(viewUrl(o))
    if (!r.ok) throw new Error(`the backend answered ${r.status}`)
    await open(new File([await r.arrayBuffer()], o.filename, { type: 'image/png' }))
  } catch (e: any) {
    toast(`${o.filename}: ${e.message}`, 'error', 10000)
  }
}

async function forget(id: string) {
  try {
    await ui('/history/forget', { method: 'POST', body: { ids: [id] } })
    await loadHistory()
  } catch (e: any) {
    toast(e.message, 'error')
  }
}

// ── the prompt writer ─────────────────────────────────────────────────────────

const idea = ref('')
const writing = ref(false)

/** the CLIPTextEncode feeding a sampler's positive, else the first one */
function positiveNode(): LGraphNode | null {
  const nodes = graph._nodes as LGraphNode[]
  for (const n of nodes) {
    const slot = n.inputs?.find((i) => i.name === 'positive' && i.link != null)
    const link = slot ? graph.links.get(slot.link!) : undefined
    const from = link ? graph.getNodeById(link.origin_id) : null
    if (from?.type === 'CLIPTextEncode') return from
  }
  return nodes.find((n) => n.type === 'CLIPTextEncode') ?? null
}

/** The idea, with the prompt as it stands (its character and style tags stay), into that node. */
async function writePrompt() {
  if (writing.value) return
  const node = positiveNode()
  const widget = node?.widgets?.find((w: any) => w.name === 'text') as any
  if (!widget) return toast('there is no prompt node to write into', 'error')
  if (!idea.value.trim() && !String(widget.value ?? '').trim()) return toast('write an idea first', 'error')
  const from = sheet
  writing.value = true
  try {
    const r = await ui('/write', { method: 'POST', body: { idea: idea.value.trim(), prompt: String(widget.value ?? '') } })
    // another graph opened, or this node left the canvas, while the writer ran
    if (sheet !== from || graph.getNodeById(node!.id) !== node) {
      toast('the writer finished, but that graph is no longer open', 'info', 4000)
      return
    }
    remember() // so that Undo brings the prompt before it back
    widget.value = r.prompt
    graph.setDirtyCanvas(true, true)
    remember()
    toast(`written in ${r.seconds.toFixed(1)} s into "${node!.title}"`, 'ok', 3000)
  } catch (e: any) {
    toast(`the writer: ${e.message}`, 'error', 12000)
  } finally {
    writing.value = false
  }
}

async function freeVram() {
  try {
    const r = await api('/free', { method: 'POST', body: {} })
    toast(r.loaded ? 'the backend lets its models go after the current prompt' : 'nothing is loaded', 'ok')
  } catch (e: any) {
    toast(e.message, 'error')
  }
}

function togglePanel() {
  panelOpen.value = !panelOpen.value
  write(PANEL, panelOpen.value ? '1' : '0')
}

// ── wiring ───────────────────────────────────────────────────────────────────

/** the canvas at the screen's pixel density, as LiteGraph expects it (and ComfyUI sizes it) */
function resize() {
  const el = canvasEl.value
  if (!el || !canvas || !stage.value) return
  const { width, height } = stage.value.getBoundingClientRect()
  const ratio = window.devicePixelRatio || 1
  el.width = Math.round(width * ratio)
  el.height = Math.round(height * ratio)
  el.getContext('2d')?.scale(ratio, ratio)
  canvas.setDirty(true, true)
  canvas.draw(true, true)
}

function onKey(e: KeyboardEvent) {
  const typing = e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement
  const mod = e.ctrlKey || e.metaKey
  if (e.key === 'Escape' && viewing.value) {
    viewing.value = null
  } else if (mod && e.key === 'Enter') {
    e.preventDefault()
    if (!e.repeat) queue()
  } else if (mod && !typing && (e.key.toLowerCase() === 'z' || e.key.toLowerCase() === 'y')) {
    e.preventDefault()
    travel(e.shiftKey || e.key.toLowerCase() === 'y')
  } else if (mod && e.key.toLowerCase() === 's' && !typing) {
    e.preventDefault()
    saveWorkflow()
  } else if (mod && e.key.toLowerCase() === 'o' && !typing) {
    e.preventDefault()
    fileEl.value?.click()
  }
}

/** Keeps the graph as it is now: for the next visit, and as an undo step if it changed. */
function remember() {
  // not before the graph is up: an empty canvas would take the saved one's place
  if (!ready) return
  const json = JSON.stringify(graph.serialize())
  if (json !== lastSaved) {
    lastSaved = json
    write(SAVED, json)
  }
  undo.push({ json, sheet })
  canUndo.value = undo.canUndo
}

/** Undo, or redo. */
function travel(forward: boolean) {
  remember() // an edit made since the last look is the first thing to undo
  const s = forward ? undo.redo() : undo.undo()
  if (!s) return
  loadWorkflow(graph, JSON.parse(s.json))
  if (s.sheet !== sheet) previews.clear()
  sheet = s.sheet
  // as the graph writes it back, so that reading it is not taken for an edit
  undo.amend({ json: JSON.stringify(graph.serialize()), sheet })
  remember()
}

let pressed = false
function onPress(e: PointerEvent) {
  if (e.button === 0) pressed = true
}
function onBlur() {
  pressed = false
}
/** a drag, a click or a key is over: LiteGraph has changed what it will by the next frame */
function onRelease(e: Event) {
  if (e.type !== 'keyup') pressed = false
  else if (e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLInputElement) return
  requestAnimationFrame(remember)
}

function onVisible() {
  if (!document.hidden) poller.kick()
}

/** Reads the backend's nodes, then puts up the graph left open last time (or the default one). */
async function start(quiet = false) {
  try {
    await loadInfo()
  } catch (e: any) {
    if (!quiet) toast(`cannot read what the backend runs: ${e.message}`, 'error', 15000)
    return
  }
  try {
    // the first editor's own format starts over
    const saved = JSON.parse(read(SAVED) ?? 'null')
    if (!isWorkflow(saved)) throw new Error('nothing saved')
    loadWorkflow(graph, saved)
  } catch {
    defaultGraph(graph)
  }
  ready = true
  lastSaved = JSON.stringify(graph.serialize())
  undo.amend({ json: lastSaved, sheet })
}

let observer: ResizeObserver | null = null
let dprQuery: MediaQueryList | null = null

onMounted(async () => {
  LiteGraph.release_link_on_empty_shows_menu = true
  LiteGraph.middle_click_slot_add_default_node = true
  LiteGraph.alt_drag_do_clone_nodes = true
  graph = new LGraph()
  canvas = new LGraphCanvas(canvasEl.value!, graph)
  canvas.clear_background_color = '#1d1d1d'
  canvas.onDrawForeground = drawRunning
  canvas.show_info = false // LiteGraph's frame counter
  attachTextareas(canvas, layerEl.value!)
  observer = new ResizeObserver(resize)
  observer.observe(stage.value!)
  // a window moved to a screen of another density
  dprQuery = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`)
  dprQuery.addEventListener('change', resize)
  resize()
  // for poking at from the console (and the headless tests): check() is what Queue would send
  ;(window as any).rustyui = { graph, canvas, previews, check: () => graphToPrompt(graph) }
  window.addEventListener('keydown', onKey)
  window.addEventListener('pagehide', remember)
  window.addEventListener('pointerdown', onPress, true)
  window.addEventListener('blur', onBlur)
  for (const ev of ['pointerup', 'pointercancel', 'keyup']) window.addEventListener(ev, onRelease, true)
  document.addEventListener('visibilitychange', onVisible)
  await start()
  // what no key or button told of (typing in a prompt), but nothing halfway through a drag
  saveTimer = window.setInterval(() => pressed || remember(), 2000)
  poller.kick()
})

onBeforeUnmount(() => {
  poller.stop()
  clearInterval(saveTimer)
  observer?.disconnect()
  dprQuery?.removeEventListener('change', resize)
  window.removeEventListener('keydown', onKey)
  window.removeEventListener('pagehide', remember)
  window.removeEventListener('pointerdown', onPress, true)
  window.removeEventListener('blur', onBlur)
  for (const ev of ['pointerup', 'pointercancel', 'keyup']) window.removeEventListener(ev, onRelease, true)
  document.removeEventListener('visibilitychange', onVisible)
})
</script>

<template>
  <div class="app" :class="{ 'panel-open': panelOpen }">
    <header class="bar">
      <div class="brand"><img :src="icon" alt="" /><span>rustyui</span></div>
      <button id="queue-btn" class="primary" title="Queue the graph (Ctrl+Enter)" :disabled="queueing" @click="queue">Queue</button>
      <input v-model.number="batch" class="batch" type="number" min="1" max="64" title="how many to queue" />
      <span class="sep"></span>
      <button title="Open a workflow, an API graph or a PNG (Ctrl+O), or drop one on the canvas" @click="fileEl?.click()">Open</button>
      <button title="Save the workflow (Ctrl+S)" @click="saveWorkflow">Save</button>
      <button title="Undo (Ctrl+Z); Ctrl+Shift+Z does it again" :disabled="!canUndo" @click="travel(false)">Undo</button>
      <button title="Start again from the default graph" @click="resetGraph">Default</button>
      <button title="Read the models and nodes again" @click="refreshModels">Models</button>
      <button title="Unload the backend's models (frees the card)" @click="freeVram">Free VRAM</button>
      <template v-if="status?.writer">
        <span class="sep"></span>
        <input v-model="idea" class="idea" placeholder="an idea for the prompt writer" @keydown.enter.exact="writePrompt" />
        <button :disabled="writing" title="An LLM on the card writes the tags into the prompt node" @click="writePrompt">{{ writing ? 'Writing…' : 'Write' }}</button>
      </template>
      <div class="spacer"></div>
      <div v-if="progress" class="progress" :title="`${progress}%`"><div :style="{ width: progress + '%' }"></div></div>
      <div id="engine" class="pill" :class="statusClass"><span class="dot"></span>{{ statusText }}</div>
      <div class="pinned">
        <button v-if="runningId" class="stop" title="Stop the prompt that is rendering" :disabled="stopping.has(runningId)" @click="cancel([runningId])">
          {{ stopping.has(runningId) ? 'Stopping…' : 'Stop' }}
        </button>
        <button class="panel-btn" :title="panelOpen ? 'Hide the queue' : 'Show the queue'" @click="togglePanel">
          Queue{{ queued ? ` (${queued})` : '' }} {{ panelOpen ? '▸' : '◂' }}
        </button>
      </div>
    </header>
    <main ref="stage" class="stage" @dragover.prevent @drop.prevent="onDrop">
      <canvas ref="canvasEl" class="graph" tabindex="0"></canvas>
      <div ref="layerEl" class="layer"></div>
    </main>
    <QueuePanel v-if="panelOpen" :items="history" :stopping="stopping" @cancel="cancel" @open="openHistory" @forget="forget" @view="(o) => (viewing = o)" />
    <input ref="fileEl" type="file" accept=".json,.png,application/json,image/png" hidden @change="onPick" />
    <div v-if="viewing" class="lightbox" @click="viewing = null">
      <figure>
        <video v-if="isVideo(viewing)" :src="viewUrl(viewing)" controls autoplay loop @click.stop />
        <img v-else :src="viewUrl(viewing)" alt="" />
        <figcaption>{{ (viewing.subfolder ? viewing.subfolder + '/' : '') + viewing.filename }}</figcaption>
      </figure>
      <div class="lacts" @click.stop>
        <button @click="openPicture(viewing)">Open its graph</button>
        <a class="button" :href="viewUrl(viewing)" target="_blank" rel="noopener">Full size</a>
      </div>
    </div>
    <div class="toasts">
      <div v-for="t in toasts" :key="t.id" class="toast" :class="t.kind">{{ t.text }}</div>
    </div>
  </div>
</template>
