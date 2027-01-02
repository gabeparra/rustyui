// Undo and redo over whole graphs, as ComfyUI's change tracker keeps them: the editor hands in the
// serialized graph after something may have changed, and a state is kept only when it did.

export interface Saved {
  /** the workflow, serialized */
  json: string
  /** which opened graph it belongs to (a picture is drawn only on the graph that made it) */
  sheet: number
}

/** What counts as a change: clicking a node brings it to the front, which only reorders the list. */
function shape(json: string): string {
  const wf = JSON.parse(json)
  const nodes = (wf.nodes ?? []).map(({ order: _, ...n }: any) => n).sort((a: any, b: any) => Number(a.id) - Number(b.id))
  return JSON.stringify({ ...wf, nodes })
}

export class Undo {
  private past: Saved[] = []
  private future: Saved[] = []
  private now: (Saved & { shape: string }) | null = null

  constructor(private keep = 50) {}

  get canUndo() {
    return this.past.length > 0
  }

  get canRedo() {
    return this.future.length > 0
  }

  /** The graph as it is now; the state before it becomes an undo step if this one differs. */
  push(s: Saved): boolean {
    if (this.now?.json === s.json && this.now.sheet === s.sheet) return false
    const next = { ...s, shape: shape(s.json) }
    const changed = !!this.now && (this.now.shape !== next.shape || this.now.sheet !== s.sheet)
    if (changed) {
      this.past.push({ json: this.now!.json, sheet: this.now!.sheet })
      if (this.past.length > this.keep) this.past.shift()
      this.future = []
    }
    this.now = next
    return changed
  }

  /** The graph as it is now, without an undo step: a change that was not an edit (seeds moving). */
  amend(s: Saved) {
    this.now = { ...s, shape: shape(s.json) }
  }

  undo(): Saved | null {
    return this.step(this.past, this.future)
  }

  redo(): Saved | null {
    return this.step(this.future, this.past)
  }

  private step(from: Saved[], to: Saved[]): Saved | null {
    if (!this.now) return null
    const s = from.pop()
    if (!s) return null
    to.push({ json: this.now.json, sheet: this.now.sheet })
    this.amend(s)
    return s
  }
}
