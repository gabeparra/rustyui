// The prompts queued from this editor, and the graph ("sheet") each was queued from. Opening
// another graph starts a new sheet: node ids repeat between graphs, so a picture, a progress
// outline or an error belongs on a node only while the graph that was queued is still open.
import type { HistoryItem } from './api'

export class Jobs {
  private sheets = new Map<string, number>()

  add(id: string, sheet: number) {
    this.sheets.set(id, sheet)
  }

  /** whether this prompt came from the graph open now */
  on(id: string, sheet: number): boolean {
    return this.sheets.get(id) === sheet
  }

  /** our prompts that have ended, each told once; `here` when their graph is still the open one */
  ended(items: HistoryItem[], sheet: number): { item: HistoryItem; here: boolean }[] {
    const out: { item: HistoryItem; here: boolean }[] = []
    for (const item of items) {
      if (!this.sheets.has(item.id) || item.status === 'queued' || item.status === 'running') continue
      out.push({ item, here: this.on(item.id, sheet) })
      this.sheets.delete(item.id)
    }
    return out
  }
}
