// The one polling chain. Queue and Cancel want an answer now, and a poll may already be waiting
// for the backend: starting another loop beside it would leave both running for good.

export class Poller {
  private timer: ReturnType<typeof setTimeout> | undefined
  private busy = false
  private again = false
  private on = false

  /** `step` does one poll and answers how long to wait for the next (ms), or null to wait for a kick */
  constructor(private step: () => Promise<number | null>) {}

  /** Polls now, or once more right after the poll that is under way. Starts a stopped poller. */
  kick() {
    this.on = true
    clearTimeout(this.timer)
    if (this.busy) this.again = true
    else void this.run()
  }

  stop() {
    this.on = false
    this.again = false
    clearTimeout(this.timer)
  }

  private async run() {
    this.busy = true
    let wait: number | null = 2500
    try {
      wait = await this.step()
    } catch (e) {
      console.error('poll', e)
    }
    this.busy = false
    if (!this.on) return
    if (this.again) {
      this.again = false
      void this.run()
    } else if (wait != null) {
      this.timer = setTimeout(() => void this.run(), wait)
    }
  }
}
