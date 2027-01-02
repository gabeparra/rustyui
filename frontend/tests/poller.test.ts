import { expect, test } from 'bun:test'
import { Poller } from '../src/poller'

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms))

test('kicks during a slow poll do not start more loops', async () => {
  let running = 0
  let most = 0
  let polls = 0
  const p = new Poller(async () => {
    polls++
    most = Math.max(most, ++running)
    await sleep(20)
    running--
    return 1000
  })
  p.kick()
  for (let i = 0; i < 5; i++) p.kick()
  await sleep(120)
  p.stop()
  // the one under way, and one more for all five kicks
  expect([polls, most]).toEqual([2, 1])
})

test('null waits for a kick, and a failed poll is not the last', async () => {
  let polls = 0
  const p = new Poller(async () => {
    if (++polls === 1) return null
    throw new Error('the backend went away')
  })
  const log = console.error
  console.error = () => {}
  p.kick()
  await sleep(10)
  expect(polls).toBe(1)
  p.kick()
  await sleep(10)
  p.kick()
  await sleep(10)
  p.stop()
  console.error = log
  expect(polls).toBe(3)
})

test('stop during a poll ends the loop', async () => {
  let polls = 0
  const p = new Poller(async () => {
    polls++
    await sleep(5)
    return 0
  })
  p.kick()
  p.stop()
  await sleep(30)
  expect(polls).toBe(1)
})
