import { expect, test } from 'bun:test'
import type { HistoryItem } from '../src/api'
import { Jobs } from '../src/jobs'

const item = (id: string, status: HistoryItem['status']) => ({ id, status, outputs: [] }) as unknown as HistoryItem

test('a picture belongs to the graph that was queued, not the one open when it is done', () => {
  const jobs = new Jobs()
  jobs.add('first', 0)
  jobs.add('second', 1)
  const ended = jobs.ended([item('first', 'success'), item('second', 'success')], 1)
  expect(ended.map((e) => [e.item.id, e.here])).toEqual([['first', false], ['second', true]])
})

test('each of our prompts is told once, when it ends, and others never', () => {
  const jobs = new Jobs()
  jobs.add('a', 0)
  expect(jobs.ended([item('a', 'running'), item('tool', 'error')], 0)).toEqual([])
  expect(jobs.on('a', 0)).toBe(true)
  expect(jobs.ended([item('a', 'error')], 0).length).toBe(1)
  expect(jobs.ended([item('a', 'error')], 0)).toEqual([])
})
