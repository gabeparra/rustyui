import { expect, test } from 'bun:test'
import { Undo } from '../src/graph/undo'

const wf = (...nodes: [id: number, x: number][]) => JSON.stringify({ nodes: nodes.map(([id, x], order) => ({ id, pos: [x, 0], order })), links: [] })
const s = (json: string, sheet = 0) => ({ json, sheet })

test('undo and redo walk the edits, and a new edit drops what was undone', () => {
  const u = new Undo()
  const [a, b, c] = [wf([1, 0]), wf([1, 10]), wf([1, 20])]
  for (const g of [a, b, b, c]) u.push(s(g))
  expect(u.undo()?.json).toBe(b)
  expect(u.undo()?.json).toBe(a)
  expect(u.undo()).toBeNull()
  expect(u.redo()?.json).toBe(b)
  u.push(s(wf([1, 99])))
  expect(u.canRedo).toBe(false)
  expect(u.undo()?.json).toBe(b)
})

test('bringing a node to the front is not an edit', () => {
  const u = new Undo()
  u.push(s(wf([1, 0], [2, 5])))
  expect(u.push(s(wf([2, 5], [1, 0])))).toBe(false)
  expect(u.canUndo).toBe(false)
})

test('seeds moving after Queue are not an undo step', () => {
  const u = new Undo()
  u.push(s(wf([1, 0])))
  u.push(s(wf([1, 1])))
  u.amend(s(wf([1, 2])))
  expect(u.undo()?.json).toBe(wf([1, 0]))
  expect(u.redo()?.json).toBe(wf([1, 2]))
})

test('opening an identical graph is a step back to the sheet before', () => {
  const u = new Undo()
  u.push(s(wf([1, 0]), 0))
  u.push(s(wf([1, 0]), 1))
  expect(u.undo()).toEqual(s(wf([1, 0]), 0))
})

test('keeps a bounded number of steps', () => {
  const u = new Undo(3)
  for (let i = 0; i < 10; i++) u.push(s(wf([1, i])))
  let n = 0
  while (u.undo()) n++
  expect(n).toBe(3)
})
