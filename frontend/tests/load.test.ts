import { expect, test } from 'bun:test'
import { thumbUrl } from '../src/api'
import { openFile } from '../src/graph/load'

test('a file that holds no graph is refused before the open graph is touched', async () => {
  // no graph is passed in at all: the refusal comes from reading the file
  for (const text of ['{"hello": 1}', '[]', 'not json']) {
    await expect(openFile(new File([text], 'x.json', { type: 'application/json' }))).rejects.toThrow()
  }
  await expect(openFile(new File([new Uint8Array(20)], 'x.png', { type: 'image/png' }))).rejects.toThrow('not a PNG')
})

test('a workflow or an API graph answers what loads it', async () => {
  const wf = new File([JSON.stringify({ nodes: [], links: [], version: 0.4 })], 'wf.json')
  expect(typeof (await openFile(wf))).toBe('function')
  const api = new File([JSON.stringify({ prompt: { 1: { class_type: 'SaveImage', inputs: {} } } })], 'api.json')
  expect(typeof (await openFile(api))).toBe('function')
})

test('a thumbnail address changes when its file name is used again', () => {
  const o = { filename: 'a b.png', subfolder: 'x/y' }
  expect(thumbUrl(o, 100)).toBe('/rustyui/thumb?filename=a%20b.png&subfolder=x%2Fy&w=256&v=100')
  expect(thumbUrl(o, 100)).not.toBe(thumbUrl(o, 200))
})
