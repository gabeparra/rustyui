import { expect, test } from 'bun:test'
import type { LGraph } from '@comfyorg/litegraph'
import { graphToPrompt } from '../src/graph/prompt'
import { info } from '../src/graph/registry'

// Model just the LiteGraph slots and links read by graphToPrompt, without a canvas.
function build(inputs: Record<string, string[]>, reroutes: string[] = []) {
  const links = new Map()
  const nodes = Object.entries(inputs).map(([id, sources]) => {
    const type = reroutes.includes(id) ? 'Reroute' : id === 'out' ? 'SaveImage' : 'Node' + id
    const slots = sources.map((origin_id, index) => {
      const link = links.size + 1
      links.set(link, { origin_id, origin_slot: 0 })
      return { name: 'image' + index, link }
    })
    info[type] = {
      name: type, display_name: type, category: 'test', output: [], output_name: [],
      output_node: id === 'out',
      input: { required: Object.fromEntries(slots.map(s => [s.name, ['IMAGE']])) },
    }
    return { id, type, inputs: slots, title: type }
  })
  return graphToPrompt({
    _nodes: nodes, links, getNodeById: (id: string) => nodes.find(n => n.id === id),
  } as unknown as LGraph)
}

test('reports a two-node cycle behind the output', () => {
  expect(build({ out: ['a'], a: ['b'], b: ['a'] }).problems.join()).toContain('cycle')
})

test('reports a self-link', () => {
  expect(build({ out: ['a'], a: ['a'] }).problems.join()).toContain('cycle')
})

test('reports a reroute loop', () => {
  expect(build({ out: ['a'], a: ['b'], b: ['a'] }, ['a', 'b']).problems.join()).toContain('cycle')
})

test('allows shared dependencies and ignores disconnected cycles', () => {
  const result = build({ out: ['a', 'b'], a: ['shared'], b: ['shared'], shared: [], orphan: ['orphan'] })
  expect(result.problems).toEqual([])
  expect(Object.keys(result.prompt).sort()).toEqual(['a', 'b', 'out', 'shared'])
})
