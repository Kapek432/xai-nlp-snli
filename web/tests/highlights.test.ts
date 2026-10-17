import assert from 'node:assert/strict'
import { test } from 'node:test'
import { highlightParts } from '../src/lib/highlights.ts'

test('repeated words keep separate attributions and original whitespace', () => {
  const parts = highlightParts('good  good!', [
    { word: 'good', importance: 1, segment: 'text', kind: 'token', start: 0, end: 4 },
    { word: 'good', importance: -2, segment: 'text', kind: 'token', start: 6, end: 10 },
  ], 'text')
  assert.equal(parts.map(p => p.text).join(''), 'good  good!')
  assert.deepEqual(parts.filter(p => p.score !== undefined), [
    { text: 'good', score: 1 }, { text: 'good', score: -2 },
  ])
})

test('offsets use Unicode code points including characters after emoji', () => {
  const parts = highlightParts('😀 good', [
    { word: 'good', importance: 1, segment: 'text', kind: 'token', start: 2, end: 6 },
  ], 'text')
  assert.deepEqual(parts, [{ text: '😀 ' }, { text: 'good', score: 1 }])
})

test('token scores without positions never spread to matching words', () => {
  const parts = highlightParts('good good', [
    { word: 'good', importance: 1, segment: 'text', kind: 'token' },
  ], 'text')
  assert.deepEqual(parts, [{ text: 'good good' }])
})

test('feature highlights are lexical, exclude ngrams and other segments', () => {
  const parts = highlightParts('Good\n good movie.', [
    { word: 'good', importance: 1, segment: 'hypothesis', kind: 'feature' },
    { word: 'movie', importance: -1, segment: 'premise', kind: 'feature' },
    { word: 'good movie', importance: 3, segment: 'hypothesis', kind: 'feature' },
  ], 'hypothesis')
  assert.equal(parts.map(p => p.text).join(''), 'Good\n good movie.')
  assert.deepEqual(parts.filter(p => p.score !== undefined), [
    { text: 'Good', score: 1 }, { text: 'good', score: 1 },
  ])
})
