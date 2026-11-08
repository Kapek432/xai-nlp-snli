import assert from 'node:assert/strict'
import { test } from 'node:test'
import { attributionColor, explanationLegend } from '../src/lib/explanation-style.ts'

test('attention and random are not labelled as class support', () => {
  for (const method of ['attention_rollout', 'random']) {
    assert.equal(attributionColor(0.5, 1, method), attributionColor(-0.5, 1, method))
    assert.doesNotMatch(explanationLegend(method), /Zielony wspiera/)
  }
  assert.match(explanationLegend('attention_rollout'), /uwag/)
  assert.match(explanationLegend('random'), /Losow/)
  assert.notEqual(attributionColor(0.5, 1, 'ig'), attributionColor(-0.5, 1, 'ig'))
})
