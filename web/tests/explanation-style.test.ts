import assert from 'node:assert/strict'
import { test } from 'node:test'
import { attributionColor, attributionScale, explanationLegend } from '../src/lib/explanation-style.ts'
import { modelProbability } from '../src/lib/format.ts'

test('attention and random are not labelled as class support', () => {
  for (const method of ['attention_rollout', 'random']) {
    assert.equal(attributionColor(0.5, 1, method), attributionColor(-0.5, 1, method))
    assert.doesNotMatch(explanationLegend(method), /Zielony wspiera/)
  }
  assert.match(explanationLegend('attention_rollout'), /uwag/)
  assert.match(explanationLegend('random'), /Losow/)
  assert.notEqual(attributionColor(0.5, 1, 'ig'), attributionColor(-0.5, 1, 'ig'))
})

test('a small attribution scale gives the same colors as the equivalent large scale', () => {
  const small = attributionScale([{importance: 1e-12}, {importance: -3e-12}])
  assert.equal(attributionColor(1e-12, small), attributionColor(1, 3))
  assert.equal(attributionColor(-3e-12, small), attributionColor(-3, 3))
  assert.equal(attributionColor(0, small), 'transparent')
})

test('prediction labels do not round non-extreme probabilities to 0 or 100 percent', () => {
  assert.equal(modelProbability(0.9997957348823547), '99,98%')
  assert.equal(modelProbability(0.999999), '>99,99%')
  assert.equal(modelProbability(0.000001), '<0,01%')
  assert.equal(modelProbability(1), '100%')
  assert.equal(modelProbability(0), '0%')
})
