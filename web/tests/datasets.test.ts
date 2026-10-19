import assert from 'node:assert/strict'
import { test } from 'node:test'
import { datasetsFor, modelsForDataset, predictionMatchesModel, labelText } from '../src/lib/datasets.ts'

test('language and semantic task select datasets independently of identifiers', () => {
  const catalog = [
    { id: 'polemo2', language: 'pl', task_type: 'sentiment' },
    { id: 'cdsc_e', language: 'pl', task_type: 'nli' },
    { id: 'sst2', language: 'en', task_type: 'sentiment' },
  ]
  assert.deepEqual(datasetsFor(catalog, 'pl', 'sentiment').map(d => d.id), ['polemo2'])
  assert.deepEqual(datasetsFor(catalog, 'pl', 'nli').map(d => d.id), ['cdsc_e'])
})

test('model selection follows explicit dataset metadata, not the model ID prefix', () => {
  const models = [{ id: 'opaque-model', dataset_id: 'cdsc_e' }, { id: 'cdsc_e_fake', dataset_id: 'snli' }]
  assert.deepEqual(modelsForDataset(models, 'cdsc_e').map(m => m.id), ['opaque-model'])
})

test('predictions from a previous model or dataset cannot enter the active result panel', () => {
  const active = { id: 'model-2', dataset_id: 'polemo2' }
  assert.equal(predictionMatchesModel({ model_id: 'model-1', dataset_id: 'polemo2' }, active), false)
  assert.equal(predictionMatchesModel({ model_id: 'model-2', dataset_id: 'sst2' }, active), false)
  assert.equal(predictionMatchesModel({ model_id: 'model-2', dataset_id: 'polemo2' }, active), true)
})

test('four sentiment labels stay distinct in the Polish UI', () => {
  assert.deepEqual(['negative', 'positive', 'neutral', 'ambiguous'].map(labelText),
    ['Negatywna', 'Pozytywna', 'Neutralna', 'Ambiwalentna'])
  assert.equal(labelText('entailment'), 'Wynikanie')
  assert.equal(labelText('future-label'), 'future-label')
})

test('figure scope uses language and dataset metadata including shared comparisons', async () => {
  const { figuresForDataset } = await import('../src/lib/datasets.ts')
  const figures = [
    { name: 'opaque', language: 'pl', dataset_ids: ['polemo2', 'cdsc_e'] },
    { name: 'polemo2_fake', language: 'en', dataset_ids: ['sst2'] },
    { name: 'nli', language: 'pl', dataset_ids: ['cdsc_e'] },
  ]
  assert.deepEqual(figuresForDataset(figures, 'pl', 'polemo2').map(f => f.name), ['opaque'])
  assert.deepEqual(figuresForDataset(figures, 'pl', 'cdsc_e').map(f => f.name), ['opaque', 'nli'])
  assert.deepEqual(figuresForDataset(figures, 'en', 'sst2').map(f => f.name), ['polemo2_fake'])
})
