import assert from 'node:assert/strict'
import { test } from 'node:test'
import { comparisonKey, comparisonMatches, defaultComparisonMethods, visibleComparisonText } from '../src/lib/comparison.ts'

test('defaults prefer available quick methods and never add unsupported methods', () => {
  assert.deepEqual(defaultComparisonMethods(['ig','shap','random','attention_rollout']), ['ig','attention_rollout','random'])
  assert.deepEqual(defaultComparisonMethods(['linear_weights','lime','random']), ['linear_weights','random'])
  assert.deepEqual(defaultComparisonMethods([]), [])
})

test('comparison context retains exact text, method set and metrics choice', () => {
  const key = comparisonKey('own', {text:'good  film'}, ['random','ig'], true)
  assert.equal(key, comparisonKey('own', {text:'good  film'}, ['ig','random'], true))
  assert.notEqual(key, comparisonKey('other', {text:'good  film'}, ['ig','random'], true))
  assert.notEqual(key, comparisonKey('own', {text:'good film'}, ['ig','random'], true))
  assert.notEqual(key, comparisonKey('own', {text:'good  film'}, ['ig'], true))
  assert.notEqual(key, comparisonKey('own', {text:'good  film'}, ['ig','random'], false))
  assert.notEqual(key, comparisonKey('own', {text:'good  film'}, ['ig','random'], true, 'mask'))
})

test('a response cannot mix runs, targets, inputs or model contexts', () => {
  const result = {
    prediction:{model_id:'own',run_id:'run42',predicted_index:1}, input:{text:'good'}, include_faithfulness:false,
    methods:[{method:'ig',explanation:{model_id:'own',run_id:'run42',target_index:1}}],
  }
  assert.equal(comparisonMatches(result,'own',{text:'good'},['ig'],false),true)
  const masked = {...result, include_faithfulness:true, removal:'mask' as const}
  assert.equal(comparisonMatches(masked,'own',{text:'good'},['ig'],true,'mask'),true)
  assert.equal(comparisonMatches(masked,'own',{text:'good'},['ig'],true,'delete'),false)
  assert.equal(comparisonMatches(result,'own',{text:'bad'},['ig'],false),false)
  assert.equal(comparisonMatches({...result,methods:[{method:'ig',explanation:{model_id:'own',run_id:'run43',target_index:1}}]},'own',{text:'good'},['ig'],false),false)
  assert.equal(comparisonMatches({...result,methods:[{method:'ig',explanation:{model_id:'own',run_id:'run42',target_index:0}}]},'own',{text:'good'},['ig'],false),false)
})

test('truncated tails use source Unicode positions and remain explicitly separate', () => {
  const attrs = [{word:'kot',importance:1,segment:'text',kind:'token',start:2,end:5}]
  assert.deepEqual(visibleComparisonText('😀 kot śpi',attrs,'text',true), {visible:'😀 kot',hidden:' śpi'})
  assert.deepEqual(visibleComparisonText('😀 kot śpi',attrs,'text',false), {visible:'😀 kot śpi',hidden:''})
  assert.deepEqual(visibleComparisonText('kot',[], 'hypothesis',true), {visible:'',hidden:'kot'})
})
