"""The Lens Design preview must stay usable while the server verifies the trial."""

from pathlib import Path

from viewer_js import _run


def test_sampling_modes_manual_verification_and_discard():
    static = Path(__file__).parents[2] / "optomech/view/static/lens"
    scripts = ["lens.js", "lens-sheet.js", "lens-solver.js"]
    _run("""
const dlg = {showModal() {this.open = true}, close() {this.open = false}}, app = {}
const document = {
  getElementById: id => ({app,dlg,trialReview:dlg.innerHTML?.includes('id="trialReview"')})[id],
  createElement: () => ({style:{}, remove(){}}), body:{append(){}, style:{}}, addEventListener(){}
}
""" + "\n".join((static / name).read_text() for name in scripts) + """
const environment = {reference:20}, saving = false
const conditionReview = () => '', diameterReview = () => ''
function draw() {cur = trial ? db[draft.solution] : draft}
draft = db[key] = {p:{T1:10}}
draw()
bounds.T1 = [9,11]
waves = [532]
angles = [[0,0]]
const run = {strategy, initial_merit:3, merit:1, stop:'stationary', rays:counts[1], elapsed_ms:15}
const design = {p:{T1:9.5}, rows:[{r:2,hits:50}]}
const verified = {design, baseline:{rows:[{r:3,hits:50}]},
  run:{...run, pupil:{ok:true}, verification:counts[2], lost:0, baseline_lost:0}}
const pending = [], requests = []
const parent = {fetch:async (url, {body,signal}) => ({json: async () => {
  const request = JSON.parse(body)
  if (url === '/api/lens/candidate') {
    requests.push(request)
    if (request.p.T1 !== 9.5) return structuredClone({design,run:{...run,rays:request.optimization}})
    return new Promise(resolve => pending.push({resolve,signal}))
  }
  assert.equal(url, '/api/lens/verify_solution')
  assert.deepEqual(JSON.parse(body).candidate, design.p)
  return new Promise(resolve => pending.push({resolve,signal}))
}})}
const finish = async result => {
  await new Promise(resolve => setImmediate(resolve))
  pending.shift().resolve(structuredClone(result))
  await new Promise(resolve => setImmediate(resolve))
}
;(async () => {
  assert.equal(solveMode, 'full')
  await solve()
  assert.equal(requests.pop().optimization, counts[2])
  assert.equal(pending.length, 0)
  assert.ok(!failedTrial())
  closeDialog()
  discard()
  solveMode = 'progressive'
  await solve()
  assert.deepEqual(requests.map(r=>r.optimization), [counts[1],counts[2]])
  assert.deepEqual(requests[1].p, design.p)
  assert.deepEqual(requests[1].bounds, requests[0].bounds)
  assert.ok(!failedTrial() && draft.refining)
  await finish({design,run:{...run,rays:counts[2]}})
  assert.match(dlg.innerHTML, /30 ms/)
  assert.match(dlg.innerHTML, /Quick merit/)
  closeDialog()
  discard()
  await solve()
  closeDialog()
  discard()
  assert.ok(pending[0].signal.aborted)
  solveMode = 'quick'
  await solve()
  await finish({design,run:{...run,rays:counts[2]}})
  assert.equal(draft.run.rays, counts[1])
  assert.ok(!failedTrial())
  checkTrial()
  await new Promise(resolve => setImmediate(resolve))
  assert.ok(review && trial && !busy && !app.inert)
  assert.match(dlg.innerHTML, /Verifying draft and trial/)
  assert.match(dlg.innerHTML, /disabled[^>]*>Keep changes/)
  keep()
  assert.ok(review && failedTrial())
  closeDialog()
  discard()
  assert.ok(pending[0].signal.aborted)
  await solve()
  checkTrial()
  await finish(verified)
  assert.ok(failedTrial(), 'Late verification must not approve another trial')
  await finish({error:'<offline>'})
  assert.match(dlg.innerHTML, /&lt;offline&gt;/)
  assert.ok(failedTrial())
  retryVerification()
  await finish({...verified,run:{...verified.run,verificationConditions:[{ok:false}]}})
  assert.ok(failedTrial(), 'Failed temperature blocks acceptance')
  closeDialog()
  discard()
  await solve()
  checkTrial()
  pop('A different dialog')
  await finish(verified)
  assert.equal(dlg.innerHTML, 'A different dialog')
  assert.equal(failedTrial(), false)
  compare()
  assert.match(dlg.innerHTML, /Reference verification/)
  assert.doesNotMatch(dlg.innerHTML, /disabled[^>]*>Keep changes/)
})().catch(e => {console.error(e);process.exitCode = 1})
""")
