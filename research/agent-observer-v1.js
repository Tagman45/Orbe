/* AgentCore -> Orbe: observation only, never a neural stimulus or proof of cognition. */
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (root) root.OrbeAgentObserverV1 = api;
})(typeof globalThis !== 'undefined' ? globalThis : undefined, function () {
  'use strict';
  const STATES = new Set(['INIT','PLAN','EXECUTE','OBSERVE','REFLECT','REPLAN','VERIFY','DONE','ERROR','PAUSED']);
  function create(maxHistory = 128) {
    if (!Number.isSafeInteger(maxHistory) || maxHistory < 1 || maxHistory > 4096) throw Error('history budget');
    let state = 'INIT', testVerified = false, done = false;
    const history = [];
    function ingest(event) {
      if (!event || typeof event !== 'object' || Array.isArray(event) || typeof event.type !== 'string') return false;
      if (event.type === 'state_change') {
        if (!STATES.has(event.state)) return false;
        if (event.state === 'DONE' && !testVerified) return false;
        state = event.state;
      } else if (event.type === 'verify_result') {
        testVerified = event.test_success === true && event.returncode === 0;
        if (!testVerified) done = false;
      } else if (event.type === 'done') {
        if (!testVerified || event.verified !== true || !Number.isSafeInteger(event.tasks_total)
            || event.tasks_total <= 0 || event.tasks_done !== event.tasks_total) return false;
        done = true;
        state = 'DONE';
      } else if (event.type === 'error') {
        state = 'ERROR'; done = false; testVerified = false;
      } else if (!['task_update','patch_generated','patch_approved','approval_required'].includes(event.type)) {
        return false;
      }
      const safe = Object.freeze({type: event.type, state, verified: testVerified,
        done, cycle: Number.isSafeInteger(event.cycle) && event.cycle >= 0 ? event.cycle : null});
      history.push(safe);
      if (history.length > maxHistory) history.shift();
      return true;
    }
    function snapshot() {
      return Object.freeze({schema: 1, source: 'external-agent-observation', state,
        testsVerified: testVerified, done, eventCount: history.length,
        events: Object.freeze(history.slice())});
    }
    return Object.freeze({ingest, snapshot});
  }
  return Object.freeze({create});
});
