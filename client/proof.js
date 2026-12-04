'use strict';
const selector = document.querySelector('#source');
const status = document.querySelector('#status');
const content = document.querySelector('#content');
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function section(parent, title, lines, className) {
  const details = node('details');
  details.open = true;
  details.append(node('summary', title));
  const list = node('ol');
  for (const line of lines || []) list.append(node('li', line, className));
  if (!list.childElementCount) details.append(node('p', 'No recorded entries.', 'muted'));
  else details.append(list);
  parent.append(details);
}
function runView(data, label) {
  content.append(node('p', `Profile: ${data.profile} · Started: ${data.started_at} · Git: ${data.git_sha}`, 'muted'));
  const link = node('a', 'Open original results JSON');
  link.href = `/api/proof/runs/${encodeURIComponent(label)}`;
  content.append(link);
  for (const call of data.scenarios || []) {
    const card = node('article', null, 'card');
    card.append(node('h2', call.scenario_id));
    const grade = call.grade || {};
    card.append(node('p', `Database grade: ${grade.success ? 'PASS' : 'FAIL'} · End: ${call.end_reason || 'unknown'}`, grade.success ? 'pass' : 'fail'));
    if (grade.reasons?.length) card.append(node('pre', grade.reasons.join('\n')));
    section(card, 'Synthetic caller speech (intended text)', call.caller_lines, 'user');
    section(card, 'Speech recognition transcript (what the agent received)', call.user_finals, 'user');
    section(card, 'Agent transcript', call.agent_finals, 'agent');
    const tools = node('details');
    tools.open = true;
    tools.append(node('summary', 'Tool calls and backend responses'));
    for (const t of call.tools || []) tools.append(node('pre', JSON.stringify({turn_id:t.turn_id, name:t.name, args:t.args, result:t.result}, null, 2)));
    if (!call.tools?.length) tools.append(node('p', 'No recorded tool calls.', 'muted'));
    card.append(tools);
    const rows = node('details');
    rows.open = true;
    rows.append(node('summary', 'Reservation rows saved by the grader'));
    rows.append(node('pre', JSON.stringify(call.reservations || [], null, 2)));
    card.append(rows);
    if (call.error) card.append(node('pre', `Error: ${call.error}`, 'fail'));
    content.append(card);
  }
}
function sessionView(data, id) {
  const link = node('a', 'Open original trace JSON');
  link.href = `/api/proof/sessions/${encodeURIComponent(id)}`;
  content.append(link);
  content.append(node('p', 'Recorded final turn text. Greeting, interim text, audio, and tool events are not included in these trace summaries.', 'muted'));
  for (const turn of data) {
    if (turn.type === 'session_end') continue;
    const card = node('article', null, 'card');
    card.append(node('h2', `Turn ${turn.turn_id}`));
    card.append(node('p', `Caller (ASR): ${turn.user_text || '—'}`, 'user'));
    card.append(node('p', `Agent: ${turn.agent_text || '—'}`, 'agent'));
    if (turn.interrupted) card.append(node('p', 'Agent turn interrupted.', 'muted'));
    content.append(card);
  }
}
async function load() {
  content.replaceChildren(); status.textContent = '';
  const [kind, id] = selector.value.split(':');
  if (!id) return;
  try {
    const response = await fetch(`/api/proof/${kind}/${encodeURIComponent(id)}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (kind === 'runs') runView(data, id); else sessionView(data, id);
  } catch (err) { status.textContent = `Could not load recorded data: ${err.message}`; }
}
async function init() {
  try {
    const response = await fetch('/api/proof/runs');
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    selector.replaceChildren(node('option', 'Choose a recording'));
    selector.firstChild.value = '';
    for (const run of data.runs) {
      const option = node('option', `Synthetic run: ${run.label} · ${run.calls} calls · ${run.profile || 'unknown'}`);
      option.value = `runs:${run.label}`; selector.append(option);
    }
    for (const id of data.sessions) {
      const option = node('option', `Live session: ${id}`);
      option.value = `sessions:${id}`; selector.append(option);
    }
    if (!data.runs.length && !data.sessions.length) status.textContent = 'No saved calls found.';
  } catch (err) { selector.replaceChildren(node('option', 'Unavailable')); status.textContent = `Could not list recordings: ${err.message}`; }
}
selector.addEventListener('change', load);
init();
