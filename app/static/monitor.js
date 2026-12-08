const $ = id => document.getElementById(id);
const NAMES = {hungry: 'Hungry', belly_pain: 'Belly pain', burping: 'Burping', discomfort: 'Discomfort', tired: 'Tired',
  other: 'Other', not_cry: 'Not a cry'};
const REASONS = ['hungry', 'belly_pain', 'burping', 'discomfort', 'tired'];
const CHOICES = [...REASONS, 'other', 'not_cry'];
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const color = label => css(`--c${CHOICES.indexOf(label)}`);
const COLORS = REASONS.map((_, i) => `var(--c${i})`);
const pct = v => v == null ? '—' : `${Math.round(v * 100)}%`;
const local = ['localhost', '127.0.0.1', '[::1]'].includes(location.hostname);

// Token: taken once from ?token=, then kept in this device's storage and removed from the URL.
const params = new URLSearchParams(location.search);
if (params.get('token')) {
  localStorage.setItem('monitor-token', params.get('token'));
  history.replaceState(null, '', location.pathname);
}
let token = localStorage.getItem('monitor-token') || '';
const headers = () => token ? {'X-Monitor-Token': token} : {};

$('auth-form').onsubmit = e => {
  e.preventDefault();
  token = $('token-input').value.trim();
  localStorage.setItem('monitor-token', token);
  $('auth').hidden = true;
  poll();
};

function bars(el, distribution, labels) {
  el.replaceChildren();
  if (!distribution) {
    const p = document.createElement('p');
    p.className = 'muted';
    p.textContent = el.id === 'episode' ? 'No crying detected right now.' : 'No cry windows yet.';
    el.append(p);
    return;
  }
  const top = labels.reduce((a, b) => distribution[a] >= distribution[b] ? a : b);
  const order = [...labels].sort((a, b) => distribution[b] - distribution[a]);
  for (const name of order) {
    const row = document.createElement('div');
    row.className = 'bar-row' + (name === top ? ' top' : '');
    const label = document.createElement('span');
    label.className = 'bar-label';
    label.textContent = NAMES[name] || name;
    const track = document.createElement('div');
    track.className = 'bar-track';
    const fill = document.createElement('div');
    fill.className = 'bar-fill';
    fill.style.width = `${distribution[name] * 100}%`;
    fill.style.background = COLORS[labels.indexOf(name) % COLORS.length];
    track.append(fill);
    const value = document.createElement('span');
    value.className = 'mono';
    value.textContent = pct(distribution[name]);
    row.append(label, track, value);
    el.append(row);
  }
}

function drawTimeline(points, threshold, now) {
  const c = $('timeline'), dpr = devicePixelRatio || 1, w = c.clientWidth, h = 70;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext('2d');
  g.scale(dpr, dpr);
  const span = 300;
  g.strokeStyle = css('--warn');
  g.setLineDash([4, 4]);
  g.beginPath(); g.moveTo(0, h - threshold * h); g.lineTo(w, h - threshold * h); g.stroke();
  g.setLineDash([]);
  g.strokeStyle = css('--muted');
  g.lineWidth = 1.5;
  g.beginPath();
  const xy = ([t, p]) => [w - (now - t) / span * w, h - p * (h - 4) - 2];
  points.forEach((pt, i) => { const [x, y] = xy(pt); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
  for (const pt of points) {  // cry windows: dot in the color of the model's top reason
    if (!pt[2]) continue;
    const [x, y] = xy(pt);
    g.fillStyle = color(pt[2]);
    g.beginPath(); g.arc(x, y, 3, 0, 7); g.fill();
  }
}

// Episode chart: stacked class probabilities, model top-reason strip, and the user's label strip.
const CHART = {top: 6, area: 110, model: 122, modelH: 12, you: 140, youH: 24, axis: 182, h: 190};
function drawEpisodeChart(c, {trace, duration, bins = null, binSeconds = 0.25, playhead = null, hop = 1}) {
  const dpr = devicePixelRatio || 1, w = c.clientWidth, h = CHART.h;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext('2d');
  g.scale(dpr, dpr);
  const X = t => Math.max(0, Math.min(w, t / duration * w));
  g.fillStyle = css('--line');
  g.fillRect(0, CHART.top, w, CHART.area - CHART.top);
  for (const [t, cry, probs] of trace) {
    const x0 = X(t - hop), x1 = X(t);
    if (!probs) continue;
    let y = CHART.area;
    probs.forEach((p, k) => {
      const hh = p * (CHART.area - CHART.top);
      g.fillStyle = color(REASONS[k]);
      g.fillRect(x0, y - hh, x1 - x0 + 0.5, hh);
      y -= hh;
    });
    const top = probs.indexOf(Math.max(...probs));
    g.fillStyle = color(REASONS[top]);
    g.fillRect(x0, CHART.model, x1 - x0 + 0.5, CHART.modelH);
  }
  g.strokeStyle = css('--text'); g.lineWidth = 1.5; g.beginPath();  // cry probability line
  trace.forEach(([t, cry], i) => { const x = X(t - hop / 2), y = CHART.area - cry * (CHART.area - CHART.top); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
  g.fillStyle = css('--muted'); g.font = '11px system-ui';
  g.fillText('model', 4, CHART.model - 2);
  if (bins) {
    g.strokeStyle = css('--line'); g.strokeRect(0.5, CHART.you + 0.5, w - 1, CHART.youH - 1);
    bins.forEach((label, i) => {
      if (!label) return;
      g.fillStyle = color(label);
      g.fillRect(X(i * binSeconds), CHART.you, X((i + 1) * binSeconds) - X(i * binSeconds) + 0.5, CHART.youH);
    });
    g.fillStyle = css('--muted'); g.fillText('you', 4, CHART.you - 2);
  }
  const step = duration > 120 ? 30 : duration > 40 ? 10 : 5;
  for (let t = 0; t <= duration; t += step) g.fillText(`${t}s`, Math.min(X(t) + 2, w - 24), CHART.h - 1);
  if (playhead != null) { g.fillStyle = css('--text'); g.fillRect(X(playhead) - 1, CHART.top, 2, CHART.you + CHART.youH - CHART.top); }
}

const clock = t => new Date(t * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
const dur = s => s < 60 ? `${Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;

function render(s) {
  const status = $('status');
  status.textContent = s.running ? (s.status === 'listening' ? 'Listening' : s.status) : 'Stopped';
  status.className = 'chip' + (s.running && s.status === 'listening' ? ' on' : s.running ? ' warn' : '');
  $('start').disabled = s.running;
  $('stop').disabled = !s.running;
  const video = $('video');
  if (s.running && s.video_available) {
    if (video.hidden) {
      video.src = `/api/monitor/video.mjpg${token ? `?token=${encodeURIComponent(token)}` : ''}`;
      video.hidden = false;
      $('video-empty').hidden = true;
    }
  } else if (!video.hidden) {
    video.removeAttribute('src');
    video.hidden = true;
    $('video-empty').hidden = false;
  }
  const info = s.info, sum = s.summary, last = s.last;
  const threshold = info?.cry_threshold ?? 0.2;
  $('cry-threshold').style.left = `${threshold * 100}%`;
  if (last) {
    $('cry-value').textContent = pct(last.cry_probability);
    $('cry-fill').style.width = `${last.cry_probability * 100}%`;
    $('cry-fill').style.background = last.cry_detected ? 'var(--warn)' : 'var(--accent)';
    $('cry-text').textContent = last.cry_detected ? 'Baby cry detected — estimating category.' : 'No baby cry detected.';
  }
  drawTimeline(s.timeline || [], threshold, s.server_time);
  $('rec-live').hidden = !s.recording_active;
  if (!sum) return;
  const labels = sum.labels;
  const ep = sum.current_episode;
  bars($('episode'), ep?.distribution, labels);
  $('episode-meta').textContent = ep ? `since ${clock(ep.start)} · ${dur(ep.duration_seconds)} · ${ep.cry_windows} windows` : '';
  $('episode-chart').hidden = !ep;
  if (ep) {
    const t0 = ep.start - (info?.hop_seconds ?? 1);
    drawEpisodeChart($('episode-chart'), {trace: ep.trace.map(([t, c, p]) => [t - t0, c, p]),
      duration: Math.max(20, s.server_time - t0), hop: info?.hop_seconds ?? 1});
  }
  bars($('recent'), sum.recent.distribution, labels);
  $('recent-meta').textContent = sum.recent.cry_windows ? `${sum.recent.cry_windows} cry windows` : '';
  bars($('session'), sum.session.distribution, labels);
  $('session-meta').textContent = `${sum.session.cry_windows} cry / ${sum.session.windows} windows`;
  const newest = sum.episodes[0]?.id ?? null;
  if (newest !== lastEpisode) {  // an episode finished: its recording is being written
    lastEpisode = newest;
    setTimeout(loadRecordings, 1500);
  }
}
let lastEpisode = null;

async function api(path, method = 'GET', body) {
  const opts = {method, headers: {...headers(), ...(body ? {'Content-Type': 'application/json'} : {})}};
  if (body) opts.body = JSON.stringify(body);
  const r = await fetch(path, opts);
  if (r.status === 401) {
    $('auth').hidden = false;
    throw Error('unauthorized');
  }
  if (!r.ok) throw Error((await r.json()).detail || r.statusText);
  return r.json();
}

let timer = null;
async function poll() {
  clearTimeout(timer);
  try {
    render(await api('/api/monitor/state'));
  } catch (e) {
    if (e.message !== 'unauthorized') {
      $('status').textContent = 'Server unreachable';
      $('status').className = 'chip warn';
    }
  }
  timer = setTimeout(poll, document.hidden ? 5000 : 1000);
}

$('start').onclick = async () => {
  $('start').disabled = true;
  $('status').textContent = 'Loading models…';
  try { render(await api('/api/monitor/start', 'POST')); } catch (e) { $('status').textContent = e.message; $('start').disabled = false; }
};
$('stop').onclick = async () => { try { render(await api('/api/monitor/stop', 'POST')); } catch { /* shown by poll */ } };
document.addEventListener('visibilitychange', () => { if (!document.hidden) poll(); });

// ---------------------------------------------------------------- recordings + label editor
const withToken = url => token ? `${url}?token=${encodeURIComponent(token)}` : url;
const day = t => new Date(t * 1000).toLocaleString([], {weekday: 'short', hour: '2-digit', minute: '2-digit'});

function badge(label, mine) {
  const b = document.createElement('span');
  b.className = 'badge' + (mine ? ' mine' : '');
  b.textContent = (mine ? '' : 'model: ') + (NAMES[label] || label);
  if (mine) b.style.background = color(label);
  return b;
}

async function loadRecordings() {
  let data;
  try { data = await api('/api/monitor/recordings'); } catch { return; }
  const list = $('recordings');
  list.replaceChildren();
  const labeled = data.recordings.filter(r => r.episode_label || r.labeled_seconds).length;
  $('rec-meta').textContent = data.recordings.length ? `${data.recordings.length} saved · ${labeled} labeled` : '';
  if (!data.recordings.length) {
    const li = document.createElement('li'); li.className = 'muted'; li.textContent = 'None yet.'; list.append(li);
  }
  for (const r of data.recordings) {
    const li = document.createElement('li');
    const left = document.createElement('span');
    left.textContent = `${day(r.start)} · ${dur(r.cry_seconds)}`;
    const right = document.createElement('span');
    right.style.display = 'flex'; right.style.gap = '6px';
    if (r.predicted) right.append(badge(r.predicted, false));
    right.append(r.episode_label ? badge(r.episode_label, true)
      : r.labeled_seconds ? badge('other', false) : Object.assign(document.createElement('span'), {className: 'badge', textContent: 'unlabeled'}));
    if (!r.episode_label && r.labeled_seconds) right.lastChild.textContent = 'partly labeled';
    li.append(left, right);
    li.onclick = () => openEditor(r.id);
    list.append(li);
  }
}

const ed = {rec: null, bins: [], binSeconds: 0.25, brush: 'hungry', episodeLabel: null, saveTimer: null};

function buildPalette() {
  const pal = $('palette');
  for (const label of [...CHOICES, null]) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label ? NAMES[label] : 'Eraser';
    if (label) b.style.background = color(label); else b.className = 'erase';
    b.onclick = () => { ed.brush = label; [...pal.children].forEach(x => x.classList.toggle('selected', x === b)); };
    if (label === ed.brush) b.classList.add('selected');
    pal.append(b);
  }
}

function binsFromSegments(segments, n) {
  const bins = new Array(n).fill(null);
  for (const s of segments) for (let i = Math.floor(s.start / ed.binSeconds); i < Math.min(n, Math.ceil(s.end / ed.binSeconds)); i++) bins[i] = s.label;
  return bins;
}

function segmentsFromBins() {
  const out = [];
  ed.bins.forEach((label, i) => {
    const last = out[out.length - 1];
    if (!label) return;
    if (last && last.label === label && Math.abs(last.end - i * ed.binSeconds) < 1e-6) last.end = (i + 1) * ed.binSeconds;
    else out.push({start: i * ed.binSeconds, end: (i + 1) * ed.binSeconds, label});
  });
  return out.map(s => ({...s, start: +s.start.toFixed(2), end: +Math.min(s.end, ed.rec.audio_seconds).toFixed(2)})).filter(s => s.end > s.start);
}

function redraw() {
  if (!ed.rec) return;
  drawEpisodeChart($('ed-chart'), {trace: ed.rec.trace, duration: ed.rec.audio_seconds, bins: ed.bins,
    binSeconds: ed.binSeconds, playhead: $('ed-audio').currentTime, hop: ed.rec.model?.hop_seconds ?? 1});
  $('ed-episode-label').textContent = ed.episodeLabel ? NAMES[ed.episodeLabel] : 'not set';
}

function scheduleSave() {
  clearTimeout(ed.saveTimer);
  $('ed-saved').textContent = '· saving…';
  ed.saveTimer = setTimeout(async () => {
    try {
      await api(`/api/monitor/recordings/${ed.rec.id}/labels`, 'PUT',
        {episode_label: ed.episodeLabel, segments: segmentsFromBins(), note: $('ed-note').value});
      $('ed-saved').textContent = '· saved';
      loadRecordings();
    } catch (e) { $('ed-saved').textContent = `· not saved (${e.message})`; }
  }, 600);
}

async function openEditor(id) {
  const rec = await api(`/api/monitor/recordings/${id}`);
  ed.rec = rec;
  ed.bins = binsFromSegments(rec.labels.segments || [], Math.ceil(rec.audio_seconds / ed.binSeconds));
  ed.episodeLabel = rec.labels.episode_label;
  $('ed-note').value = rec.labels.note || '';
  $('ed-title').textContent = `Cry · ${day(rec.audio_start_time + rec.episode_start_offset)}`;
  $('ed-audio').src = withToken(`/api/monitor/recordings/${id}/audio.wav`);
  $('ed-saved').textContent = '';
  $('editor').hidden = false;
  $('editor').scrollIntoView({behavior: 'smooth'});
  requestAnimationFrame(redraw);
}

// Paint by dragging; a tap (no movement) seeks the audio instead.
(() => {
  const c = $('ed-chart');
  let down = null, painted = false;
  const tAt = e => { const r = c.getBoundingClientRect(); return Math.max(0, Math.min(ed.rec.audio_seconds, (e.clientX - r.left) / r.width * ed.rec.audio_seconds)); };
  const paint = (a, b) => {
    const [lo, hi] = a < b ? [a, b] : [b, a];
    for (let i = Math.floor(lo / ed.binSeconds); i <= Math.min(ed.bins.length - 1, Math.floor(hi / ed.binSeconds)); i++) ed.bins[i] = ed.brush;
    redraw();
  };
  c.addEventListener('pointerdown', e => { if (!ed.rec) return; c.setPointerCapture(e.pointerId); down = {x: e.clientX, t: tAt(e)}; painted = false; });
  c.addEventListener('pointermove', e => {
    if (!down) return;
    if (!painted && Math.abs(e.clientX - down.x) < 6) return;
    painted = true;
    paint(down.t, tAt(e));
  });
  c.addEventListener('pointerup', e => {
    if (!down) return;
    if (painted) scheduleSave(); else { $('ed-audio').currentTime = tAt(e); redraw(); }
    down = null;
  });
  c.addEventListener('pointercancel', () => { down = null; });
})();

$('ed-audio').addEventListener('timeupdate', redraw);
$('ed-whole').onclick = () => {
  if (!ed.rec) return;
  ed.episodeLabel = ed.brush;
  ed.bins.fill(ed.brush);
  redraw(); scheduleSave();
};
$('ed-clear').onclick = () => { ed.bins.fill(null); ed.episodeLabel = null; redraw(); scheduleSave(); };
$('ed-note').addEventListener('input', () => ed.rec && scheduleSave());
$('ed-close').onclick = () => { $('editor').hidden = true; $('ed-audio').pause(); ed.rec = null; };
$('ed-delete').onclick = async () => {
  if (!ed.rec || !confirm('Delete this recording and its labels permanently?')) return;
  await api(`/api/monitor/recordings/${ed.rec.id}`, 'DELETE');
  $('ed-close').onclick();
  loadRecordings();
};
addEventListener('resize', redraw);

$('legend').replaceChildren(...REASONS.map(l => {
  const s = document.createElement('span');
  const i = document.createElement('i'); i.style.background = color(l);
  s.append(i, NAMES[l]);
  return s;
}));
buildPalette();
if (!token && !local) $('auth').hidden = false;
poll();
loadRecordings();
