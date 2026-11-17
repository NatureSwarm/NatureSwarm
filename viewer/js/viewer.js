/* NatureSwarm episode viewer: the page around the player (js/natureswarm-player.js).
 *
 * Loads the list of bundled episodes (traces/index.json), mounts the player on one trace or on two or three traces
 * of the same world, and keeps the controls, the outcome panel and the address in step with it. A trace can also come
 * from a file chosen by the reader or from the address (?trace=URL&compare=URL&autoplay=0), which is how
 * "natureswarm view a.json b.json" opens local files. Nothing is drawn here: the canvas is the player's.
 *
 * Author: Kunlun Zhu. MIT licence.
 */
(function () {
  'use strict';

  const SCHEMA = 'natureswarm.trace/1';
  const GROUP_COLOR = { rescue: '#c8503f', bees: '#e7a21b', forage: '#3d9a57', ants: '#d6336c', birds: '#2f7fc1', hard: '#6b4fa3' };
  const TEAM_COLOR = ['#1f5fae', '#b5367a', '#17766b'];
  const MODELS = { 'gemini-2.5-flash-lite': 'Gemini 2.5 Flash-Lite', 'gemini-3.1-flash-lite': 'Gemini 3.1 Flash-Lite', 'gemini-4-argon': 'Gemini 4 Argon',
    'or/openai/gpt-oss-20b': 'gpt-oss 20B', 'or/google/gemma-3-12b-it': 'Gemma 3 12B' };
  // traces made by the research recorders carry the code name of a design; the panel shows the paper's name
  const DESIGNS = { bee: 'Bee design', ant: 'Ant design', hierarchy: 'Coordinator', solitary: 'Solitary agents', flock: 'Flock design', broadcast: 'Broadcast',
    'roost-v3': 'Team-wide NatureSwarm', 'roost-v1': 'Team-wide NatureSwarm', 'flock (three-rule model)': 'Flock (three-rule model)', 'each bird alone': 'Each bird on its own' };
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const canvas = $('canvas');
  const cache = {};
  let DATA = { groups: [], episodes: [] }, player = null, speed = 1, current = -1, ticket = 0, autoplay = true;

  function check(tr) {
    if (!tr || typeof tr !== 'object' || tr.schema !== SCHEMA) throw new Error('not a trace of schema ' + SCHEMA);
    if (!tr.meta || !Array.isArray(tr.frames) || tr.frames.length < 2) throw new Error('a trace needs meta and at least two frames');
    return tr;
  }
  const fetchTrace = (u) => cache[u] || (cache[u] = fetch(u).then((r) => { if (!r.ok) throw new Error(u + ': ' + r.status); return r.json(); })
    .then(NatureSwarmTrace.unpack).then(check));

  function runBy(m) {
    if (m.policy === 'rule') return (/alone/.test(m.design) ? "each bird's own cue" : 'a fixed rule named by the recorder') + ', an illustration';
    if (m.policy === 'classic') return "the design's model-free policy, no language model";
    const id = String(m.policy).replace('llm:', '');
    return MODELS[id] || id;
  }

  function outcome(m) {
    const o = m.outcome || {};
    if (m.scene === 'rescue' || m.env === 'rescueenv') return o.victims ? [Math.round(100 * o.rescued / o.victims) + '%', `${o.rescued} of ${o.victims} victims rescued, ${o.drones_lost} of ${m.n_agents} drones lost`] : ['', ''];
    if (m.scene === 'bees') { const L = (k) => (k == null ? 'none' : String.fromCharCode(65 + k)); return [o.chose_best ? 'best cavity' : 'cavity ' + L(o.chosen), `chose cavity ${L(o.chosen)} in round ${o.round} (${o.how}); the best was cavity ${L(o.best)}`]; }
    if (m.scene === 'ants') return [String(o.food), 'units of food brought home'];
    if (m.scene === 'forage') return [String(o.food), 'units of food brought home' + (o.rival_food != null ? `; the other colony brought ${o.rival_food}` : '')];
    if (m.scene === 'birds') return [`${o.arrived} / ${m.n_agents}`, `birds arrived, ${o.lost} taken by hawks`];
    return ['', Object.keys(o).filter((k) => k !== 'trips').map((k) => k + ' ' + o[k]).join(', ')];
  }

  function show(traces, entry) {
    const opts = entry.opts || {};
    if (player) player.pause();
    player = NatureSwarmPlayer.mount(canvas, traces.length === 1 ? traces[0] : traces, opts);
    player.speed = speed;
    const anyEvents = traces[0].frames.some((f) => f.events && f.events.length);
    $('evbox').style.display = anyEvents ? '' : 'none';
    player.onframe = (t, d) => {
      if (!$('scrub').matches(':active')) $('scrub').value = String(Math.round(1000 * t / d));
      $('clock').textContent = t.toFixed(1) + ' / ' + d.toFixed(1) + ' s';
      if (!anyEvents) return;
      const fr = traces[0].frames, k = Math.min(fr.length - 1, Math.floor(fr.length * t / d)), seen = [];
      for (let i = k; i >= 0 && seen.length < 4; i--) (fr[i].events || []).forEach((e) => { if (seen.indexOf(e) < 0) seen.push(e); });
      const html = seen.map((e) => '<li>' + esc(e) + '</li>').join('') || '<li>none yet</li>';
      if ($('events').innerHTML !== html) $('events').innerHTML = html;
    };
    $('teams').innerHTML = traces.map((tr, i) => {
      const m = tr.meta, o = outcome(m), c = (opts.colors && opts.colors[i]) || (traces.length > 1 ? TEAM_COLOR[i % 3] : '#17766b');
      const name = (opts.titles && opts.titles[i]) || DESIGNS[m.design] || m.design;
      return `<div class="vw-team" style="--c:${esc(c)}"><i></i><b>${esc(name)}</b><em>${esc(o[0])}</em><span>run by ${esc(runBy(m))}${o[1] ? ' · ' + esc(o[1]) : ''}</span></div>`;
    }).join('');
    const m0 = traces[0].meta;
    const facts = [['test bed', m0.env === 'rescueenv' ? 'RescueEnv' : 'NatureEnv'], ['mission or world', m0.mission], ['seed', m0.seed], ['agents per team', m0.n_agents], ['frames', traces[0].frames.length]];
    if (m0.source) facts.push(['source', traces.map((t) => t.meta.source).filter((s, i, a) => s && a.indexOf(s) === i).join('; ')]);
    $('meta').innerHTML = facts.map((r) => '<dt>' + esc(r[0]) + '</dt><dd>' + esc(r[1]) + '</dd>').join('');
    player.render(0);
    if (autoplay) { player.play(); $('play').textContent = '❚❚'; } else $('play').textContent = '▶';
  }

  function describe(entry) {
    const g = DATA.groups.find((x) => x.id === entry.group) || { title: '', method: '' };
    $('stage').style.setProperty('--g', GROUP_COLOR[entry.group] || '#17766b');
    $('kicker').lastElementChild.textContent = g.title || 'Your trace';
    $('title').textContent = entry.name;
    $('tags').innerHTML = (entry.tags || []).map((t) => '<span>' + esc(t) + '</span>').join('');
    $('about').textContent = entry.about || '';
    $('method').textContent = entry.method || g.method || 'A trace opened from a file: the player draws what the file holds.';
  }

  function own(traces, names, about) {
    ticket++; current = -1;
    Array.from(document.querySelectorAll('.vw-item.on')).forEach((b) => b.classList.remove('on'));
    const entry = { group: '', name: names.join(' and '), tags: ['your trace'], about: about, opts: traces.length > 1 ? { titles: traces.map((x) => DESIGNS[x.meta.design] || x.meta.design) } : {} };
    describe(entry); $('wait').classList.remove('on'); show(traces, entry);
  }

  function select(i, push) {
    const entry = DATA.episodes[i]; if (!entry) return;
    current = i; const mine = ++ticket;
    describe(entry);
    Array.from(document.querySelectorAll('.vw-item')).forEach((b) => { const on = +b.dataset.i === i; b.classList.toggle('on', on); if (on) { b.setAttribute('aria-current', 'true'); if (b.scrollIntoView) b.scrollIntoView({ block: 'nearest' }); } else b.removeAttribute('aria-current'); });
    $('pick').value = String(i);
    if (push !== false) { try { history.replaceState(null, '', '#' + entry.id); } catch (e) { /* a sandboxed frame */ } }
    $('wait').textContent = 'Loading the recording…'; $('wait').classList.add('on');
    Promise.all(entry.traces.map(fetchTrace)).then((t) => { if (mine !== ticket) return; $('wait').classList.remove('on'); show(t, entry); })
      .catch((e) => { if (mine === ticket) $('wait').textContent = 'This recording could not be loaded (' + e.message + ').'; });
  }

  function build() {
    const list = $('list'), pick = $('pick'); list.innerHTML = ''; pick.innerHTML = '';
    $('count').textContent = String(DATA.episodes.length) + ' recorded';
    DATA.groups.forEach((g) => {
      const eps = DATA.episodes.map((e, i) => [e, i]).filter((x) => x[0].group === g.id); if (!eps.length) return;
      const box = document.createElement('div'); box.className = 'vw-group'; box.style.setProperty('--g', GROUP_COLOR[g.id] || '#17766b');
      box.innerHTML = `<div class="vw-group-head"><i></i><b>${esc(g.title)}</b><span>${eps.length}</span></div><p class="vw-group-note">${esc(g.note || '')}</p>`;
      const og = document.createElement('optgroup'); og.label = g.title;
      eps.forEach(([e, i]) => {
        const b = document.createElement('button'); b.type = 'button'; b.className = 'vw-item'; b.dataset.i = String(i);
        b.innerHTML = `<strong>${esc(e.name)}</strong><small>${esc((e.tags || []).filter((t) => !/^seed /.test(t)).join(' · '))}</small>`;
        b.addEventListener('click', () => select(i)); box.appendChild(b);
        const o = document.createElement('option'); o.value = String(i); o.textContent = e.name; og.appendChild(o);
      });
      list.appendChild(box); pick.appendChild(og);
    });
  }

  function start() {
    build();
    const q = new URLSearchParams(location.search), urls = [q.get('trace'), q.get('compare')].filter(Boolean);
    autoplay = q.get('autoplay') !== '0';
    if (urls.length) {
      $('wait').classList.add('on');
      Promise.all(urls.map(fetchTrace)).then((t) => own(t, urls.map((u) => u.split('/').pop()), 'A trace named in the address of this page.'))
        .catch((e) => { $('wait').textContent = 'This trace could not be loaded (' + e.message + ').'; });
      return;
    }
    if (!DATA.episodes.length) {
      $('title').textContent = 'Open a trace file';
      $('wait').textContent = 'The list of bundled episodes needs a local server (natureswarm view, or python -m http.server in this folder). A trace file can be opened below.';
      $('wait').classList.add('on');
      return;
    }
    const want = decodeURIComponent((location.hash || '').slice(1)), k = DATA.episodes.findIndex((e) => e.id === want);
    select(k >= 0 ? k : 0, false);
  }

  const step = (d) => { if (DATA.episodes.length) select((current + d + DATA.episodes.length) % DATA.episodes.length); };
  $('pick').addEventListener('change', () => select(+$('pick').value));
  $('prev').addEventListener('click', () => step(-1));
  $('next').addEventListener('click', () => step(1));
  $('file').addEventListener('change', () => {
    const files = Array.from($('file').files).slice(0, 3); if (!files.length) return;
    Promise.all(files.map((f) => f.text().then(JSON.parse).then(NatureSwarmTrace.unpack).then(check)))
      .then((t) => own(t, files.map((f) => f.name), 'A trace opened from your computer; it is not uploaded anywhere.'))
      .catch((e) => { $('wait').textContent = 'This file is not a trace (' + e.message + ').'; $('wait').classList.add('on'); });
  });
  const toggle = () => { if (!player) return; player.toggle(); $('play').textContent = player.playing ? '❚❚' : '▶'; };
  $('play').addEventListener('click', toggle); canvas.addEventListener('click', toggle);
  $('scrub').addEventListener('input', () => { if (player) player.seek($('scrub').value / 1000); });
  $('speed').addEventListener('click', (e) => { const s = e.target.dataset.s; if (!s) return; speed = +s; if (player) player.speed = speed; Array.from($('speed').children).forEach((b) => b.classList.toggle('on', b === e.target)); });
  document.addEventListener('keydown', (e) => {
    if (/^(INPUT|SELECT|TEXTAREA|BUTTON)$/.test(e.target.tagName) && e.key !== '[' && e.key !== ']') return;
    if (e.key === ' ') { e.preventDefault(); toggle(); }
    else if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { if (!player) return; e.preventDefault(); player.pause(); $('play').textContent = '▶'; player.seek((player.time + (e.key === 'ArrowLeft' ? -0.3 : 0.3)) / player.duration); }
    else if (e.key === '[') step(-1); else if (e.key === ']') step(1);
  });
  window.addEventListener('hashchange', () => { const k = DATA.episodes.findIndex((e) => e.id === decodeURIComponent(location.hash.slice(1))); if (k >= 0 && k !== current) select(k, false); });

  fetch('traces/index.json').then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
    .then((d) => { if (d && d.episodes && d.episodes.length) DATA = d; }).catch(() => { /* opened from disk: no list */ }).then(start);
})();
