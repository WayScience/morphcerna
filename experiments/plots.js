// 2D comparison of the models: each score against storage and against peak
// memory. Reads the points from #plot-data and draws plain SVG, so it needs no
// library. Nothing here changes a number.
(() => {
  const root = document.getElementById('plots');
  const legend = document.getElementById('plot-legend');
  const tip = document.getElementById('plot-tip');
  if (!root || !legend || !tip) return;
  const data = JSON.parse(document.getElementById('plot-data').textContent);
  const SVG = 'http://www.w3.org/2000/svg';
  const COSTS = {storage: 'Storage', memory: 'Peak memory'};
  const TASKS = Object.fromEntries(data.tasks);

  const trim = value => String(+value.toFixed(value < 10 ? 1 : 0));
  const size = bytes => bytes < 1e3 ? bytes + ' B' : bytes < 1e6 ? trim(bytes / 1e3) + ' KB'
    : bytes < 1e9 ? trim(bytes / 1e6) + ' MB' : trim(bytes / 1e9) + ' GB';

  const make = (name, attrs = {}, text = '') => {
    const node = document.createElementNS(SVG, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    if (text) node.textContent = text;
    return node;
  };

  // The same horizontal range for every plot of one cost, so the columns compare.
  const span = Object.fromEntries(Object.keys(COSTS).map(cost => {
    const logs = data.models.map(model => Math.log10(model[cost]));
    return [cost, [Math.min(...logs) - 0.2, Math.max(...logs) + 0.2]];
  }));

  const niceStep = range => [0.01, 0.02, 0.05, 0.1, 0.2].find(step => range / step <= 6) ?? 0.2;

  const tooltipLines = (model, task) => {
    const lines = [[model.label, 'name'], [TASKS[task] + ': ' + model.scores[task].toFixed(3)]];
    for (const [key, name] of data.tasks) {
      if (key !== task && model.scores[key] !== null) lines.push([name + ': ' + model.scores[key].toFixed(3)]);
    }
    lines.push(['Total score: ' + model.total.toFixed(3)],
      ['Storage: ' + model.storage_text], ['Peak memory: ' + model.memory_text]);
    if (model.note) lines.push([model.note, 'note']);
    return lines;
  };

  const hidden = new Set();
  const plots = [];

  // The best score at each cost or lower: a step line over the visible models.
  const frontier = points => {
    const ordered = [...points].sort((a, b) => a.cost - b.cost || b.score - a.score);
    const kept = [];
    let best = -Infinity;
    for (const point of ordered) {
      if (point.score > best) { kept.push(point); best = point.score; }
    }
    return kept;
  };

  const showTip = (target, model, task) => {
    tip.replaceChildren(...tooltipLines(model, task).map(([text, kind]) => {
      const line = document.createElement('div');
      if (kind) line.className = kind;
      line.textContent = text;
      return line;
    }));
    tip.hidden = false;
    const area = root.getBoundingClientRect();
    const dot = target.getBoundingClientRect();
    const left = dot.left - area.left + dot.width / 2;
    const flip = left > area.width / 2;
    tip.style.left = (flip ? left - tip.offsetWidth - 12 : left + 12) + 'px';
    const top = dot.top - area.top - tip.offsetHeight / 2;
    tip.style.top = Math.max(0, Math.min(top, area.height - tip.offsetHeight)) + 'px';
  };
  const highlight = key => {
    root.classList.toggle('picked', key !== null);
    for (const node of root.querySelectorAll('.point')) node.classList.toggle('on', node.dataset.model === key);
  };
  const leave = () => { tip.hidden = true; highlight(null); };

  const draw = plot => {
    const {svg, task, cost} = plot;
    const width = Math.max(280, Math.round(svg.parentElement.clientWidth));
    const height = Math.min(380, Math.max(250, Math.round(width * 0.6)));
    const pad = {left: 50, right: 12, top: 10, bottom: 44};
    const models = data.models.filter(model => model.scores[task] !== null);
    const shown = models.filter(model => !hidden.has(model.key));
    const [low, high] = span[cost];
    const x = value => pad.left + (Math.log10(value) - low) / (high - low) * (width - pad.left - pad.right);
    const scores = models.map(model => model.scores[task]);
    const step = niceStep(Math.max(...scores) - Math.min(...scores) + 0.06);
    const bottom = Math.max(0, Math.floor((Math.min(...scores) - 0.03) / step) * step);
    const top = Math.min(1, Math.ceil((Math.max(...scores) + 0.03) / step) * step);
    const y = value => height - pad.bottom - (value - bottom) / (top - bottom) * (height - pad.top - pad.bottom);

    svg.replaceChildren();
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', width);
    svg.setAttribute('height', height);
    for (let value = Math.round(bottom / step) * step; value <= top + 1e-9; value += step) {
      svg.append(make('line', {x1: pad.left, x2: width - pad.right, y1: y(value), y2: y(value), class: 'grid'}),
        make('text', {x: pad.left - 7, y: y(value) + 4, class: 'tick', 'text-anchor': 'end'}, value.toFixed(2)));
    }
    const first = Math.ceil(low + 0.2), last = Math.floor(high - 0.2);
    const every = (width - pad.left - pad.right) / (last - first + 1) < 56 ? 2 : 1;
    for (let power = first; power <= last; power += 1) {
      const at = x(10 ** power);
      svg.append(make('line', {x1: at, x2: at, y1: pad.top, y2: height - pad.bottom, class: 'grid'}));
      if ((power - first) % every === 0) {
        svg.append(make('text', {x: at, y: height - pad.bottom + 16, class: 'tick', 'text-anchor': 'middle'}, size(10 ** power)));
      }
    }
    svg.append(make('line', {x1: pad.left, x2: width - pad.right, y1: height - pad.bottom, y2: height - pad.bottom, class: 'axis'}),
      make('line', {x1: pad.left, x2: pad.left, y1: pad.top, y2: height - pad.bottom, class: 'axis'}),
      make('text', {x: (pad.left + width - pad.right) / 2, y: height - 6, class: 'label', 'text-anchor': 'middle'},
        COSTS[cost] + ' (log scale, less is better) →'),
      make('text', {transform: `translate(12 ${(pad.top + height - pad.bottom) / 2}) rotate(-90)`, class: 'label', 'text-anchor': 'middle'},
        TASKS[task] + ' (more is better) →'));

    const line = frontier(shown.map(model => ({cost: model[cost], score: model.scores[task]})));
    if (line.length) {
      let path = `M${x(line[0].cost)} ${y(line[0].score)}`;
      for (const point of line.slice(1)) path += `H${x(point.cost)}V${y(point.score)}`;
      path += `H${width - pad.right}`;
      svg.append(make('path', {d: path, class: 'frontier'}));
    }
    for (const model of shown) {
      const at = {x: x(model[cost]), y: y(model.scores[task])};
      const dot = make('g', {class: 'point', 'data-model': model.key, tabindex: 0, role: 'img',
        'aria-label': tooltipLines(model, task).map(([text]) => text).join('. ')});
      dot.style.setProperty('--dot', model.color);
      dot.append(model.gpu
        ? make('path', {d: `M${at.x} ${at.y - 8}L${at.x + 8} ${at.y}L${at.x} ${at.y + 8}L${at.x - 8} ${at.y}Z`})
        : make('circle', {cx: at.x, cy: at.y, r: 6.5}));
      dot.addEventListener('pointerenter', () => { highlight(model.key); showTip(dot, model, task); });
      dot.addEventListener('pointerleave', leave);
      dot.addEventListener('focus', () => { highlight(model.key); showTip(dot, model, task); });
      dot.addEventListener('blur', leave);
      svg.append(dot);
    }
    svg.dataset.points = shown.length;
  };

  for (const [task] of data.tasks) {
    for (const cost of Object.keys(COSTS)) {
      plots.push({task, cost, svg: document.getElementById(`plot-${task}-${cost}`)});
    }
  }
  const redraw = () => { tip.hidden = true; plots.forEach(draw); };

  // The legend: one button per model hides or shows it in every plot.
  const buttons = new Map();
  const sync = () => {
    for (const [key, button] of buttons) button.setAttribute('aria-pressed', String(!hidden.has(key)));
    redraw();
  };
  for (const model of data.models) {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-pressed', 'true');
    button.style.setProperty('--swatch', model.color);
    button.innerHTML = '<span class="swatch"></span>';
    button.append(model.label);
    button.addEventListener('click', () => { if (!hidden.delete(model.key)) hidden.add(model.key); sync(); });
    button.addEventListener('pointerenter', () => highlight(model.key));
    button.addEventListener('pointerleave', () => highlight(null));
    buttons.set(model.key, button);
    legend.append(button);
  }
  const all = document.createElement('button');
  all.type = 'button';
  all.className = 'action';
  all.textContent = 'Show all';
  all.addEventListener('click', () => { hidden.clear(); sync(); });
  legend.append(all);

  try {
    redraw();
    let waiting = 0;
    new ResizeObserver(() => { cancelAnimationFrame(waiting); waiting = requestAnimationFrame(redraw); }).observe(root);
    root.dataset.plots = 'ready';
  } catch (error) {
    root.dataset.plots = 'failed';
    const note = document.createElement('p');
    note.className = 'plot-error';
    note.textContent = 'This browser could not draw the plots (' + (error?.message ?? error) + '). The tables have the same numbers.';
    root.before(note);
  }
})();
