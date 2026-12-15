// Interactive 3D comparison of the models: score, storage and peak memory.
// Reads the points from #plot-data, draws four Plotly scatter3d plots, and
// keeps them turning together. Nothing here changes a number.
(() => {
  const root = document.getElementById('plots');
  const legend = document.getElementById('plot-legend');
  if (!root || !legend) return;
  const data = JSON.parse(document.getElementById('plot-data').textContent);
  const KB = 1e3, MB = 1e6, GB = 1e9;
  const size = bytes => bytes < KB ? bytes + ' B' : bytes < MB ? (bytes / KB).toFixed(0) + ' KB'
    : bytes < GB ? (bytes / MB).toFixed(0) + ' MB' : (bytes / GB).toFixed(1) + ' GB';
  const ink = '#c7d2e2', grid = '#343e4c';
  const baseEye = {x: 1.45, y: -1.45, z: 0.8};
  const scaled = (eye, factor) => ({x: eye.x * factor, y: eye.y * factor, z: eye.z * factor});
  const norm = eye => Math.hypot(eye.x, eye.y, eye.z);
  // Narrow plots sit further back, so their axis titles are not cut off.
  const backOff = element => Math.min(1.5, Math.max(1, 520 / element.clientWidth));

  // One tick per power of ten that the data spans.
  const ticks = values => {
    const low = Math.floor(Math.log10(Math.min(...values)));
    const high = Math.ceil(Math.log10(Math.max(...values)));
    const at = [];
    for (let power = low; power <= high; power += 1) at.push(10 ** power);
    return {tickvals: at, ticktext: at.map(size)};
  };
  const storageTicks = ticks(data.models.map(model => model.storage));
  const memoryTicks = ticks(data.models.map(model => model.memory));

  const hover = (model, task, label) => {
    const lines = ['<b>' + model.label + '</b>', label + ': ' + model.scores[task].toFixed(3)];
    for (const [key, name] of data.tasks) {
      if (key !== task && model.scores[key] !== null) lines.push(name + ': ' + model.scores[key].toFixed(3));
    }
    lines.push('Storage: ' + model.storage_text, 'Peak memory: ' + model.memory_text);
    if (model.note) lines.push('<i>' + model.note.slice(0, 90) + '</i>');
    return lines.join('<br>');
  };

  const plots = data.tasks.map(([task, label], index) => {
    const models = data.models.filter(model => model.scores[task] !== null);
    const traces = models.map(model => ({
      type: 'scatter3d', mode: 'markers', name: model.label,
      x: [model.scores[task]], y: [model.storage], z: [model.memory],
      text: [hover(model, task, label)], hoverinfo: 'text',
      marker: {size: index === 0 ? 8 : 6, color: model.color, symbol: model.gpu ? 'diamond' : 'circle',
        opacity: 1, line: {color: '#ffffff', width: 1}},
    }));
    const scores = models.map(model => model.scores[task]);
    const range = [Math.max(0, Math.min(...scores) - 0.05), Math.min(1, Math.max(...scores) + 0.05)];
    const small = index > 0;
    const axis = title => ({title: {text: title, font: {size: small ? 11 : 13}}, color: ink,
      tickfont: {size: small ? 9 : 11}, gridcolor: grid, zerolinecolor: grid,
      backgroundcolor: 'rgba(26,32,40,0.6)', showbackground: true});
    const element = document.getElementById('plot-' + task);
    const eye = scaled(baseEye, backOff(element));
    const layout = {
      paper_bgcolor: 'rgba(0,0,0,0)', font: {color: ink, size: 12}, showlegend: false,
      margin: {l: 12, r: 12, t: 0, b: 0}, hoverlabel: {font: {size: 13}, align: 'left'},
      scene: {
        camera: {eye}, aspectmode: 'manual', aspectratio: {x: 1, y: 1, z: 0.9},
        xaxis: {...axis(label + ' ↑'), range},
        yaxis: {...axis('Storage'), type: 'log', ...storageTicks},
        zaxis: {...axis('Peak memory'), type: 'log', ...memoryTicks},
      },
    };
    return {task, models, traces, layout, element, eye};
  });

  // The legend: one button per model hides or shows it in every plot.
  const hidden = new Set();
  const buttons = new Map();
  const apply = () => {
    for (const plot of plots) {
      const visible = plot.models.map(model => hidden.has(model.key) ? 'legendonly' : true);
      Plotly.restyle(plot.element, {visible}, plot.models.map((_, at) => at));
    }
    for (const [key, button] of buttons) button.setAttribute('aria-pressed', String(!hidden.has(key)));
  };
  for (const model of data.models) {
    const button = document.createElement('button');
    button.type = 'button';
    button.setAttribute('aria-pressed', 'true');
    button.style.setProperty('--swatch', model.color);
    button.innerHTML = '<span class="swatch"></span>';
    button.append(model.label);
    button.addEventListener('click', () => {
      if (!hidden.delete(model.key)) hidden.add(model.key);
      apply();
    });
    buttons.set(model.key, button);
    legend.append(button);
  }
  const action = (text, run) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'action';
    button.textContent = text;
    button.addEventListener('click', run);
    legend.append(button);
  };
  action('Show all', () => { hidden.clear(); apply(); });
  action('Reset view', () => {
    for (const plot of plots) Plotly.relayout(plot.element, {'scene.camera': {eye: plot.eye}});
  });

  // Turn one plot and the others follow. `on` exists only after the first draw.
  let following = false;
  const follow = plot => plot.element.on('plotly_relayout', change => {
    const camera = change['scene.camera'];
    if (following || !camera) return;
    following = true;
    // Same direction, but each plot keeps its own distance.
    const turn = norm(camera.eye);
    Promise.all(plots.filter(other => other !== plot).map(other => {
      const ratio = norm(other.eye) / turn;
      return Plotly.relayout(other.element, {'scene.camera': {...camera, eye: scaled(camera.eye, ratio)}});
    })).finally(() => { following = false; });
  });

  const config = {responsive: true, displaylogo: false, modeBarButtonsToRemove: ['sendDataToCloud']};
  const failed = error => {
    root.dataset.plots = 'failed';
    const note = document.createElement('p');
    note.className = 'plot-error';
    note.textContent = 'This browser could not draw the 3D plots (' + (error?.message ?? error)
      + '). The tables have the same numbers.';
    root.before(note);
  };
  try {
    Promise.all(plots.map(plot => Plotly.newPlot(plot.element, plot.traces, plot.layout, config)
      .then(() => follow(plot))))
      .then(() => { root.dataset.plots = 'ready'; }, failed);
  } catch (error) {
    failed(error);
  }
})();
