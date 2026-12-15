// Verify the standalone report against real images and saved results.
import assert from 'node:assert/strict';
import {pathToFileURL} from 'node:url';

const [html, playwright, preview] = process.argv.slice(2);
const overHttp = /^https?:\/\//.test(html);
const url = overHttp ? html : pathToFileURL(html).href;
const {chromium, firefox} = await import(pathToFileURL(playwright));
for (const engine of [chromium, firefox]) {
  const browser = await engine.launch();
  try {
    const page = await browser.newPage({ viewport: {width: 1440, height: 1000}, offline: !overHttp });
    const errors = [];
    const requests = [];
    page.on('pageerror', error => errors.push(error.message));
    page.on('request', request => requests.push(request.url()));
    const response = await page.goto(url, {timeout: 20000});
    if (overHttp) assert.equal(response.status(), 200);
    const data = await page.evaluate(async () => {
      const images = [...document.images];
      await Promise.all(images.map(image => image.decode()));
      const examples = [...document.querySelectorAll('.example')];
      const crops = examples.map(example => {
        const panels = [...example.querySelector(':scope > .image-grid').children];
        const canvas = document.createElement('canvas');
        const context = canvas.getContext('2d', {willReadFrequently: true});
        const painted = panels.slice(1).map(panel => {
          const color = getComputedStyle(panel.querySelector('.color')).backgroundColor;
          const [red, green, blue] = color.match(/\d+/g).map(Number);
          const image = panel.querySelector('img');
          canvas.width = image.naturalWidth;
          canvas.height = image.naturalHeight;
          context.drawImage(image, 0, 0);
          const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
          return pixels.some((value, index) => index % 4 === 0 && value === red &&
            pixels[index + 1] === green && pixels[index + 2] === blue) ? color : null;
        });
        const a = panels[2].getBoundingClientRect();
        const b = panels[3].getBoundingClientRect();
        return {panels: panels.length, painted, adjacent: a.top === b.top && a.right < b.left};
      });
      return {
        crops,
        assets: images.length,
        tableRows: [...document.querySelectorAll('tbody')].map(t => t.rows.length),
        scripts: [...document.scripts].map(script => script.src),
        offline: images.every(image => image.src.startsWith('data:image/png;')),
        aligned: document.querySelector('h1').getBoundingClientRect().left ===
          document.querySelector('.lede').getBoundingClientRect().left,
        scoreText: document.querySelector('#scores').textContent,
        taskSections: [...document.querySelectorAll('#scores h3')].map(h => h.textContent),
        taskRows: [...document.querySelectorAll('#scores tbody')].map(t => t.rows.length),
      };
    });
    assert.deepEqual(data.taskSections, [
      '1. Focus quality', '2. Algorithm selection', '3. Parameter configuration',
      'Combined segmentation result',
    ]);
    assert.deepEqual(data.taskRows, [19, 18, 18, 18, 18, 19, 19]);
    assert.deepEqual(data.tableRows, [
      20, 18, 5, 19, 18, 18, 18, 18, 19, 19, 19, 19, 20, 3, 19, 3, 12, 10, 3, 10, 8, 32, 10,
    ]);
    assert.equal(data.assets, 100);
    // The pickle-free files: one comparison table and one rescore table.
    assert.equal(await page.locator('#safe table').count(), 2);
    assert.match(await page.locator('#safe').innerText(), /never imported/);
    assert.equal(await page.locator('#safe a[href$="d33bs/morphcerna"]').count(), 1);
    // Every script is inline: the data, the plot library, the plot code and the table sorting.
    assert.equal(data.scripts.length, 4);
    assert.ok(data.scripts.every(src => src === ''));
    // The 3D plots: drawn, one point per model, and the same numbers as the summary table.
    await page.waitForFunction(() => document.getElementById('plots').dataset.plots !== 'loading', null, {timeout: 60000});
    const plots = await page.evaluate(() => {
      const div = task => document.getElementById('plot-' + task);
      return {
        state: document.getElementById('plots').dataset.plots,
        counts: ['overall', 'focus', 'algorithm', 'configuration'].map(task => div(task).data.length),
        canvases: document.querySelectorAll('#plots canvas').length,
        axes: ['overall', 'focus', 'algorithm', 'configuration'].map(task => {
          const scene = div(task).layout.scene;
          return [scene.yaxis.type, scene.zaxis.type];
        }),
        colors: div('overall').data.map(trace => trace.marker.color),
        points: div('overall').data.map(trace => [trace.name, trace.x[0], trace.y[0], trace.z[0], trace.text[0]]),
        autoPlots: ['overall', 'focus', 'algorithm', 'configuration'].map(task =>
          div(task).data.some(trace => trace.name === 'CP Anywhere AutoSegment')),
      };
    });
    assert.equal(plots.state, 'ready');
    assert.deepEqual(plots.counts, [19, 19, 18, 18]);
    assert.ok(plots.canvases >= 4);
    assert.ok(plots.axes.every(([y, z]) => y === 'log' && z === 'log'));
    assert.equal(new Set(plots.colors).size, plots.colors.length);
    assert.deepEqual(plots.autoPlots, [true, true, false, false]);
    const table = page.locator('#overall table', {hasText: 'All cohorts in one table'});
    const cost = await table.locator('tbody tr').evaluateAll(rows => Object.fromEntries(rows.map(row => [
      row.cells[0].textContent, [row.cells[1].dataset.value ?? row.cells[1].textContent, row.cells[row.cells.length - 2].dataset.value, row.cells[row.cells.length - 1].dataset.value]])));
    for (const [name, score, storage, memory, text] of plots.points) {
      const [tableScore, tableStorage, tableMemory] = cost[name];
      assert.equal(storage, Number(tableStorage), name);
      assert.equal(memory, Number(tableMemory), name);
      assert.ok(Math.abs(score - Number(tableScore)) < 0.0005, `${name}: ${score} vs ${tableScore}`);
      assert.match(text, /Storage: .*<br>Peak memory: /);
    }
    // Hiding a model in the legend hides it in all four plots; Show all brings it back.
    const hide = page.locator('#plot-legend button', {hasText: 'Fixed recipe'});
    await hide.click();
    assert.equal(await hide.getAttribute('aria-pressed'), 'false');
    const visibility = () => page.evaluate(() => ['overall', 'focus', 'algorithm', 'configuration'].map(task =>
      document.getElementById('plot-' + task).data.find(trace => trace.name === 'Fixed recipe').visible));
    assert.deepEqual(await visibility(), Array(4).fill('legendonly'));
    await page.locator('#plot-legend button', {hasText: 'Show all'}).click();
    assert.deepEqual(await visibility(), Array(4).fill(true));
    assert.equal(await hide.getAttribute('aria-pressed'), 'true');
    // Turning one plot turns the others in the same direction.
    const eyes = () => page.evaluate(() => ['overall', 'focus', 'algorithm', 'configuration'].map(task =>
      document.getElementById('plot-' + task)._fullLayout.scene.camera.eye));
    await page.evaluate(() => Plotly.relayout(document.getElementById('plot-overall'), {'scene.camera': {eye: {x: -2, y: 1, z: 0.5}}}));
    await page.waitForTimeout(800);
    const turned = await eyes();
    const direction = eye => { const size = Math.hypot(eye.x, eye.y, eye.z); return [eye.x / size, eye.y / size, eye.z / size]; };
    for (const eye of turned.slice(1)) {
      direction(eye).forEach((part, at) => assert.ok(Math.abs(part - direction(turned[0])[at]) < 1e-6));
    }
    await page.locator('#plot-legend button', {hasText: 'Reset view'}).click();
    await page.waitForTimeout(800);
    const reset = await eyes();
    assert.ok(reset[0].x > 0 && reset[0].y < 0);
    assert.ok(data.offline && data.aligned);
    // The plots come first, then the tables, then the model list.
    const order = await page.locator('main > section').evaluateAll(sections => sections.map(section => section.id));
    assert.deepEqual(order.slice(0, 3), ['compare', 'overall', 'models']);
    const above = await page.evaluate(() => document.getElementById('plots').getBoundingClientRect().top
      < document.querySelector('#overall table').getBoundingClientRect().top);
    assert.ok(above);
    const definitions = await page.locator('#models dt').allTextContents();
    const leaderboard = page.locator('#overall table', {hasText: 'Pilot: one score across all three tasks'});
    const names = leaderboard.locator('tbody th');
    const originalOrder = await names.allTextContents();
    for (const name of originalOrder) assert.ok(definitions.includes(name));
    assert.equal(originalOrder[0], 'RealMLP TD');
    const components = await leaderboard.locator('tbody tr').evaluateAll(rows =>
      rows.map(row => [...row.querySelectorAll('td')].map(cell => Number(cell.dataset.value))));
    // Every model in this table has all three scores, Nimble included.
    const scored = components.filter(row => row.every(Number.isFinite));
    assert.equal(scored.length, originalOrder.length);
    assert.equal(scored.length, 18);
    assert.ok(originalOrder.some(name => name.startsWith('Nimble')));
    assert.equal(originalOrder.at(scored.length - 1), 'Kev frozen backbone');
    for (const [focus, algorithm, configuration, overall] of scored) {
      assert.ok(Math.abs((focus + algorithm + configuration) / 3 - overall) < 1e-12);
    }
    assert.deepEqual(scored.map(row => row.at(-1)),
      scored.map(row => row.at(-1)).toSorted((a, b) => b - a));
    const overall = leaderboard.getByRole('button', {name: /Overall score/});
    await overall.focus();
    await page.keyboard.press('Enter');
    assert.equal(await names.first().textContent(), 'Kev frozen backbone');
    assert.equal(await leaderboard.locator('[aria-sort]').getAttribute('aria-sort'), 'ascending');
    await overall.click();
    assert.deepEqual(await names.allTextContents(), originalOrder);
    await leaderboard.getByRole('button', {name: 'Model'}).click();
    assert.equal(await names.first().textContent(), 'CatBoost');
    assert.equal(await names.last().textContent(), 'Validation-selected mix');
    const summary = page.locator('#overall table', {hasText: 'All cohorts in one table'});
    const summaryNames = await summary.locator('tbody th').allTextContents();
    assert.equal(summaryNames.length, 20);
    for (const name of summaryNames) assert.ok(definitions.includes(name), name);
    const headings = await summary.locator('thead th').allTextContents();
    assert.deepEqual(headings.slice(0, 2), ['Model', 'Pilot three-task score']);
    assert.deepEqual(headings.slice(-3), ['Cohorts scored (of 6)', 'Storage', 'Peak memory']);
    // The arrow marks the column the rows are ordered by on load.
    const marked = await summary.locator('thead th[aria-sort]').allTextContents();
    assert.deepEqual(marked, ['Cohorts scored (of 6)']);
    // Storage and memory sort by their numbers, not their text ("2 MB" vs "110 MB").
    for (const column of ['Storage', 'Peak memory']) {
      const index = headings.indexOf(column);
      await summary.getByRole('button', {name: column}).click();
      const bytes = await summary.locator('tbody tr').evaluateAll((rows, i) =>
        rows.map(row => Number(row.cells[i].dataset.value)), index);
      assert.ok(bytes.every(value => value > 0), column);
      assert.deepEqual(bytes, bytes.toSorted((a, b) => b - a));
    }
    // Sorting a cohort column puts the best score first and keeps dashes last.
    const kromp = headings.indexOf('Kromp chain F1');
    await summary.getByRole('button', {name: 'Kromp chain F1'}).click();
    const column = await summary.locator('tbody tr').evaluateAll((rows, index) =>
      rows.map(row => row.cells[index].textContent), kromp);
    // Every cell holds a score, or says why not. Only the unrepeatable four-choice
    // Nimble prompt has no Kromp score; it sorts last.
    const scores = column.filter(value => value !== 'not run').map(Number);
    assert.ok(scores.length > 1 && scores.every(Number.isFinite));
    assert.equal(scores.length, column.length - 1);
    assert.deepEqual(scores, scores.toSorted((a, b) => b - a));
    assert.deepEqual(column.slice(scores.length), ['not run']);
    // Cells that say "not run" sort to the bottom whichever way the column is ordered.
    for (const direction of [1, 2]) {
      await summary.getByRole('button', {name: 'Pilot three-task score'}).click();
      const cells = await summary.locator('tbody tr').evaluateAll(rows =>
        rows.map(row => row.cells[1].textContent.trim()));
      const done = cells.filter(value => value !== 'not run');
      assert.ok(done.length > 1 && done.every(value => Number.isFinite(Number(value))));
      assert.deepEqual(cells.slice(done.length), cells.slice(done.length).map(() => 'not run'), `click ${direction}`);
      assert.equal(cells.length - done.length, 1);
      const order = done.map(Number);
      assert.deepEqual(order, order.toSorted((x, y) => direction === 1 ? y - x : x - y));
    }
    // AutoSegment's three-task score is two parts; the page says so next to the number.
    const autoCell = summary.locator('tbody tr', {hasText: 'CP Anywhere AutoSegment'}).locator('td.caveat');
    assert.equal(await autoCell.count(), 1);
    assert.match(await autoCell.getAttribute('title'), /Two parts, not three/);
    // No blank cell is left: each "n/a" and "not run" carries its reason.
    const bare = await summary.locator('tbody td').evaluateAll(cells =>
      cells.filter(cell => cell.textContent.trim() === '—' || (
        /^(n\/a|not run)$/.test(cell.textContent.trim()) && !cell.title)).length);
    assert.equal(bare, 0);
    const config = page.locator('#scores table').nth(3);
    await config.getByRole('button', {name: /Configuration regret/}).click();
    const regrets = await config.locator('tbody tr').evaluateAll(rows =>
      rows.map(row => Number(row.cells[row.cells.length - 1].textContent)));
    assert.ok(regrets.length > 1 && regrets.every(Number.isFinite));
    assert.deepEqual(regrets, regrets.toSorted((a, b) => a - b));
    assert.match(data.scoreText, /0\.833/);
    assert.match(data.scoreText, /0\.821/);
    assert.match(data.scoreText, /0\.792/);
    assert.deepEqual(data.crops.map(crop => crop.panels), [12, 12, 12, 12]);
    for (const crop of data.crops) {
      assert.ok(crop.adjacent);
      assert.ok(crop.painted.every(Boolean), JSON.stringify(crop));
      assert.equal(new Set(crop.painted).size, crop.painted.length);
    }
    await page.locator('.example').first().locator('summary').click();
    assert.equal(await page.locator('.example details[open]').count(), 3);
    await page.locator('.example').first().locator('summary').click();
    if (preview && engine === chromium) {
      await page.locator('.example').first().locator(':scope > .image-grid').screenshot({path: preview});
    }
    await page.setViewportSize({width: 390, height: 844});
    // The plots resize themselves a moment after the window does.
    await page.waitForFunction(() => document.documentElement.scrollWidth <= innerWidth, null, {timeout: 10000});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.ok(await page.evaluate(() => [...document.querySelectorAll('.plot-box')].every(box => box.getBoundingClientRect().width <= innerWidth)));
    const panel = page.locator('.example').first().locator('figure img').first();
    await panel.scrollIntoViewIfNeeded();
    await panel.hover();
    const start = await page.evaluate(() => scrollY);
    await page.mouse.wheel(0, 330);
    await page.waitForFunction(value => scrollY > value, start, {timeout: 3000});
    assert.deepEqual(errors, []);
    if (overHttp) assert.deepEqual(requests.filter(r => /^https?:\/\//.test(r)), [url]);
    console.log(`${engine.name()}: ${data.assets} images, ${data.tableRows.length} tables, offline and mobile passed`);
  } finally {
    await browser.close();
  }
}
