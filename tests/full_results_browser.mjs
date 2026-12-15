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
    // Every script is inline: the data, the plot code and the table sorting.
    assert.equal(data.scripts.length, 3);
    assert.ok(data.scripts.every(src => src === ''));
    // The 2D plots: plain SVG, one point per model, the same numbers as the summary table.
    await page.waitForFunction(() => document.getElementById('plots').dataset.plots !== 'loading', null, {timeout: 60000});
    const tasks = ['overall', 'focus', 'algorithm', 'configuration'];
    const costs = ['storage', 'memory'];
    const ids = tasks.flatMap(task => costs.map(cost => `plot-${task}-${cost}`));
    const plots = await page.evaluate(ids => ({
      state: document.getElementById('plots').dataset.plots,
      counts: ids.map(id => Number(document.getElementById(id).dataset.points)),
      library: typeof Plotly, canvases: document.querySelectorAll('#plots canvas').length,
      steps: ids.map(id => document.querySelectorAll(`#${id} .frontier`).length),
      colors: [...document.querySelectorAll('#plot-overall-storage .point')].map(point => point.style.getPropertyValue('--dot')),
      owners: ids.map(id => [...document.querySelectorAll(`#${id} .point`)]
        .some(point => point.getAttribute('aria-label').startsWith('CP Anywhere AutoSegment'))),
    }), ids);
    assert.equal(plots.state, 'ready');
    assert.deepEqual(plots.counts, [19, 19, 19, 19, 18, 18, 18, 18]);
    assert.equal(plots.library, 'undefined');  // no plot library, and no WebGL
    assert.equal(plots.canvases, 0);
    assert.deepEqual(plots.steps, Array(8).fill(1));
    assert.equal(new Set(plots.colors).size, 19);
    assert.deepEqual(plots.owners, [true, true, true, true, false, false, false, false]);
    // Each point says the same as the summary table row, and it sits where the numbers put it.
    const table = page.locator('#overall table', {hasText: 'All cohorts in one table'});
    const rows = await table.locator('tbody tr').evaluateAll(rows => Object.fromEntries(rows.map(row => {
      const cells = [...row.cells].map(cell => cell.textContent.trim());
      const count = cells.length;
      return [cells[0], {score: cells[1], storage: cells[count - 3], memory: cells[count - 2], total: cells[count - 1],
        bytes: Number(row.cells[count - 3].dataset.value), memoryBytes: Number(row.cells[count - 2].dataset.value)}];
    })));
    const drawn = await page.evaluate(() => Object.fromEntries(['storage', 'memory'].map(cost => [cost,
      [...document.querySelectorAll(`#plot-overall-${cost} .point`)].map(point => {
        const box = point.getBBox();
        return {label: point.getAttribute('aria-label'), x: box.x + box.width / 2, y: box.y + box.height / 2};
      })])));
    for (const cost of costs) {
      assert.equal(drawn[cost].length, 19);
      for (const point of drawn[cost]) {
        const name = point.label.split('. ')[0];
        const row = rows[name];
        assert.ok(row, name);
        assert.ok(point.label.includes(`Overall score: ${row.score}`), `${name}: ${point.label}`);
        assert.ok(point.label.includes(`Total score: ${row.total}`), `${name}: ${point.label}`);
        assert.ok(point.label.includes(`Storage: ${row.storage}`) && point.label.includes(`Peak memory: ${row.memory}`), `${name}: ${point.label}`);
        point.score = Number(row.score);
        point.cost = cost === 'storage' ? row.bytes : row.memoryBytes;
      }
      // Further right is more cost; higher up is a higher score.
      const byCost = drawn[cost].toSorted((a, b) => a.cost - b.cost);
      byCost.forEach((point, at) => { if (at) assert.ok(point.x >= byCost[at - 1].x - 1e-6, cost); });
      const byScore = drawn[cost].toSorted((a, b) => b.score - a.score);
      byScore.forEach((point, at) => { if (at) assert.ok(point.y >= byScore[at - 1].y - 1.5, cost); });  // the table rounds to 3 digits
    }
    // Pointing at a model shows its numbers and lights it up in every plot that has it.
    const tip = page.locator('#plot-tip');
    await page.locator('#plot-overall-storage .point[data-model="fixed"]').hover();
    assert.match(await tip.innerText(), /Fixed recipe[\s\S]*Total score: [0-9.]+[\s\S]*Storage: 6 KB/);
    assert.equal(await page.locator('#plots .point.on').count(), 8);
    assert.ok(await page.locator('#plots.picked').count());
    await page.mouse.move(2, 2);
    assert.equal(await tip.isHidden(), true);
    assert.equal(await page.locator('#plots .point.on').count(), 0);
    // Hiding a model in the legend removes it from every plot; Show all brings it back.
    const hide = page.locator('#plot-legend button', {hasText: 'Fixed recipe'});
    await hide.click();
    assert.equal(await hide.getAttribute('aria-pressed'), 'false');
    assert.equal(await page.locator('#plots .point[data-model="fixed"]').count(), 0);
    assert.deepEqual(await page.evaluate(ids => ids.map(id => Number(document.getElementById(id).dataset.points)), ids),
      [18, 18, 18, 18, 17, 17, 17, 17]);
    await page.locator('#plot-legend button', {hasText: 'Show all'}).click();
    assert.equal(await page.locator('#plots .point[data-model="fixed"]').count(), 8);
    assert.equal(await hide.getAttribute('aria-pressed'), 'true');
    // A point can be reached and read with the keyboard.
    await page.locator('#plot-overall-memory .point').first().focus();
    assert.ok((await tip.innerText()).includes('Total score'));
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
    assert.deepEqual(headings.slice(-4), ['Cohorts scored (of 6)', 'Storage', 'Peak memory', 'Total score (with storage and memory)']);
    // The arrow marks the column the rows are ordered by on load.
    const marked = await summary.locator('thead th[aria-sort]').allTextContents();
    assert.deepEqual(marked, ['Cohorts scored (of 6)']);
    // Storage and memory sort by their numbers, not their text ("2 MB" vs "110 MB").
    for (const column of ['Storage', 'Peak memory']) {
      const index = headings.indexOf(column);
      await summary.getByRole('button', {name: new RegExp('^' + column)}).click();
      const bytes = await summary.locator('tbody tr').evaluateAll((rows, i) =>
        rows.map(row => Number(row.cells[i].dataset.value)), index);
      assert.ok(bytes.every(value => value > 0), column);
      assert.deepEqual(bytes, bytes.toSorted((a, b) => b - a));
    }
    // The total score sorts by its number; the one model with no total says why and sorts last.
    const totalName = 'Total score (with storage and memory)';
    const totalAt = headings.indexOf(totalName);
    for (const direction of [1, 2]) {
      await summary.getByRole('button', {name: totalName}).click();
      const totals = await summary.locator('tbody tr').evaluateAll((rows, i) =>
        rows.map(row => row.cells[i].textContent.trim()), totalAt);
      const numbers = totals.filter(value => value !== 'not run').map(Number);
      assert.ok(numbers.length === 19 && numbers.every(value => value > 0 && value < 1), totals.join());
      assert.deepEqual(totals.slice(19), ['not run']);
      assert.deepEqual(numbers, numbers.toSorted((x, y) => direction === 1 ? y - x : x - y));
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
    assert.equal(await autoCell.count(), 2);  // the score and the total built from it
    for (const title of await autoCell.evaluateAll(cells => cells.map(cell => cell.title))) assert.match(title, /Two parts, not three/);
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
    assert.ok(await page.evaluate(() => [...document.querySelectorAll('#plots svg')].every(svg => svg.getBoundingClientRect().width <= innerWidth)));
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
