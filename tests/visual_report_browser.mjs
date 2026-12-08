import assert from "node:assert/strict";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { readFile, stat } from "node:fs/promises";
import { extname, resolve, sep } from "node:path";
import { pathToFileURL } from "node:url";

const [buildPath, browserModule, screenshot] = process.argv.slice(2);
assert(buildPath && browserModule, "Pass the built site and the Playwright package directory.");
const require = createRequire(import.meta.url);
const { chromium, firefox } = require(resolve(browserModule));
const root = resolve(buildPath);
const types = { ".html": "text/html", ".png": "image/png", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml" };
const server = createServer(async (request, response) => {
  try {
    const pathname = new URL(request.url, "http://localhost").pathname.replace(/^\/morphcerna(?=\/)/, "");
    let file = resolve(root, `.${decodeURIComponent(pathname)}`);
    if (file !== root && !file.startsWith(`${root}${sep}`)) throw new Error("outside site");
    if ((await stat(file)).isDirectory()) file = resolve(file, "index.html");
    response.writeHead(200, { "Content-Type": types[extname(file)] ?? "application/octet-stream" });
    response.end(await readFile(file));
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const origin = `http://127.0.0.1:${server.address().port}`;

async function decoded(page, selector, path, size) {
  const img = page.locator(selector);
  assert.equal(await img.getAttribute("src"), path);
  const actual = await img.evaluate(async (image) => {
    await image.decode();
    return [image.naturalWidth, image.naturalHeight];
  });
  assert.deepEqual(actual, size);
}

async function exercise(page) {
  const data = JSON.parse(await page.locator("#report-data").textContent());
  assert.equal(await page.locator("#summary tbody tr").count(), Object.keys(data.models).length);
  const summary = await page.locator("#conclusion").innerText();
  assert(summary.includes(data.summary.fixed.segmentation_f1.toFixed(3)));
  assert(summary.includes(data.summary.composed.segmentation_f1.toFixed(3)));
  assert(summary.includes(`Focus was tested separately on ${data.focus.length}`));
  await page.locator("#seg-settings summary").click();
  await page.locator("#focus-settings summary").click();

  const example = data.segmentation.findIndex((field) => field.choices.fixed.outline !== field.choices.composed.outline);
  assert(example >= 0, "at least one sample must change its mask across models");
  for (const [i, field] of data.segmentation.entries()) {
    await page.locator("#seg-sample").selectOption(String(i));
    assert((await page.locator("#seg-status").textContent()).includes(field.id));
    await decoded(page, "#seg-input img", field.image, field.size);
    await decoded(page, "#seg-human .outline", field.reference, field.size);
    await decoded(page, "#seg-a .prediction", field.choices.fixed.outline, field.size);
    for (const name of Object.keys(data.models)) {
      await page.locator("#seg-right").selectOption(name);
      const choice = field.choices[name];
      await decoded(page, "#seg-b .prediction", choice.outline, field.size);
      assert((await page.locator("#seg-b figcaption").innerText()).includes(choice.instance_f1.toFixed(3)));
    }
  }
  await page.locator("#seg-sample").selectOption(String(example));
  const field = data.segmentation[example];
  await page.locator("#seg-left").selectOption("composed");
  await page.locator("#seg-reference").check();
  assert(await page.locator("#seg-a .reference").isVisible());
  await decoded(page, "#seg-a .reference", field.reference, field.size);
  await page.locator("#seg-reference").uncheck();
  assert(!(await page.locator("#seg-a .reference").isVisible()));
  await page.locator("#seg-next").click();
  assert.equal(await page.locator("#seg-sample").inputValue(), String((example + 1) % data.segmentation.length));
  await page.locator("#seg-previous").click();
  assert.equal(await page.locator("#seg-sample").inputValue(), String(example));

  const wells = new Set(data.focus.map((row) => row.well));
  for (const well of wells) {
    await page.locator("#focus-well").selectOption(well);
    const planes = data.focus.filter((row) => row.well === well);
    assert.equal(await page.locator("#plane-results tbody tr").count(), planes.length);
    for (const row of planes) {
      await page.locator("#focus-plane").selectOption(row.id);
      await decoded(page, "#focus-current img", row.image, row.size);
      assert((await page.locator("#focus-current figcaption").innerText()).includes(`plane z${String(row.plane).padStart(2, "0")}`));
    }
    const reference = planes.find((row) => row.reference === "in_focus");
    await decoded(page, "#focus-in img", reference.image, reference.size);
  }
  const uncertain = data.focus.find((row) => row.choices.lightgbm.confidence < 1);
  await page.locator("#focus-well").selectOption(uncertain.well);
  await page.locator("#focus-plane").selectOption(uncertain.id);
  await page.locator("#focus-model").selectOption("lightgbm");
  await page.locator("#confidence").focus();
  await page.keyboard.press("End");
  assert((await page.locator("#focus-current figcaption").innerText()).includes("Review manually"));
  assert.equal(await page.locator("#confidence-value").textContent(), "100%");
  await page.keyboard.press("Home");
  assert(!(await page.locator("#focus-current figcaption").innerText()).includes("Review manually"));
  await page.locator("#plane-next").click();
  assert.notEqual(await page.locator("#focus-plane").inputValue(), uncertain.id);
  await page.locator("#plane-previous").click();
  assert.equal(await page.locator("#focus-plane").inputValue(), uncertain.id);
  console.log(`Verified ${data.segmentation.length} segmentation fields × ${Object.keys(data.models).length} models, and ${data.focus.length} focus planes`);
}

try {
  for (const engine of [chromium, firefox]) {
    const browser = await engine.launch();
    try {
      const page = await browser.newPage({ viewport: { width: 1280, height: 880 } });
      const errors = [];
      page.on("pageerror", (error) => errors.push(String(error)));
      page.on("response", (response) => { if (response.status() >= 400) errors.push(response.url()); });
      await page.route("**/*", (route) => route.request().url().startsWith(origin)
        ? route.continue() : route.abort());
      await page.goto(`${origin}/morphcerna/results.html`);
      await page.getByRole("link", { name: "Explore the interactive visual report" }).click();
      await page.locator("#explorer").waitFor();
      assert.equal(await page.title(), "morphcerna | Held-out microscopy results");
      assert.equal(await page.locator("h1 a").textContent(), "morphcerna");
      await exercise(page);
      assert.deepEqual(errors, []);
      await page.goto(`${origin}/visual-report/`);
      await page.locator("#explorer").waitFor();
      if (screenshot && engine === chromium) {
        await page.locator("#seg-images img[src], #focus-images img[src]").evaluateAll((images) => Promise.all(images.map((img) => img.decode())));
        await page.screenshot({ path: screenshot, fullPage: true });
      }
      await page.setViewportSize({ width: 360, height: 760 });
      const geometry = await page.evaluate(() => ({
        fits: document.documentElement.scrollWidth <= window.innerWidth,
        aligned: document.querySelector("h1").getBoundingClientRect().left === document.querySelector(".lede").getBoundingClientRect().left,
        centered: [...document.querySelectorAll("p")].some((p) => getComputedStyle(p).textAlign === "center"),
        gap: Number.parseFloat(getComputedStyle(document.querySelector(".grid")).gap),
      }));
      assert(geometry.fits && geometry.aligned && !geometry.centered && geometry.gap > 0, JSON.stringify(geometry));
      for (const control of ["#seg-settings summary", "#focus-settings summary"]) {
        await page.locator(control).click();
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), control);
      }
      for (const view of ["#seg-input .image", "#focus-current .image"]) {
        const image = page.locator(view);
        await image.scrollIntoViewIfNeeded();
        await image.hover();
        const before = await page.evaluate(() => window.scrollY);
        await page.mouse.wheel(0, 200);
        await page.waitForFunction((previous) => window.scrollY > previous, before);
      }
      assert.deepEqual(errors, []);
      await page.unrouteAll();
      await page.goto(pathToFileURL(resolve(root, "visual-report/index.html")).href);
      await page.locator("#explorer").waitFor();
      const raw = page.locator("#seg-input img");
      assert((await raw.evaluate(async (img) => { await img.decode(); return img.naturalWidth; })) > 0);
      console.log(`${engine.name()}: project prefix, site root, mobile layout, wheel scroll, and offline file verified`);
    } finally {
      await browser.close();
    }
  }
} finally {
  server.close();
}
