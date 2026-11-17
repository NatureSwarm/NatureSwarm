#!/usr/bin/env node
/* Screenshot of the viewer page with one episode open, for documentation.
 *
 *   natureswarm view --no-browser --port 8770 &
 *   node viewer/tools/capture_ui.js --url "http://127.0.0.1:8770/#rescue-128" --out assets/viewer_ui.png [--at 0.6]
 *        [--size 1360x900] [--scale 2] [--clip player|page|full]
 *
 * Needs the Node package "playwright" with its Chromium. The episode is paused at the fraction --at of its length.
 */
const fs = require('fs');
const path = require('path');

function arg(name, dflt) {
  const i = process.argv.indexOf('--' + name);
  return i < 0 ? dflt : process.argv[i + 1];
}

(async () => {
  const url = arg('url'), out = arg('out');
  if (!url || !out) { console.error('usage: capture_ui.js --url URL --out file.png [--at 0.6] [--size 1360x900] [--scale 2] [--clip player|page|full]'); process.exit(2); }
  let chromium;
  try { ({ chromium } = require('playwright')); } catch (e) {
    console.error('capture_ui.js needs the Node package "playwright" (npm install playwright; npx playwright install chromium)');
    process.exit(3);
  }
  const [width, height] = String(arg('size', '1360x900')).split('x').map(Number);
  const at = Math.max(0, Math.min(1, +arg('at', 0.6)));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: +arg('scale', 2) });
  await page.goto(url, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => document.getElementById('wait') && getComputedStyle(document.getElementById('wait')).display === 'none', null, { timeout: 30000 }).catch(() => {});
  await page.evaluate((f) => {                       // pause, then move the slider to the wanted place
    const play = document.getElementById('play'), scrub = document.getElementById('scrub');
    if (play.textContent.trim() !== '▶') play.click();
    scrub.value = String(Math.round(f * +scrub.max));
    scrub.dispatchEvent(new Event('input', { bubbles: true }));
  }, at);
  await page.waitForTimeout(400);
  fs.mkdirSync(path.dirname(path.resolve(out)), { recursive: true });
  const clip = arg('clip', 'page');                     // page: the window; player: the player alone; full: the whole page
  if (clip === 'player') await page.locator('#stage').screenshot({ path: out });
  else await page.screenshot({ path: out, fullPage: clip === 'full' });
  console.log(`${out}: ${(fs.statSync(out).size / 1024).toFixed(0)} kB`);
  await browser.close();
})().catch((e) => { console.error(e.message || e); process.exit(1); });
