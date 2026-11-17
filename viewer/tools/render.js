#!/usr/bin/env node
/* Render a trace, or two or three traces of the same world side by side, to a GIF, an MP4 or a PNG still, with the
 * player of the viewer (viewer/js/natureswarm-player.js). Called by `natureswarm render`; it also runs on its own:
 *
 *   node viewer/tools/render.js --traces a.json[,b.json[,c.json]] [--gif out.gif] [--mp4 out.mp4] [--png out.png]
 *        [--titles "A|B"] [--width 720] [--fps 12] [--speed 1] [--at 0.6] [--size 960x600]
 *
 * Needs the Node package "playwright" with its Chromium, and ffmpeg for --gif and --mp4. Frames are drawn at fixed
 * times of the recording, so the output does not depend on the speed of the machine.
 */
const fs = require('fs');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');

function arg(name, dflt) {
  const i = process.argv.indexOf('--' + name);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : v;
}

(async () => {
  const traces = String(arg('traces', '')).split(',').filter(Boolean);
  const gif = arg('gif'), mp4 = arg('mp4'), png = arg('png');
  if (!traces.length || traces.length > 3 || !(gif || mp4 || png)) {
    console.error('usage: render.js --traces a.json[,b.json[,c.json]] [--gif out.gif] [--mp4 out.mp4] [--png out.png]');
    process.exit(2);
  }
  let chromium;
  try { ({ chromium } = require('playwright')); } catch (e) {
    console.error('render.js needs the Node package "playwright" (npm install playwright; npx playwright install chromium)');
    process.exit(3);
  }
  const fps = +arg('fps', 12), speed = +arg('speed', 1), width = +arg('width', 720), at = +arg('at', 0.6);
  const [w, h] = String(arg('size', traces.length > 1 ? '1200x600' : '960x600')).split('x').map(Number);
  const opts = {};
  if (arg('titles')) opts.titles = String(arg('titles')).split('|');
  const js = path.resolve(__dirname, '..', 'js');
  const player = fs.readFileSync(path.join(js, 'natureswarm-player.js'), 'utf8');
  const { unpack } = require(path.join(js, 'trace-pack.js'));                 // packed rescue traces of the viewer
  const data = traces.map((t) => unpack(JSON.parse(fs.readFileSync(t, 'utf8'))));
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: w + 40, height: h + 40 }, deviceScaleFactor: 1 });
  page.on('pageerror', (e) => { console.error('page error:', e.message); process.exitCode = 1; });
  await page.setContent(`<!doctype html><html><body style="margin:0;background:#fff"><canvas id="c" style="width:${w}px;height:${h}px"></canvas></body></html>`);
  await page.addScriptTag({ content: player });
  const scale = Math.max(1, Math.min(2, width / w));
  const duration = await page.evaluate(([d, o, s]) => {
    window.P = NatureSwarmPlayer.mount(document.getElementById('c'), d.length === 1 ? d[0] : d, Object.assign({ dpr: s }, o));
    return window.P.duration;
  }, [data, opts, scale]);
  const grab = async (t, file) => {
    const url = await page.evaluate((tt) => { window.P.render(tt); return document.getElementById('c').toDataURL('image/png'); }, t);
    fs.writeFileSync(file, Buffer.from(url.split(',')[1], 'base64'));
  };
  const mk = (f) => fs.mkdirSync(path.dirname(path.resolve(f)), { recursive: true });
  const kb = (f) => (fs.statSync(f).size / 1024).toFixed(0) + ' kB';
  if (png) { mk(png); await grab(duration * Math.max(0, Math.min(1, at)), png); console.log(`${png}: still at ${(100 * at).toFixed(0)}% of ${duration.toFixed(1)} s, ${kb(png)}`); }
  if (gif || mp4) {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'natureswarm-frames-'));
    const n = Math.ceil(duration / speed * fps);
    for (let k = 0; k < n; k++) await grab(Math.min(duration, k / fps * speed), path.join(dir, `f${String(k).padStart(5, '0')}.png`));
    const ff = (a) => execFileSync('ffmpeg', ['-y', '-loglevel', 'error', '-framerate', String(fps), '-i', path.join(dir, 'f%05d.png'), ...a]);
    try {
      if (mp4) { mk(mp4); ff(['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-movflags', '+faststart', '-vf', `scale=${width}:-2:flags=lanczos`, mp4]); }
      if (gif) { mk(gif); ff(['-vf', `scale=${width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle`, gif]); }
    } finally { fs.rmSync(dir, { recursive: true, force: true }); }
    console.log([gif && `${gif}: ${kb(gif)}`, mp4 && `${mp4}: ${kb(mp4)}`].filter(Boolean).join('; ') + ` (${n} frames, ${(duration / speed).toFixed(1)} s)`);
  }
  await browser.close();
})().catch((e) => { console.error(e.message || e); process.exit(1); });
