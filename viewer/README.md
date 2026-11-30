# Episode viewer

A static page that plays recorded episodes (traces, schema `natureswarm.trace/1`). Plain HTML, CSS and JavaScript:
no build step, and nothing is loaded from the network.

```bash
natureswarm view                          # serves this folder on a free local port and opens the browser
natureswarm view a.json b.json            # your own trace, or two of the same world side by side
cd viewer && python -m http.server        # without the package; then open http://localhost:8000
```

Opened directly from disk (`index.html`), the page plays any trace chosen under *Open your own trace* (up to three
traces of the same world). Browsers do not let a page opened from disk read neighbouring files, so the list of
recorded episodes needs the local server.

## The page

- **The list** on the left groups the 17 recorded episodes; on a narrow screen it becomes a menu.
- **The player** shows one team, or two or three teams of the same world side by side, with the score of each team
  at the current frame and a legend. Controls: play and pause (space bar), the slider, speeds 0.5, 1 and 2, previous
  and next episode (`[` and `]`); the arrow keys step back and forward.
- **Under the player** the page says what the recording is: test bed, mission, team size, model, seed and the rule by
  which the seed was chosen; then the teams and their outcome, how the episode was recorded, and the events of the
  current frame.
- **The address** `#<episode>` opens a recorded episode, and `?trace=a.json&compare=b.json&autoplay=0` opens trace
  files served next to the page.

## Recorded episodes

A recording is never chosen for its result. A single episode recorded with this package's model-free policies uses
seed 0 (the rescue example uses seed 600, the first seed of the adaptive study). A comparison of teams, whether of
stored episodes of the paper or of recordings made with the model-free rule of each design, shows the seed whose
scores lie closest to each design's mean over the candidate seeds. The text under the player names the seed of every
recording and, for comparisons, the rule.

| Address | Episode | Teams | How it was recorded |
|---|---|---|---|
| `#rescue-128` | 128 drones: coordinator against NatureSwarm | 2 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#rescue-8` | 8 drones: a small team, where the coordinator keeps up | 2 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#rescue-512` | 512 drones: a frontier model's coordinator against NatureSwarm | 2 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#rescue-32-offline` | 32 drones: NatureSwarm with neighbour sharing, model-free | 1 | `natureswarm record rescue --design natureswarm-neighbour-fade10 --world simple --drones 32 --seed 600 -o viewer/traces/rescue_natureswarm_32.json` |
| `#bees-static` | Seven cavities, 24 scouts | 1 | `natureswarm record bees --seed 0 --agents 24 -o viewer/traces/bees.json` |
| `#bees-liars` | Lying scouts: coordinator against bee design | 2 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#forage-renew-pair` | New patches: coordinator against ant design | 2 | recorded in the research repository with the model-free rule of each design; the package's recorder does not cover this scene |
| `#compete-coordinator` | Two colonies: bee design against a coordinator | 1 | recorded in the research repository with the model-free rule of each design; the package's recorder does not cover this scene |
| `#ants-static` | Three paths, 24 ants | 1 | `natureswarm record ants --seed 0 --agents 24 -o viewer/traces/ants.json` |
| `#ants-shortcut-pair` | The new shortcut: ant design against coordinator | 2 | recorded in the research repository with the model-free rule of each design; the package's recorder does not cover this scene |
| `#birds-flock` | A flock migrates past hawks | 1 | `natureswarm record birds --seed 0 --agents 24 -o viewer/traces/birds.json` |
| `#birds-llm-f30` | Migration with hawks: coordinator, flock and solitary birds | 3 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#hard-ridge` | A ridge across the route: three designs | 3 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#hard-crosswind` | A crosswind toward the hawks: three designs | 3 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#hard-maze` | A path network with a blocked stretch | 2 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#hard-rival` | Two equally good cavities: does the swarm split? | 3 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |
| `#hard-risk` | A hunter on the rich flowers | 2 | a stored language-model episode of the paper, turned into a trace in the research repository; it cannot be recorded again without the model's replies |

Four episodes carry the command that records them again, and `tests/test_trace.py` checks the bundled rescue trace
against that recording. The others are stored episodes of the paper run by a language model, or recordings made with
the model-free rule of a design in the research repository. In a trace's `meta.source`, the path names the episode's
file in the records of the study (the data deposit named in the paper).

## Your own traces

```bash
natureswarm run rescue --design natureswarm-neighbour --world simple --drones 32 --seed 600 --trace nsw.json
natureswarm run natureenv --mission migrate-f30-hawks --design flock --trace birds.json
natureswarm record bees --seed 0 --agents 24 -o bees.json          # the same recorders, without printing a score
natureswarm record rescue --stored episode.json -o rescue.json     # an episode kept with run_rescue(..., keep_trace=True)
```

Traces are written for the district worlds of RescueEnv (any design; model-free or with a language model) and for
the nest-site, trail and migration missions of NatureEnv (the first designs; model-free or with `--model`). A rescue
episode recorded with the model-free policies keeps the exact state of every victim site. One run by a language
model keeps the drones' positions after every second time step and the number rescued after every step, so its trace
reconstructs which site each rescue belongs to by the rule of the mission (`meta.reconstruction` says how well that
fits). A design that has no model-free policy in district worlds (the coordinator among them) is played offline by
drawing among its valid options; its trace carries `meta.note` and is not a result.

## Export: GIF, MP4, PNG

```bash
natureswarm render nsw.json -o episode.gif
natureswarm render coord.json nsw.json -o pair.mp4 --titles "coordinator|NatureSwarm, neighbour sharing"
natureswarm render nsw.json -o still.png --at 0.5
```

`natureswarm render` draws the frames with the player in a headless Chromium (`tools/render.js`), so the file shows
what the page shows. It is optional and needs Node.js with the `playwright` package
(`npm install playwright && npx playwright install chromium`) and, for GIF and MP4, ffmpeg; without them the command
names what is missing. `tools/capture_ui.js` takes a screenshot of the page with an episode open.

## Files

| File | Content |
|---|---|
| `index.html`, `css/viewer.css`, `js/viewer.js` | the page |
| `js/natureswarm-player.js` | the canvas player: `NatureSwarmPlayer.mount(canvas, trace or [a, b(, c)], options)`, with `play`, `pause`, `toggle`, `seek(u)`, `render(seconds)`, `duration`, `time`, `speed` and `onframe`. Scenes: `bees`, `ants`, `birds`, `forage`, `maze`, `rescue` (chosen from `meta.scene`) |
| `js/trace-pack.js` | unpacks the compact form of large rescue traces (`docs/trace_schema.md`) |
| `traces/index.json` | the list of recorded episodes (schema `natureswarm.trace-index/2`): groups, and per episode its name, tags, text, trace files, player options and either the `command` that records it or its `source` |
| `traces/*.json` | 33 trace files |
| `tools/render.js`, `tools/capture_ui.js` | export and screenshot tools (Node.js) |

To add an episode, record a trace into `traces/` and add an entry to `traces/index.json`.
