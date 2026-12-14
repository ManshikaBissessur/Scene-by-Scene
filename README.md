# Scene-by-Scene project page

Source of the project page at https://manshikabissessur.github.io/Scene-by-Scene/,
served by GitHub Pages from this `gh-pages` branch. The dataset itself is on `main`.

Plain HTML/CSS/JS, no build step. To preview locally:

```bash
python3 -m http.server 8765   # then open http://localhost:8765/
```

- `index.html`: overview page
- `examples.html`: all video examples
- `static/data/scene_examples.json`: boundaries, shots and sluglines for each clip
- `static/videos/`: short film excerpts for research illustration only; the films remain
  the property of their copyright holders

Page layout adapted from the [Nerfies](https://github.com/nerfies/nerfies.github.io)
project page (CC BY-SA 4.0).
