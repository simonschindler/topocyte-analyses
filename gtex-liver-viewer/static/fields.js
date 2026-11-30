// Precomputed grid fields over the H&E (serve.py --fields): /api/fields/<id> lists a slide's fields and where its
// grid lies in level-0 px; /api/fields/<id>/<name>.png is one field, one pixel per grid bin, transparent off tissue.
// Each field's colour range is shared by every slide it was computed for, so slides compare by colour.

// A few stops of each colour map the PNGs were drawn with (matplotlib), for the legend's gradient.
const STOPS = {
  magma: ["#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"],
  viridis: ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
  RdBu_r: ["#053061", "#4393c3", "#f7f7f7", "#d6604d", "#67001f"],
};

const $ = (id) => document.getElementById(id);

function number(x) {
  const a = Math.abs(x);
  return a >= 100 ? x.toFixed(0) : a >= 1 ? x.toFixed(2) : x.toFixed(3);
}

// deps: viewer (OpenSeadragon), url(path) (adds the page's tissue), cellsCanvas() (the points overlay's canvas).
export function setupFields({ viewer, url, cellsCanvas }) {
  const box = $("fields");
  const select = $("field-name");
  let slide = null;
  let meta = null;
  let item = null; // the shown field's TiledImage
  let width = 1; // the slide's level-0 width: OpenSeadragon's viewport unit

  function legend(spec) {
    const bar = $("field-bar");
    bar.style.background = `linear-gradient(to right, ${(STOPS[spec.cmap] ?? STOPS.viridis).join(", ")})`;
    $("field-lo").textContent = number(spec.lo);
    $("field-hi").textContent = number(spec.hi);
    $("field-note").textContent = `${spec.label}; the colours span the same range on every development slide, `
      + "values beyond it take the end colours.";
  }

  function remove() {
    if (item) viewer.world.removeItem(item);
    item = null;
  }

  function show() {
    remove();
    const name = select.value;
    const spec = meta?.fields.find((f) => f.name === name);
    $("field-legend").hidden = !spec;
    if (!spec) return;
    legend(spec);
    const id = slide;
    const place = meta.layers?.[name] ?? meta; // a field on a grid of its own names it in "layers"
    viewer.addSimpleImage({
      url: url(`/api/fields/${encodeURIComponent(id)}/${name}.png`),
      x: place.origin_px[0] / width,
      y: place.origin_px[1] / width,
      width: (place.shape[1] * place.bin_px) / width,
      opacity: Number($("field-alpha").value),
      success: (event) => {
        if (slide !== id || select.value !== name) viewer.world.removeItem(event.item); // a later choice won
        else { remove(); item = event.item; }
      },
    });
  }

  select.addEventListener("change", show);
  $("field-alpha").addEventListener("input", () => item?.setOpacity(Number($("field-alpha").value)));
  $("field-cells").addEventListener("change", () => {
    const canvas = cellsCanvas();
    if (canvas) canvas.style.visibility = $("field-cells").checked ? "visible" : "hidden";
  });

  return {
    // Called once a slide is open (its world holds only the H&E): list its fields and show the one chosen before.
    async load(id, info) {
      slide = id;
      item = null; // opening the slide cleared the world
      width = info.width;
      meta = null;
      const keep = select.value;
      const response = await fetch(url(`/api/fields/${encodeURIComponent(id)}`));
      if (slide !== id) return;
      if (!response.ok) {
        box.hidden = true;
        return;
      }
      meta = await response.json();
      if (slide !== id) return;
      select.replaceChildren(new Option("none", ""), ...meta.fields.map((f) => new Option(f.label, f.name)));
      select.value = meta.fields.some((f) => f.name === keep) ? keep : "";
      $("field-params").textContent = meta.params.sigma_um
        ? `${meta.params.bin_um} µm bins, Gaussian σ ${meta.params.sigma_um} µm, k ${meta.params.k} nearest for the excesses`
        : `${meta.params.bin_um} µm tiles, unsmoothed (the Phase 1 field: 50 µm bins, σ 100 µm)`;
      box.hidden = false;
      show();
    },
  };
}
