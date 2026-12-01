// Precomputed grid fields over the H&E (serve.py --fields): /api/fields/<id> lists a slide's fields and where its
// grid lies in level-0 px; /api/fields/<id>/<name>.png is one field, one pixel per grid bin, transparent off tissue.
// Two kinds of field PNG:
// - legacy, a field without "encoding": drawn in colour already, its range shared by every slide it was computed for;
// - "encoding": "u16rg", the values themselves (scaling.js): the page colours them over percentiles of the cohort's
//   reference (/api/fieldref/<ref>, the layer's "ref") or of this slide, in the colour map chosen.

import { STOPS, colourise, decodeLayer, defaultCmap, percentilePair, scaleRange } from "/static/scaling.js";

const $ = (id) => document.getElementById(id);

function number(x) {
  const a = Math.abs(x);
  return a >= 100 ? x.toFixed(0) : a >= 1 ? x.toFixed(2) : x.toFixed(3);
}

// A value layer's PNG as RGBA bytes, exactly as written (no colour management, no premultiplied alpha).
async function readPixels(response) {
  const bitmap = await createImageBitmap(await response.blob(), {
    colorSpaceConversion: "none", premultiplyAlpha: "none",
  });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  return context.getImageData(0, 0, canvas.width, canvas.height);
}

// deps: viewer (OpenSeadragon), url(path) (adds the page's tissue), cellsCanvas() (the points overlay's canvas),
// onChange(state) (called with getState() whenever the field shown or its scaling changes, for the page's address).
export function setupFields({ viewer, url, cellsCanvas, onChange = () => {} }) {
  const box = $("fields");
  const select = $("field-name");
  let slide = null;
  let meta = null;
  let item = null; // the shown field's TiledImage
  let itemUrl = null; // the object URL a coloured value layer was handed to OpenSeadragon by, kept while it shows
  let width = 1; // the slide's level-0 width: OpenSeadragon's viewport unit
  let shown = 0; // counts the layers asked for; an answer to an older request is dropped
  let layer = null; // the value layer shown: {spec, values, width, ref}
  let percentiles = [2, 98]; // the last valid pair of the percentile inputs
  let cmapOf = null; // the field whose default colour map the menu holds; a choice made then stays across slides
  const refs = new Map(); // ref key -> promise of its sidecar (200), or of null (404: the server has none)
  let wanted = null; // a field asked for by setState before the slide's fields were listed: shown once they are

  // The field shown (or asked for) and its scaling, as the page's address holds them.
  function getState() {
    return {
      layer: wanted ?? (select.value || null), scale: $("field-mode").value, from: percentiles[0], to: percentiles[1],
      cells: $("field-cells").checked ? null : 0, // in the address only when the cells are hidden
    };
  }
  const changed = () => onChange(getState());

  // A layer's cohort reference, or null without one. Only a 200 or a 404 is kept; a failed fetch or another status
  // gives null now and is asked again the next time.
  function ref(key) {
    if (!refs.has(key)) {
      const answer = fetch(url(`/api/fieldref/${encodeURIComponent(key)}`)).then((response) => {
        if (response.ok) return response.json();
        if (response.status === 404) return null;
        throw new Error(`status ${response.status}`);
      });
      refs.set(key, answer);
      answer.catch(() => {
        if (refs.get(key) === answer) refs.delete(key);
      });
    }
    return refs.get(key).catch(() => null);
  }

  // The note's text when a field could not be shown, if it is still the one asked for.
  function failed(label, request) {
    return (error) => {
      if (request === shown) $("field-note").textContent = `${label}: could not be shown (${error?.message ?? error}).`;
    };
  }

  function ends(stops, lo, hi) {
    $("field-bar").style.background = `linear-gradient(to right, ${stops.join(", ")})`;
    $("field-lo").textContent = number(lo);
    $("field-hi").textContent = number(hi);
  }

  function remove() {
    if (item) viewer.world.removeItem(item);
    if (itemUrl) URL.revokeObjectURL(itemUrl);
    item = null;
    itemUrl = null;
  }

  // Put an image on the field's grid; it replaces the shown one once loaded, unless a later request came first.
  function place(name, label, imageUrl, request, objectUrl = null) {
    const spot = meta.layers?.[name] ?? meta; // a field on a grid of its own names it in "layers"
    viewer.addSimpleImage({
      url: imageUrl,
      x: spot.origin_px[0] / width,
      y: spot.origin_px[1] / width,
      width: (spot.shape[1] * spot.bin_px) / width,
      opacity: Number($("field-alpha").value),
      success: (event) => {
        if (request !== shown) {
          viewer.world.removeItem(event.item);
          if (objectUrl) URL.revokeObjectURL(objectUrl);
        } else {
          remove();
          item = event.item;
          itemUrl = objectUrl;
        }
      },
      error: (event) => {
        if (objectUrl) URL.revokeObjectURL(objectUrl);
        failed(label, request)(new Error(event?.message ?? "the image did not load"));
      },
    });
  }

  // Colour the value layer by the scaling controls and show it.
  function paint() {
    changed();
    if (!layer) return;
    const request = ++shown;
    paintLayer(layer, request).catch(failed(layer.spec.label, request));
  }

  async function paintLayer(shownLayer, request) {
    const { spec, values, ref: reference } = shownLayer;
    const mode = $("field-mode").value;
    const [from, to] = percentiles;
    const cmap = $("field-cmap").value;
    const [lo, hi] = scaleRange(values, mode, reference?.percentiles, from, to, Boolean(spec.diverging));
    ends(STOPS[cmap], lo, hi);
    const of = mode === "cohort" ? reference.label : "this slide";
    $("field-note").textContent = `${spec.label}; colours span percentiles ${from}–${to} of ${of}`
      + (spec.diverging ? ", widened to be even about 0" : "")
      + (reference ? `. Fold reference: ${spec.ref} (${reference.n_slides} slides).`
        : `. No cohort reference (${spec.ref ?? "none named"}) on the server.`);
    const canvas = new OffscreenCanvas(shownLayer.width, values.length / shownLayer.width);
    canvas.getContext("2d").putImageData(colourise(values, lo, hi, STOPS[cmap], shownLayer.width), 0, 0);
    const blob = await canvas.convertToBlob({ type: "image/png" });
    if (request !== shown) return;
    const objectUrl = URL.createObjectURL(blob);
    place(spec.name, spec.label, objectUrl, request, objectUrl);
  }

  async function showValues(spec, id, request) {
    const [response, reference] = await Promise.all([
      fetch(url(`/api/fields/${encodeURIComponent(id)}/${spec.name}.png`)),
      spec.ref ? ref(spec.ref) : null,
    ]);
    if (request !== shown) return;
    if (!response.ok) {
      $("field-note").textContent = `${spec.label}: the server has no image of it (${response.status}).`;
      return;
    }
    const pixels = await readPixels(response);
    if (request !== shown) return;
    if (cmapOf !== spec.name) {
      $("field-cmap").value = defaultCmap(spec);
      cmapOf = spec.name;
    }
    const cohort = $("field-mode").querySelector('option[value="cohort"]');
    cohort.disabled = !reference;
    if (!reference && $("field-mode").value !== "slide") {
      $("field-mode").value = "slide";
      changed();
    }
    layer = { spec, values: decodeLayer(pixels, spec.lo, spec.hi), width: pixels.width, ref: reference };
    $("field-scale").hidden = false;
    paint();
  }

  function show() {
    changed();
    const request = ++shown;
    remove();
    layer = null;
    $("field-scale").hidden = true;
    const name = select.value;
    const spec = meta?.fields.find((f) => f.name === name);
    $("field-legend").hidden = !spec;
    if (!spec) return;
    if (spec.encoding === "u16rg") {
      $("field-note").textContent = `${spec.label}: loading…`;
      showValues(spec, slide, request).catch(failed(spec.label, request));
      return;
    }
    if (spec.encoding) {
      $("field-note").textContent = `${spec.label}: encoding ${spec.encoding} is not one this page reads.`;
      return;
    }
    ends(STOPS[spec.cmap] ?? STOPS.viridis, spec.lo, spec.hi);
    $("field-note").textContent = `${spec.label}; the colours span the same range on every development slide, `
      + "values beyond it take the end colours.";
    place(name, spec.label, url(`/api/fields/${encodeURIComponent(slide)}/${name}.png`), request);
  }

  select.addEventListener("change", () => {
    wanted = null; // a choice made here replaces one the address asked for
    show();
  });
  $("field-mode").addEventListener("change", paint);
  $("field-cmap").addEventListener("change", paint);
  for (const input of [$("field-from"), $("field-to")]) {
    input.addEventListener("change", () => {
      const pair = percentilePair($("field-from").value, $("field-to").value);
      if (pair) percentiles = pair;
      [$("field-from").value, $("field-to").value] = percentiles; // an invalid pair goes back to the last valid one
      if (pair) paint();
    });
  }
  $("field-alpha").addEventListener("input", () => item?.setOpacity(Number($("field-alpha").value)));
  // Show or hide the cells as the checkbox says; again once a slide opens, since the cells' canvas is made then.
  function applyCells() {
    const canvas = cellsCanvas();
    if (canvas) canvas.style.visibility = $("field-cells").checked ? "visible" : "hidden";
  }
  $("field-cells").addEventListener("change", () => {
    applyCells();
    changed();
  });

  // Set the field and its scaling (any of them; one left out stays): {layer: name or null, scale: "cohort" | "slide",
  // from, to: percentiles}. A field the open slide does not list (or not yet) is shown once a slide that has it opens.
  function setState({ layer: name, scale, from, to, cells } = {}) {
    if (scale === "cohort" || scale === "slide") $("field-mode").value = scale;
    if (cells !== undefined && cells !== null) {
      $("field-cells").checked = String(cells) !== "0";
      applyCells();
    }
    if (from !== undefined && to !== undefined) {
      const pair = percentilePair(from, to);
      if (pair) percentiles = pair;
      [$("field-from").value, $("field-to").value] = percentiles;
    }
    if (name !== undefined) {
      if (meta && (name === null || meta.fields.some((f) => f.name === name))) {
        wanted = null;
        select.value = name ?? "";
        show();
        return;
      }
      wanted = name;
    }
    paint(); // repaints the value layer shown, if any, and reports the state
  }

  return {
    getState,
    setState,
    // Called once a slide is open (its world holds only the H&E): list its fields and show the one chosen before.
    async load(id, info) {
      slide = id;
      applyCells();
      shown++; // a field still loading belongs to the slide before
      if (itemUrl) URL.revokeObjectURL(itemUrl);
      item = null; // opening the slide cleared the world
      itemUrl = null;
      layer = null;
      width = info.width;
      meta = null;
      const keep = wanted ?? select.value;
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
      if (select.value) wanted = null; // a field asked for stays wanted until a slide lists it
      $("field-params").textContent = meta.params.sigma_um
        ? `${meta.params.bin_um} µm bins, Gaussian σ ${meta.params.sigma_um} µm, k ${meta.params.k} nearest for the excesses`
        : `${meta.params.bin_um} µm tiles, unsmoothed (the Phase 1 field: 50 µm bins, σ 100 µm)`;
      box.hidden = false;
      show();
    },
  };
}
