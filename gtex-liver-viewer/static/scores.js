// Per-slide model scores (serve.py --scores, /api/scores): a model chooser, the slide list's predicted stage and
// error (pred − stage) with sorting by them, filters on the true stage, the fold in repeat 0, the predicted stage,
// the error and the disagreement of two models, and the open slide's table of every model's pred_mean. Without
// --scores the server answers 404 and the page shows none of it.

const $ = (id) => document.getElementById(id);

// Address parameter -> control id, for the page's address (app.js).
export const SCORE_PARAMS = {
  model: "score-model", stage: "score-stage", fold: "score-fold", pmin: "score-pmin", pmax: "score-pmax",
  emin: "score-emin", emax: "score-emax", da: "score-da", db: "score-db", dmin: "score-dmin", sort: "score-sort",
};

const keyOf = (m) => `${m.variant}/${m.run}/${m.model}`;
const labelOf = (m) => `${m.model} · ${m.variant} · ${m.run}`;
const signed = (x) => `${x >= 0 ? "+" : "−"}${Math.abs(x).toFixed(2)}`;

function bound(id) {
  const text = $(id).value.trim();
  return text === "" || !Number.isFinite(Number(text)) ? null : Number(text);
}

// deps: url(path) (adds the page's tissue), onChange() (a score control changed). Null when the server has no scores.
export async function setupScores({ url, onChange }) {
  let response;
  try {
    response = await fetch(url("/api/scores"));
  } catch {
    return null;
  }
  if (!response.ok) return null;
  const { models, rows } = await response.json();
  const values = (field) => [...new Set(Object.values(rows).map((r) => r[field]).filter((v) => v !== null))]
    .sort((a, b) => a - b);
  const modelOptions = (none) => [new Option(none, ""), ...models.map((m) => new Option(labelOf(m), keyOf(m)))];
  $("score-model").replaceChildren(...modelOptions("none"));
  $("score-da").replaceChildren(...modelOptions("model A"));
  $("score-db").replaceChildren(...modelOptions("model B"));
  $("score-stage").replaceChildren(new Option("all", ""), ...values("stage").map((v) => new Option(String(v), String(v))));
  $("score-fold").replaceChildren(new Option("all", ""), ...values("fold_r0").map((v) => new Option(String(v), String(v))));
  for (const id of Object.values(SCORE_PARAMS)) $(id).addEventListener("change", onChange);
  $("scores").hidden = false;
  $("score-note").textContent = `${models.length} models, ${Object.keys(rows).length} of the shown slides scored. `
    + "The list's \"mean\" is the prediction averaged over three repeats, each slide predicted by the fold model "
    + "that held it out; \"export model\" in a slide's group is the one model whose maps are shown.";

  // The chosen model's pred and error on a slide, or null.
  function scored(id) {
    const key = $("score-model").value;
    const row = rows[id];
    const pred = key && row ? row[key] : null;
    return pred === null || pred === undefined ? null : { pred, error: pred - row.stage };
  }

  // Whether a slide passes the filters; a slide without scores passes only when no filter is set.
  function passes(id) {
    const stage = $("score-stage").value;
    const fold = $("score-fold").value;
    const key = $("score-model").value;
    const [pmin, pmax, emin, emax, dmin] = ["score-pmin", "score-pmax", "score-emin", "score-emax", "score-dmin"].map(bound);
    const [a, b] = [$("score-da").value, $("score-db").value];
    const byModel = key && [pmin, pmax, emin, emax].some((x) => x !== null);
    const byPair = a && b && dmin !== null;
    if (stage === "" && fold === "" && !byModel && !byPair) return true;
    const row = rows[id];
    if (!row) return false;
    if (stage !== "" && row.stage !== Number(stage)) return false;
    if (fold !== "" && row.fold_r0 !== Number(fold)) return false;
    if (byModel) {
      const s = scored(id);
      if (!s) return false;
      if ((pmin !== null && s.pred < pmin) || (pmax !== null && s.pred > pmax)) return false;
      if ((emin !== null && s.error < emin) || (emax !== null && s.error > emax)) return false;
    }
    if (byPair) {
      const [pa, pb] = [row[a], row[b]];
      if (pa === null || pa === undefined || pb === null || pb === undefined || Math.abs(pa - pb) < dmin) return false;
    }
    return true;
  }

  // The slides in the chosen order (unchanged without a model or under "list order"); unscored slides go last.
  function sort(slides) {
    const how = $("score-sort").value;
    if (!how || !$("score-model").value) return slides;
    const value = (s) => {
      const x = scored(s.slide_id);
      if (!x) return null;
      return { "pred-asc": x.pred, "pred-desc": -x.pred, "err-asc": x.error, "err-desc": -x.error,
        "abs-desc": -Math.abs(x.error) }[how];
    };
    return slides.map((s) => [s, value(s)])
      .sort(([, x], [, y]) => (x === null) - (y === null) || (x ?? 0) - (y ?? 0))
      .map(([s]) => s);
  }

  return {
    passes,
    sort,
    sorted: () => Boolean($("score-sort").value && $("score-model").value),
    // The list's columns for a slide: the chosen model's predicted stage and error, or "" without a model.
    label(id) {
      if (!$("score-model").value) return "";
      const s = scored(id);
      return s ? `mean ${s.pred.toFixed(2)} (${signed(s.error)}) · ` : "mean – · ";
    },
    // The open slide's table of every model's pred_mean against its true stage.
    renderTable(id) {
      const row = rows[id];
      $("score-table").hidden = !row;
      if (!row) return;
      $("score-truth").textContent = `stage ${row.stage} · fold ${row.fold_r0 ?? "–"} in repeat 0`;
      const chosen = $("score-model").value;
      $("score-rows").replaceChildren(...models.map((m) => {
        const pred = row[keyOf(m)];
        const tr = document.createElement("tr");
        if (keyOf(m) === chosen) tr.className = "chosen";
        const have = pred !== null && pred !== undefined;
        for (const text of [labelOf(m), have ? pred.toFixed(2) : "–", have ? signed(pred - row.stage) : "–"]) {
          const td = document.createElement("td");
          td.textContent = text;
          tr.append(td);
        }
        return tr;
      }));
    },
    // The controls' values by address parameter (SCORE_PARAMS), "" for one not set.
    getState() {
      return Object.fromEntries(Object.entries(SCORE_PARAMS).map(([param, id]) => [param, $(id).value]));
    },
    // Set the controls from address parameters; a select's value it does not offer is left as it is.
    setState(params) {
      for (const [param, id] of Object.entries(SCORE_PARAMS)) {
        const value = params.get(param);
        if (value === null) continue;
        const control = $(id);
        if (control.tagName === "SELECT" && ![...control.options].some((o) => o.value === value)) continue;
        control.value = value;
      }
    },
  };
}
