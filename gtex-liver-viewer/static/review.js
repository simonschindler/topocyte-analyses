// The review form (serve.py --review): one slide at a time, its answers saved to the server, which keeps every save
// in a log and rebuilds a reviewed copy of the cohort table. Shown only when the page's address carries the token
// that the server printed at the start.

const TOKEN = new URLSearchParams(window.location.search).get("review_token");

// What each field asks and how its choices read; the server's CHOICES are the allowed values.
const FIELDS = {
  fibrosis_stage_reviewed: { label: "Fibrosis stage", names: { 0: "0", 1: "1", 2: "2", 3: "3", 4: "4" } },
  architecture_reviewed: {
    label: "Architecture",
    names: { nodular: "nodular", non_nodular_fibrosis: "non-nodular fibrosis", none: "none", unclear: "unclear" },
  },
  complete_nodule_in_piece: { label: "Complete nodule inside a piece", names: { yes: "yes", no: "no", na: "n/a" } },
  include_primary: { label: "Include in primary analysis", names: { yes: "yes", no: "no" } },
  review_basis: { label: "Based on", names: { slide: "slide", note_only: "note only" } },
};
const TEXTS = { exclude_reason: "Exclude reason", review_comment: "Comment", reviewer: "Reviewer" };
const DEFAULTS = { review_basis: "slide" };

function storedReviewer() {
  try { return localStorage.getItem("review-reviewer") || ""; } catch { return ""; }
}
function storeReviewer(name) {
  try { localStorage.setItem("review-reviewer", name); } catch { /* private window: typed again next time */ }
}

function el(tag, props = {}, children = []) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// deps: slides() (the page's slide rows, in list order), select(id) (open a slide), onSaved(id) (redraw its label).
export async function setupReview(deps) {
  if (!TOKEN) return null;
  const url = (path) => `${path}?token=${encodeURIComponent(TOKEN)}`;
  const response = await fetch(url("/api/review"));
  const body = await response.json();
  if (!response.ok) throw new Error(`review form: ${body.error || response.status}`);
  const answers = body.answers;
  const box = document.getElementById("review");
  let current = null;
  let dirty = false;

  // A radio group's value cannot be set to none (the setter only checks a match), so each radio is set.
  const setChoice = (field, value) => {
    for (const radio of form.querySelectorAll(`input[name="${field}"]`)) radio.checked = radio.value === value;
  };
  const status = el("span", { className: "review-status" });
  const progress = el("span", { className: "review-progress" });
  const form = el("form", { className: "review-form", noValidate: true });
  for (const [field, spec] of Object.entries(FIELDS)) {
    const allowed = body.choices[field];
    const group = el("fieldset", {}, [el("legend", { textContent: spec.label })]);
    for (const value of allowed) {
      group.append(el("label", {}, [
        el("input", { type: "radio", name: field, value }), spec.names[value] ?? value,
      ]));
    }
    const clear = el("button", { type: "button", className: "review-clear", textContent: "clear", title: "leave undecided" });
    clear.addEventListener("click", () => { setChoice(field, ""); markDirty(); });
    group.append(clear);
    form.append(group);
  }
  for (const [field, label] of Object.entries(TEXTS)) {
    const input = field === "review_comment"
      ? el("textarea", { name: field, rows: 3 })
      : el("input", { type: "text", name: field });
    form.append(el("label", { className: "review-text" }, [label, input]));
  }
  const prev = el("button", { type: "button", textContent: "← Previous" });
  const save = el("button", { type: "button", textContent: "Save" });
  const next = el("button", { type: "submit", className: "primary", textContent: "Save & next →", title: "Ctrl+Enter" });
  const todo = el("button", { type: "button", textContent: "Next unanswered" });
  form.append(el("div", { className: "review-buttons" }, [prev, save, next, todo]));
  box.replaceChildren(
    el("div", { className: "head" }, [el("span", { textContent: "Review" }), progress]),
    form,
    status,
    el("div", { className: "review-where", textContent: `Saved to ${body.reviewed_copy}` }),
  );
  box.hidden = false;

  const ids = () => deps.slides().map((s) => s.slide_id);
  const answered = (id) => Boolean(answers[id]);
  function showProgress() {
    const list = ids();
    progress.textContent = `${list.filter(answered).length} of ${list.length} answered`;
  }
  function markDirty() {
    dirty = true;
    status.textContent = "Unsaved changes";
    status.className = "review-status unsaved";
  }
  form.addEventListener("input", markDirty);
  form.addEventListener("change", markDirty);

  function fill(id) {
    const saved = answers[id] || {};
    for (const field of Object.keys(FIELDS)) setChoice(field, saved[field] ?? DEFAULTS[field] ?? "");
    for (const field of Object.keys(TEXTS)) form.elements[field].value = saved[field] ?? "";
    if (!form.elements.reviewer.value) form.elements.reviewer.value = storedReviewer();
    dirty = false;
    status.className = "review-status";
    status.textContent = saved.saved_at ? `Saved ${saved.saved_at.replace("T", " ")}` : "Not answered yet";
  }

  function answer() {
    const out = {};
    for (const field of [...Object.keys(FIELDS), ...Object.keys(TEXTS)]) out[field] = form.elements[field].value.trim();
    return out;
  }

  async function saveCurrent() {
    if (!current) return false;
    const id = current;
    const values = answer();
    if (values.reviewer) storeReviewer(values.reviewer);
    status.textContent = "Saving…";
    const response = await fetch(url(`/api/review/${encodeURIComponent(id)}`), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(values),
    });
    const saved = await response.json().catch(() => ({}));
    if (!response.ok) {
      status.textContent = `Not saved: ${saved.error || response.status}`;
      status.className = "review-status unsaved";
      return false;
    }
    answers[id] = saved;
    if (current === id) {
      dirty = false;
      status.className = "review-status";
      status.textContent = `Saved ${saved.saved_at.replace("T", " ")}`;
    }
    deps.onSaved(id);
    showProgress();
    return true;
  }

  function step(offset) {
    const list = ids();
    const i = list.indexOf(current);
    const target = list[i + offset];
    if (target) deps.select(target);
  }

  prev.addEventListener("click", () => step(-1));
  save.addEventListener("click", () => saveCurrent());
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (await saveCurrent()) step(1);
  });
  todo.addEventListener("click", () => {
    const list = ids();
    const start = list.indexOf(current);
    const target = [...list.slice(start + 1), ...list.slice(0, start)].find((id) => !answered(id));
    if (target) deps.select(target);
    else status.textContent = "Every slide is answered.";
  });
  form.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      form.requestSubmit();
    }
  });
  window.addEventListener("beforeunload", (event) => {
    if (dirty) event.preventDefault();
  });
  showProgress();

  return {
    answered,
    firstUnanswered: () => ids().find((id) => !answered(id)),
    // Called whenever the page opens a slide; unsaved answers of the slide left are saved first, so none are lost.
    async show(id) {
      if (current && current !== id && dirty) await saveCurrent();
      current = id;
      fill(id);
    },
  };
}
