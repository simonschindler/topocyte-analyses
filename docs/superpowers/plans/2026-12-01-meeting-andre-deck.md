# Meeting Deck for André Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deck of about 12 slides on the LBI template from the
agenda for the meeting with André.

**Architecture:**
- One hand-written reveal.js HTML file in `meetings/`, next to a vendored,
  shared copy of the LBI template's runtime.
- The figures are copied into an assets folder.
- The video and the reports stay where they are, behind absolute `file://`
  links.
- The live viewers are background iframes that fill their slides.

**Tech Stack:**
- reveal.js 5 (template `pub/templates/reveal.js` at 6488f512), with the
  `white_lbi.css` theme and the notes and zoom plugins
- Python 3, standard library only, for the checker

**Spec:** `docs/superpowers/specs/2026-12-01-meeting-andre-deck-design.md`

## Global Constraints

Paths and display:
- Deck: `meetings/20261206_meeting_andre.html`. Assets:
  `meetings/20261206_meeting_andre/`. Runtime: `meetings/reveal.js/`.
- Slides are 1920×1080 with margin 0.04, as in
  `tissuegeometry/public/20260715_rendeiro_lab_meeting.html`.

Content:
- At most one takeaway line per slide.
- Numbers only from the reports or tutorial 04.
- No external resource URLs: images, video and iframes are local files or
  `http://127.0.0.1`. Plain links (`<a href>`) may point anywhere.
- The viewer URLs are byte-for-byte the agenda's:
  - `http://127.0.0.1:8767/?slide=GTEX-1C6VS-1726`
  - `http://127.0.0.1:8767/?slide=GTEX-1PWST-1326&layer=stromal_immune_frac&scale=cohort&from=2&to=98&cells=0`
  - `http://127.0.0.1:8766/?slide=GTEX-1H2FU-2126&layer=fm_gflh1_filt_0&scale=cohort&from=2&to=98&cells=0`
  - `http://127.0.0.1:8766/?slide=GTEX-13FHO-1126&layer=comp_filt_0&scale=slide&from=2&to=98&cells=0`

Files and git:
- Video: `file:///Users/simon/rep/lbi/reindero/tissuegeometry/public/videos/alpha-filtration_GTEX-1192X-1026.mp4`
- Reports: `file:///Users/simon/rep/lbi/reindero/topocyte-analyses/delaunay-density-slices/report.html`
  and `file:///Users/simon/rep/lbi/reindero/topocyte-analyses/gtex-liver-topo-gnn/report_phase1.html`.
  Their headings carry no `id`, so the links go to the top of each report and
  the slide says which section to look at.
- Nothing is committed. Simon commits.

## Review Focus

1. **The tunnel or the remote viewer is down.** The viewer slide still shows
   its title and its "open in tab ↗" link, because both sit in the slide
   content and not in the iframe. Task 3 checks this.
2. **After clicking into a viewer, arrow keys go to the iframe.** Clicking the
   slide's title chip gives the keys back to reveal.js. Task 4 checks this in
   the browser.
3. **A 16:10 laptop screen (1440×900).** The slides letterbox and nothing is
   clipped. Task 4 checks every slide's height at that size.
4. **Autoplay of a video with sound is blocked.** The video plays because it is
   `muted` and has `data-autoplay`. Task 3 checks this.
5. **The deck is served over http instead of opened from disk.** The `file://`
   links fail. The title slide's speaker note says "open from disk", and the
   final report says so too. There is no test for this, by design.

---

### Task 1: Vendored runtime and git visibility

**Files:**
- Create, copied from the template worktree:
  - `meetings/reveal.js/dist/{reset.css,reveal.css,reveal.js}`
  - `meetings/reveal.js/dist/theme/white_lbi.css`
  - `meetings/reveal.js/dist/theme/fonts/source-sans-pro/{source-sans-pro.css,*.woff,LICENSE}`.
    Browsers use only the last `src` descriptor, and they pick woff from it.
  - `meetings/reveal.js/dist/theme/images/lbi_w_text.svg`
  - `meetings/reveal.js/plugin/notes/notes.js`
  - `meetings/reveal.js/plugin/zoom/zoom.js`
- Modify: `.gitignore`, right after the viewer exception (line 7). Add:
  `# ...and the meeting decks, which are written by hand.` and then
  `!meetings/*.html`.

**Interfaces:**
- Produces: the runtime paths above. Task 3 links them as `reveal.js/...`
  relative to `meetings/`.

- [ ] **Step 1: Check that git cannot see the deck yet.** Run
  `git check-ignore -v meetings/20261206_meeting_andre.html`. Expected:
  prints `.gitignore:5:*.html`, exit 0.
- [ ] **Step 2: Copy the runtime and add the exception.**
- [ ] **Step 3: Check that git sees decks and nothing else.** Run
  `git check-ignore -v meetings/20261206_meeting_andre.html`; expected: exit
  1. Run `git check-ignore -v delaunay-density-slices/report.html`; expected:
  exit 0.

### Task 2: Assets

**Files:**
- Create in `meetings/20261206_meeting_andre/`:
  - `metavir.webp`: the chat image
    `/private/tmp/claude-502/-Users-simon-rep-lbi-reindero-topocyte--claude-worktrees-admiring-morse-585fbc/7c6fc1a2-7a92-4827-bcef-019692403ecd/images/1.webp`
  - `fpca_scores.png`, `confusion_matrix.png` and `log_odds_by_scale.png`:
    from `topocyte/docs/tutorials/04-ph-of-liver-wsis_files/04-ph-of-liver-wsis_{57,58,67}_0.png`
    in the main checkout. Main and the live site match by sha1 prefix:
    `351828129c1c`, `f46bc08a8062`, `db78bdec77bc`.
  - `density_slices_accuracy.png`: decoded from the base64 `<img>` in
    `delaunay-density-slices/report.html` whose alt starts with "Held-out
    accuracy against slice index" (section 5).

**Interfaces:**
- Produces: the five file names above, used by Task 3.

- [ ] **Step 1: Copy the four files and decode the fifth.**
- [ ] **Step 2: Verify.** Check the sha1 prefixes of the three PNGs against
  the values above. Check that `file` reports PNG or WebP for all five.

### Task 3: Deck

**Files:**
- Create: `meetings/20261206_meeting_andre.html`
- Test: `check_deck.py` in the scratchpad, not in the repository

**Interfaces:**
- Consumes: the paths from Task 1 and the file names from Task 2.

**Page structure:**
- The `<head>` follows the July deck: favicon omitted, reset, reveal and
  `white_lbi.css`.
- The style block keeps only these rules from the July deck: the type scale,
  `.two-col`, `.result-box`, `figure`, `figcaption`, and the white lightbox.
- It adds one rule, `.viewer-chip`: a translucent white box, top left, with
  `pointer-events:auto`, holding the slide's `h2` and the "open in tab ↗"
  link. reveal.css already sets `pointer-events:none` on
  `section[data-background-interactive]`, so the iframe underneath takes the
  input.
- The LBI logo is in the bottom left, as in the July deck.
- Reveal settings:
  - `width:1920, height:1080, margin:0.04`
  - `hash:true, controls:true, progress:true, slideNumber:'c/t'`
  - `transition:'slide'`
  - `plugins:[RevealNotes, RevealZoom]`

**Slides**, in this order, using the spec table:
- **0.** Title "TDA for liver fibrosis", a subtitle line, and a list of the
  seven agenda points, tidied. Speaker note: "Open from disk (file://);
  viewers need the 8766/8767 tunnels."
- **1a.** `metavir.webp`. Caption: "METAVIR staging, from
  researchgate.net/publication/23655076 (fig. 4)". Takeaway: F1 portal
  fibrosis → F2 few septa → F3 many septa → F4 septa close into rings
  around nodules.
- **1b.** The video, with `data-src` set to the video URL from Global
  Constraints and `controls muted loop playsinline data-autoplay`. Caption:
  "Alpha filtration of GTEX-1192X-1026 (cirrhosis)".
- **2.** `fpca_scores.png` and `confusion_matrix.png` side by side. The
  takeaway quotes the accuracy and the cohort size from tutorial 04's text
  next to cell 58.
- **3.** `log_odds_by_scale.png`. The takeaway comes from tutorial 04's text
  at cell 67.
- **4, 6a, 7a, 7b.** These are viewer slides:
  - `<section class="viewer" data-background-iframe="<URL>" data-background-interactive>`
    containing the `.viewer-chip`
  - the chip's link is `<a href="<URL>" target="_blank">`
  - the URL is the same in both places
- **5.** `density_slices_accuracy.png`, a link to the density report with
  "(section 5)", and this takeaway from the verdict: "None of the 36
  (slice, model) combinations beats both slice 0 and its own density-only
  control."
- **6b.** The phase-1 report has no result figure; all its images are in the
  contact sheet. The slide therefore shows numbers from the verdict, in a
  three-row `.result-box`:
  - H1 persistence per mm²: AUROC 0.81 (95% CI 0.70–0.91)
  - composition vector: 0.98
  - added to composition and clustering: −0.002 (LR p = 0.99)

  The takeaway is the report's reading: "ring persistence measures how much
  stroma, infiltrate or scar signal a slide has, not an arrangement". The
  report is linked.
- **7.** Three bullets: cell composition vectors, foundation-model embeddings,
  potentially other data modalities. A small footnote names the methods:
  GFL is Graph Filtration Learning (Hofer et al., ICML 2020) and TOGL is
  Topological Graph Neural Networks (Horn et al., ICLR 2022).

- [ ] **Step 1: Write `check_deck.py <deck>` and run it.** Its assertions:
  - there are exactly 12 top-level `<section>`s
  - every `src`, `data-src`, `poster` and `data-background-iframe` value is
    either a relative path to an existing file under `meetings/`, a `file://`
    path that exists, or an `http://127.0.0.1:` URL
  - the set of `data-background-iframe` values equals the four agenda viewer
    URLs, and each viewer section has an `<a href>` equal to its own iframe
    URL
  - the `<video>` has `muted` and `data-autoplay`

  Expected on a missing deck: FAIL.
- [ ] **Step 2: Write the deck.**
- [ ] **Step 3: Run `check_deck.py` again.** Expected: all assertions PASS.

### Task 4: Browser check and review

- [ ] **Step 1: Step through every slide.** Open
  `file://…/meetings/20261206_meeting_andre.html` in the in-app browser at
  1440×900. Expected:
  - no console errors
  - each section's `scrollHeight` is at most 1080
  - images decoded (`naturalWidth > 0`)
  - the video plays muted
  - the viewer iframes render
- [ ] **Step 2: Check the keys come back after a viewer.** On slide 4, click
  inside the iframe, click the chip, then press → . Expected: the slide
  index advances.
- [ ] **Step 3: Review.** Have one fresh reviewer (model `opus`) compare the
  deck against the spec and this plan. Fix the findings that hold up.
