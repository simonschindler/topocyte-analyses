# Meeting deck for André (6 December 2026): design

Status: approved in chat on 2026-12-01; Simon moved the deck from the
reveal.js template folder into topocyte-analyses and supplied the METAVIR
figure.

## Intent

A short LBI-branded reveal.js deck for Simon's meeting with his PI. It follows
the agenda in `~/Documents/remote/_inbox/2026-12-06 Meeting Andre.md`:

1. fibrosis staging is topological, so TDA should help
2. the fPCA of Betti curves separated cirrhosis from healthy livers
3. the signal sat at a few scales
4. the density profile of the cell point clouds matched it
5. the density slices did no better than the density profile
6. a sublevel-set filtration of the stromal-immune fraction did no better than
   the cell-type composition vector
7. GFL and TOGL can learn the filtered field by backpropagation

## Goals, non-goals, anti-goals

- Goals:
  - one slide per agenda point, and a separate slide for each sub-point that
    has its own media
  - each figure, video, viewer and report from the agenda on its slide
  - at most one takeaway line per slide
  - numbers only from the reports
- Non-goals:
  - new analyses
  - new figures
  - a speaker script
- Anti-goals:
  - slides heavy with text
  - claims that the reports do not make
  - anything that fails without warning during the meeting, such as an image
    hotlinked from ResearchGate (it returns 403)

## Approaches

- **Chosen:** plain HTML on the LBI template (`white_lbi.css`), styled like
  `tissuegeometry/public/20260715_rendeiro_lab_meeting.html`. That deck is
  1920×1080, with a figure and a takeaway box side by side.
- **Rejected:** the reveal.js markdown plugin. Two-column and iframe layouts
  are awkward in it.
- **Rejected:** screenshots of the viewers. They are static, and the viewers
  are running.

## Decided

- **Location (Simon's decision):** topocyte-analyses. The file layout below
  is my call:
  - the deck: `meetings/20261206_meeting_andre.html`
  - a vendored, shared `meetings/reveal.js/`, with `dist/`, the LBI theme, its
    fonts and logo, and the notes and zoom plugins
  - assets: `meetings/20261206_meeting_andre/`
- **Ignore rule:** the repository ignores `*.html`, so the root `.gitignore`
  gets `!meetings/*.html`, the same kind of exception as the viewer's page.
  Without it git cannot see the deck. Nothing is committed unless Simon asks.
- **Video and reports:** relative paths inside the assets folder, so the deck
  works both from disk and over http. This was changed on 2026-12-01: the
  first version used absolute `file://` links, as in the agenda, and its
  video failed in the Claude browser pane, which serves the deck over http
  and refuses `file://`.
  - The video is a byte-for-byte copy of
    `tissuegeometry/public/videos/alpha-filtration_GTEX-1192X-1026.mp4`
    (92 MB; the July deck also keeps its full videos).
  - Each report is a symlink to the live report in the topocyte-analyses main
    checkout. Git ignores the symlinks, as it ignores every generated report.
- **METAVIR figure:** Simon's copy, kept as webp in the assets folder.
- **Viewers:** each one is a live background iframe that fills its slide and
  stays interactive, with an "open in tab ↗" link. They need the SSH tunnels
  on ports 8766 and 8767.
- **Reports:** one key figure from each report, plus the verdict line and a
  link to the matching section.

## Slides

| # | Title (agenda wording, tidied) | Media |
|---|---|---|
| 0 | Title and the seven-point arc | none |
| 1a | Fibrosis staging is topological | METAVIR figure |
| 1b | Early signs that TDA finds the right signal | alpha-filtration video, GTEX-1192X-1026 |
| 2 | It worked: fPCA of Betti curves | scatter (tutorial 04, cell 57) and confusion matrix (cell 58) |
| 3 | …but the signal was very localized | log-odds against scale (cell 67) |
| 4 | …and matched by an easy-to-compute confounder: the density profile | viewer on 8767, GTEX-1C6VS-1726 |
| 5 | The density bifiltration was on par with the density profile | section 7 figure of the 10-slice report (combined models against the density arm), its verdict sentence and a link |
| 6a | Still, we probably analyse density implicitly | viewer on 8767, stromal-immune fraction field, GTEX-1PWST-1326 |
| 6b | Persistent holes and curves: matched by the composition vector | phase-1 report AUROCs: hole count 0.94 and Betti-curve fPCA 0.94–0.95 against the composition vector's 0.98; total persistence 0.81, which adds nothing to a composition-and-clustering model (0.948 → 0.946); with a link |
| 7 | GFL and TOGL learn this field by backprop | bullets: composition vectors, foundation-model embeddings, other modalities |
| 7a | GFL learned field | viewer on 8766, GTEX-1H2FU-2126 |
| 7b | TOGL learned field | viewer on 8766, GTEX-13FHO-1126 |

## Left to the builder

- which figure to take from each report
- the exact takeaway wording, within the rules above
- the CSS details
