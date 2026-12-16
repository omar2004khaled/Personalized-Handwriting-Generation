# Phase 1 — Dataset Inventory & Quality Audit

## 1. Inventory Summary (`E:\pdfs` — Unmodified)
| Metric | Count |
| :--- | ---: |
| Total PDF files scanned | 106 |
| Unique PDFs (by SHA-256) | 77 |
| Exact duplicate PDF files | 29 |
| Excluded non-user / typed solution PDFs | 2 |
| Active unique writer PDFs | 75 |
| Total pages across all 106 PDFs | 609 |
| Total pages across active unique PDFs | 412 |
| Exact / near-duplicate pages removed across PDFs (dHash <= 4) | 32 |
| **Canonical unique authentic handwritten pages extracted** | **380** |
| PDF read errors | 0 |

## 2. Selectable Text vs. Scanned Handwriting
- Virtually all authentic CamScanner PDFs embed only a single `"CamScanner"` watermark string as selectable text and store each page as a full-resolution scanned RGB image plus a `234×234` CamScanner logo image (filtered out during extraction).
- Only 3 files contained real selectable text/solution formatting:
  - `22010962_Sheet_02.pdf`: 1 URL string on page 1; remaining pages are authentic handwritten notes (kept).
  - Excluded non-user files:
- `Sheet 6 Solution.pdf` (12 pages, Excluded non-user / typed solution PDF per audit)
- `Sheet 7-Sol.pdf` (3 pages, Excluded non-user / typed solution PDF per audit)

## 3. Exact Duplicate PDFs Removed
- `22010962-sheet1arch.pdf` == `CamScanner 22-02-2026 18.35.pdf`
- `CamScanner 01-05-2026 20.52.pdf` == `modernsheet4_22010962.pdf`
- `CamScanner 04-05-2026 20.20.pdf` == `sheet5_22010962_PR.pdf`
- `CamScanner 05-05-2026 17.39.pdf` == `sheet7_CA_22010962.pdf`
- `CamScanner 06-03-2026 12.31.pdf` == `sheet2_22010962_PR.pdf`
- `CamScanner 06-03-2026 14.53.pdf` == `modernsheet1_22010962.pdf`
- `CamScanner 06-04-2026 15.05.pdf` == `sheet3_22010962_PR.pdf`
- `CamScanner 06-04-2026 18.53.pdf` == `sheet3_control_22010962.pdf`
- `CamScanner 07-01-2026 13.21.pdf` == `sheet11.pdf`
- `CamScanner 09-01-2026 16.41.pdf` == `sheetnetwork6omar.pdf`
- `CamScanner 09-05-2026 00.19.pdf` == `modernsheet5_22010962.pdf`
- `CamScanner 10-03-2026 13.26.pdf` == `sheet2_control_22010962.pdf`
- `CamScanner 13-04-2026 14.28.pdf` == `sheet4_22010962_PR.pdf`
- `CamScanner 14-05-2026 13.52.pdf` == `sheet6_control_22010962.pdf`
- `CamScanner 15-05-2026 20.56.pdf` == `sheet6_22010962_PR.pdf`
- `CamScanner 16-03-2026 01.22.pdf` == `sheet4_CA_22010962.pdf`
- `CamScanner 16-05-2026 04.09.pdf` == `modersheet5_part2_22010962.pdf`
- `CamScanner 16-12-2025 22.08.pdf` == `sheetDatabase11omar.pdf`
- `CamScanner 17-12-2025 23.01.pdf` == `swesheet9.pdf`
- `CamScanner 18-05-2026 15.58.pdf` == `sheet8_CA_22010962.pdf`
- `CamScanner 22-12-2025 23.57.pdf` == `sheetnet.pdf`
- `CamScanner 23-12-2025 16.24.pdf` == `sheet12datab.pdf`
- `CamScanner 25-03-2026 02.13.pdf` == `sheet5_CA_22010962.pdf`
- `CamScanner 25-03-2026 17.00.pdf` == `modernsheet2_22010962.pdf`
- `CamScanner 27-02-2026 11.13.pdf` == `sheet1_control_22010962.pdf`
- `CamScanner 27-02-2026 13.27.pdf` == `sheet2_CA_22010962.pdf`
- `CamScanner 27-05-2026 19.28.pdf` == `modernsheet6_22010962.pdf`
- `CamScanner 28-04-2026 19.33.pdf` == `sheet6_CA_22010962.pdf`
- `sheet3_CA_22010962.pdf` == `Sign 08-03-2026 17.53.pdf`

## 4. Extracted Page Resolution & Image Quality Distribution (380 Pages)
- **Width (px):** min `994`, median `2235`, max `2780`
- **Height (px):** min `1357`, median `3270`, max `4032`
- **Laplacian Sharpness:** min `56.7`, median `1442.6`, max `9484.1`
- **Ink-to-Paper Contrast (P95 - P5 luma):** min `26.0`, median `94.0`, max `255.0`
- **Landscape pages (`width > height`):** 7
- **Lower-resolution pages (`w < 1400` or `h < 1800`):** 6
- **Lower-contrast / washed-out pages (`contrast < 80`):** 134

## 5. Observed Writing & Scan Characteristics (Visual Audit)
1. **Single Consistent Writer:** Header on page 1 shows student ID `22010962` and Arabic signature `عمر خالد حسين`. Body content is predominantly English coursework (NLP, Computer Vision, Compilers, Control Systems, Computer Architecture, Machine Learning) with math derivations, matrices, and diagrams.
2. **Notebook & Scan Artifacts Requiring Careful Preprocessing:**
   - Left-edge spiral notebook binding rings/holes (`~0–10%` width) and printed rounded rectangular page borders.
   - Dark gray/blue horizontal **ruled notebook lines** across every page.
   - Occasional top header band (student ID + Arabic name) above the main ruled region.
   - Some CamScanner B&W/high-contrast scans exhibit slight stroke breakup or uneven shadow along the binding edge.
3. **Recommended Preprocessing Strategy:**
   - Trim spiral binding & outer frame margins automatically.
   - Gentle skew correction (`[-5°, +5°]`) from horizontal rules.
   - **Stroke-preserving ruled-line attenuation** (protecting vertical ink strokes so letter crossbars `t, e, f, z` and baselines are never eroded).
   - Line-level segmentation + aspect-ratio-preserving height-64 normalization (`h64`), filtering out pure 2D math blocks/diagrams so the text-line generator learns clean English handwriting lines without geometric distortion.
