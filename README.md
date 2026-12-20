# Spotlight Fund 🐾

**Live demo:** https://dreamccm.github.io/spotlight-fund/

An AI profile coach and fundraiser generator for shelter pets, built for the
[PetFinder.my AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon.

Some pets wait months for a home, and their listings are often thin — an
association in the data, not proof that the listing caused the wait.
Spotlight Fund diagnoses a shelter pet's listing with on-device AI, shows
exactly what to fix, and turns the waiting time into a fundraising page —
in about a minute, at near-zero running cost.

## How it works

1. **Diagnose** — Enter a pet profile (or pick a sample). A LightGBM model
   trained on 14,993 real PetFinder.my profiles predicts adoption speed
   entirely in your browser via ONNX Runtime Web. No server, no uploads.
2. **Improve** — Counterfactual cards show which changes help most
   (photos, description, fee, name, video), with predicted effect sizes.
   Suggestions are model-based estimates, not causal claims.
3. **Check the photo** — Client-side brightness/sharpness/contrast checks
   plus an evidence-based photo checklist.
4. **Fundraise** — Auto-generate a fundraising page with a suggested goal
   (adoption fee counted once + two months of care per pet, rounded to the
   nearest RM10, RM150 minimum), share text, and a sandbox donate button.
   In production, donations route through the shelter's own payment link —
   the platform never holds funds. A demo share link carries only
   name/goal/score, so its recipient cannot donate from the link yet.
5. **Cheer** — Demo counter on one device (not verified yet) with honeypot,
   rate limiting, and behavior signals shown openly. Production verifies
   server-side before a sponsor pays the shelter directly.

## Model

- LightGBM regression on adoption speed (0–4), 68 features including
  description text/style features and target-encoded breed/state/color.
- Honest holdout validation (thresholds tuned only on inner OOF):
  **QWK 0.410 ± 0.010**, continuous MAE 0.873 bands (band MAE 0.907).
- Exported to ONNX (gzip ≈ 563 KB), single-row inference ≈ 0.15 ms on CPU.
  The model ships as base64 text in `model/model.onnx.b64.part01`–`part06`
  and is reassembled and decoded in the browser at load time.
- Photo-composition flags alone cannot predict Pawpularity (R² ≈ 0), so
  photo guidance is an honest checklist, not a fake score. See `docs/`.

## Repository layout

- `index.html`, `app.js`, `styles.css` — static web app (GitHub Pages)
- `model/model.onnx.b64.part01`–`part06`, `model_meta.json` — browser model + feature metadata
- `scripts/` — EDA, modeling, and ONNX export scripts
- `docs/` — EDA/baseline, stage 2 (text + photo), stage 3 (web MVP) reports
- `results/` — measured metrics as JSON

Competition data is **not** redistributed here; obtain it from the Kaggle
competition page and place it under `data/` to rerun the scripts.

## Running cost

Static hosting + browser inference ≈ **$0/month** at hackathon scale.
GitHub-hosted first-visit files are 0.794 MB gzipped; the ONNX Runtime WASM
is CDN-served and cached after first visit, so a first visit downloads more
in total. Production cheer verification / verified-QR serving / live totals
need a small backend (roughly US$5/month at pilot scale), excluded above.
See `docs/COST_MODEL.md`.

## License

MIT — see [LICENSE](LICENSE).
