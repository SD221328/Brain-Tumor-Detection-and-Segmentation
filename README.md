# NeuroScan — Brain Tumor MRI Detection (Web App)

A Flask web app that wraps the CNN classifier from your notebook
(`Brain Tumor Detection & Segmentation System`, BraTS 2020 pipeline).
Upload an MRI slice image and get a Tumor / Healthy prediction with confidence.

## 1. Get your trained model into this app

In your notebook, after training the classifier (the `build_cnn_classifier` /
`best_cnn_brats2020.h5` model), make sure it's saved, then copy it here:

```python
model.save("best_cnn_brats2020.h5")   # if not already saved by ModelCheckpoint
```

Copy that file into:

```
brain_tumor_app/model/best_cnn_brats2020.h5
```

(This app expects exactly that filename/path — change `MODEL_PATH` in `app.py`
if yours differs.)

## 2. Install dependencies

```bash
cd brain_tumor_app
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Run

**Streamlit (simplest — recommended for JupyterLab terminal):**
```bash
streamlit run streamlit_app.py
```
It'll open automatically in your browser (usually `http://localhost:8501`).

**Flask (alternative, same features via a custom HTML/JS front-end):**
```bash
python app.py
```
Open **http://localhost:5000**.

Both share the exact same model-loading and inference code (`inference.py`) —
pick whichever you prefer. If TensorFlow fails to load with a Windows
"Application Control policy has blocked this file" error in one, it will
likely hit the same wall in the other, since that block is on the DLL file
itself, not the framework — see the troubleshooting note at the bottom.

Drop in an MRI slice (JPG/PNG/BMP/TIFF) and click **Analyze Scan**.

## How it works

- `app.py` loads your `.h5` model once at startup (lazily, on first request).
- Uploaded images are converted to grayscale, resized to `128x128`
  (matches `IMG_SIZE` in your notebook), normalized to `[0,1]`, and reshaped
  to `(1, 128, 128, 1)` — the same preprocessing your notebook used.
- The model outputs `P(tumor)`; the app reports **Tumor Detected** if
  `P(tumor) >= 0.5`, else **No Tumor Detected**, with confidence = the
  winning class's probability.
- `/health` — quick endpoint to check whether the model loaded correctly.
- `/predict` — POST an image file (`multipart/form-data`, field name `file`),
  get back JSON with `has_tumor`, `label`, `confidence`, `raw_probability`.

## Notes / things you may want to extend

- **Input type**: this app takes ordinary image files (PNG/JPG) of a single
  MRI slice — not raw `.nii` volumes. If you want to upload full NIfTI scans
  and auto-pick the axial slice (like `SLICE_IDX` in your notebook), that
  needs an extra preprocessing step with `nibabel`, which I can add.
- **Segmentation + severity**: your notebook also has a U-Net segmentation
  model and a clinical report generator (tumor area, severity, Grad-CAM).
  This app only wires up the classifier for now — happy to extend it to
  show the segmentation mask and Grad-CAM overlay too.
- **Deployment**: for anything beyond local/demo use, run behind a proper
  WSGI server (e.g. `gunicorn app:app`) rather than Flask's dev server.
- This is a research/educational tool, not a certified medical device —
  keep the in-app disclaimer intact if you share it with anyone.

## Troubleshooting: "DLL load failed... Application Control policy has blocked this file"

This is **Windows Smart App Control** (or an org-managed WDAC policy)
blocking TensorFlow's native DLL — not a bug in this app. Fixes, in order:

1. Windows Security → App & browser control → Smart App Control → turn **Off**
   (note: once off, it can't be re-enabled without reinstalling Windows).
2. If this is a work/managed PC, you likely can't toggle it yourself — ask
   IT to allow `python.exe` / your venv's `site-packages` folder.
3. Try running inside **WSL2** instead — it's a separate Linux environment,
   so this Windows policy doesn't apply there.
4. If TensorFlow already imports fine elsewhere on the same machine (e.g. in
   Jupyter), the issue may be specific to a particular Python install or
   venv — try running the app from that same environment/interpreter.
