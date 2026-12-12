# BestShot (bin) + photo-culling: phase 1, final version

The web page groups the photos with **BEiT-Large** (`microsoft/beit-large-patch16-224`) features +
**Agglomerative clustering (Average linkage) + Absorb** (all settings in `configs/default.yaml` -> `modes.default`).

* The slider (default **0.4**) is the cosine-distance threshold of the Agglomerative clustering.
* Absorb threshold is fixed at **0.74**: clusters of at most 2 images are merged into the nearest
  larger cluster if it is closer than 0.74 (`src/photoculling/grouping/clustering.py`). Distances use the same cosine
  distance and linkage as the clustering, are measured against the clusters as they were before the step (order
  independent), and small clusters are never merged with each other.
* **Time windows:** if the photos carry a capture time (EXIF), photos whose shots are at most 60 s apart
  (`grouping.time_gap_seconds`) form a window and clustering runs inside each window. If at least half of the photos have a
  time (`grouping.min_timestamp_fraction`), photos without one form one extra window and are clustered by looks only.
  If fewer than half have a time (or none), clustering runs over all photos together. The browser reads the EXIF time
  itself (big JPEGs are shrunk before upload, which removes EXIF), and the result page says which case was used.
* Quality scoring: sharpness, exposure, faces, eyes, expression. The "Final photos" ZIP is built from the grouping that is shown.

## Weights of the final-photo score (adjustable in the UI)
The recommended photo of a group is the one with the highest total score = weighted average of five criteria
(sharpness, exposure, face, eyes, smile/expression).

* **Default: all five criteria count the same (20 % each)** (`CRITERIA` / `DEFAULT_WEIGHTS` in `quality_adapter.py`).
* On the results page the panel **"وزن معیارها در انتخاب عکس نهایی"** lets the user change how much each criterion counts:
  * moving one slider marks that criterion as *manual* (it keeps the value the user set); the rest of the 100 % is shared
    **equally** among the criteria the user has not touched ("auto");
  * several criteria can be changed together; if the manual values leave no room for a new value, the other manual
    criteria are scaled down proportionally so the total is always exactly 100 %;
  * `↺` next to a manual criterion makes it automatic again; "بازگشت به وزن‌های برابر" resets everything to 20 % each.
* The photos are **re-ranked instantly in the browser, no new analysis** (the five criterion scores are already in the result).
  `web/js/weights.js` mirrors `combine_group()` of `quality_adapter.py`; `tests/test_weights.py` checks that both give the
  same totals. The server sends the scoring rules (`result.scoring`) so there is one place for the constants.
* Rules kept from before: a criterion that fewer than half of the images of a group have is left out (its weight is shared by
  the others; if all remaining criteria have weight 0 they count equally), a missing value counts as 0.5, and a photo with
  closed eyes is multiplied by 0.3 unless every photo of the group has closed eyes. **If the user sets the eyes weight to 0,
  the closed-eyes penalty is switched off too.**
* The "Final photos" ZIP uses the recommendation that is shown at that moment (i.e. with the user's weights).
* The weights are kept while the user analyses another set of photos in the same page session.

## Face analysis models (faces / smile / eyes)
Three separate models, all configured in `configs/default.yaml` -> `quality.faces` (code in `src/photoculling/quality/`):

| Criterion | Model | File |
|---|---|---|
| Face detection | **RetinaFace, MobileNetV2 backbone** (through the `uniface` package, ONNX weights downloaded on first use) | `retinaface.py` |
| Smile | **CLIP ViT-B/32** (`openai/clip-vit-base-patch32`), **zero-shot** | `smile_clip.py` |
| Eyes open / closed | **ViT-base** classifier (`dima806/closed_eyes_image_detection`) | `eye_state.py` |

* RetinaFace returns, for every face, a box, a confidence and 5 landmarks (eyes, nose, mouth corners). Faces smaller than
  `min_face_px` are ignored; at most `max_faces` (the largest) are kept.
* **Smile:** the face crop (box + 25 % padding) is compared by CLIP with 4 "smiling" and 4 "not smiling" text prompts; one softmax
  over the 8 prompts, the probabilities of the 4 "smiling" prompts are summed = P(smiling). No training is needed.
* **Eyes:** the classifier was trained on small crops of ONE eye, so each eye is cut out with the landmarks (centered on the eye,
  rotated so that the eye line is horizontal, side = `crop_scale` x eye distance) and classified separately. A face's `eye_open` is
  the mean P(open) of its two eyes. Faces that are too small (`min_eye_distance_px`) or turned too far (`max_yaw_ratio`) are not judged.
  `EyesScorer` stretches `eye_open` with a ramp (`closed_prob` -> 0, `open_prob` -> 1) and the WORST face of an image decides.
* The analysis cache tag changed (`q2_...`), so old cached measurements (MediaPipe) are never reused.

Install: `pip install uniface==1.5.3` (plus `transformers` and `torch`). The first run downloads about 1 GB for these three models.

## Speed (why the stronger face models are not slow any more)
The three face models (RetinaFace + CLIP + ViT) are much heavier than the old MediaPipe code, so the way they are
called matters. What the code does now (same models, same decisions):

* **CLIP text prompts are encoded once** (at load time). Before, the whole text tower ran again for every photo.
* **fp16 weights on a GPU** (`quality.faces.fp16`, converted once at load time) instead of `autocast`, which re-cast all
  weights at every call.
* **Big batches:** `FaceDetector.detect_batch` gives CLIP and the ViT the face / eye crops of 16 photos at once
  (`FACE_CHUNK`) instead of one or two faces at a time.
* **Decoding in helper threads** (`FACE_WORKERS`): the next photos are decoded while the models work; every photo is
  decoded once (it used to be opened twice).
* **Overlap:** the face analysis does not depend on the grouping, so it runs in its own thread *while* BEiT extracts
  the features and the clustering runs (`web_server._run_variant`). The total time is about the longer of the two, not the sum.
* A warm-up batch is run through each model when it is loaded, so the first photo is not slower than the others.
* After every analysis a `[perf]` line is printed (ms per photo, time spent in detection / smile / eyes).

Further knobs if it is still too slow: `quality.analysis_max_side` (1024 -> 800 shrinks what RetinaFace sees),
`quality.faces.max_faces`, and `batch_size` of the smile / eye models.

## Run on a laptop
    pip install -r requirements.txt     # plus torch (needs internet on the first run to download the models)
    THREADS=2 PYTHONPATH=src:. python web_server.py     ->  http://127.0.0.1:8000

## Run on Kaggle GPU
1. Upload the `photo-culling` folder as a Kaggle dataset (e.g. `photo-culling-code3`).
2. Import `kaggle_run.ipynb`, add the dataset to it (use the newest version of the dataset).
3. Session options: Accelerator = GPU, Internet = On.
4. Run the cells in order; open the printed address in your laptop browser.

## Tests
    pytest
