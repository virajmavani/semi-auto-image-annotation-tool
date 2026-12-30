# Changelog

## 2.1.0 — 2026-12-30

### Added

- YOLO format export: one `.txt` file per image under
  `annotations/annotations_yolo/`, with a `classes.txt` mapping class names
  to integer IDs, so annotations can train YOLO-family detectors without a
  conversion step. (Contributed by @nareshmethuku in #29.)
- JSONL format export (`annotations/annotations.jsonl`), one JSON object per
  image, Hugging Face-compatible.

### Changed

- Labels list view is now consistent across model types.
- Raised the `python-multipart` dependency floor to `>=0.0.26`, matching the
  backend requirements and CI.
- Aligned version numbers across the Python package, backend API and
  frontend.

## 2.0.5 — 2026-04-16

- Web app release: FastAPI backend and React frontend, OWL-v2 zero-shot
  open-vocabulary detection with arbitrary user-defined labels, RetinaNet
  model support, CSV and Pascal VOC XML export, PyPI distribution as
  `anno-mage`, and deprecation of the Tkinter desktop version.
