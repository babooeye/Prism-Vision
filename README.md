# Prism Vision

Prism Vision is the planned native desktop computer-vision application. Its custom model is **PrismFormer**, trained from random initialization.

## Repository status

This GitHub repository is being populated incrementally. At this point it contains this status file and the Open Images per-image provenance helper plus its regression test. The complete 58-file project snapshot and local Git history are preserved separately; the rest of the source tree has not yet been pushed here.

## Development boundaries

- Native desktop application and live inference: C++20.
- Python is permitted for model training, dataset preparation, tests, and export when useful.
- The final desktop installer must not require Python.
- ONNX is only a model interchange/deployment format; it does not imply a pretrained or third-party architecture.

## Provenance helper

`training/tools/build_openimages_provenance.py` joins official Open Images image-information CSVs to local exported images and preserves per-image source URL, landing page, stated license, author, and title. It deliberately does not approve training, redistribution, or commercial use automatically. By default, unmatched local images are recorded with blank source metadata and counted in the summary; use `--require-metadata` to fail closed when any image lacks a matching metadata row. The builder supports only `train` and `validation` splits and rejects unknown split names rather than silently ignoring them. A successful metadata join is not rights clearance.

### Provenance manifest example\n\n```bash\npython training/tools/build_openimages_provenance.py \\\n  --dataset /path/to/open-images-export \\\n  --train-image-info /path/to/train-images.csv \\\n  --validation-image-info /path/to/validation-images.csv \\\n  --require-metadata\n```\n\nThe strict flag is recommended before any training run. It checks metadata coverage only; it does not inspect image bytes, verify licenses, or replace individual rights review.\n\n## Training status

No real Open Images dataset has been downloaded and no real PrismFormer training run or trained weights are claimed yet. Synthetic tests validate pipeline behavior only.
## License

The application source in this repository is licensed under the MIT License; see [LICENSE](LICENSE).

This license does not grant rights to third-party datasets, source images, annotations, trademarks, or other externally supplied materials. Dataset images and annotations retain their own applicable terms. Trained model weights and model releases must carry a separate, documented data-provenance and licensing review before redistribution or commercial use.
