# IMDb deployment evaluation update

The December 31, 2026 rerun used the saved **compact 40-dimensional, six-epoch TextCNN checkpoint**. It reproduced **84.97% accuracy on all 25,000 official test reviews** and **84.98% on 24,672 reviews after removing exact encoded-input development overlap, repeated inputs and conflicting groups**.

The filtering removed 123 test reviews whose encoded inputs overlapped development inputs, plus 205 other repeated or conflicting cases. The remaining test inputs had zero exact encoded-input overlap with development. This filtering does not rule out every textual or source-level similarity.

Full-set metrics use the matching PyTorch checkpoint. The deployed NumPy implementation was compared on **200 stratified test reviews**; the maximum absolute probability difference was **1.1921e-7**. The full test set was not rescored through the NumPy implementation.

These previously evaluated reviews provide reproduction evidence. **The original 20-epoch, 300-dimensional TextCNN experiment and GloVe variant remain incomplete.** They must not inherit this compact model's scores.

See [aggregate metrics, confusion matrices and model/data fingerprints](evaluation.json). Review text, review identifiers and model weights are excluded.
