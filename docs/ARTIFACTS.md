# Real Artifact Audit (2026-12-10)

## Conclusion

There are **no real CIFAR-100 checkpoints or logits** in this repository,
and no public download of the paper authors' trained logits was found. The
reproduction path therefore remains blocked on artifacts; the synthetic
self-check is not a substitute and is labelled accordingly.

## What the paper says

Appendix F of arXiv:2510.06388v2 describes the training protocol:

- CIFAR-100 via torchvision; official 50,000 training images kept intact.
- Official 10,000 test images split 5,000 validation / 5,000 test, seed 42.
- Nine ImageNet-pretrained `timm` architectures; MobileNetV3-Small-1.0 for
  the within-model traces.
- 224×224, ImageNet normalization, SGD momentum 0.9, LR 1e-3, weight decay
  5e-4, cosine schedule, batch 256, 100 epochs, mixed precision.
- Within-model: 40 traces = full data plus subsets from 2.5% to 97.5% in
  2.5% steps.
- Every epoch's temperature is fit on validation logits and applied to test
  logits.

The paper says the empirical-results code was uploaded with supplementary
materials, but the arXiv/author pages do not expose a public checkpoint link.

## Searches performed

- Paper HTML/PDF and author publication page: no code or checkpoint URL.
- Papers with Code entry: “No GitHub repositories linked yet.”
- GitHub repository/code search for the title, arXiv id and author names: no
  official implementation or artifact repository found.
- OpenReview forum for the earlier withdrawn ICLR version advertises a
  supplementary ZIP, but the attachment endpoint returned HTTP 403
  (`ChallengeRequiredError`) from the audit environment; it was not possible
  to inspect it. Even if that ZIP contains code, it is not evidence that it
  contains the trained logits.

## What would be required to unblock

1. Obtain the authors' checkpoints/logits from the authors, or
2. Reproduce the training runs from scratch with the Appendix F recipe and
   save per-epoch validation/test logits in the format expected by
   `src/data.py`, or
3. Obtain a documented, citable public artifact release and record its
   checksum and license.

Until one of these exists, `reproduce_table1.py` must exit 3 rather than
report a number. Do not replace the missing logits with unrelated pretrained
models or synthetic data and call it a reproduction.
