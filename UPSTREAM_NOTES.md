# Upstream behavior audited for this adaptation

- Repository: <https://github.com/Raina-Xin/I2MoE>
- Audited commit: `75b578e1f7ec20ebe990f6e6e5680b1a8860046f`
- Paper: <https://proceedings.mlr.press/v267/xin25c.html>
- Main upstream implementation:
  - `src/imoe/InteractionMoE.py`
  - `src/imoe/imoe_train.py`
  - `src/common/fusion_models/transformer.py`

Behavior intentionally preserved:

- `n + 2` interaction experts for `n` modalities.
- All interaction experts receive all modality embeddings.
- One intact and `n` random-replacement views per expert during training.
- Five Unique losses use output-level TripletMarginLoss.
- Synergy and Redundancy use output-level cosine losses.
- Expert losses are equally averaged.
- Dense temperature-softmax outer reweighting; no top-k outer routing.
- Task loss is applied only to the weighted intact prediction.
- Training is single-stage and end-to-end; inference uses intact views only.
- Experts have identical initial fusion weights but no shared parameters.

EEG-specific decisions:

- Raw channels 0..18 only, split into five anatomical regions.
- Independent temporal CNN encoders per brain region.
- Lightweight Transformer fusion experts.
- Two-class logits to avoid scalar-cosine degeneration.
- Focal task loss and the current EEG class-sampling protocol.
- Default interaction weight 0.01; configurable and not claimed optimal.
- Atomic checkpoints, epoch-boundary state/RNG resume, strict completion validation, and five-seed aggregation.

The local temporal CNN, standard PyTorch Transformer stack, and normalized
classification head are EEG-specific modules. The preserved claim is about the
I2MoE interaction contract, not layer-for-layer equivalence of the fusion model.
