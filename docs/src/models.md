# Model artifacts

Local artifacts are research outputs, not a hosted service. No public morphcerna Hub revisions have been recorded. The local `release-review/models.json` lists the staged files and their SHA-256 hashes. Its `hugging_face` fields stay null until publication and download verification. Pin any publication by immutable Hub commit, not a moving branch.

- LightGBM: native text model and task metadata for each head. Library: [LightGBM](https://github.com/microsoft/LightGBM).
- CatBoost: native CBM model and task metadata for each head. Library: [CatBoost](https://github.com/catboost/catboost).
- TabPFN: numeric fitted contexts and metadata; do not re-upload the upstream checkpoint. Its pinned [v2 model repository](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/tree/275f19d2add9c2c0de38f9ebaded3856599fa2e7) supplies the Prior Labs License (v1.1). Review its attribution requirements before distributing a TabPFN-derived artifact. The source datasets used for the contexts are CC0; the manifest preserves their attribution. Built with PriorLabs-TabPFN.
- Kev-derived prototype: one shared model with three heads. The [Kev 1.0 release](https://github.com/jaredpalmer/kev/releases/tag/kev-1.0), pinned [Kev-0.8B adapter](https://huggingface.co/jaredpalmer/kev-0.8b/tree/9a45d25eb2ab761841196625383fa1dff0e56c1e), and pinned [Qwen base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) establish provenance. Do not redistribute the base, adapter or original head in morphcerna's artifact. Preserve Apache-2.0 terms for derived LoRA tensors.
- TabICLv2: the selected focus and algorithm checkpoints contain fitted weights. The selected configuration checkpoint retained the pretrained weights. The [follow-up results](follow-up.md) distinguish the two cases and show the reload test. Use the pinned upstream checkpoint for configuration instead of redistributing a copy of unchanged weights.

These artifacts are intended only for technical focus and candidate selection on comparable single-channel fluorescence images. They must not replace acquisition review or validate performance on new instruments, stains, assays, or species.
