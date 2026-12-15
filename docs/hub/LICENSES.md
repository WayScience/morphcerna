# Licences

Each folder has its own licence. The repository as a whole has no single licence.

| Folder                                                  | Licence                                      | Notes                                                                                                                                                                            |
| ------------------------------------------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fixed`, `lightgbm`, `catboost`, `kev-residual`         | BSD-3-Clause, Copyright (c) 2026 Dave Bunten | Trained by us. They hold no upstream weights.                                                                                                                                    |
| `kev-fine-tuned`, `kev-frozen-backbone`, `kev-pointer`  | Apache-2.0                                   | Fine-tuned from Kev-0.8B (jaredpalmer/kev-0.8b, Apache-2.0) on Qwen3.5-0.8B-Base (Apache-2.0). We changed these files. Keep the Kev and Qwen notices when you reuse them.        |
| `realmlp`, `tabm`, `tabdpt`, `safe-weights`, `code`     | Apache-2.0                                   | RealMLP and TabM were fitted with pytabkit (Apache-2.0). `tabdpt` holds our training rows only; the TabDPT 1.3 weights (Layer6/TabDPT, Apache-2.0) are not included. No pickles. |
| `mitra-results`                                         | BSD-3-Clause                                 | Our scores only. Mitra-v2 (autogluon/mitra-classifier-2, Apache-2.0) is not included.                                                                                            |
| `tabicl-fine-tuned`                                     | BSD-3-Clause                                 | Fine-tuned from the TabICL v2 checkpoint (jingang/TabICL, BSD-3-Clause, soda-inria).                                                                                             |
| `nimble-fine-tuned-adapter` (`algorithm/` and `focus/`) | **CC BY-NC 4.0, non-commercial only**        | Two adapters fine-tuned from Bespoke-Nimble-9B-v3 (bespokelabs, CC BY-NC 4.0). You must credit Bespoke Labs and say we changed it. You may not use it commercially.              |
| `tabpfn-context`                                        | See below                                    | Training rows only.                                                                                                                                                              |

## `tabpfn-context`

These files are training rows (11 summary numbers and a label per image). They hold no TabPFN weights. The TabPFN v2 weights are under the Prior Labs licence and you must download them from Prior-Labs/TabPFN-v2-clf yourself.

The rows come from two datasets:

- **BBBC039v1** (algorithm and configuration): CC0.
- **BBBC006v1** (focus): CC0. The dataset page says the author waived all copyright on the images and ground truth.

## Changes to the Nimble adapters

Each `adapter_config.json` had a path on a private computer as its base model. We replaced it with the public name `bespokelabs/Bespoke-Nimble-9B-v3`. The weights are unchanged. The checksum of the original file is in `adapter_config.original.sha256`. The adapter was trained on the shipped Nimble model after its adapter was merged into Qwen3.5-9B, so load it on that merged model.
