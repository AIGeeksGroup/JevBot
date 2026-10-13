# Third-party source provenance

- The official scene/environment snapshot was exported from `Zxy-MLlab/LIBERO-PRO`, code revision `eafdb809426b13153aa1e4c42d6601844217dfec`, dataset revision `c86fc3b8293185a6f373677018ff3e37f8391602`. [Repository](https://github.com/Zxy-MLlab/LIBERO-PRO).
- LIBERO's upstream copyright/license notice is preserved in `LICENSE_LIBERO_MIT.txt`. [Upstream license](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/LICENSE).
- Baseline 1 additionally carries archived runtime/configuration/readout from `Maincode/matilda-jev-fp4`; its supplied `LICENSE` remains in `shared/model_runtime/`. Large packed weight shards are downloaded separately and checked against the archived inventory. [Model repository](https://huggingface.co/Maincode/matilda-jev-fp4).
- RM75 geometry and the project's adapter were exported from the owner-provided AutoDL workspace; original copies remain in `original_runtime/` and `shared/robot_meshes/`. Migration helpers are separate in `tools/`.
- Installed MuJoCo, robosuite, Torch, Transformers and other dependencies retain their own upstream notices. Environment version inventories are evidence of the original installations, not installation instructions for NVIDIA packages on the AMD host.

No credentials from the training handoff are included or needed. This source bundle is an internal research handoff; it does not include trained JevBot checkpoints or instruct training.
