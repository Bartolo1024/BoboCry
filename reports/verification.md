# Execution verification

Executed in this workspace on 2026-12-02.

| Check | Observed outcome |
|---|---|
| Isolated environment | `.venv`, Python 3.12.3 |
| Installed dependency consistency | `uv pip check`: all 82 installed packages compatible |
| Full requested requirements install | Attempted; failed resolving PyPI DNS |
| Missing requested libraries | Librosa, PyTorch, Torchaudio, XGBoost, Audiomentations, Roboflow |
| FFmpeg | Not available on PATH |
| Compute used in tests | CPU; PyTorch CUDA/MPS probing not executed because PyTorch is absent |
| Acquisition `--all` | Executed for all eight entries; seven DNS failures, one manual-access requirement |
| Acquisition `--resume` | Executed; same blockers, no false success |
| Dataset validation | Executed; zero audio recordings, zero corrupt files; exit 2 because corpus is empty |
| Unit/integration tests | 20 passed |
| Ruff | All checks passed |
| Git initialization | Attempted; protected `.git/hooks` is read-only |

Tests exercise synthetic audio resampling, silence retention, window tails, acoustic features, grouped split components, official split conflict rejection, conservative unknown-identity handling, annotation semantics, training-only augmentation, numerical model export parity, full processing/training/evaluation/prediction, corrupt audio reporting, unsafe ZIP members, HTTP resume/validator behavior, server range fallback, incomplete HTTP responses, checksum-based download skipping and DNS/manual status handling.

The end-to-end fixture uses explicitly synthetic signals in a temporary directory, including six training, six validation and six test recordings. Its labels only test program paths; they are not infant annotations. No fixture is placed in `data/raw`, and no fixture metric is presented as infant-cry model performance.

Not verified: real source transfer APIs end-to-end, real corpus decoding/label distributions/deduplication, full-stack dependency resolution, pretrained AST loading/embeddings, GPU execution, clinical targets, microphone streaming or mobile deployment. Provider code uses inspected documentation and installed SDK source where available, but network mocks do not establish remote service compatibility.

Reproduce the installed environment using `requirements.installed.lock.txt` only when intentionally testing the partial stack. Finish full setup using `requirements.txt` in a network-enabled shell; then rerun acquisition, validation and tests. The exact commands, network host requirements and access procedures are in README and source_research.md. No source authorization, access form, institutional email or payment was submitted.
