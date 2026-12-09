# Photo to Three.js module

Builds one Three.js module for each prompt photo through the competition witness: one draft, then a long
chain of rewrites and small edits, each kept only when its renders match the photo better. Calls and credits stay inside the
per-prompt limits. The module is centered on the origin and scaled by one factor to fit the unit cube. (B0-elm: the
upstream's fixed lean of low objects is removed; the tilt switch ("b15" = the upstream lean, "flat" or "photo"), set by
the active plan, is described in NOTICE.md.)

Entry point: `main.py` -> `async generate(image, seed, witness) -> str | None`. The plan is `ACTIVE_PLAN` in
`miner404/versions.py`.

## Live run

```sh
uv venv --python 3.13 .venv-live
uv pip install --python .venv-live/bin/python -r requirements.txt
git clone --branch miner-runtime-v0.1.5 --depth 1 https://github.com/404-Repo/404-gen-subnet.git ../404-sdk
```

Create `witness.json` next to `main.py`, with `witness_url` set to `https://witness.subnet404.xyz` and
`proof_parameters` set to the absolute path of `404-sdk/witness-server/verifier/params`. Then:

```sh
.venv-live/bin/python main.py --prompts prompts.txt --seed PUBLISHED_SEED --wallet-name NAME --wallet-hotkey HOTKEY
```

Generate with the Codex login. Validator replay reads the call records of `WITNESS_PROVIDER` (default `codex`), so an
`--api` run leaves none it can read: `main.py --api` exits with code 2 unless `SN17_ALLOW_API_ROUTE=1` is set. Set it
only when the round's `WITNESS_PROVIDER` is `api`.

Third-party notices: see `NOTICE.md`.
