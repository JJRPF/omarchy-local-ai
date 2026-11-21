# Handoff: Apple Silicon support for omarchy-local-ai

Branch `apple-silicon-support` on the fork `JJRPF/omarchy-local-ai`, cut from `omacom/omarchy-local-ai` master `f587b93`.
Goal: a PR to `omacom/omarchy-local-ai` adding native Local AI on Apple Silicon Macs under Asahi/Aurora: text, images (FLUX.2 Klein) and music (ACE-Step).
Test machine: MacBook Pro M2 Pro (T6020, `apple-g14x`), 32 GB, Omarchy edge (`omarchy-dev`), packaged `omarchy-local-ai 0.6.4`.

Delete this file before opening the upstream PR.

## READ FIRST: the OOM, and the rules that follow from it

On 2026-11-21 at about 01:00, a `tools/bench` run sent the 4B MLX model a 30,519-token prompt. MLX's buffer cache grew to 26.6 GB of unevictable GPU memory (shmem, which can't be swapped or reclaimed). The kernel OOM killer took down Hyprland, the agent sessions, quickshell and audio. The desktop session ended, and the next login started with no memory free.

Rules for this work on this Mac:
- **Never run `tools/bench` here**: it always sends a ~32K-token prompt. Measure by hand with prompts of 4K tokens or less.
- **Run one model at a time.** Check `free -m` before starting one: available should be over 20 GB.
- While testing, watch `cat /sys/class/drm/renderD128/device/gpu_memory` (`user_committed`). Stop if `free -m` available drops below about 6 GB.
- The old `local-llm` podman container (port 8080, key `local-dev-key`, serving the 4B from `~/.cache/omarchy-local-ai-bench/models/qwen3-4b-instruct-2507-4bit`) is used by `~/ai-phone-poc`. The user asked for it to be kept running. Stop it during the image and music tests (it holds about 3 GB), then start it again afterwards with `podman start local-llm`.

## What is done

Engine (`agent_local.py`), tests, docs and README (largely from the earlier Antigravity session):
- `apple_gpus()` detects the Asahi/aurora render node and reads its family from the device tree (here `apple-g14x`). It sizes the Honeykrisp heap and reads live use from `gpu_memory`. `VENDORS` includes `apple`, and `RAM_CLASSES` adds 16, 24, 36 and 48.
- **New in this session, untested on hardware (tests pass): a memory guard for Apple model units.**
  - `apple_memory_max_bytes()` returns the variant's peak × 1.25 + 2 GiB, capped at the GPU heap (RAM minus 8 GiB).
  - The unit gets `MemoryMax=` (that value), `MemorySwapMax=0`, `OOMPolicy=stop` and `RestartPreventExitStatus=137 SIGKILL`, and `HK_SYSMEM` is set to the same value.
  - GPU buffers are charged to the unit's cgroup (systemd reported the 26.6 GB peak for it). An overrun should therefore OOM-kill the model alone and not restart it.
  - Tests are in `tests/engine-test.sh`, near "an Apple unit's heap and cgroup".
- `./omarchy-local-ai validate .` passes (20 recipes, 13 runtimes), and `./tests/engine-test.sh` passes (450 ok).

Images (`images/*-apple/`, all built locally and tagged `localhost/omarchy-local-ai/<name>:dev` and `ghcr.io/omacom/omarchy-local-ai/<name>:dev`, so the digest pins below resolve without a registry):

| image | digest | contents |
| --- | --- | --- |
| `mlx-apple` | `dadf450fa401…` | joshuaswarren/omarchy-mlx v0.7.47 plus a private Honeykrisp ICD from joshuaswarren/mesa-1 `439dc032` (coopmat); Fedora 44 Mesa 26.2.7 as fallback |
| `sdcpp-apple` | `e346a808628d…` | stable-diffusion.cpp `532d2c15` with the same patches as `images/sdcpp`, Fedora 44 Honeykrisp |
| `acestep-apple` | `02783307713c…` | acestep.cpp `973517be` with the same patch as `images/acestep`, Fedora 44 Honeykrisp |

`.github/workflows/images.yml` builds them on `ubuntu-24.04-arm` and checks for the ICD. Once the upstream workflow publishes them, the published digests will differ from these: re-pin the runtimes and rename the reviews then.

Catalog:
- `runtimes/{mlx,sdcpp,acestep}-apple.toml`, all `gpus = ["apple"]`, render node only.
- `recipes/qwen3-4b-instruct-2507-mlx-apple.toml` (ctx 8192), `qwen3.8-27b-mlx-apple.toml` (ctx 16384), `flux2-klein-4b-sdcpp-apple.toml`, `ace-step-1.5-turbo-acestep-apple.toml`.
- `reviews/*-apple-*.toml` are drafts. **Acceptance lines still to add**: sandbox, `--network none`, 401/200 with the key, SIGTERM stop.
- `measurements/*-apple-g14x-32.toml` are **placeholders** (they contain one comment line). They must be filled with real numbers or removed before the PR, together with the recipes' `[[hardware]]` entries and, if wanted, a `best.toml` class for `apple-g14x`/32.

`images/mlx-apple/mlx-server.py` now calls `mx.set_cache_limit` (new `--cache-limit-gib`, default 1.0) and sets `mx.set_memory_limit(HK_SYSMEM)`. **This is only in the source; the built `mlx-apple:dev` image does not have it yet.**
- Rebuild with `podman build --format docker -t localhost/omarchy-local-ai/mlx-apple:dev images/mlx-apple`. This reuses the cached Mesa and wheel layers.
- Retag the image as `ghcr.io/omacom/omarchy-local-ai/mlx-apple:dev`, then update the digest in `runtimes/mlx-apple.toml` and the review's file name and `image`.
- Before the crash, a 9K-token prompt against the patched server (mounted over the image's script) served fine. The 28K test is what must **not** be repeated.

## Verified on the Mac
- `omarchy-local-ai profile` reports `apple-g14x`, 30.93 GiB of RAM, a 22.93 GiB heap and `gpu_memory` tracking.
- `omarchy-local-ai use qwen3-4b-instruct-2507-mlx-apple` downloaded about 2.1 GiB, started the unit, passed the health check and answered on `http://127.0.0.1:11435/v1`. A request without the key got 401.
- The 4B takes 4 s to load and uses about 2 GiB. Prefill runs at about 100 tok/s for prompts of 0.5K to 4K tokens and collapses with depth (about 23 tok/s by 24K, then the OOM).
- ACE-Step 1.5 Turbo was installed through the engine and its unit started healthy. **No song generated yet.**
- FLUX.2 Klein 4B was downloaded and installed (8.3 GiB), but the engine's memory check correctly refused to start it while other models held memory. **No image generated yet.**
- Qwen3.8 27B (MLX) was downloaded and installed through the engine and has not been started. Its recipe was rewritten afterwards (ctx 16384, new peaks), so its stored manifest is out of date. Run `omarchy-local-ai update qwen3.8-27b-mlx-apple` (or `use` again) before starting it, and check the generated unit has `MemoryMax=`.

## Changes made to the user's system (all reversible)
- `/usr/local/bin/omarchy-local-ai` is a symlink to this checkout's `omarchy-local-ai`, so `omarchy agent local` and the model units' status hooks use this engine and not the packaged 0.6.4. The packaged 0.6.4 crashed with `KeyError: 'ctx'` on image manifests. **Undo:** `sudo rm /usr/local/bin/omarchy-local-ai`.
- Podman images and tags as listed above, plus the `local-llm` container.
- Model data lives in `~/.local/share/omarchy/agent-local/models/` (four recipes) and `~/.cache/omarchy-local-ai-bench/models/` (the 4B, for `local-llm`).
- Units live in `~/.config/containers/systemd/omarchy-agent-local-model-*.container`. They were generated before the memory guard existed, so **regenerate them** with `omarchy-local-ai update <recipe>` (or `use` again) and check they contain `MemoryMax=`.

## Next steps
1. Check the machine: `free -m`, `podman ps -a`, `systemctl --user list-units 'omarchy-agent-local-model*' --all`. Stop anything left over.
2. Regenerate the units for the installed recipes and confirm `MemoryMax=` and `HK_SYSMEM=` in each.
3. Rebuild `mlx-apple` with the cache-limit patch, re-pin it, and confirm the log line `MLX cache limit 1.0 GiB, memory limit …`.
4. **Images:** stop the other models and `local-llm`, run `omarchy-local-ai start flux2-klein-4b-sdcpp-apple`, then generate one 1024×1024 image through `/v1/images/generations` (4 steps). Record the seconds per image and the peak `gpu_memory`, and save the image.
5. **Music:** start ACE-Step on its own and make one 30 to 60 s song (`/lm`, then `/synth`; see `reviews/acestep-93d2296c887c.toml`). Record the time and peak memory, and save the audio.
6. **Text:** measure the 4B and 27B by hand: a short prompt, a ~2K-token prompt and a ~2K-token code edit (`bench/edit.py.txt`). Write the measurement TOMLs in the same format as the existing ones and note the method. Do not use `tools/bench`.
7. Acceptance for each image: read-only root, a tmpfs at /tmp, caps dropped and no-new-privileges (the engine does all of these); `--network none` blocks outbound; 401 without the key and 200 with it; SIGTERM stops it cleanly. Add these to the reviews.
8. Optionally add `best.toml`: `[[class]] gpu = "apple-g14x" ram_class = 32 recipes = [...] images = ["flux2-klein-4b-sdcpp-apple"]`.
9. Run `./omarchy-local-ai validate .` (and `--online`) and `./tests/engine-test.sh`, delete this file, and squash the WIP commit.
10. Show the user the PR text and ask before opening the PR on `omacom/omarchy-local-ai`. Follow the style of upstream PR #81: a short context paragraph, acceptance bullets, then what was not tested. State that the 32K long-context measurement was skipped on a 32 GB Mac because it exhausts memory.

Credit: joshuaswarren/omarchy-mlx and joshuaswarren/mesa-1 (the MLX Vulkan backend and the Honeykrisp coopmat ICD).
