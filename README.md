# dbtp

dbtp — a dynamic binary translation (DBT) profiler.

[Project site and quick start](https://apoorva87.github.io/dbtp/)

dbtp profiles programs on Apple silicon. It records native CPU work with
Frida Gum or DynamoRIO, Linux guest CPU work with QEMU TCG, and Metal compute
dispatches with the Frida and DynamoRIO backends. The CLI checks that the
instrumented workload produced the expected output and generates browser
reports and Perfetto traces.

## Quick start

Use an M-series Mac with macOS 26, Xcode command-line tools, and Python 3.11.
Leave SIP enabled. The commands below run without sudo and prepare
project-local binaries for profiling. The stock system Python may be
protected from instrumentation.

    make check
    sh bootstrap/build.sh frida
    make -C workloads bin/w1_scalar
    framework/bin/dbtp list
    workloads/bin/w1_scalar

The commands above check the source tree, build both Frida hooks and run a
native baseline. To build a CPU profiling report, install uv, CMake and Ninja.
The CLI and the graph environment use Python 3.11.

    uv venv --python python3.11 framework/.venv
    uv pip install --python framework/.venv/bin/python --require-hashes -r framework/requirements-graph.txt
    sh bootstrap/build.sh dynamorio
    framework/bin/dbtp run w1_scalar --tool dynamorio --mode cpu

Open the report path printed by dbtp.

## Known limits

- On macOS 26, the stock Frida Gum devkit can stall in CPU Stalker mode.
- The Frida Metal hook marks MLX captures incomplete when library provenance
  is unavailable. In the tested workloads this affected two fused GEMM
  pipelines in `w6_mlx` and five pipelines in `w8_smollm2`.

## Additional backends and models

- QEMU's host build uses Python 3.14, Ninja, pkg-config, GLib, pixman,
  libslirp and Capstone.
  Run `sh bootstrap/build.sh qemu`, then `sh bootstrap/build.sh guest`.
  Follow the [guest preparation steps](docs/run-guide.html#qemu) before
  running a Linux workload.
- MLX workloads use Python 3.14 in `workloads/.venv`. Use the Python 3.11
  bootstrap launcher, `python3.11 bootstrap/fetch.py python`, to create
  that environment and install the locked MLX stack. Fetch the SmolLM2 model
  with `python3.11 bootstrap/fetch.py smollm`.
- Qwen uses the pinned TensorFold checkout and its compatible Zig toolchain.
  Run `sh bootstrap/build.sh tensorfold` and `python3.11 bootstrap/fetch.py qwen`.
  The source checkout and model are fetched independently. The public build uses
  upstream TensorFold with its stock build configuration. The experiment used a
  locally adjusted Metal build, so runtime and availability can differ.

Use `python3.11 bootstrap/fetch.py --plan TARGET` to display expected download
sizes. Git transport and Python wheel sizes are estimates. Package archives
and model files are verified by hash, and Git checkouts use verified commits.

## Checking changes

`make check` runs the repository privacy scan, unit tests and the static Metal
fixture checks offline. A live Metal fixture requires the Frida hook and the
MLX metallib. See the [run guide](docs/run-guide.html),
[design](docs/design.html) and [visualization guide](docs/visualization.html)
for commands and interpretation. See [third-party licenses](THIRD_PARTY.md)
for upstream terms.


## Reviewed reports

See [profiling evidence](https://apoorva87.github.io/dbtp/reports/) for the
w1 and w2 exact-count and sampled CPU views, the application-module
Frida/DynamoRIO agreement, and the historical and diagnostic GPU replay.
The evidence page records coverage and the remaining whole-step prediction gaps.

For CPU instruction counts, build the same workload binaries used in ordinary
CPU mode and use the count collector for your backend.

```sh
sh bootstrap/build.sh dynamorio
framework/bin/dbtp run w1_scalar --tool dynamorio --mode count
sh bootstrap/build.sh frida
framework/bin/dbtp run w2_neon --tool frida --mode count
```

Frida count mode focuses on w1 and w2 and follows the initial thread of the
main executable from entry to its exit handler. The archived agreement used
the Frida client build fingerprint in the evidence receipts. For fields and
coverage semantics, see [AArch64 count runs](framework/dbtp/counts-schema.md).
