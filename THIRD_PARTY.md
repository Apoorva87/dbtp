# Third-party dependencies

Project source is MIT licensed. Bootstrap fetches the components below and
builds binaries locally. Follow each component's upstream notices, including
submodule and guest-package licenses.

| Component | Pin | License |
| --- | --- | --- |
| [Frida Gum ARM64 devkit](https://github.com/frida/frida/releases/tag/17.28.1) | 17.28.1 | wxWindows Library Licence |
| [DynamoRIO](https://github.com/DynamoRIO/dynamorio/blob/91436532c0ebdf440d429f8d415c3de16c9f3ea8/License.txt) | `91436532c0ebdf440d429f8d415c3de16c9f3ea8` | BSD-3-Clause, with upstream file-specific exceptions |
| [QEMU](https://github.com/qemu/qemu/blob/9751c62358073580cbf330a4df22077a7c6a407c/COPYING) | `9751c62358073580cbf330a4df22077a7c6a407c` | GPL-2.0-or-later, with file-specific terms |
| [Debian guest image](https://cloud.debian.org/images/cloud/trixie/20261123-2671/) | Debian 13 ARM64 nocloud, `20261123-2671` | Per-package licenses in the guest's copyright files |
| [TensorFold](https://github.com/ashhart/TensorFold/tree/f2392a01cf90661bbc2754cb8595c3ac201cbb12) | `f2392a01cf90661bbc2754cb8595c3ac201cbb12` | Apache-2.0 |
| [Qwen3.5-2B-MLX-4bit](https://huggingface.co/mlx-community/Qwen3.5-2B-MLX-4bit/tree/93760be4f1f69842a46bc13dbdc0f19e291392a3) | `93760be4f1f69842a46bc13dbdc0f19e291392a3` | Apache-2.0 |
| [SmolLM2-135M-Instruct](https://huggingface.co/mlx-community/SmolLM2-135M-Instruct/tree/422de227b90002f443a21a58b1087f6ee7632731) | `422de227b90002f443a21a58b1087f6ee7632731` | Apache-2.0 |
| [NetworkX](https://pypi.org/project/networkx/) | `framework/requirements-graph.txt` | BSD-3-Clause |
| [Perfetto UI](https://ui.perfetto.dev/) | Hosted service, only used when opened | Apache-2.0 |

The MIT-licensed QEMU plugin source builds against QEMU's GPL-2.0-or-later
plugin API. Binaries built from it fall under GPL-2.0-or-later. The plugin
header and compiled plugin are supplied by the local build workflow.

The three patches in `dynamorio/scripts/patches/` modify DynamoRIO files
under DynamoRIO's BSD-3-Clause terms.

## Locked Python packages

The pinned packages below include MLX, MLX Metal and MLX-LM. The full
platform wheel hashes are recorded in `workloads/w8-mlx-lm.requirements.txt`.
Release-specific license metadata comes from the packages on PyPI.

| Package | Version | License |
| --- | --- | --- |
| [annotated-doc](https://pypi.org/project/annotated-doc/0.0.7/) | 0.0.7 | MIT |
| [annotated-types](https://pypi.org/project/annotated-types/0.8.0/) | 0.8.0 | MIT |
| [anyio](https://pypi.org/project/anyio/4.16.0/) | 4.16.0 | MIT |
| [click](https://pypi.org/project/click/8.5.1/) | 8.5.1 | BSD-3-Clause |
| [filelock](https://pypi.org/project/filelock/4.3.2/) | 4.3.2 | MIT |
| [fsspec](https://pypi.org/project/fsspec/2026.9.0/) | 2026.9.0 | BSD-3-Clause |
| [h11](https://pypi.org/project/h11/0.16.0/) | 0.16.0 | MIT License |
| [hf-xet](https://pypi.org/project/hf-xet/1.8.0/) | 1.8.0 | Apache-2.0 |
| [httpcore2](https://pypi.org/project/httpcore2/2.16.2/) | 2.16.2 | BSD-3-Clause |
| [httpx2](https://pypi.org/project/httpx2/2.16.2/) | 2.16.2 | BSD-3-Clause |
| [huggingface-hub](https://pypi.org/project/huggingface-hub/2.5.0/) | 2.5.0 | Apache Software License |
| [idna](https://pypi.org/project/idna/3.20/) | 3.20 | BSD-3-Clause |
| [jinja2](https://pypi.org/project/jinja2/3.1.6/) | 3.1.6 | BSD License |
| [markdown-it-py](https://pypi.org/project/markdown-it-py/4.3.0/) | 4.3.0 | MIT License |
| [markupsafe](https://pypi.org/project/markupsafe/3.0.4/) | 3.0.4 | BSD-3-Clause |
| [mdurl](https://pypi.org/project/mdurl/0.1.2/) | 0.1.2 | MIT License |
| [mlx](https://pypi.org/project/mlx/0.32.5/) | 0.32.5 | MIT |
| [mlx-lm](https://pypi.org/project/mlx-lm/0.32.2/) | 0.32.2 | MIT |
| [mlx-metal](https://pypi.org/project/mlx-metal/0.32.5/) | 0.32.5 | MIT |
| [numpy](https://pypi.org/project/numpy/2.5.5/) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [packaging](https://pypi.org/project/packaging/26.4/) | 26.4 | Apache-2.0 OR BSD-2-Clause |
| [protobuf](https://pypi.org/project/protobuf/7.36.2/) | 7.36.2 | 3-Clause BSD License |
| [pydantic](https://pypi.org/project/pydantic/2.14.4/) | 2.14.4 | MIT |
| [pydantic-core](https://pypi.org/project/pydantic-core/2.50.5/) | 2.50.5 | MIT |
| [pygments](https://pypi.org/project/pygments/2.21.0/) | 2.21.0 | BSD-2-Clause |
| [pyyaml](https://pypi.org/project/pyyaml/6.0.4/) | 6.0.4 | MIT License |
| [regex](https://pypi.org/project/regex/2026.11.25/) | 2026.11.25 | Apache-2.0 AND CNRI-Python |
| [rich](https://pypi.org/project/rich/15.0.0/) | 15.0.0 | MIT License |
| [safetensors](https://pypi.org/project/safetensors/0.8.0/) | 0.8.0 | Apache Software License |
| [sentencepiece](https://pypi.org/project/sentencepiece/0.2.3/) | 0.2.3 | Apache-2.0 |
| [shellingham](https://pypi.org/project/shellingham/1.5.4/) | 1.5.4 | ISC License (ISCL) |
| [tokenizers](https://pypi.org/project/tokenizers/0.23.3/) | 0.23.3 | Apache Software License |
| [tqdm](https://pypi.org/project/tqdm/4.70.1/) | 4.70.1 | MPL-2.0 AND MIT |
| [transformers](https://pypi.org/project/transformers/5.24.1/) | 5.24.1 | Apache 2.0 License |
| [truststore](https://pypi.org/project/truststore/0.10.5/) | 0.10.5 | MIT |
| [typer](https://pypi.org/project/typer/0.29.3/) | 0.29.3 | MIT |
| [typing-extensions](https://pypi.org/project/typing-extensions/4.16.0/) | 4.16.0 | PSF-2.0 |
| [typing-inspection](https://pypi.org/project/typing-inspection/0.4.5/) | 0.4.5 | MIT |


The [captured Metal shader views](docs/reports/gpu/) display shader source
from the TensorFold revision above. The pages carry the
[Apache 2.0 license](docs/reports/gpu/tensorfold-license.txt),
[upstream notice](docs/reports/gpu/third-party.txt) and
[MIT notice for earlier code](docs/reports/gpu/tensorfold-mit.txt).
