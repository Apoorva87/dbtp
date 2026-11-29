<!-- SPDX-License-Identifier: MIT -->
# AArch64 count runs

`dbtp run <workload> --tool dynamorio --mode count` writes `counts.json` and
keeps collector output under `raw/`. A native invocation supplies the stdout
identity check. The record contains no duration. Run `dbtp check <run-dir>` to
check closure, `dbtp analyze <run-dir>` for aggregate counts, or
`dbtp report <run-dir>` for an interactive instruction profile.

The report ranks blocks by executed instructions within the selected module
scope. Application and shared-cache counts are available individually or
together as workload code. Profiler code has its own view. Source links use
local debug line tables with a matching Mach-O UUID and files inside the
workload's configured `source_roots`.

## Collector input

The collector writes `dbtp.blocks/1` with `modules`, `coverage` and `blocks`.
Module IDs are local to the capture. Match code using path and Mach-O UUID.
A shared-cache module also carries `cache_uuid` and `os_build`. Modules with
`role: "tool"` stay in the raw data and the normalized block list. The workload
projections exclude them. Coverage includes thread IDs, excluded images, the
start point, and signal and fault counts. Unknown signal and fault counts are
`null`. When available, `skipped_instruction_executions` maps each excluded
image to skipped dynamic instructions. Missing counts mean unknown.

A block carries its module ID, byte offset from module load, captured size in
bytes, execution count, and ordered instructions with their individual offsets
and eight-digit hex encodings. Blocks may overlap or be noncontiguous. The
optional collector metrics are static values for one execution. Assembly text
from a collector is only a debugging aid.

## Normalized record

| Field | Meaning |
| --- | --- |
| `schema` | `dbtp.counts/1` |
| `run` | Run ID, collector and its SHA-256, workload, working directory, exact argv, workload binary and spec hashes, hashes of input files, code-path environment and stdout SHA-256 |
| `classifier` | Canonical decoder version, classification-rule version and rule source SHA-256 |
| `modules`, `coverage` | Collector identities and coverage with function ranges where local Mach-O symbols are available |
| `blocks` | Original instruction offsets, size, executions and a SHA-256 of the ordered words serialized as little-endian 32-bit values |
| `instructions` | Executions summed over every block containing each module/offset/encoding and its canonical classification |
| `encoding_conflicts` | Observed addresses with multiple encodings |
| `summary` | Dynamic class mix, counted values, extra upper bounds and unquantified metrics |
| `hot_blocks`, `hot_50_count` | Reconstructed blocks ranked by executed instructions and the shortest prefix reaching 50% |
| `cross_check` | Static collector metrics compared against the shared definitions, with differences and incomparable metrics |

Distinct encodings at the same address are retained. A block begins at a
recorded entry, a direct branch target, the instruction after a branch, an
address gap or a count change. Equal dynamic shares are ordered by module
identity and offset. Each executed instruction contributes to one primary class.

FLOPs use one per lane for add, subtract, multiply, divide and square root,
and two for FMA. Comparisons, min/max, abs/neg, rounding and reciprocal
estimates contribute zero. Bytes describe architectural load/store accesses.
A prefetch contributes zero bytes. Literal loads count the accessed width.
A pair or register-list operation contributes one instruction and all of its
accessed bytes. `DC ZVA` writes the reported zero-block size. The legacy
DynamoRIO counter reports the operand size for this opcode, so write-byte
cross-checks for its blocks are listed as incomparable. Conditional CAS and
store-exclusive writes contribute up to their access width. Predicated or
scalable operations report upper bounds where the instruction and vector
geometry permit. Unquantified operations retain their instruction counts.

## Checking separate runs

`dbtp check <run-dir> --repeat <second-run-dir>` compares per-address counts
by function for the binary and the workload modules listed in the workload
spec. Exact means the two captures agree, with zero recorded signal or fault
events. Varying functions show the minimum and maximum dynamic totals and
the per-instruction differences. Unsymbolized code has no exact function
claim.

`dbtp check <run-dir> --timing <timing.json>` accepts a separate
`dbtp.timing/1` record with `method: "native"`, its own `run` identity,
the observed module identities and nonempty `samples_ns`. The join compares
spec, binary, declared input hashes, argv, working directory, environment,
stdout and module identities. Set `count_inputs` for scripts, models or
files the command opens indirectly, and `count_modules` for additional
workload images whose functions should be checked. Matching records identify
the same program and inputs. QEMU guest counts cannot join macOS timing.
