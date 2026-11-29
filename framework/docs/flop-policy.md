# FLOP and byte counting policy

One definition for every backend (Frida, DynamoRIO, QEMU). A tool that cannot follow a rule says so
in its report instead of using its own rule. Written 2026-11-29 after the review found the tools
disagreeing by definition (`fmax.4s`: DynamoRIO 0, QEMU 4; `frecps.4s`: 8 vs 4; `fmlal.4s`: 0 vs 8).
The baseline is what Frida already counted; the rest are decisions, marked as such.

## FLOPs

A FLOP is one floating-point add, subtract, multiply, divide or square root on one element.
Counts are per active lane. For predicated SVE/SME code, a tool that cannot read the governing
predicate counts all lanes and says so.

| Instructions | FLOPs per lane (or per element) |
|---|---|
| `fadd` `fsub` `fmul` `fnmul` `fdiv` `fsqrt` `fabd` | 1 |
| `fmadd` `fmsub` `fnmadd` `fnmsub`, `fmla` `fmls` (vector, by-element, scalar, SVE) | 2 |
| `frecps` `frsqrts` (Newton steps, fused multiply-subtract) | 2 (decision) |
| `faddp` (pairwise) | 1 per output lane |
| `faddv` (tree reduction) | lanes − 1 per instruction |
| `fadda` (ordered accumulate into a scalar) | lanes per instruction |
| `fmlal` `fmlal2` `fmlsl` `fmlsl2`, `bfmlalb` `bfmlalt` | 2 per output lane |
| `fcmla` | 2 per lane |
| `fcadd` | 1 per lane |
| `bfdot`, `fdot` | 2 per product (`bfdot v.4s` = 4 lanes × 2 products × 2 = 16) |
| `bfmmla` | 2 per product (`.4s` = 4 outputs × 4 products × 2 = 32) |
| SME `fmopa` `fmops` `bfmopa` `bfmops` | 2 per ZA element per product; non-widening 1 product, widening (`.h` → `za.s`) 2 products, so 4 per element |
| SME2 multi-vector forms (`vgx2`, `vgx4`, `{z0.s-z3.s}`) | the single-vector count × the group size |

Not counted (0), each a decision:

- `fmax` `fmin` `fmaxnm` `fminnm` and their pairwise and across-vector forms
- compares (`fcmp`, `fcm*`, `facge`, ...), `fabs`, `fneg`, moves
- conversions (`fcvt*`, `scvtf`, `ucvtf`, `bfcvt*`) and rounding (`frint*`)
- estimates (`frecpe` `frsqrte` `frecpx`) and SVE trig helpers (`ftmad` `ftssel` `fexpa`)

## Bytes

Logical bytes the instruction architecturally reads or writes:

- Prefetches (`prfm`, `prfum`, SVE `prf*`) count 0.
- `ldp`/`stp` and multi-register `ld1`–`ld4`/`st1`–`st4` count every register; lane and replicate
  forms count the element size times the elements accessed.
- Atomics (`swp*`, `cas*`, `casp*`, `ld<op>*`) count one load and one store of the access size
  (`b` = 1, `h` = 2, `w`/32-bit register = 4, `x` = 8, `casp` twice that).
- `dc zva` stores one block of `4 << DCZID_EL0.BS` bytes (64 on the M4).
- MOPS `cpy*`/`set*` count the bytes each step processes (the change in the size register).
