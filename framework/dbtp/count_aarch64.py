# SPDX-License-Identifier: MIT
"""Canonical AArch64 classification for count runs."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

WORD = re.compile(r"[0-9a-f]{8}\Z")
ROW = re.compile(r"^\s*[0-9a-f]+:\s+([0-9a-f]{8})\s+(\S.*)$")
REGISTER = re.compile(r"\b(?:[wxqdsbhv](?:\d+|zr)|sp)\b")

INTEGER = frozenset("""add adds sub subs adc adcs sbc sbcs neg negs cmp cmn and ands orr eor bic bics
    orn eon tst lsl lsr asr ror lslv lsrv asrv rorv extr sbfm ubfm bfm mov movn movz movk
    csel csinc csinv csneg ccmp ccmn cset csetm clz cls rbit rev rev16 rev32
    abs sqadd uqadd sqsub uqsub saddl uaddl ssubw usubw shl sshr ushr addp andv
    smax smin umax umin sshl ushl sqshl uqshl xtn sqxtn uqxtn lsl ldadd""".split())
MULTIPLY = frozenset("""mul madd msub mneg smull umull smulh umulh smaddl umaddl smsubl umsubl
    sdiv udiv mla mls smull2 umull2 smlal umlal sdot udot usdot""".split())
FP = dict.fromkeys("fadd faddp fsub fmul fmulx fdiv fsqrt fnegmul fnmul fabd".split(), 1)
FP.update(dict.fromkeys("fmadd fmsub fnmadd fnmsub fmla fmls fmlal fmlal2 fmlsl fmlsl2 bfmlalb bfmlalt".split(), 2))
FP.update({"fmlalb": 2, "fmlalt": 2, "fmlslb": 2, "fmlslt": 2, "bfmmla": 4, "fmmla": 4})
FP_OTHER = frozenset("""fcmp fcmpe fccmp fccmpe fcsel fmax fmin fmaxnm fminnm fmaxp fminp
    fmaxnmp fminnmp fmaxv fminv fmaxnmv fminnmv fabs fneg frecpe frecps frecpx frsqrte frsqrts
    facge facgt fcmeq fcmge fcmgt fcmle fcmlt""".split())
LOAD = re.compile(r"(?:ldr|ldur|ldtr|ldar|ldapr|ldxr|ldaxr)(?:b|h|sb|sh|sw)?\Z")
STORE = re.compile(r"(?:str|stur|sttr|stlr|stlur)(?:b|h)?\Z")
ATOMIC = re.compile(r"(?:cas(?:p)?|swp|ldadd|ldclr|ldeor|ldset|ldsmax|ldsmin|ldumax|ldumin|"
                    r"stadd|stclr|steor|stset|stsmax|stsmin|stumax|stumin)(?:al|a|l)?[bh]?\Z")
BRANCH = frozenset("b bl br blr cbz cbnz tbz tbnz ret braa braaz brab brabz blraa blraaz blrab blrabz retaa retab eret".split())
PRECISION = {"b": "fp8", "h": "fp16", "s": "fp32", "d": "fp64"}
VERSION = "aarch64/1"


@dataclass(frozen=True)
class Instruction:
    primary: str
    loads: int = 0
    stores: int = 0
    bytes_read: int | None = 0
    bytes_written: int | None = 0
    flops: int | None = 0
    precision: str | None = None
    lane_ops: int = 0
    bound: bool = False


def decode_words(encodings):
    words = sorted(set(encodings))
    if not all(WORD.fullmatch(word) for word in words):
        raise ValueError("Expected eight lowercase hex digits per AArch64 word")
    llvm = ["xcrun", "llvm-objdump"]
    try:
        version = subprocess.check_output([*llvm, "--version"], text=True).splitlines()[0]
        if not words:
            return version, {}
        with TemporaryDirectory(prefix="dbtp-decode-") as tmp:
            src, obj = Path(tmp) / "words.s", Path(tmp) / "words.o"
            src.write_text(".text\n" + "".join(f".inst 0x{word}\n" for word in words))
            subprocess.run(["xcrun", "clang", "-arch", "arm64", "-c", src, "-o", obj], check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            output = subprocess.check_output([*llvm, "-d", "-M", "no-aliases",
                                              "--mattr=+lse,+sve,+sme,+fullfp16,+bf16,+pauth,+rcpc-immo", obj], text=True)
    except subprocess.CalledProcessError as error:
        raise ValueError("Canonical AArch64 disassembly failed with the installed Xcode tools") from error
    decoded = {}
    for line in output.splitlines():
        if match := ROW.match(line):
            word, text = match.groups()
            decoded[word] = " ".join(text.split(";", 1)[0].split())
    if decoded.keys() != set(words):
        raise ValueError("Canonical disassembly did not account for each captured instruction encoding")
    return version, decoded


def table_sha256():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def width(register):
    return {"w": 4, "x": 8, "q": 16, "d": 8, "s": 4, "h": 2, "b": 1}.get(register[0])


def vector_shape(suffix, operands):
    return re.search(r"(\d+)([bhsd])\Z", suffix) or re.search(r"\bv\d+\.(\d+)([bhsd])\b", operands)


def memory(name, suffix, operands, shape, vl, zero_block_bytes):
    registers = REGISTER.findall(operands.split("[", 1)[0])
    first = width(registers[0]) if registers else None
    if name == "prfm" or name == "prfum":
        return Instruction("prefetch")
    if name == "dc" and operands.startswith("zva,"):
        return Instruction("store", stores=1, bytes_written=zero_block_bytes)
    if re.fullmatch(r"(?:ld|st)[1-4](?:r)?", name):
        load = name.startswith("ld")
        register_list = operands.partition("{")[2].partition("}")[0]
        count = len(re.findall(r"\b[vz]\d+", register_list))
        if not count:
            return Instruction("load" if load else "store", loads=int(load), stores=int(not load),
                               bytes_read=None if load else 0, bytes_written=None if not load else 0)
        if "-" in register_list:
            ends = re.findall(r"\b[vz](\d+)", register_list)
            count = (int(ends[-1]) - int(ends[0])) % 32 + 1 if len(ends) == 2 else count
        scalable = bool(re.search(r"\bz\d+", register_list))
        element = re.search(r"[bhsd]", suffix)
        scalar_bytes = width(element[0]) if element else None
        lane = bool(re.search(r"}\s*\[\d+\]", operands))
        if scalable:
            size = count * (vl or 256)
        elif scalar_bytes and (lane or name.endswith("r")):
            size = count * scalar_bytes
        elif shape:
            size = count * int(shape[1]) * width(shape[2])
        else:
            size = None
        return Instruction("load" if load else "store", loads=int(load), stores=int(not load),
                           bytes_read=size if load else 0, bytes_written=size if not load else 0,
                           bound=scalable)
    if name in {"ldraa", "ldrab", "ldapr", "ldapurb", "ldapurh", "ldapursb", "ldapursh", "ldapursw", "ldapur"}:
        size = 1 if name.endswith("b") and name != "ldrab" else 2 if name.endswith("h") else 4 if name.endswith("sw") else first
        return Instruction("load", loads=1, bytes_read=size)
    if name in {"ldp", "ldnp", "ldpsw", "ldxp", "ldaxp", "stp", "stnp"}:
        load = name.startswith("ld")
        size = 8 if name == "ldpsw" else 2 * first if first is not None else None
        return Instruction("load" if load else "store", loads=int(load), stores=int(not load),
                           bytes_read=size if load else 0, bytes_written=size if not load else 0)
    if re.fullmatch(r"stl?x(?:r[bh]?|p)", name):
        last = width(registers[1]) if len(registers) > 1 else None
        size = 1 if name.endswith("b") else 2 if name.endswith("h") else (
            (2 if name.endswith("p") else 1) * last if last is not None else None)
        return Instruction("store", stores=1, bytes_written=size, bound=True)
    if ATOMIC.fullmatch(name):
        size = 1 if name.endswith("b") else 2 if name.endswith("h") else first
        if name.startswith("casp") and size is not None:
            size *= 2
        return Instruction("atomic", loads=1, stores=1, bytes_read=size, bytes_written=size,
                           bound=name.startswith("cas"))
    if LOAD.fullmatch(name) or STORE.fullmatch(name):
        load = name.startswith("ld")
        size = 1 if name.endswith("b") else 2 if name.endswith("h") else 4 if name.endswith("sw") else first
        return Instruction("load" if load else "store", loads=int(load), stores=int(not load),
                           bytes_read=size if load else 0, bytes_written=size if not load else 0)
    return None


def classify(text, *, sve_vl_bytes=None, sme_svl_bytes=None, zero_block_bytes=None):
    opcode, _, operands = text.lower().partition(" ")
    name, _, suffix = opcode.partition(".")
    shape = vector_shape(suffix, operands)
    scalable = bool(re.search(r"\b(?:z\d+|za\d*|p\d+)\b", operands))
    if (mem := memory(name, suffix, operands, shape, sve_vl_bytes, zero_block_bytes)) is not None:
        return mem
    if name in BRANCH or opcode.startswith(("b.", "bc.")):
        branch = "call" if name.startswith("bl") else "return" if name.startswith("ret") or name == "eret" else (
            "indirect" if name.startswith("br") else "unconditional" if opcode == "b" else "conditional")
        return Instruction("branch_" + branch)
    if name in {"fmopa", "fmops", "bfmopa", "bfmops", "smopa", "umopa", "sumopa", "usmopa"}:
        element = re.search(r"\bza\d*\.([hsd])", operands)
        lanes = (sme_svl_bytes or 256) // width(element[1]) if element else None
        fp = name.startswith(("f", "bf"))
        source = re.search(r"\bz\d+\.([bhsd])", operands)
        inputs = "bf16" if name.startswith("bf") else PRECISION.get(source[1]) if source else None
        terms = width(element[1]) // width(source[1]) if element and source else None
        return Instruction("sve_sme", flops=2 * lanes * lanes * terms if fp and terms and lanes else (
                               None if fp else 0),
                           precision=inputs, bound=True)
    if name in FP:
        elem = shape[2] if shape else (
            suffix[-1] if suffix and suffix[-1] in PRECISION else (
                match[1] if (match := re.search(r"\b([bhsd])\d+\b|\bz\d+\.([bhsd])", operands)) and match[1]
                else match[2] if match else None))
        scalar = re.match(r"^[bhsd]\d+\b", operands) is not None
        lanes = (sve_vl_bytes or 256) // width(elem) if scalable and elem else (
            1 if scalar else int(shape[1]) if shape else None)
        if name in {"fmlal", "fmlal2", "fmlsl", "fmlsl2"}:
            # Widening NEON forms operate on as many inputs as output lanes.
            elem = "h"
        return Instruction("sve_sme" if scalable else "fp_scalar" if scalar else "fp_vector" if shape else "fp_scalar",
                           flops=FP[name] * lanes if lanes is not None else None,
                           precision="bf16" if name.startswith("bf") else PRECISION.get(elem),
                           bound=scalable)
    if name in FP_OTHER or name.startswith("frint"):
        return Instruction("fp_other")
    if name.startswith(("fcvt", "scvt", "ucvt", "bfcvt")) or name == "fmov":
        return Instruction("fp_convert_move")
    if name in INTEGER or name in MULTIPLY:
        if scalable:
            return Instruction("sve_sme")
        if shape:
            return Instruction("integer_simd", lane_ops=int(shape[1]))
        return Instruction("integer_mul_div" if name in MULTIPLY else "integer_alu")
    if name in {"ins", "dup", "umov", "smov", "movi", "mvni", "ext", "tbl", "tbx", "zip1", "zip2", "uzp1",
                "uzp2", "trn1", "trn2"}:
        return Instruction("simd_move")
    if name in {"mrs", "msr", "sys", "sysl", "isb", "dmb", "dsb", "hint", "nop", "svc", "brk", "dc", "ic"}:
        return Instruction("system")
    if opcode in {".long", ".word", "<unknown>", "udf"}:
        return Instruction("undecoded", loads=0, stores=0, bytes_read=None, bytes_written=None, flops=None)
    return Instruction("other")


def direct_target(word, offset):
    value = int(word, 16)
    if value & 0x7c000000 == 0x14000000:  # B, BL
        bits, shift = 26, 0
    elif value & 0xff000000 == 0x54000000 or value & 0x7e000000 == 0x34000000:
        bits, shift = 19, 5                # B.cond, CBZ, CBNZ
    elif value & 0x7e000000 == 0x36000000:
        bits, shift = 14, 5                # TBZ, TBNZ
    else:
        return None
    imm = (value >> shift) & ((1 << bits) - 1)
    sign = 1 << (bits - 1)
    return offset + 4 * ((imm ^ sign) - sign)
