# SPDX-License-Identifier: MIT
"""Extract launch shapes and describe Qwen 2B's logical work and replay bindings."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

ROOT = Path('tensorfold/src/zig/kernels/metal/qwen3_5')
DESCRIPTIONS = {
    'embed': ('Embedding', 'Look up a token and unpack its quantized embedding.'),
    'norm': ('Normalization', 'Add the residual and apply RMS normalization.'),
    'norm_nores': ('Normalization', 'Apply RMS normalization without a residual.'),
    'head_norm': ('Normalization and layout', 'Normalize each query or key head and repack it.'),
    'gdn_pre': ('Recurrent preparation', 'Convolve Q/K/V and prepare the recurrent decay and update gates.'),
    'gdn_chain': ('Recurrent update', 'Update the per-head recurrent matrix and project its output.'),
    'gdn_post': ('Recurrent readout', 'Normalize the recurrent output and gate it with the Z projection.'),
    'mlp_act': ('Activation', 'Apply SiLU to the gate and multiply it by the up projection.'),
    'queries': ('Rotary embedding', 'Rotate query pairs and place them in attention order.'),
    'keys': ('KV cache write', 'Rotate keys and append key/value rows to the cache.'),
    'attn_partial': ('Attention', 'Compute causal QK scores and accumulate a partial softmax-weighted value.'),
    'attn_merge': ('Attention reduction', 'Merge chunk maxima, normalizers and partial values.'),
    'attention_gate': ('Activation', 'Apply the sigmoid attention gate and write the result.'),
}

def kernel_key(name):
    match = re.match(r'custom_kernel_qwen35_(qmm_\d+_\d+|gdn_chain|gdn_pre|gdn_post|norm_nores|norm|mlp_act|attn_partial|attn_merge)_', name)
    return match[1] if match else name.removeprefix('qwen35_')

def inline(fmt, *values):
    return {'hex': struct.pack('<'+fmt, *values).hex()}

def binding_list(key, grid, phase, known=None):
    """known: launch parameters decoded from the captured inline constants (rows, past, decode)."""
    known = known or {}
    x,y,z = grid
    # The one-row decode shape and 29-token fill come from the HTTP and lane receipts.
    past = known.get('past', 52 if phase == 'decode' else 0)
    if key.startswith('qmm_'):
        n,k = map(int,key.split('_')[1:])
        rows = known.get('rows', 1 if y==1 else 29 if phase=='prefill' else y*8)
        weight=n*k//2
        affine=n*k//64*2
        buffers=[rows*k*2,inline('2i', rows, k),weight,affine,affine,inline('f',1),rows*n*2]
        return rows,buffers,(2*rows*n*k,rows*k*2+weight+2*affine,rows*n*2,'Logical GEMM and unique tensor footprint. Dequantization, padded work, rereads and cache traffic are extra.')
    if key in ('norm','norm_nores'):
        row=y*4096
        return y,([row,row,4096,inline('f',1e-6),row,row] if key=='norm' else [row,4096,inline('f',1e-6),row]),((5 if key=='norm' else 4)*2048*y, row*(2 if key=='norm' else 1)+4096,row*(2 if key=='norm' else 1),'Approximate scalar RMS arithmetic. Reduction and reciprocal square root are not counted at hardware granularity.')
    if key=='mlp_act':
        return y,[2*x*y]*3,(3*x*y,4*x*y,2*x*y,'Three basic operations per element. Exponential and division do not have a fixed hardware FLOP equivalence.')
    if key=='attention_gate':
        return y,[2*x*y,4*x*y,2*x*y],(2*x*y,4*x*y,2*x*y,'Basic scalar operations only. Exponential and division are excluded.')
    if key=='embed':
        return y,[4*y,1024,64,64,4096*y],(4096*y,1156*y,4096*y,'Logical unpack/dequantize for 2,048 values. Reads assume a unique embedding row per token.')
    if key=='head_norm':
        heads=2 if x in (128,384,3712,4096) else 8
        rows=x//(64*heads)
        # A dispatch of 4096 threads is ambiguous (8 rows of queries or 32 rows of keys).
        stride=heads*256*(2 if heads==8 else 1)
        return rows,[rows*stride*2,512,rows*heads*512,inline('4I',rows,heads,stride,512 if heads==8 else 256)],(4*rows*heads*256,rows*heads*512+512,rows*heads*512,'Logical unique input/output elements. Startup grid 4096 is interpreted as the 32-row key variant.')
    if key=='queries':
        n=x*y*z*2
        return z,[n,n,inline('4I',past,z,0,0)],(4*64*y*z,n,n,'Logical BF16 payload and rotary arithmetic, excluding trigonometry.')
    if key=='keys':
        n=x*y*z*2
        return z,[n,n,2048*y*x*2,2048*y*x*2,inline('4I',past,2048,0,0)],(4*64*y*z,2*n,2*n,'Logical BF16 KV payload and rotary arithmetic, excluding trigonometry.')
    if key=='gdn_pre':
        conv=6144
        windows=struct.pack('<'+'i'*(4*z),*(r+i for r in range(z) for i in range(4)))
        buffers=[conv*z*2,conv*3*2,conv*4*2,{'hex':windows.hex(),'device':True},z*32,z*32,64,32,z*4096,z*4096,z*4096,z*64,z*32,z*conv*6]
        return z,buffers,(8*conv*z,conv*2*(z+7)+80*z+96,3*z*4096+96*z+z*conv*6,'Convolution multiply-add work only. Read estimate includes unique convolution and gating inputs. Gating FLOPs are excluded.')
    if key=='gdn_chain':
        rows=known.get('rows', 29 if phase=='prefill' else 1)
        # The constant's second field is the shader's save_all flag: it stores the state on
        # save_all || node + 1 == W, so one matrix per row with save_all and one matrix otherwise.
        save_all=known.get('decode', phase=='decode')
        state=16*128*128*4
        state_output=state*(rows if save_all else 1)
        output=rows*4096
        return rows,[output]*3+[rows*64,rows*32,state,inline('2i',rows,int(save_all)),output,state_output],(7*16*128*128*rows,state+rows*(3*4096+96),state_output+output,'Logical recurrent state and tensor footprint. Phase supplies the rows and save-all flag when constants are unavailable.')
    if key=='gdn_post':
        n=4096*z
        return z,[n,n,256,inline('f',1e-6),n],(7*2048*z,2*n+256,n,'Approximate logical arithmetic and tensor footprint, excluding transcendental operations.')
    if key in ('attn_partial','attn_merge'):
        rows=z//2 if key=='attn_partial' else z
        chunks=y if key=='attn_partial' else 1
        dims=inline('8i',past,rows,2048,chunks,0,rows,0,0)
        partial=rows*8*chunks*4
        values=partial*256
        if key=='attn_partial':
            keys=sum(past+i+1 for i in range(rows))
            return rows,[rows*4096,2048*1024,2048*1024,inline('f',1/16),dims,partial,partial,values],(4*8*256*keys,rows*4096+2048*(past+rows),2*partial+values,'Approximate dot and value-weighting work at representative context. Cache and softmax work are excluded.')
        return rows,[partial,{'fill_float':1.0,'bytes':partial},values,dims,rows*4096],((2*257*chunks+256)*8*rows,2*partial+values,rows*4096,'Logical partial tensors. Approximate basic merge arithmetic, excluding exponentials and maximum reduction.')
    raise ValueError(key)

def read_capture(path):
    data=json.loads(path.read_text())
    for item in data['kernels']:
        for shape in item['shapes']:
            yield (item['function'],'all',tuple(shape['grid']),tuple(shape['group'])),shape['count'],item

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--w7',type=Path,required=True)
    p.add_argument('--w6',type=Path,required=True)
    p.add_argument('--capture',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    w6=0
    for line in args.w6.open():
        feat=re.search(r'gemm M=(\d+) N=(\d+) K=(\d+) batch=(\d+) flops=(\d+)',line)
        if feat:
            m,n,k,b,expected=map(int,feat.groups())
            flops=2*m*n*k*b
            assert flops==expected
            w6+=flops
    assert w6==218103808
    if args.capture:
        inputs=read_capture(args.capture)
    else:
        counts=Counter()
        for line in args.w7.open():
            m=re.match(r'dispatch#\d+ dispatchThreads kernel=(\S+) threads=\(([^)]*)\) threadsPerThreadgroup=\(([^)]*)\)',line)
            if m:
                phase='decode' if '.verifyFn' in line else 'prefill' if '.prefillStepFn' in line else 'startup'
                counts[m[1],phase,tuple(map(int,m[2].split(','))),tuple(map(int,m[3].split(',')))]+=1
        inputs=((shape,count,None) for shape,count in sorted(counts.items()))
    cases=[]
    for (name,phase,grid,group),count,metadata in inputs:
        key=kernel_key(name)
        source=ROOT/(key+'.metal' if not name.startswith('qwen35_') else 'layout.metal')
        if metadata and metadata['source_file']:
            source=args.capture.parent/metadata['source_file']
            if metadata.get('source_sha256'):
                assert hashlib.sha256(source.read_bytes()).hexdigest()==metadata['source_sha256']
        rows,buffers,(flops,reads,writes,reason)=binding_list(key,grid,phase)
        kind,description=('Quantized projection','Multiply BF16 activations by affine 4-bit weights.') if key.startswith('qmm_') else DESCRIPTIONS[key]
        cases.append(dict(name=name,key=key,source=str(source),phase=phase,grid=grid,group=group,count=count,rows=rows,buffers=buffers,flops=flops,read_bytes=reads,write_bytes=writes,kind=kind,description=description,reason=reason,status='approximate',captured_bindings=metadata.get('buffers',[]) if metadata else []))
    buffers=json.loads(args.capture.read_text())['command_buffers'] if args.capture else []
    args.output.write_text(json.dumps(dict(w6_flops=w6,cases=cases,command_buffers=buffers),indent=2)+'\n')

if __name__=='__main__':
    main()


# Inline constant slots that carry the phase-dependent launch parameters.
CONSTANT_SLOTS = {"qmm": (1, "<2i", ("rows",)), "gdn_chain": (6, "<2i", ("rows", "decode")),
                  "attn_partial": (4, "<8i", ("past",))}


def known_parameters(key, constants):
    slot = CONSTANT_SLOTS.get("qmm" if key.startswith("qmm_") else key)
    raw = (constants or {}).get(slot[0]) if slot else None
    if raw is None or len(raw) < struct.calcsize(slot[1]):
        return {}
    values = struct.unpack_from(slot[1], raw)
    return {name: bool(value) if name == "decode" else value for name, value in zip(slot[2], values)}


def estimate(kernel_id, grid, bindings):
    """bindings: function, phase (None when unknown) and constants ({argument index: bytes})."""
    name = bindings.get("function", kernel_id)
    phase = bindings.get("phase")
    key = kernel_key(name)
    if not (name.startswith(("qwen35_", "custom_kernel_qwen35_")) and
            (key in DESCRIPTIONS or key.startswith("qmm_"))):
        return None
    known = known_parameters(key, bindings.get("constants"))
    # Rows, the decode flag and context length depend on the phase unless the constants give them.
    needed = {"rows"} if key.startswith("qmm_") else {"gdn_chain": {"rows", "decode"}, "attn_partial": {"past"}}.get(key, set())
    if phase is None and not needed <= known.keys():
        return None
    return binding_list(key, grid, phase or "decode", known)[2]


def write_extent(kernel_id, grid, argument):
    """Return the contiguous byte count of a Qwen 2B norm output."""
    operands = {"norm": (4, 5), "norm_nores": (3,)}
    if kernel_id.startswith("custom_kernel_qwen35_") and len(grid) == 3:
        if argument in operands.get(kernel_key(kernel_id), ()):
            return grid[1] * 4096
    return None
