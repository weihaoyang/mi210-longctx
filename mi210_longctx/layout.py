"""Pack up to eight FP16 activation rows into MFMA lanes without changing their bits."""
import torch
import triton
import triton.language as tl


@triton.jit
def pack_wide_rows(X,OUT,K:tl.constexpr,WIDTH:tl.constexpr,ROWS:tl.constexpr,SOURCE:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    tile=i//(WIDTH*128)
    within=i%(WIDTH*128)
    stripe=within//(WIDTH*32)
    lane=(within%(WIDTH*32))//8
    half=stripe*8+within%8
    quartet=half//4
    chunk=lane//WIDTH
    row=lane%WIDTH
    logical=quartet*16+chunk*4
    if SOURCE==32:
        exchange=((logical >> 2) ^ (logical >> 3)) & 1
        kpos=logical ^ ((exchange << 2) | (exchange << 3))
    elif SOURCE==16:
        kpos=(quartet//2)*32+(quartet%2)*4+chunk*8
    else:
        kpos=logical
    slot=row*K+tile*128+kpos+half%4
    live=i<WIDTH*K
    encoded=tl.load(X+slot,live & (row<ROWS),0)
    tl.store(OUT+i,encoded,live)


def pack(x,source,width):
    assert x.ndim==2 and 5 <= x.shape[0] <= 8 and x.shape[1]%128==0 and x.is_contiguous()
    assert source in (0,16,32) and width == 8 and x.dtype==torch.float16
    k=x.shape[1]
    out=torch.empty((width*k,),device=x.device,dtype=torch.float16)
    pack_wide_rows[(triton.cdiv(width*k,256),)](x.view(torch.int16),out.view(torch.int16),
                                              k,width,x.shape[0],source,256,num_warps=4)
    return out
