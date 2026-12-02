"""Decoders for the existing physical designs; no reference payloads used to decode."""
from functools import lru_cache
import random
import numpy as np
from reedsolo import RSCodec, ReedSolomonError
from ldpc import BpDecoder
import ldpc.code_util
from ldpc_math import generate_ldpc_parity_check, to_systematic_form

BASES='ACGT'
INDEXES=[''.join(BASES[(i >> shift)&3] for shift in (6,4,2,0)) for i in range(255)]

def unpack(strands, length):
    ordered=[None]*255
    for s in strands:
        if len(s)!=length or any(c not in BASES for c in s):
            raise ValueError('malformed reconstructed strand')
        idx=int(''.join(format(BASES.index(c),'02b') for c in s[:4]),2)
        if idx==255 or ordered[idx] is not None:raise ValueError('invalid or duplicated index')
        ordered[idx]=s[4:]
    return ordered

@lru_cache(maxsize=2)
def matrices(redundancy):
    h=generate_ldpc_parity_check(redundancy,255,seed=2)
    g=ldpc.code_util.construct_generator_matrix(h)
    g,order=to_systematic_form(g)
    hsys=h[:,order].tocsr()
    k=255-redundancy
    assert g.shape==(k,255)
    assert np.array_equal(g[:,:k].toarray(),np.eye(k,dtype=int))
    assert not np.any((hsys@g.T).toarray()%2)
    return h,hsys,g,order

def decode(strands, codec, anchored, error_rate=0.01, design='physical', matrix_seed=2):
    redundancy=40 if anchored else 50
    k=255-redundancy
    length=168 if anchored else 176
    ordered=unpack(strands,length)
    missing=[i for i,s in enumerate(ordered) if s is None]
    if codec=='rs':
        rsc=RSCodec(redundancy); output=bytearray()
        for row in range((length-4)//4):
            symbols=bytearray(0 if s is None else int(''.join(format(BASES.index(c),'02b') for c in s[4*row:4*row+4]),2) for s in ordered)
            try:data=rsc.decode(symbols,erase_pos=missing)[0]
            except ReedSolomonError:return None, {'erasures':len(missing),'decode_failed_row':row}
            rng=random.Random(row)
            output.extend(x^rng.randint(0,255) for x in data)
        return bytes(output[:8815]), {'erasures':len(missing)}
    if design=='physical': _,h,_,_=matrices(redundancy)
    elif design=='distinct3-v1':
        from ldpc_design import matrices as simulation_matrices
        _,h,_,_=simulation_matrices(redundancy,matrix_seed)
    else: raise ValueError(f'Unknown LDPC design: {design}')
    channel=[0.5 if s is None else error_rate for s in ordered]
    bp=BpDecoder(h,error_channel=channel,max_iter=255,bp_method='product_sum',input_vector_type='received_vector')
    matrix=np.array([[0]*((length-4)*2) if s is None else [int(b) for c in s for b in format(BASES.index(c),'02b')] for s in ordered],dtype=np.uint8).T
    output=[]; failures=0
    for row,word in enumerate(matrix):
        decoded=bp.decode(word)
        failures+=not bool(bp.converge)
        rng=random.Random(row)
        output.extend(int(x)^rng.randint(0,1) for x in decoded[:k])
    return np.packbits(output).tobytes()[:8815], {'erasures':len(missing),'nonconverged_rows':failures}
