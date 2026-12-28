#!/usr/bin/env python3
"""Direct raw luma candidate: exact parity, geometry, EOF and fallback."""
import os
import tempfile
from pathlib import Path
import test_cambi_numeric as ref

MARKER="pixvqa-cambi: direct raw luma"

def pix(path, bits, chroma, direct=True, **kw):
    os.environ["PIXVQA_CAMBI_DIRECT_RAW"] = "1" if direct else "0"
    p = ref.pix(ref.args(path,bits,chroma),**kw)
    ref.check((MARKER in p.stderr)==direct, "wrong direct-raw path")
    return p

def main():
    # A width that exercises non-packed luma strides in both 8/10-bit pictures.
    ref.W,ref.H=958,538
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for bits,chroma in ((8,"420"),(10,"420"),(8,"422"),(10,"444")):
            p=d/f"{bits}-{chroma}.yuv"
            ref.write_gradient(p,bits,chroma,step=1 if bits==8 else 4)
            expected=ref.oracle(p,bits,chroma)
            ref.check(any(s>0 for s in expected[0]),"nonzero luma fixture required")
            for t in (1,4):
                base=pix(p,bits,chroma,False,threads=t)
                ref.parity(f"baseline {bits}/{chroma} t{t}",base,expected)
                cand=pix(p,bits,chroma,threads=t)
                ref.parity(f"direct {bits}/{chroma} t{t}",cand,expected)
                ref.check(ref.parse(base)==ref.parse(cand),"base/candidate mismatch")
            ref.parity("direct prefix",pix(p,bits,chroma,n=2),ref.oracle(p,bits,chroma,n=2),n=2)
            ref.parity("direct summary only",pix(p,bits,chroma,verbosity=0),expected,per_frame=False)
        p=d/"10-420.yuv"
        data=p.read_bytes()
        luma=ref.W*ref.H*2
        frame=luma*3//2
        # clean EOF before next frame is valid; truncated luma or either
        # chroma plane must fail, including exact Y/UV plane boundaries.
        for i,size in enumerate((0,frame+1,frame+luma,frame+luma+luma//4,len(data)-1)):
            q=d/f"short-{i}.yuv";q.write_bytes(data[:size])
            r=ref.run([ref.PIX,"--metrics","cambi","--device","cpu","--threads","4",*ref.args(q)],ok=False)
            ref.check(r.returncode!=0 and MARKER in r.stderr and
                      ("no frames read" in r.stderr if i==0 else "truncat" in r.stderr.lower()),
                      f"incorrect handling of truncated/empty file {i}: {r.stderr}")
        expected=ref.oracle(p)
        # Mixed and live paths must not enter the deferred direct reader.
        mixed=ref.pix(ref.args(p),metrics="psnr,cambi",extra=["-r",p],threads=2)
        ref.check(MARKER not in mixed.stderr,"direct path used for mixed metrics")
        ref.parity("mixed fallback",mixed,expected)
        live=ref.pix(ref.args(p),extra=["--cambi-window-frames","3"])
        ref.check(MARKER not in live.stderr,"direct path used for live")
        ref.parity("live fallback",live,expected)
        os.environ.pop("PIXVQA_CAMBI_DIRECT_RAW",None)
        os.environ["PIXVQA_CAMBI_PROFILE"]="1"
        default=ref.pix(ref.args(p),threads=4)
        ref.check(MARKER in default.stderr,"default failed to use direct raw")
        ref.parity("default direct",default,expected)
    print(f"PASS direct raw regression; maximum printed error={ref.MAX_ERROR:.9g}")

if __name__=="__main__": main()
