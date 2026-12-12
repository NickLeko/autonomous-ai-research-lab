"""One offline forward pass per prompt. Save compact features, never use labels."""
import os
os.environ['HF_HUB_OFFLINE']='1'
import time,json,sys,hashlib,resource
from pathlib import Path
from collections import defaultdict
import numpy as np
from tokenizers import Tokenizer
from data import read
start=time.monotonic()
import mlx.core as mx
from mlx_lm.utils import load_model
from mlx_lm.models.base import create_attention_mask

def score_row(layer,h,j,n):
    """Pre-softmax QK logits reconstructed only for the target row, over list slots."""
    u=layer.input_layernorm(h)
    B,L,_=u.shape
    att=layer.self_attn
    def project(fn,heads):
        return fn(u).reshape(B,L,heads,64).transpose(0,2,1,3)
    q=project(att.q_proj,14)
    k=project(att.k_proj,2)
    def dot(q,k):
        q=q[:,:,j,:].reshape(B,2,7,64)
        k=k[:,:,5:5+n,:]
        s=((q@k.transpose(0,1,3,2))*att.scale).reshape(B,14,n)
        return s.transpose(0,2,1)
    return dot(att.rope(q),att.rope(k)),dot(q,k),dot(q,mx.roll(k,17,axis=-1))
def run(model_path,src,dest):
    assert hashlib.sha256((model_path/'model.safetensors').read_bytes()).hexdigest()=='ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153'
    tok=Tokenizer.from_file(str(model_path/'tokenizer.json'))
    model,_=load_model(model_path)
    m=model.model
    mx.set_cache_limit(512*1024**2)
    mx.set_memory_limit(4*1024**3)
    digits=[tok.encode(str(i)).ids[0] for i in range(10)]
    rows=read(src)
    assert len(rows)<=6000
    batches=defaultdict(list)
    for i,r in enumerate(rows):
        ids=tok.encode(r["text"]).ids
        assert len(ids)<=160 and len(ids)==len(r['items'])+(25 if 'Count occurrences' in r['text'] else 27)
        # Known list boundary and target slot from the template. No equality scan.
        j=len(r["items"])+(9 if 'Count occurrences' in r["text"] else 10)
        assert tok.decode([ids[j]])==' '+r['target']
        assert tok.decode(ids[5:5+len(r["items"])])==' '+' '.join(r['items'])
        batches[len(ids),j,len(r["items"])].append((i,ids))
    features={}
    stats=[]
    width=max(len(r["items"]) for r in rows)
    for (length,j,n),group in batches.items():
        t=time.monotonic()
        for k in range(0,len(group),32):
            assert time.monotonic()-start<900
            idx,ids=zip(*group[k:k+32])
            x=mx.array(ids)
            h=m.embed_tokens(x)
            mask=create_attention_mask(h,None)
            out={}
            scores=[]
            unrot=[]
            broken=[]
            for a,layer in enumerate(m.layers,1):
                rot,raw,wrong=score_row(layer,h,j,n)
                scores.append(rot)
                unrot.append(raw)
                broken.append(wrong)
                h=layer(h,mask,None)
                if a in (4,8,12,16,20,24):
                    for tag,pos in [('q',j),('end',-1)]:
                        out[tag+str(a)]=h[:,pos,:]
            logits=m.embed_tokens.as_linear(m.norm(h[:,-1,:]))
            out['scores']=mx.concatenate(scores,axis=2)
            out['raw']=mx.concatenate(unrot,axis=2)
            out['broken']=mx.concatenate(broken,axis=2)
            out['digits']=logits[:,digits]
            out['free']=mx.argmax(logits,axis=1)
            if k==0:
                # Check manual taps against unmodified MLX-LM forward pass.
                ref=model(x[:1])[:,-1,:]
                assert float(mx.max(mx.abs(ref[:,digits]-logits[:1,digits])).item())<0.35
            mx.eval(*out.values())
            for key,v in out.items():
                z=np.array(v)
                if key in ("scores","raw","broken"):
                    if key not in features:features[key]=np.zeros((len(rows),width,z.shape[-1]),np.float16)
                    features[key][list(idx),:n]=z
                    continue
                if key not in features:features[key]=np.empty((len(rows),)+z.shape[1:],dtype=z.dtype)
                features[key][list(idx)]=z
        stats.append(dict(count=len(group),tokens=length,query_position=j,seconds=time.monotonic()-t))
        print(stats[-1],flush=True)
    report=dict(source=src.name,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),batches=stats,
        total_seconds=time.monotonic()-start,peak_mlx_bytes=mx.get_peak_memory(),maxrss_mac_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,digits=digits)
    print(report,flush=True)
    np.savez(dest,**features)
    dest.with_suffix('.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
