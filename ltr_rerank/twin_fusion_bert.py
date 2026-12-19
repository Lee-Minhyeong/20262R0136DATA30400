import json, sys, pickle, numpy as np
sys.path.insert(0,'/home/user/work'); sys.path.insert(0,'/mnt/project-files/project_release')
from sklearn.feature_extraction.text import TfidfVectorizer
from twin_fusion import fuse, text
from kaggle_submission import write_submission
from pathlib import Path
D=Path('/mnt/project-files/project_release')
V=np.load('/mnt/project-files/query_vectors.npz')
gold=json.load(open(D/'train_gold.json')); test=json.load(open(D/'test_queries.json'))
val=set(json.load(open(D/'validation_outputs/validation_query_ids.json')))
emb={**dict(zip(V['train_ids'],V['train'])),**dict(zip(V['test_ids'],V['test']))}
def twins(queries,bank,depth=50,a=0.7):
    corpus=[text(q) for q in bank]+[text(q) for q in queries]
    vs=[TfidfVectorizer(sublinear_tf=True,min_df=2).fit(corpus),TfidfVectorizer(sublinear_tf=True,min_df=2,analyzer='char_wb',ngram_range=(3,5),max_features=1000000).fit(corpus)]
    bs=[v.transform([text(q) for q in bank]) for v in vs]
    BE=np.stack([emb[q['query_id']] for q in bank]).astype(np.float32); items=[q['item_id'] for q in bank]
    z=lambda S:(S-S.mean(1,keepdims=True))/S.std(1,keepdims=True)
    out={}
    for s in range(0,len(queries),1000):
        ch=queries[s:s+1000]; tx=[text(q) for q in ch]
        T=sum((v.transform(tx)@b.T).toarray() for v,b in zip(vs,bs))/2
        Dn=np.stack([emb[q['query_id']] for q in ch]).astype(np.float32)@BE.T
        S=a*z(Dn)+(1-a)*z(T)
        for row,q in zip(S,ch):
            top=np.argsort(-row)[:depth]; out[q['query_id']]=([items[i] for i in top],row[top].tolist())
        print('twins',s+len(ch),file=sys.stderr,flush=True)
    return out
mode=sys.argv[1]
if mode=='val':
    qs=[q for q in gold if q['query_id'] in val]; bank=[q for q in gold if q['query_id'] not in val]
    ltr,_=pickle.load(open('/tmp/val_twin.pkl','rb')); tw=twins(qs,bank)
    pickle.dump(tw,open('/tmp/val_twin3.pkl','wb'))
    tgt={q['query_id']:q['item_id'] for q in qs}
    top1=np.array([tw[q][1][0] for q in ltr]); print('null pct 90/95/99',np.percentile(top1,[90,95,99]).round(3))
    for w in (0.25,0.4,0.5): print(w, np.mean([tgt[q] in fuse(ltr[q],tw[q],15,w) for q in ltr]))
else:
    ltr,_=pickle.load(open('/tmp/test_twin.pkl','rb')); tw=twins(test,gold)
    pickle.dump(tw,open('/tmp/test_twin3.pkl','wb'))
    top1=np.array([tw[q['query_id']][1][0] for q in test]); print('test pct 90/95/99',np.percentile(top1,[90,95,99]).round(3))
