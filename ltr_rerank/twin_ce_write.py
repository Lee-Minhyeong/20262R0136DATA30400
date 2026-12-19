"""Final fusion: LambdaMART(+CE) ranking + twin ranking (RRF of TF-IDF and twin cross-encoder)."""
import json, sys
sys.path.insert(0,'/home/user/work'); sys.path.insert(0,'/mnt/project-files/project_release')
from twin_fusion import ltr_rankings, fuse
from kaggle_submission import write_submission
from pathlib import Path
D=Path('/mnt/project-files/project_release'); O=D/'outputs/twin_ce_fusion'
gold={q['query_id']:q['item_id'] for q in json.load(open(D/'train_gold.json'))}
tf={r['query_id']:r['candidates'] for r in map(json.loads,open(D/'outputs/twin_prep/twin_test.jsonl'))}
ce={r['query_id']:r['train_query_ids'] for r in map(json.loads,open(sys.argv[1]))}
def twin(q, wce=1.0, k=15):
    s={}
    for r,x in enumerate(tf[q],1): s[x]=s.get(x,0)+1/(k+r)
    for r,x in enumerate(ce[q],1): s[x]=s.get(x,0)+wce/(k+r)
    o=sorted(s,key=lambda x:-s[x])
    return ([gold[x] for x in o],[s[x] for x in o])
ltr=ltr_rankings('/tmp/ce/val_app.npz','/tmp/ce/test_app.npz',False)
t=json.load(open(D/'test_queries.json')); ids=[x['item_id'] for x in json.load(open(D/'catalog.json'))]
tw={q:twin(q) for q in ltr}
for w in [float(x) for x in sys.argv[2:]]:
    r={q:fuse(ltr[q],tw[q],15,w) for q in ltr}
    write_submission(t,ids,lambda q:r[q['query_id']],O/f'twince_w{w:g}'/'2022320078_final.csv')
