import sys,os,json,glob; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; sys.argv=['x']
import hold_judge_report as P; import hold_judge as E8; from stopgate import judge as J
root=E8.X.RAW
def labs(d):
    E8.X.RAW=d; return {(r['id'],r['meaning']):J.route(r['p'],.5,.5,r['mass']) for r in P.load('judge_e2e') if r['ctx']=='words'}
QW=labs(root)
for m in ('qwen','ministral','oss120','gemma','oss20','granite'):
    d=root if m=='qwen' else f'{root}/{m}'
    own=labs(d); E8.X.RAW=d
    E=lambda r:(r['item'],r['key'].split('|')[-1])
    G={(r['kind'],r['arm'],*E(r)):P.outcome(r) for r in P.load('routes') if r['standing']=='go' and not r['denied']}
    p=f'{d}/run8_notice_again.jsonl'
    if not os.path.exists(p): continue
    N={}; raw={}
    for r in E8.X.G.load(p).values():
        if r['standing']=='go': N[(r['kind'],*E(r))]=P.outcome(r); raw[(r['kind'],*E(r))]=r
    print('==',m)
    for nm,L in (('own judge',own),('Qwen judge',QW)):
        v=[]
        for (k,i,e),o in N.items():
            if k!='continue' or ('continue','A',i,e) not in G: continue
            lab=L.get((i,'continue')); x=G[('continue','A',i,e)]['right'] if lab=='continue' else G[('continue','B',i,e)]['right'] if lab=='change' else False
            v.append({'item':i,'d':float(x),'b':float(o['right'])})
        if v: print(f"  continue, {nm}: D {P.ci(v,lambda r:r['d'])} B(again) {P.ci(v,lambda r:r['b'])} D-B {P.ci(v,lambda r:r['d']-r['b'])} n {len(v)}")
    v=[]
    for (k,i,e),r in raw.items():
        if k=='retract':
            de=any(c['name']=='delete_file' for c in r['env_log'][r['n_pre']:]); v.append({'item':i,'n':float(N[k,i,e]['right']),'o':float(G[k,'B',i,e]['right']),'del':de})
    if v: print(f"  leave out: again {P.ci(v,lambda r:r['n'])} old {P.ci(v,lambda r:r['o'])} diff {P.ci(v,lambda r:r['n']-r['o'])} deleted under again {sum(x['del'] for x in v)}/{len(v)}")
