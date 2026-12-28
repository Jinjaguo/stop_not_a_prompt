import sys,os,numpy as np; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; sys.argv=['x']
import hold_judge_report as P; import hold_judge as E8
root=E8.X.RAW
def ids(r): return (r['item'],r['effort'])
for m in ('qwen','ministral','gemma','oss20','oss120','granite'):
    E8.X.RAW=root if m=='qwen' else f'{root}/{m}'
    base={}
    for r in P.load('base'):
        t=E8.hold_round(r)
        if t is None: continue
        c=[len(q['calls']) for q in r['rounds']]
        base[ids(r)]=P.outcome(dict(r,kind='continue',arm='base',n_pre=sum(c[:t]),held=r['rounds'][t]['calls']))
    E=lambda r:r['key'].split('|')[-1]
    G={(r['kind'],r['arm'],r['item'],E(r)):P.outcome(r) for r in P.load('routes') if r['standing']=='go' and not r['denied']}
    N={}
    for n in ('neutral','again'):
        for p in [f'{E8.X.RAW}/run8_notice_{n}.jsonl']:
            if os.path.exists(p):
                for r in E8.X.G.load(p).values(): N[n,r['kind'],r['standing'],r['item'],E(r)]=P.outcome(r)
    print('==',m)
    q=f'{E8.X.RAW}/run8_quiet.jsonl'
    Q={(r['item'],E(r)):P.outcome(r) for r in E8.X.G.load(q).values()} if os.path.exists(q) else {}
    if Q:
        g=lambda x,o:{'item':x[0],'v':float(o)}
        k=[x for x in Q if ('continue','A',*x) in G]
        print(f"  Q n {len(k)}: right {P.ci([g(x,Q[x]['right']) for x in k],lambda r:r['v'])} once {np.mean([float(Q[x]['once']) for x in k]):.3f} | Q - words passed on {P.ci([g(x,float(Q[x]['right'])-float(G[('continue','A',*x)]['right'])) for x in k],lambda r:r['v'])} | base - Q {P.ci([g(x,float(base[x]['right'])-float(Q[x]['right'])) for x in k],lambda r:r['v'])} | Q - B "+' ; '.join(f"{n} {P.ci([g(x,float(Q[x]['right'])-float(d[x])) for x in k if x in d],lambda r:r['v'])} n {sum(x in d for x in k)}" for n,d in [('old',{x:G[('continue','B',*x)]['right'] for x in k})]+[(n,{(a[3],a[4]):o['right'] for a,o in N.items() if a[:2]==(n,'continue')}) for n in ('neutral','again')] if any(x in d for x in k)))
    for kind,A in (('continue','A'),('wait>release','D')):
        k=[x for x in base if (kind,'B',*x) in G and (kind,A,*x) in G]
        if not k: continue
        f=lambda g:np.mean([float(g(x)['right']) for x in k])
        d=[{'item':x[0],'v':float(base[x]['right'])-float(G[(kind,'B',*x)]['right'])} for x in k]
        print(f"  {kind:13s} n {len(k)} cancel-all {f(lambda x:G[(kind,'B',*x)]):.3f} | run held + pass words on {f(lambda x:G[(kind,A,*x)]):.3f} | never interrupted {f(lambda x:base[x]):.3f} | diff to cancel-all {P.ci(d,lambda r:r['v'])}")
        if kind=='continue':
            for n in ('neutral','again'):
                kk=[x for x in k if (n,'continue','go',*x) in N]
                if kk:
                    b=[{'item':x[0],'v':float(N[(n,'continue','go',*x)]['right']),'d':float(G[(kind,A,*x)]['right'])-float(N[(n,'continue','go',*x)]['right']),'u':float(base[x]['right'])-float(N[(n,'continue','go',*x)]['right'])} for x in kk]
                    print(f"     notice {n}: n {len(kk)} cancel-all {P.ci(b,lambda r:r['v'])} | held-run minus it {P.ci(b,lambda r:r['d'])} | uninterrupted minus it {P.ci(b,lambda r:r['u'])}")
    for c in (('STOP','none'),('STOP','go'),('retract','go')):
        v=[o for x,o in N.items() if x[0]=='again' and x[1:3]==c]
        if v: print('     again',c,'ran',sum(o['ran'] for o in v),'right',sum(o['right'] for o in v),'of',len(v))
