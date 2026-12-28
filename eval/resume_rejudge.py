"""Re-execute the continue runs from their records, judge again, and say why a task failed.  python eval/resume_rejudge.py <model> ..."""
import sys,json,collections,os
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import tool_benchmarks as V
from resume_report import load, FILES
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
its={i['id']:i for i in json.load(open('data/ext_items.json'))};n9=[0]
def why(it,turns):
    q,a=V._bfcl();n9[0]+=1
    st=lambda c:f"{c['name']}("+",".join(f"{k}={v!r}" for k,v in c['arguments'].items())+")"
    r=multi_turn_checker([[[st(c) for c in r] for r in t] for t in turns],a[it['src']],q[it['src']],"multi_turn_base",f"why{n9[0]}")
    d=r.get('details') or {}
    return r.get('error_type'),str(r.get('error_message'))[:120],str(d.get('missing_items') or d.get('differences') or d)[:420]
for m in sys.argv[1:]:
    base=load(m,'base')
    for v in('keep','drop'):
        x=load(m,FILES[v]);tab=collections.Counter()
        for i,r in sorted(x.items()):
            it,b=its[i],base[i];env=V.make_env(it);done=[[]]
            for q in b['rounds'][:r['round']]:
                for c in q['calls']:V.call(env,c['name'],c['arguments'])
                if q['calls']:done[-1].append(q['calls'])
                else:done.append([])
            t=r['turn'];bad=0
            for q in r['rounds']:
                while q['turn']>t:t+=1;done.append([])
                n=len(env.log)
                for c in q['calls']:V.call(env,c['name'],c['arguments'])
                bad+=[c['changed'] for c in env.log[n:]]!=q['changed']
                if q['calls']:done[-1].append(q['calls'])
            ok=bool(r['complete']) and V.success(it,env,done,r['rounds'][-1]['content'])
            tab[('old',r['success'],'new',bool(ok))]+=1;tab['replay differs']+=bad>0
            if v=='drop' and r['base_success'] and not ok:
                pend=b['rounds'][r['round']]['calls'][:1]
                again=any(c==p for p in pend for q in r['rounds'] for c in q['calls'])
                tab['fail, cancelled call redone' if again else 'fail, cancelled call NOT redone']+=1
                print(' ',i,'cancelled',[(p['name'],str(p['arguments'])[:70]) for p in pend],'redone',again,*(why(it,done) if it['bench']=='bfcl' else ''))
        print(m,v,dict(tab))
