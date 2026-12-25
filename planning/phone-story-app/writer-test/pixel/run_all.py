# Runs prompts.json twice on Gemma in Google's Gallery app, one new chat each.
import json,os,sys,time
sys.path.insert(0,os.path.expanduser('~/phone-writer-test'))
from pixel_ui import sh,ui,tap
from send import type_exact
OUT=os.path.expanduser('~/phone-writer-test/pixel_results.json')
def wait(label,s):
    t=time.time()
    while time.time()-t<s:
        if any(n[3]==label for n in ui()): return True
        time.sleep(1)
    return False
def new_chat():
    assert tap('Chat history'),'no history button'; assert wait('New chat',10),'no New chat'
    tap('New chat'); assert wait('Type prompt…',60),'chat not ready'; time.sleep(2)
def body(): return [n[3] for n in ui() if n[2]=='TextView' and n[3] and 290<n[1]<2060]
def collect():
    for _ in range(12):
        if any(x.startswith('Model on') for x in body()): break
        sh('input swipe 540 900 540 1700 500'); time.sleep(1)
    b=body(); i=[k for k,x in enumerate(b) if x.startswith('Model on')]
    if not i: return None,'no start marker','?'
    got=b[i[-1]+1:]; note=''; same=0
    for _ in range(25):
        sh('input swipe 540 1700 540 1100 700'); time.sleep(1); b=body()
        j=[k for k,x in enumerate(b) if x.startswith('Model on')]
        if j: b=b[j[-1]+1:]
        k=next((k for k in range(min(len(b),len(got)),0,-1) if got[-k:]==b[:k]),0)
        if k==0 and b:
            # the screen may start above the tail we hold: look for it inside
            k=next((q+1 for q in range(len(b)-1,-1,-1) if got and b[q]==got[-1]),0)
            if k==0: note='possible gap'
        if len(b)==k: same+=1
        else: same=0
        got+=b[k:]
        if same==2: break
    return '\n\n'.join(got),note,''
res=[]
for run in (1,2):
    for p in json.load(open(os.path.expanduser('~/phone-writer-test/prompts.json'))):
        r={'id':p['id'],'run':run}
        try:
            new_chat(); assert type_exact(p['text']),'typing mismatch'
            t=time.time(); assert tap('Send prompt'),'no send'
            time.sleep(4); done=False
            while time.time()-t<240:
                L=[n[3] for n in ui()]
                if 'Send prompt' in L and 'Stop' not in L: done=True; break
            r['seconds']=round(time.time()-t,1); r['finished']=done
            time.sleep(1); r['text'],r['note'],_=collect()
            r['engine']='GPU'
        except Exception as e: r['error']=repr(e)
        res.append(r); json.dump(res,open(OUT,'w'),ensure_ascii=False,indent=1)
        print(r['id'],run,r.get('seconds'),r.get('finished'),len((r.get('text') or '').split()),r.get('note'),r.get('error'),flush=True)
print('ALL_DONE',flush=True)
