import sys,json,os,time
sys.path.insert(0,os.path.expanduser('~/phone-writer-test'))
from pixel_ui import sh,ui,tap
def box(): return [n for n in ui() if n[2]=='EditText'][0]
def type_exact(p):
    for gap in ("0.02","0.12"):
        b=box(); sh(f"input tap {b[0]} {b[1]}; sleep 0.5; input keycombination 113 29; input keyevent 67; sleep 0.5")
        t0=time.time()
        sh("; ".join("input text \"%s\"; sleep %s"%("%s" if c==" " else c,gap) for c in p))
        time.sleep(1); got=box()[3]
        print("typing took",round(time.time()-t0,1))
        if got==p: return True
        print("mismatch",gap,len(got),len(p),got[:120])
    return False
if __name__=='__main__':
    p=json.load(open(os.path.expanduser('~/phone-writer-test/prompts.json')))[int(sys.argv[1])]['text']
    ok=type_exact(p); print('typed',ok)
    if not ok: sys.exit(1)
    t=time.time(); print('sent',tap('Send prompt'))
    while time.time()-t<45:
        time.sleep(3); u=ui(); L=[n[3] for n in u if n[3]]
        print(round(time.time()-t,1), sum(len(x) for x in L), [x[:30] for x in L if len(x)<30])
