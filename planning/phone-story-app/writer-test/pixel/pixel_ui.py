import json,subprocess,sys,time,re,os
A=os.path.expanduser('~/Library/Android/sdk/platform-tools/adb')
def sh(c): return subprocess.run([A,'shell',c],stdin=subprocess.DEVNULL,capture_output=True,text=True).stdout
import xml.etree.ElementTree as E
def ui():
    s=sh('uiautomator dump /sdcard/ui.xml >/dev/null 2>&1; cat /sdcard/ui.xml; rm -f /sdcard/ui.xml'); i=s.find('<?xml')
    if i<0: return []
    o=[]
    for n in E.fromstring(s[i:].strip()).iter('node'):
        a=list(map(int,re.findall(r'\d+',n.get('bounds'))))
        o.append(((a[0]+a[2])//2,(a[1]+a[3])//2,n.get('class').split('.')[-1],n.get('text') or n.get('content-desc') or '',n.get('enabled')=='true'))
    return o
def tap(label):
    for x,y,c,t,e in ui():
        if t==label: sh(f'input tap {x} {y}'); return True
    return False
if __name__=='__main__':
    p=json.load(open(os.path.expanduser('~/phone-writer-test/prompts.json')))[int(sys.argv[1])]['text']
    box=[n for n in ui() if n[2]=='EditText'][0]; print('enabled',box[4])
    sh(f'input tap {box[0]} {box[1]}'); time.sleep(1)
    for w in [p[i:i+200] for i in range(0,len(p),200)]: sh("input text '"+w.replace(' ','%s')+"'")
    typed=[n[3] for n in ui() if n[2]=='EditText'][0]; print('typed ok',typed==p, len(typed),len(p))
    if typed!=p: print(typed); sys.exit(1)
    t=time.time(); print('send',tap('Send prompt'))
    for k in range(9):
        time.sleep(4); u=ui(); print(round(time.time()-t),[ (n[3][:60]) for n in u if n[3]][:40] if k in(0,3,8) else len(u))
    for n in ui(): print(n)
