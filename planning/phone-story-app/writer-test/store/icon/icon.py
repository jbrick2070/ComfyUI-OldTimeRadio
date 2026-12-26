# Draws the app icon: an old cathedral radio whose speaker is a mouth telling a story. Three kinds: full, dark (see-through back) and tinted (gray).
import math
def icon(back=True, mono=False):
    p = dict(hi='#FFDD8A', gold='#E3B04E', low='#8A5A1C', deep='#4B2A85', ink='#12061F', cream='#FFF3D6', lip='#D8343F', lip2='#7E1024', glow='#FFB347')
    if mono: p = dict(hi='#FFFFFF', gold='#DDDDDD', low='#8C8C8C', deep='#444444', ink='#000000', cream='#FFFFFF', lip='#BDBDBD', lip2='#6A6A6A', glow='#FFFFFF')
    o = ['<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024"><defs>',
      '<radialGradient id="b" cx="0.5" cy="0.55" r="0.72"><stop offset="0" stop-color="#8A52D6"/><stop offset="0.45" stop-color="{deep}"/><stop offset="1" stop-color="{ink}"/></radialGradient>'.format(**p),
      '<linearGradient id="g" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{hi}"/><stop offset="0.45" stop-color="{gold}"/><stop offset="1" stop-color="{low}"/></linearGradient>'.format(**p),
      '<linearGradient id="l" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{lip}"/><stop offset="1" stop-color="{lip2}"/></linearGradient>'.format(**p),
      '<radialGradient id="d" cx="0.5" cy="1" r="1"><stop offset="0" stop-color="{cream}"/><stop offset="1" stop-color="{glow}"/></radialGradient></defs>'.format(**p)]
    if back:
        o.append('<rect width="1024" height="1024" fill="url(#b)"/>')
        for i in range(24):
            a, b = i * math.pi / 12 + 0.03, i * math.pi / 12 + 0.03 + math.pi / 26
            o.append(f'<path d="M512 610 L{512+1300*math.cos(a):.0f} {610+1300*math.sin(a):.0f} L{512+1300*math.cos(b):.0f} {610+1300*math.sin(b):.0f}Z" fill="#fff" opacity="0.05"/>')
        o.append('<ellipse cx="512" cy="892" rx="370" ry="34" fill="#000" opacity="0.35"/>')
    body = lambda k: f'M{180+k} {868-k} V{468} A{332-k} {332-k+20} 0 0 1 {844-k} 468 V{868-k}Z'
    o.append(f'<path d="{body(0)}" fill="url(#g)" stroke="{p["low"]}" stroke-width="6" stroke-linejoin="round"/>')
    o.append(f'<path d="{body(40)}" fill="{p["deep"]}"/>')
    o.append(f'<path d="{body(40)}" fill="{p["ink"]}" opacity="0.45"/>')
    # the lit dial
    o.append('<path d="M376 378 A136 136 0 0 1 648 378Z" fill="url(#d)"/>')
    for i in range(1, 8):
        a = math.pi * i / 8; o.append(f'<path d="M{512-112*math.cos(a):.1f} {378-112*math.sin(a):.1f} L{512-128*math.cos(a):.1f} {378-128*math.sin(a):.1f}" stroke="{p["ink"]}" stroke-width="9"/>')
    o.append(f'<path d="M512 378 L574 284" stroke="{p["lip"] if not mono else p["ink"]}" stroke-width="13" stroke-linecap="round"/><circle cx="512" cy="376" r="17" fill="{p["ink"]}"/><rect x="352" y="378" width="320" height="16" rx="8" fill="url(#g)"/>')
    # the mouth
    lips = 'M262 600 C330 520 420 456 476 456 Q500 456 512 472 Q524 456 548 456 C604 456 694 520 762 600 C700 720 610 790 512 790 C414 790 324 720 262 600Z'
    hole = 'M316 600 C384 556 440 540 512 548 C584 540 640 556 708 600 C650 684 588 716 512 716 C436 716 374 684 316 600Z'
    o.append(f'<path d="{lips}" fill="url(#l)"/><path d="{hole}" fill="{p["ink"]}"/><clipPath id="c"><path d="{hole}"/></clipPath>')
    o.append(f'<g clip-path="url(#c)"><path d="M340 520 H684 V584 Q512 612 340 584Z" fill="{p["cream"]}"/><ellipse cx="512" cy="730" rx="112" ry="52" fill="{p["lip"]}" opacity="0.85"/></g>')
    o.append(f'<path d="M404 500 Q440 478 474 480" stroke="#fff" stroke-width="13" stroke-linecap="round" fill="none" opacity="0.55"/><path d="M452 756 Q512 768 572 756" stroke="#fff" stroke-width="11" stroke-linecap="round" fill="none" opacity="0.3"/>')
    o.append('</svg>'); return ''.join(o)
for name, kind in dict(icon={}, icon_dark=dict(back=False), icon_tinted=dict(back=False, mono=True)).items(): open(name + '.svg', 'w').write(icon(**kind))
