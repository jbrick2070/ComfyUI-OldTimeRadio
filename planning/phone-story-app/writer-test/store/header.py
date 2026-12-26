"""Draws the App Store header, 5244 x 2950, from the icon: python3 header.py <out.svg>, then a Mac renders it. No words in it; the art sits in Apple's safe area."""
import math, pathlib, re, sys
icon = (pathlib.Path(__file__).parent / "icon/icon.svg").read_text()
defs = re.search(r"<defs>.*?</defs>", icon).group(0)
radio = icon[icon.index('<ellipse cx="512" cy="892"'):icon.rindex("</svg>")]
W, H, X, Y, S = 5244, 2950, 2622, 1160, 1.3
rays = "".join(f'<path d="M{X} {Y} L{X+5000*math.cos(a):.0f} {Y+5000*math.sin(a):.0f} L{X+5000*math.cos(a+.12):.0f} {Y+5000*math.sin(a+.12):.0f}Z" fill="#fff" opacity="0.045"/>' for a in (k * math.pi / 14 for k in range(28)))
def wave(side, n):   # the sound going out, softer the farther it gets
    pts = []
    for i in range(0, 241):
        t = i / 240; x = X + side * (560 + 2060 * t)
        y = Y + 40 + math.sin(t * 34 + n * 1.3) * (190 - 26 * n) * math.sin(math.pi * min(1, t * 1.15 + .04)) * (.55 + .45 * math.sin(t * 9 + n))
        pts.append(f"{x:.0f} {y:.0f}")
    return f'<path d="M{" L".join(pts)}" fill="none" stroke="#E3B04E" stroke-width="{16-3*n}" stroke-linecap="round" stroke-linejoin="round" opacity="{.75-.17*n:.2f}"/>'
waves = "".join(wave(s, n) for s in (-1, 1) for n in range(4))
back = f'<radialGradient id="sky" gradientUnits="userSpaceOnUse" cx="{X}" cy="{Y}" r="3000"><stop offset="0" stop-color="#8A52D6"/><stop offset="0.4" stop-color="#4B2A85"/><stop offset="1" stop-color="#12061F"/></radialGradient>'
pathlib.Path(sys.argv[1]).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{defs.replace("</defs>", back + "</defs>")}<rect width="{W}" height="{H}" fill="url(#sky)"/>{rays}{waves}<g transform="translate({X-512*S:.0f} {Y-492*S:.0f}) scale({S})">{radio}</g></svg>')
