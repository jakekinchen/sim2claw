"""Generate a self-contained interactive view of the recorded descent replay."""
from pathlib import Path
import json
p=Path(__file__).parent
a=json.loads((p/'replay.json').read_text())
view="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Fixed jaw • Descent replay</title>
<style>body{margin:5vw auto;padding:0 4%;max-width:1060px;font:16px/1.5 system-ui;color:#163442;background:#f7f8f5}h1{font-size:clamp(25px,4vw,43px);line-height:1.15;letter-spacing:-.04em;margin:.3em 0}small{font-weight:700;letter-spacing:.13em;color:#386460}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(274px,1fr));gap:14px;margin:16px 0}section{background:white;border:1px solid #d4deda;border-radius:14px;padding:14px}h2{margin:0;font-size:22px}svg{width:100%;display:block;overflow:visible}text{font:12px system-ui;fill:#335364}line{stroke:#e1e9e9}input{accent-color:#06766c}body:has(#d:not(:checked)) .d, body:has(#e:not(:checked)) .e{display:none}label{font-weight:600;margin-right:1em}p{max-width:850px}circle:hover{r:5}footer{font-size:14px;color:#455b60}</style>
<small>SO-101 &nbsp; / &nbsp; OFFLINE REPLAY &nbsp; / &nbsp; RUNS 11–13</small><h1>Where the fixed jaw goes on the way down</h1>
<p>Read from top to bottom. Horizontal position is travel perpendicular to the painted row from the planned open hover. Positive points toward rank 8. Height uses the saved camera plane. All distances are millimeters.</p>
<label style="color:#af510c"><input id=d type=checkbox checked> Planned</label><label style="color:#06766c"><input id=e type=checkbox checked> From joint readings</label><main>"""
ax,ay=a['axis_world_xy']
for t in a['trials']:
 m=t['measured_deg']
 view+=f"""<section><h2>{t['src']} pickup</h2>Jaw edge at bottom &nbsp; <b>{abs(m['fixed_edge_vs_file_deg_end']):.1f}°</b> off row<svg viewBox="0 0 300 370" role="img" aria-label="Modeled {t['src']} jaw descent"><rect x="38" y="110" width="240" height="210" fill="#f0f5f3"/>"""
 for x in range(-4,5,2):
  X=158+x*26
  view+=f'<line x1="{X}" x2="{X}" y1="20" y2="320"/><text x="{X}" y="341" text-anchor="middle">{x}</text>'
 for h in (0,10,20,30,35,40,50):
  Y=320-6*h
  view+=f'<line x1="38" x2="278" y1="{Y}" y2="{Y}"/><text x="28" y="{Y+4}" text-anchor="end">{h}</text>'
 view+='<text x="46" y="105">Crown</text><text x="158" y="365" text-anchor="middle">Toward rank 8 (mm)</text>'
 u,v,_=t['samples'][0]['desired_tip_mm']
 for key,css,color in [('encoder_tip_mm','e','#06766c'),('desired_tip_mm','d','#af510c')]:
  pts=[]; sub=''
  for s in t['samples']:
   x,y,z=s[key]; delta=(x-u)*ay-(y-v)*ax
   X,Y=158+26*delta,320-6*z
   pts.append(f'{X:.2f},{Y:.2f}')
   sub+=f'<circle cx="{X:.2f}" cy="{Y:.2f}" r="1.8"><title>Sample {s["step"]} · offset {delta:+.2f} mm · height {z:.2f} mm</title></circle>'
  view+=f'<g class="{css}" fill="{color}"><polyline fill="none" stroke="{color}" stroke-width="1.7" points="{" ".join(pts)}"/>{sub}</g>'
 view+=f"""</svg><strong>{m['xy_span_below_35mm']:.2f} mm</strong> full XY span below crown height</section>"""
view+='''</main><footer>Each trace follows one modeled point on a bare jaw. The shaded region starts at the nominal 35 mm pawn height. The plotted offset is one dimension of the full XY span. Joint-derived paths omit pad deformation and camera registration error. These samples do not measure the gap to a piece or establish an allowable clearance. The horizontal scale is expanded for visibility.</footer></html>'''
assert view.count('<polyline')==6 and view.count('<circle ')==2*sum(len(t['samples']) for t in a['trials'])
(p/'descent.html').write_text(view)
