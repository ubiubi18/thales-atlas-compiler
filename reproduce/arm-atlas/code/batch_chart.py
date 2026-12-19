"""Render the two-host aggregate throughput comparison from the audited tables."""
from analyze import OUT
import csv, math
from html import escape

def plot():
    with (OUT/'al-summary.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (OUT/'al-default32.csv').open() as f:
        native=float(next(csv.DictReader(f))['tps'])
    art=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="494" viewBox="0 0 1000 494" role="img" aria-labelledby="t d">',
         '<title id="t">Qwen3 throughput by batch size</title>',
         '<desc id="d">Two charts with separate vertical scales compare stock CPU, one input per tile and shared weight decoding. The ordinary Mac BLAS result is called out at batch 32.</desc>',
         '<rect width="1000" height="494" rx="14" fill="#fafbf9"/>',
         '<g font-family="Arial, Helvetica, sans-serif">']
    ink='#172e39';muted='#446070'
    def label(x,y,s,size=14,color=ink,anchor='start',bold=False):
        art.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>')
    def line(x,y,x2,y2,c,w=1):
        art.append(f'<path d="M{x} {y}L{x2} {y2}" stroke="{c}" stroke-width="{w}"/>')
    label(35,40,'Qwen3 throughput by batch size',26,bold=True)
    label(35,68,'Total tokens/s across active sequences · Two CPU threads · Separate vertical scales',16,muted)
    colors=['#7b8498','#1767ac','#007754','#a04715']
    names=['Stock CPU','One input per tile','Shared weights','Mac default at 32']
    for i,x in enumerate((35,220,440,650)):
        line(x,101,x+22,101,colors[i],4)
        label(x+31,106,names[i],15,colors[i],bold=True)
    for i,(machine,title) in enumerate([('pi4','Raspberry Pi 4'),('m1','Apple M1 Max')]):
        a=sorted([r for r in rows if r['host']==machine],key=lambda r:int(r['batch']))
        ticks=[int(r['batch']) for r in a]
        fields=['stock_tps','solo_tps','shared_tps']
        left=76+492*i;top=174;bottom=366;w=371
        peak=max(float(r[f]) for r in a for f in fields)
        if i:peak=max(peak,native)
        step=math.ceil(peak/(40 if i else 4))*(10 if i else 1)
        def x(j):return left+w*j/5
        def y(v):return bottom-(bottom-top)*v/(4*step)
        label(left-41,152,title,19,bold=True)
        for k in range(5):
            yy=y(step*k)
            line(left,yy,left+w,yy,'#d4dfdf')
            label(left-12,yy+5,step*k,13,muted,'end')
        for j,b in enumerate(ticks):label(x(j),bottom+23,b,14,muted,'middle')
        label(left+w/2,417,'Simultaneous sequences',15,ink,'middle')
        for n,f in enumerate(fields):
            pts=[(x(j),y(float(r[f]))) for j,r in enumerate(a)]
            coords=' '.join(f'{xx:.2f},{yy:.2f}' for xx,yy in pts)
            dash=['stroke-dasharray="6 4"','stroke-dasharray="3 4"',''][n]
            art.append(f'<polyline points="{coords}" fill="none" stroke="{colors[n]}" stroke-width="3" {dash}/>')
            for xx,yy in pts:art.append(f'<circle cx="{xx}" cy="{yy}" r="4" fill="{colors[n]}"/>')
        if i:
            xx=x(5);yy=y(native)
            art.append(f'<path d="M{xx} {yy-6}l6 6 -6 6 -6 -6Z" fill="{colors[3]}"/>')
            label(xx-13,yy+4,f'BLAS {native:.1f}',14,colors[3],'end',True)
    label(35,459,'Each sequence receives three fixed next tokens. The CPU curves show medians over four measured rounds.',14,muted)
    label(35,480,'At 32 inputs the default Mac runtime bypasses our CPU path. The isolated Mac curve uses the CPU without BLAS.',14,muted)
    art.append('</g></svg>')
    (OUT/'batch.svg').write_text('\n'.join(art)+'\n')

if __name__=='__main__':plot()
