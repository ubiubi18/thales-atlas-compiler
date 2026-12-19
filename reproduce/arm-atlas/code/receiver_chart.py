"""Show what the modeled link still has to deliver after each matrix finishes."""
from html import escape
from analyze import OUT


def plot(rows):
    selected = {(r['bits_per_cycle_each_way'],r['path']): r for r in rows if r['mode']=='thales17'
                and r['bits_per_cycle_each_way'] in (16,8)}
    ink, muted, active, return_only = '#172e39', '#446070', '#1767ac', '#e3a042'
    art = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="492" viewBox="0 0 1000 492" role="img" aria-labelledby="t d">',
           '<title id="t">Simulated Thales transfer time for eight dependent matrices</title>',
           '<desc id="d">At two link widths the bars split total cycles into time through the final output of each matrix and extra time to drain its return queue. The receiver path is shortest in both cases.</desc>',
           '<rect width="1000" height="492" rx="14" fill="#fafbf9"/>',
           '<g font-family="Arial, Helvetica, sans-serif">']

    def label(x,y,text,size=16,color=ink,bold=False,anchor='start'):
        art.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}">{escape(str(text))}</text>')

    def bar(x,y,w,h,fill):
        art.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{fill}"/>')

    label(32,40,'Thales transfer time for eight dependent matrices',26,bold=True)
    label(32,68,'Modeled cycles per position · Separate input and output links · CPU work excluded',16,muted)
    for x, color, name in [(32,active,'Until the last output of each matrix'),(368,return_only,'Extra time to finish delivery')]:
        bar(x,91,19,12,color)
        label(x+28,103,name,15)
    scale = 640/max(r['cycles_with_return'] for r in selected.values())
    for i, width in enumerate((16,8)):
        top = 143+156*i
        label(32,top,f'{width} bits per clock in each direction',18,bold=True)
        label(958,top,'Total cycles',15,muted,False,'end')
        for j,(path, title) in enumerate((('original','Original'), ('reuse','Reuse inputs'), ('receiver','Reuse + CPU scaling'))):
            row = selected[width,path]
            y = top+14+36*j
            pos = 222
            label(32,y+17,title)
            for k, color in [('cycles_to_output',active), ('extra_drain_cycles',return_only)]:
                w = scale*row[k]
                bar(pos,y,w,23,color)
                if w>54:
                    label(round(pos+w/2,1),y+17,f'{row[k]:,}',15,'#ffffff' if color==active else ink,False,'middle')
                else:
                    label(round(pos+w+8,1),y+17,f'{row[k]:,}',15,ink)
                pos += w
            label(958,y+18,f"{row['cycles_with_return']:,}",18,bold=True,anchor='end')
    a = selected[8,'reuse']['cycles_with_return']
    b = selected[8,'receiver']['cycles_with_return']
    label(32,465,f'At 8 bits per clock, the smaller return message cuts the total from {a:,} to {b:,} cycles.',16,muted)
    art.append('</g></svg>')
    (OUT/'receiver.svg').write_text('\n'.join(art)+'\n')
