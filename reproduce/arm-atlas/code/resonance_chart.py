"""Compare the replicated spectral peak and the extra bytes saved by each predictor."""
from statistics import mean
from html import escape
from analyze import OUT


def plot(peaks, summary):
    first = [r for r in peaks if r['mode']=='thales17' and r['split']=='replication' and r['matrix']==0]
    assert len(first)==5 and all(r['validation_peak']==1 for r in first)
    costs = {r['method']:r['wire_per_position'] for r in summary
             if r['mode']=='thales17' and r['split']=='replication'}
    ink, muted, blue, teal, amber = '#172e39', '#436070', '#1767ac', '#147964', '#ad611b'
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="414" viewBox="0 0 1040 414" role="img" aria-labelledby="t d">',
             '<title id="t">A strong first frequency and a small predictive gain</title>',
             '<desc id="d">For the first attention projection, most energy at one cycle per window disappears after removing the position mean. Choosing past values saves more bytes than either the linear or Thales oscillator bank.</desc>',
             '<rect width="1040" height="414" rx="14" fill="#fafbf9"/>',
             '<g font-family="Arial, Helvetica, sans-serif">']

    def label(x,y,text,size=16,color=ink,bold=False):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                     f'font-weight="{700 if bold else 400}">{escape(text)}</text>')

    def bar(x,y,title,amount,unit,maxval,color):
        length=amount/maxval*330
        label(x,y,title)
        lines.append(f'<rect x="{x}" y="{y+9}" width="{length:.2f}" height="15" rx="3" fill="{color}"/>')
        label(round(x+length+10),y+23,f'{amount:.2f}{unit}',15,color,True)

    label(32,42,'How much of the signal helps compression?',27,ink,True)
    label(32,72,'Thales byte model   /   second test sample   /   128 windows of 64 positions   /   five seeds',16,muted)
    lines.append('<path d="M32 93H1008 M520 114V376" stroke="#c3d2d7"/>')
    label(32,132,'Energy at one cycle per window',20,ink,True)
    label(32,157,'First attention projection, mean removed',15,muted)
    label(554,132,'Extra bytes saved per position',20,ink,True)
    label(554,157,'Beyond width packing, all eight matrices',15,muted)
    for i,(name,key,color) in enumerate([('Original order','ordered_pct',blue),
                                         ('After subtracting position means','position_adjusted_pct',teal),
                                         ('Randomized order','shuffled_pct',amber)]):
        bar(32,200+i*68,name,mean(r[key] for r in first),'%',32,color)
    for i,(name,key,color) in enumerate([('Thales oscillators','thales',blue),
                                         ('Linear predictors','linear',amber),
                                         ('Choice of seven earlier positions','echo',teal)]):
        bar(554,200+i*68,name,costs['pack']-costs[key],' B',52,color)
    label(32,393,'Energy shares use each signal’s own total.',14,muted)
    label(554,393,f"Packing alone saved {costs['fixed']-costs['pack']:.2f} B, before setup.",14,muted)
    lines.append('</g></svg>')
    (OUT/'resonance.svg').write_text('\n'.join(lines)+'\n')
