from aa import base,build,run
import csv,sys

if sys.argv[1:]!=['--already-probed']:
    run('sensitive.log','lib/llama-imatrix','-m','original.gguf','-f','calibration.txt','-o','sensitive.gguf',
        '-ngl','99','-t','4','-c','512','--chunks','32','--no-ppl','--output-frequency','32',
        '--dkl-probe','--probe-chunks','1')
with open('results/aa.csv','a') as f:
    w=csv.writer(f,lineterminator='\n')
    for name,head in [('aaD','q4_k'),('aaE','q5_k')]:
        row=build(name,head,base.removeprefix('q2_k,'),'sensitive','measured')
        w.writerow(row);f.flush()
        print(row[:-1],flush=True)
