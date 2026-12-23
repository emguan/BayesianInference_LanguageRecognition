import tempfile, subprocess,sys
from pathlib import Path
import pandas as pd
import numpy as np
rng=np.random.default_rng(42)
with tempfile.TemporaryDirectory() as tmp:
    rows=[]
    for l in ['es','id']:
        for s in range(30):
            for v,mu in [('a',(750,1500)),('i',(300,2300)),('u',(350,850))]:
                for x in rng.normal(mu,(45,100),size=(8,2)):
                    rows.append([l,f'{l}_{s}',v,*x])
    path=Path(tmp)/'data.csv';pd.DataFrame(rows,columns=['language','speaker','vowel','f1','f2']).to_csv(path,index=False)
    subprocess.run([sys.executable,'main.py','--data',str(path),'--languages','es','id','--vowels','a','i','u','--out',str(Path(tmp)/'results')],check=True,stdout=subprocess.DEVNULL)
    m=pd.read_csv(Path(tmp)/'results/metrics.csv');assert len(m)==48 and np.isfinite(m.select_dtypes('number')).all().all()
    print('Smoke test passed')
