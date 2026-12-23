import sys
from src.dataset import load
d=load(sys.argv[1]);print(d.groupby(['language','vowel']).agg(tokens=('vowel','size'),speakers=('speaker','nunique')).to_string())
