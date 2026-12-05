"""
Diagnóstico complementario del SMA:
- significancia frente al azar (test binomial),
- fiabilidad intra-sujeto de los agentes locales,
- tareas binarias (desagradable vs agradable, neutra vs emocional),
- variación del resultado con la semilla.

Uso: python src/diagnostico.py data/dataset_v4.csv
"""
import sys, numpy as np, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, __import__('os').path.dirname(__file__)); from sma_emociones import *
from scipy.stats import binomtest
X_by,y_by,P_by,f=load_data_by_subject(sys.argv[1] if len(sys.argv)>1 else 'data/dataset_v4.csv',True)
n=1431
for acc in (0.372,0.382): print(acc, 'p vs azar', binomtest(int(acc*n),n,1/3,alternative='greater').pvalue)
# agent reliability (within-subject CV)
net=MultiAgentCooperativeNetwork().fit(X_by,y_by,P_by)
rel=np.array([a.reliability for a in net.agents.values()]); print('intra-sujeto acc media',rel.mean(),rel.std(), (rel>0.5).sum())
# binary neg vs pos LOSO centralized
Xb={s:X_by[s][y_by[s]!=1] for s in X_by}; yb={s:(y_by[s][y_by[s]!=1]==2).astype(int) for s in X_by}
yt,yp,_=loso_centralized(Xb,yb); print('binario neg vs pos LOSO', accuracy_score(yt,yp))
# neutral vs emotional
yb2={s:(y_by[s]!=1).astype(int) for s in X_by}
yt,yp,_=loso_centralized(X_by,yb2); print('neutra vs emocional LOSO acc',accuracy_score(yt,yp),'bal',f1_score(yt,yp,average="macro"))
# seeds variance SMA vs central
for sd in (1,2):
    net=MultiAgentCooperativeNetwork(seed=sd,top_k=10).fit(X_by,y_by,P_by)
    a=accuracy_score(*loso_multiagent(net,X_by,y_by,P_by)[:2]); c=accuracy_score(*loso_centralized(X_by,y_by,sd)[:2]); print('seed',sd,'SMA',a,'cent',c)
