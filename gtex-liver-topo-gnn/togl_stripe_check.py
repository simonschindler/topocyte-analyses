"""Scan-stripe check of the Virchow2 TOGL filtrations (2026-11-30): share of each map's variance explained by image column vs
row (every 5th slide), and the dominant period of the column profile of the v2-regularised maps. Run: .venv/bin/python togl_stripe_check.py"""
import os
import numpy as np, pandas as pd
from pathlib import Path
G=Path("out/togl_fm")  # graphs
FM=Path("out/togl_fm_sym" if os.environ.get("TOGL_SYM","0")=="1" else "out/togl_fm")  # TOGL_SYM=1: symmetrised runs
def r2(v, key):
    df=pd.DataFrame({"v":v,"k":key}); m=df.groupby("k")["v"].transform("mean")
    return 1-((df.v-m)**2).sum()/((df.v-df.v.mean())**2).sum()
rows=[]
slides=sorted(p.stem for p in (FM/"filtrations_togl_regv2").glob("*.npz"))[::5]
for s in slides:
    g=np.load(G/"graphs"/f"{s}.npz")
    o={int(r[0]):(r[1],r[2]) for r in g["origin"]}
    ox=np.array([o[int(t)][0] for t in g["tissue"]]); oy=np.array([o[int(t)][1] for t in g["tissue"]])
    col=np.round((ox/226.0)+g["ij"][:,1]).astype(int); row=np.round((oy/226.0)+g["ij"][:,0]).astype(int)
    sets={"PC1-4 raw":g["x"][:,:4]}
    for name,sub in (("togl","filtrations"),("togl_regstrong","filtrations_togl_regstrong"),("togl_regv2","filtrations_togl_regv2"),("gfl","filtrations_gfl")):
        if not (FM/sub/f"{s}.npz").exists(): continue
        sets[name]=np.load(FM/sub/f"{s}.npz")["F"]
    for name,F in sets.items():
        for j in range(F.shape[1]):
            rows.append({"set":name,"slide":s,"j":j,"r2_col":r2(F[:,j],col),"r2_row":r2(F[:,j],row)})
d=pd.DataFrame(rows)
print(len(slides),"slides")
print(d.groupby("set")[["r2_col","r2_row"]].median().round(3))
print((d.assign(stripe=d.r2_col>0.5).groupby("set")["stripe"].mean()).round(3))
# periodicity of the column profile for v2
s=slides[0]
per=[]
for s in slides:
    g=np.load(G/"graphs"/f"{s}.npz"); F=np.load(FM/"filtrations_togl_regv2"/f"{s}.npz")["F"]
    o={int(r[0]):(r[1],r[2]) for r in g["origin"]}
    ox=np.array([o[int(t)][0] for t in g["tissue"]])
    col=np.round((ox/226.0)+g["ij"][:,1]).astype(int); col-=col.min()
    for j in range(F.shape[1]):
        prof=np.bincount(col,F[:,j])/np.maximum(np.bincount(col),1)
        prof=prof-prof.mean(); p=np.abs(np.fft.rfft(prof))**2; fr=np.fft.rfftfreq(len(prof))
        k=1+np.argmax(p[1:]); per.append(1/fr[k])
per=np.array(per); print("dominant column period (tiles): median %.1f, IQR %.1f-%.1f; in µm: %.0f" % (np.median(per),*np.percentile(per,[25,75]), np.median(per)*112))
