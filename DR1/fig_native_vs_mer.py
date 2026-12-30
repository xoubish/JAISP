"""Native 0.3" NISP stream vs MER 0.1" NISP: same recipe (s2d_skip_ap03_ms), same sky windows.
Inputs: eval_s2d_native.py tables (wide context scored against the deep images, 322 validation tiles).
Sources are matched between the two runs by position and binned by the S/N of the MER deep image,
because the aperture S/N of the same source is ~0.78x lower in the native deep image.
usage: python DR1/fig_native_vs_mer.py [native_tag [mer_tag [suffix]]]"""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
S="/stage/irsa-jointproc-data00/JAISP/logs/"; OUT="/home/shemmati/Work/Projects/JAISP/DR1/figures/"
NT=sys.argv[1] if len(sys.argv)>1 else "nisp03"; MT=sys.argv[2] if len(sys.argv)>2 else "ap03ms40_w258"; SUF=sys.argv[3] if len(sys.argv)>3 else ""
CN,CM,INK,MUTE,GRID="#f47230","#257de0","#1f2328","#6b7280","#e3e6ea"
EB=["euclid_VIS","euclid_Y","euclid_J","euclid_H"]; NB=EB[1:]; RB=["rubin_u","rubin_g","rubin_r","rubin_i","rubin_z","rubin_y"]
lab=lambda b: b.replace("rubin_","Rubin ").replace("euclid_","Euclid ")
nmad=lambda x: 1.4826*np.nanmedian(np.abs(x-np.nanmedian(x)))
def style(a):
    for s in ("top","right"): a.spines[s].set_visible(False)
    a.tick_params(colors=MUTE,labelsize=8); a.grid(color=GRID,lw=0.6); a.set_axisbelow(True)

# ---------- matched table
N=pd.read_csv(S+f"eval_s2d_{NT}.csv"); M=pd.read_csv(S+f"eval_s2d_{MT}.csv")
Ng=dict(tuple(N.groupby(["mode","tile","band"]))); out=[]
for k,m in M.groupby(["mode","tile","band"]):
    n=Ng.get(k)
    if n is None or len(n)==0: continue
    d,i=cKDTree(n[["x","y"]].values).query(m[["x","y"]].values); ok=d<=2.5
    m=m[ok].reset_index(drop=True); n=n.iloc[i[ok]].reset_index(drop=True)
    out.append(pd.DataFrame(dict(mode=m["mode"],band=m.band,snr=m.snr_deep,peak_n=n.peak,peak_m=m.peak,
        r_n=n.f_pred/n.f_deep,r_m=m.f_pred/m.f_deep,w_n=n.f_wide/n.f_deep,w_m=m.f_wide/m.f_deep,
        o_n=np.hypot(n.dx_pred,n.dy_pred),o_m=np.hypot(m.dx_pred,m.dy_pred),ow_n=np.hypot(n.dx_wide,n.dy_wide),ow_m=np.hypot(m.dx_wide,m.dy_wide))))
D=pd.concat(out); print("matched",len(D),"of",len(M),"MER and",len(N),"native rows")
sel=lambda b,md: D[(D.band==b)&(D["mode"]==md)]
edges=np.logspace(np.log10(5),np.log10(1000),11); cen=np.sqrt(edges[1:]*edges[:-1])
def binned(x,v,f,e=edges,nmin=30):
    return [f(v[(x>=lo)&(x<hi)]) if ((x>=lo)&(x<hi)).sum()>=nmin else np.nan for lo,hi in zip(e[:-1],e[1:])]

# ---------- summary table
rows=[]
for b in RB+EB:
    for md in (("hidden","visible") if b.startswith("euclid") else ("hidden",)):
        for lo,hi in ((5,12),(12,30),(30,100),(100,1e9)):
            w=sel(b,md); w=w[(w.snr>=lo)&(w.snr<hi)]
            rows.append(dict(band=b,mode=md,snr=f"{lo}-{hi if hi<1e8 else 'inf'}",n=len(w),med_native=w.r_n.median(),med_mer=w.r_m.median(),
                sc_native=nmad(w.r_n.values),sc_mer=nmad(w.r_m.values),off_native=w.o_n.median(),off_mer=w.o_m.median(),
                wide_sc_native=nmad(w.w_n.values) if b in NB else np.nan,wide_sc_mer=nmad(w.w_m.values) if b in EB else np.nan))
T=pd.DataFrame(rows); T.to_csv(S+f"eval_s2d_native_vs_mer{SUF}_summary.csv",index=False)
pd.set_option("display.width",250); pd.set_option("display.max_rows",200); print(T.round(3).to_string(index=False))
f=pd.concat([pd.read_csv(S+f"eval_s2d_{t}_preddet.csv").assign(run=r) for t,r in ((NT,"native"),(MT,"mer"))]); f=f[f.snr_pred>=5]; f["false"]=f.snr_deep<2
print("\nfalse sources (%): prediction >= 5 sigma where the deep image has < 2 sigma\n",(f.groupby(["band","mode","run"])["false"].mean().unstack("run")*100).round(2).to_string())

# ---------- Euclid, given and hidden
def euclid(md,fn,title):
    fig,ax=plt.subplots(3,4,figsize=(14,9.5),sharex=True,gridspec_kw=dict(hspace=0.22,wspace=0.25))
    R=[("r","w",np.nanmedian,"median flux / deep flux",(0.7,1.3)),("r","w",nmad,"scatter of flux / deep flux",(0,0.5)),("o","ow",np.nanmedian,"median centroid offset from deep (arcsec)",(0,0.2))]
    for j,b in enumerate(EB):
        w=sel(b,md); x=w.snr.values
        for i,(c,cw,fu,yl,lim) in enumerate(R):
            a=ax[i,j]
            a.plot(cen,binned(x,w[cw+"_m"].values,fu),color=INK,lw=1.6,marker="o",ms=3,label="Wide image measured directly (MER 0.1\")")
            if b in NB: a.plot(cen,binned(x,w[cw+"_n"].values,fu),color=INK,lw=1.6,ls="--",marker="o",ms=3,label="Wide image measured directly (native 0.3\")")
            a.plot(cen,binned(x,w[c+"_m"].values,fu),color=CM,lw=2.2,marker="o",ms=4,label="Model with MER NISP")
            a.plot(cen,binned(x,w[c+"_n"].values,fu),color=CN,lw=2.2,marker="o",ms=4,label="Model with native NISP")
            if i==0: a.axhline(1,color=MUTE,lw=1,ls=":"); a.set_title(lab(b),fontsize=11,color=INK,loc="left")
            a.set_ylim(*lim); a.set_xscale("log"); style(a)
            if j==0: a.set_ylabel(yl,color=INK,fontsize=9)
            if i==2: a.set_xlabel('S/N in the MER deep image (1" aperture)',color=MUTE,fontsize=9)
    h,l=ax[0,1].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=4,frameon=False,fontsize=10,bbox_to_anchor=(0.5,0.02))
    fig.suptitle(title,x=0.125,ha="left",fontsize=13,color=INK,y=0.93); fig.savefig(OUT+fn,dpi=130,bbox_inches="tight"); plt.close(fig)
euclid("visible",f"native_vs_mer{SUF}_euclid_given.png","Euclid band predicted with its wide-depth image given, scored against the deep image (same sources in both runs)")
euclid("hidden",f"native_vs_mer{SUF}_euclid_hidden.png","Euclid band hidden and predicted from Rubin plus the other wide-depth Euclid bands (same sources in both runs)")

# ---------- Rubin (always hidden)
fig,ax=plt.subplots(2,6,figsize=(18,6),sharex=True,gridspec_kw=dict(hspace=0.2,wspace=0.28))
for j,b in enumerate(RB):
    w=sel(b,"hidden"); x=w.snr.values
    for i,(fu,yl,lim) in enumerate(((np.nanmedian,"median predicted / true flux",(0.6,1.6)),(nmad,"scatter of predicted / true flux",(0,0.6)))):
        a=ax[i,j]
        a.plot(cen,binned(x,w.r_m.values,fu),color=CM,lw=2.2,marker="o",ms=4,label="Model with MER NISP")
        a.plot(cen,binned(x,w.r_n.values,fu),color=CN,lw=2.2,marker="o",ms=4,label="Model with native NISP")
        if i==0: a.axhline(1,color=MUTE,lw=1,ls=":"); a.set_title(lab(b),fontsize=11,color=INK,loc="left")
        a.set_ylim(*lim); a.set_xscale("log"); style(a)
        if j==0: a.set_ylabel(yl,color=INK,fontsize=9)
        if i==1: a.set_xlabel('S/N in the deep image (1" aperture)',color=MUTE,fontsize=9)
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=10,bbox_to_anchor=(0.5,-0.03))
fig.suptitle("Rubin band hidden and predicted from the other Rubin bands plus wide-depth Euclid",x=0.125,ha="left",fontsize=13,color=INK,y=0.96)
fig.savefig(OUT+f"native_vs_mer{SUF}_rubin.png",dpi=130,bbox_inches="tight"); plt.close(fig)

# ---------- the clip: hidden NISP flux vs the brightest pixel as each model sees it
pe=np.logspace(np.log10(5),np.log10(1500),14); pc=np.sqrt(pe[1:]*pe[:-1])
fig,ax=plt.subplots(1,3,figsize=(13,4),sharey=True,gridspec_kw=dict(wspace=0.08))
for a,b in zip(ax,NB):
    w=sel(b,"hidden"); w=w[w.snr>=30]
    a.plot(pc,binned(w.peak_m.values,w.r_m.values,np.nanmedian,pe,20),color=CM,lw=2.2,marker="o",ms=4,label="Model with MER NISP")
    a.plot(pc,binned(w.peak_n.values,w.r_n.values,np.nanmedian,pe,20),color=CN,lw=2.2,marker="o",ms=4,label="Model with native NISP")
    a.axvline(100,color=MUTE,lw=1,ls="--"); a.text(104,1.17,"clip at 100",color=MUTE,fontsize=8)
    a.axhline(1,color=MUTE,lw=1,ls=":"); a.set_xscale("log"); a.set_ylim(0,1.25); style(a); a.set_title(lab(b),fontsize=11,color=INK,loc="left")
ax[0].set_ylabel("median predicted / deep flux (band hidden)",color=INK,fontsize=9); ax[0].legend(frameon=False,fontsize=9,loc="lower left")
fig.supxlabel("S/N of the source's brightest pixel in the deep image, in that model's own pixels (0.1\" MER, 0.3\" native)",color=MUTE,fontsize=9,y=-0.03)
fig.suptitle("Hidden-band flux is lost as the brightest pixel nears the 100-sigma clip; a native pixel has ~2.7x the S/N of a MER pixel",x=0.125,ha="left",fontsize=12,color=INK,y=1.0)
fig.savefig(OUT+f"native_vs_mer{SUF}_clip.png",dpi=130,bbox_inches="tight"); plt.close(fig)

# ---------- images
zn=np.load(S+f"eval_s2d_{NT}_examples.npz"); zm=np.load(S+f"eval_s2d_{MT}_examples.npz"); nn=NT; mm=MT.replace("_w258","")
nn=[k.split("|")[-1] for k in zn.files if "|visible|" in k][0]; mm=[k.split("|")[-1] for k in zm.files if "|visible|" in k][0]
def images(b,fn):
    cols=[(zm,"deep","Deep, MER 0.1\""),(zm,"wide","Wide, MER (input)"),(zm,f"visible|{mm}","MER model, band given"),(zm,f"hidden|{mm}","MER model, band hidden"),
          (zn,"deep","Deep, native 0.3\""),(zn,"wide","Wide, native (input)"),(zn,f"visible|{nn}","Native model, band given"),(zn,f"hidden|{nn}","Native model, band hidden")]
    if b=="euclid_VIS": cols=[cols[0],cols[1],cols[2],cols[6],cols[3],cols[7]]
    fig,ax=plt.subplots(4,len(cols),figsize=(2.6*len(cols),10.6),gridspec_kw=dict(hspace=0.03,wspace=0.03))
    for k in range(4):
        for j,(z,key,t) in enumerate(cols):
            im=z[f"{k}|{b}|{key}"]; c=im.shape[0]//2; h=im.shape[0]//4; im=im[c-h:c+h,c-h:c+h]
            # each image in units of its own deep sky noise per displayed pixel; native NISP pixels are replicated 3x3
            ax[k,j].imshow(np.arcsinh(im/3.0),origin="lower",cmap="gray_r",vmin=np.arcsinh(-1.5),vmax=np.arcsinh(40/3.0),interpolation="nearest")
            ax[k,j].set_xticks([]); ax[k,j].set_yticks([])
            if k==0: ax[k,j].set_title(t,fontsize=9,color=INK)
    fig.suptitle(f"{lab(b)}: central {2*h*0.1:.0f}\" of four validation windows",x=0.125,ha="left",fontsize=12,color=INK,y=0.92)
    fig.savefig(OUT+fn,dpi=120,bbox_inches="tight"); plt.close(fig)
images("euclid_J",f"native_vs_mer{SUF}_images_J.png"); images("euclid_VIS",f"native_vs_mer{SUF}_images_VIS.png")
print("figures in",OUT)
