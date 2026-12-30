"""Draw the original model and result figures directly from the public tables."""
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
import argparse
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from PIL import Image

from band3_kinetics import signal, ceiling
from src.publication_model import model, ROOT
from src.publication_stats import paired

BASE=ROOT/"publication"
EV=BASE/"evaluation"
OUT=BASE/"figures"
RESULT=BASE/"results"
W=7.35
INK="#162C40"
BLUE="#185D93"
TEAL="#007565"
GOLD="#AC4A0A"
MUTED="#526575"
GRAY="#8A9BA9"
PALE="#E0E8EE"
PLUM="#73518B"
PLOT_FONT="Arial" if any(f.name=="Arial" for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
mpl.rcParams.update({
    "font.family":PLOT_FONT,"font.size":9.1,"text.color":INK,
    "axes.labelcolor":INK,"axes.labelsize":9.1,"axes.titlesize":10.1,
    "axes.titleweight":"bold","axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":GRAY,"axes.linewidth":.65,"axes.axisbelow":True,
    "ytick.labelsize":8.4,"xtick.labelsize":8.4,"xtick.color":MUTED,"ytick.color":MUTED,
    "xtick.major.size":2.4,"ytick.major.size":2.4,
    "lines.solid_capstyle":"round","legend.frameon":False,"legend.fontsize":8.5,
    "pdf.fonttype":42,"ps.fonttype":42,"figure.dpi":115,"savefig.facecolor":"white",
    "grid.color":PALE,"grid.linewidth":.55,"axes.unicode_minus":False,
    "mathtext.fontset":"custom","mathtext.rm":PLOT_FONT,
    "mathtext.it":PLOT_FONT+":italic","mathtext.bf":PLOT_FONT+":bold",
})


def save(fig,number):
    OUT.mkdir(exist_ok=True,parents=True)
    name=OUT/("Fig"+str(number))
    fig.set_dpi(300)
    fig.canvas.draw()
    raw=np.asarray(fig.canvas.buffer_rgba())
    if raw[:,:,3].min()!=255 or raw.shape[1]>2250 or raw.shape[0]>2625:
        raise ValueError("Figure must fit print dimensions and have an opaque background")
    dest=name.with_suffix(".tif")
    Image.fromarray(raw[:,:,:3].copy()).save(dest,compression="tiff_lzw",dpi=(300,300))
    if dest.stat().st_size>10_000_000:
        raise ValueError("TIFF file is over 10 MB")
    fig.savefig(name.with_suffix(".png"),dpi=300)
    fig.savefig(name.with_suffix(".pdf"),metadata={"Creator":"Matplotlib","CreationDate":None})
    if os.environ.get("QSP_FIG_PREVIEW"):
        fig.savefig(Path(os.environ["QSP_FIG_PREVIEW"])/(name.name+".png"),dpi=146)
    print(name.name,raw.shape[1],raw.shape[0],PLOT_FONT,flush=True)
    plt.close(fig)


def label(fig,x,y,s):
    fig.text(x,y,s,weight="bold",fontsize=10.4,ha="left",va="center")


def legend_point(c,marker,label):
    return Line2D([0],[0],marker=marker,color=c,markeredgewidth=.8,
                  markersize=5.,label=label,linestyle="none")


def diagram():
    h=5.24
    fig=plt.figure(figsize=(W,h))
    ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,h))
    ax.axis("off")

    def box(x,y,w,first,second="",col=INK,fill="#F3F6F9",height=.53):
        ax.add_patch(FancyBboxPatch((x-w/2,y-height/2),w,height,
                     boxstyle="round,pad=0.012,rounding_size=0.045",
                     ec=col,lw=.88,fc=fill,zorder=3))
        ax.text(x,y+(.095 if second else 0),first,ha="center",va="center",fontsize=9.3,
                color=col,fontweight="bold",zorder=4)
        if second:
            ax.text(x,y-.105,second,ha="center",va="center",fontsize=8.6,color=INK,zorder=4)

    def arrow(x0,y0,x1,y1,color=MUTED,assumed=False):
        ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),lw=1.15,mutation_scale=10,
                     arrowstyle="-|>",color=color,linestyle="--" if assumed else "-",
                     zorder=2,shrinkA=0,shrinkB=1))

    ax.text(.06,5.05,"A   Drug exposure and cell response",fontsize=10.5,fontweight="bold")
    xs=[1.17,3.65,6.17]
    color=["#EDF5FA","#EEF7F5","#F8F2EC"]
    for x,heading,subtitle,first,second,c,bg in zip(xs,
            ["Hydroxyurea","Imatinib","Both drugs"],
            ["Daily average concentration","Unbound plasma concentration","Joint suppression of marrow"],
            ["Red-cell turnover","Red-cell drug exposure","Blood counts"],
            ["HbF distribution and cell size","Band 3 phosphorylation and injury","Scheduled tests and thresholds"],
            [BLUE,TEAL,GOLD],color):
        box(x,4.58,2.15,heading,subtitle,c,bg)
        box(x,3.76,2.15,first,second,c,bg)
        arrow(x,4.30,x,4.05,c)
    box(2.41,2.88,3.24,"Underlying episode rate","Baseline risk, susceptibility and injury",INK,"#F2F5F7")
    arrow(xs[0],3.48,1.86,3.16,BLUE,True)
    arrow(xs[1],3.48,2.95,3.16,TEAL,True)
    box(6.17,2.88,2.15,"Treatment interruption","Changes subsequent exposure",GOLD,color[2])
    arrow(xs[2],3.48,xs[2],3.17,GOLD)
    ax.plot([.06,7.29],[2.40,2.40],lw=.72,color=PALE)
    ax.text(.06,2.15,"B   Episode classification and care",fontsize=10.5,fontweight="bold")
    box(1.01,1.20,1.8,"One episode","Three-day refractory time")
    box(3.31,1.65,1.85,"Acute chest syndrome","Always attended",PLUM,"#F4F0F7")
    box(3.31,.76,1.85,"Other episodes","Attendance may change",TEAL,color[1])
    box(6.17,1.65,2.15,"Attended crisis","Counted in primary rate",BLUE,color[0])
    box(6.17,.76,2.15,"Home episode","Assumed pain duration",MUTED,"#F3F6F9")
    arrow(1.92,1.27,2.37,1.65)
    arrow(1.92,1.13,2.37,.76)
    arrow(4.25,1.65,5.08,1.65,PLUM)
    arrow(4.25,.88,5.08,1.56,TEAL)
    arrow(4.25,.76,5.08,.76,TEAL)
    ax.text(.11,.15,"Unbound imatinib may change attendance for other episodes.",fontsize=8.7,color=TEAL,va="center")
    ax.plot([4.20,4.53],[.15,.15],ls="--",color=MUTED,lw=1.15)
    ax.text(4.60,.15,"Assumed link to episode rate",color=MUTED,fontsize=8.5,va="center")
    return fig


def lab_comparisons():
    pub=pd.read_csv(EV/"public_comparisons.csv")
    past=pd.read_csv(EV/"development_checks.csv")
    kin=pd.read_csv(EV/"kinshasa_checks.csv")
    table=pd.concat([pub,past,kin],ignore_index=True)
    fig=plt.figure(figsize=(W,5.50))
    label(fig,.015,.963,"A   Guadeloupe, 24 adults")
    fig.legend(handles=[Line2D([0],[0],color=INK,marker="o",ms=3.7,lw=1.25,label="Reported mean"),
                        Line2D([0],[0],color=BLUE,ls="--",marker="s",ms=3.7,lw=1.25,label="Model mean")],
               ncol=2,loc="center right",bbox_to_anchor=(.995,.965),columnspacing=1.3)
    for j,(k,title,ylim) in enumerate([("hbf","HbF (%)",(3,19)),("mcv","MCV (fL)",(77,112)),
                                       ("retic","ARC relative to baseline",(.4,1.08))]):
        ax=fig.add_axes([.069+j*.328,.619,.244,.226])
        a=pub[(pub.group=="Guadeloupe") & (pub.model=="reference") & (pub.marker==k)].sort_values("day")
        months=np.array([0,1,3,6,12])
        start=a.baseline.iloc[0] if j<2 else 1.
        ax.fill_between(months,np.r_[start,a.simulation_p05],np.r_[start,a.simulation_p95],
                        color="#DEEAF3",linewidth=0)
        ax.plot(months,np.r_[start,a.predicted],"s--",color=BLUE,ms=3.5,lw=1.25)
        ax.plot(months,np.r_[start,a.observed],"o-",color=INK,ms=3.8,lw=1.2)
        ax.set(xlim=(-.45,12.45),ylim=ylim,xticks=[0,3,6,9,12],xlabel="Months")
        ax.set_title(title,loc="center",fontsize=9.2,pad=5)
        ax.grid(axis="y")
    label(fig,.015,.478,"B   Absolute reticulocyte counts")
    ax=fig.add_axes([.285,.112,.682,.27])
    rows=[("Creteil",182,"Créteil, 6 months","median, n = 58"),
          ("Hebert Table 1 group B",182,"Hebert, ≥6 months","median, n = 10"),
          ("Kinshasa",364,"Kinshasa, 12 months","mean, n = 39"),
          ("Kinshasa",728,"Kinshasa, 24 months","mean, n = 25")]
    ticks=[]
    for i,(group,day,title,kind) in enumerate(rows[::-1]):
        df=table[(table.group==group)&(table.day==day)&(table.marker=="retic")].set_index("model")
        ref=df.loc["reference"]
        ax.add_patch(Rectangle((.75*ref.observed,i-.33),.5*ref.observed,.66,facecolor="#E1EFE8",zorder=0))
        ax.hlines(i,ref.simulation_p05,ref.simulation_p95,color=BLUE,lw=1.55)
        for val,shade,point in [(ref.observed,INK,"D"),(ref.predicted,BLUE,"o"),
                                 (df.loc["prior","predicted"],GRAY,"s"),
                                 (df.loc["variable_residence","predicted"],GOLD,"^")]:
            ax.scatter(val,i,s=34,marker=point,c=shade,edgecolor="white",lw=.6,zorder=3)
        ticks.append(title+"\n"+kind)
    ax.set(yticks=range(4),yticklabels=ticks,xlim=(0,290),ylim=(-.5,3.5),
           xlabel="Absolute reticulocyte count (10⁹/L)")
    ax.tick_params(axis="y",length=0,pad=6)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    fig.legend(handles=[legend_point(INK,"D","Reported"),legend_point(GRAY,"s","Earlier model"),
              legend_point(BLUE,"o","Reference model"),legend_point(GOLD,"^","Variable residence")],
              loc="center",bbox_to_anchor=(.55,.423),ncol=4,handletextpad=.22,columnspacing=.92)
    return fig


def historical_arc():
    """Levels are cross-sectional. The simulated change uses matched visits."""
    def rows(name):
        frame=pd.read_csv(EV/("msh_lab_"+name+".csv"),float_precision="round_trip")
        return frame[frame.marker=="retic"].copy()
    levels,contrasts,changes=[rows(name) for name in ["levels","contrasts","trajectory"]]
    times=["week10","week104"]
    fig=plt.figure(figsize=(W,5.56))
    label(fig,.018,.966,"A    Mean absolute reticulocyte count")
    label(fig,.536,.966,"B    HU minus placebo")
    ax=fig.add_axes([.102,.592,.344,.292])
    bx=fig.add_axes([.618,.592,.35,.292])
    for arm,c,marker in [("hu",BLUE,"o"),("placebo",TEAL,"s")]:
        g=levels[(levels.model=="reference") & (levels.arm==arm)].set_index("visit").loc[times]
        for metric,style,fill,dx in [("observed","-",c,-.044),("predicted","--","white",.044)]:
            ax.plot(np.arange(2)+dx,g[metric],color=c,linestyle=style,linewidth=1.3,
                    marker=marker,markersize=5.,markerfacecolor=fill,markeredgewidth=1.1)
    ax.set(ylabel="ARC (10⁹/L)",ylim=(150,364),yticks=[150,200,250,300,350])
    ax.legend(handles=[legend_point(BLUE,"o","Hydroxyurea (HU)"),legend_point(TEAL,"s","Placebo")],
              ncol=2,bbox_to_anchor=(.50,1.00),loc="lower center",handletextpad=.25,
              borderaxespad=0.,columnspacing=1.05)
    t=contrasts[contrasts.model=="reference"].set_index("visit").loc[times]
    for observed,c,dx in [(True,INK,-.045),(False,BLUE,.045)]:
        key="observed" if observed else "predicted"
        lo,hi=(("review_ci_low","review_ci_high") if observed else ("simulation_p05","simulation_p95"))
        y=t[key].values
        bx.errorbar(np.arange(2)+dx,y,yerr=[y-t[lo].values,t[hi].values-y],
                    fmt="o-" if observed else "o--",ms=5.,mfc=c if observed else "white",
                    linewidth=1.3,elinewidth=.9,color=c,capsize=2.,mew=1.,
                    label="Reported" if observed else "Simulated")
    bx.axhline(0,linewidth=.8,color=GRAY)
    bx.set(ylabel="Difference in ARC (10⁹/L)",ylim=(-178,5),yticks=[-160,-120,-80,-40,0])
    bx.legend(ncol=2,bbox_to_anchor=(.50,1.00),loc="lower center",handlelength=2,
              handletextpad=.5,borderaxespad=0.,columnspacing=1.)
    for panel in [ax,bx]:
        panel.set(xticks=[0,1],xlim=(-.25,1.25),xticklabels=["Week 10","Late assessment"])
        panel.grid(axis="y")
    label(fig,.018,.482,"C    Change in the HU–placebo difference from week 10 to the late assessment")
    groups=[("reported","Reported means"),("reference","Reference model"),
            ("prior_matched","Earlier cell model"),("variable_residence","Variable residence"),
            ("visit_variation","15% visit variation"),("double_visit_variation","30% visit variation"),
            ("full_adherence","Full adherence")]
    cx=fig.add_axes([.254,.109,.588,.327])
    records=changes[changes.visit=="week104"].set_index("model")
    cx.axvline(0,linewidth=1.05,color=MUTED)
    cx.axhspan(.5,1.5,facecolor="#E9F3FA",alpha=.95,zorder=-2)
    for i,(key,name) in enumerate(groups):
        c=GOLD if i==0 else BLUE if i==1 else MUTED
        if i==0:
            y=records.loc["reference","observed"]
            cx.scatter(y,i,marker="D",s=22,color=c,zorder=3)
        else:
            r=records.loc[key]
            y=r.predicted
            cx.plot([r.simulation_p05,r.simulation_p95],[i,i],color=c,linewidth=1.4)
            cx.scatter(y,i,s=23,color=c,edgecolor="white",lw=.65,zorder=3)
        f=dict(transform=cx.get_yaxis_transform(),va="center",color=c,
               weight="bold" if i<2 else "normal",fontsize=8.6)
        cx.text(-.038,i,name,ha="right",**f)
        cx.text(1.19,i,f"{y:+.1f}".replace("-","−"),ha="right",**f)
    cx.set(ylim=(len(groups)-.5,-.5),xlim=(-105,82),xticks=[-100,-75,-50,-25,0,25,50,75],
           yticks=[],xlabel="Late difference minus week 10 difference (10⁹/L)")
    cx.grid(axis="x")
    cx.spines["left"].set_visible(False)
    return fig


def primary_plots(folder):
    data=pd.read_csv(folder/"primary.csv")
    if (folder/"extension.csv").exists():
        data=pd.concat([data,pd.read_csv(folder/"extension.csv")],ignore_index=True)
    g=paired(data)
    grid=pd.read_csv(folder/"thresholds.csv")
    fig=plt.figure(figsize=(W,5.37))
    label(fig,.014,.962,"A   Underlying and attended rates")
    label(fig,.519,.962,"B   Attended rates and blood counts")
    ax=fig.add_axes([.097,.513,.368,.392])
    axb=fig.add_axes([.607,.513,.371,.392])
    ax.plot([.20,1.35],[.20,1.35],color=GRAY,ls="--",lw=1.)
    for a in (ax,axb):
        a.grid()
    ax.axhline(1,c=MUTED,lw=.8)
    ax.axvline(1,c=MUTED,lw=.8)
    mask=(g.rate_ratio<1)&(g.vascular_rr>=1)
    for sel,c in ((~mask,BLUE),(mask,GOLD)):
        ax.scatter(g.vascular_rr[sel],g.rate_ratio[sel],color=c,s=8,alpha=.34,ec="none")
    ax.text(.045,.94,f"{int(mask.sum())} draws with fewer\nattended crises only",
            va="top",transform=ax.transAxes,color=GOLD,fontsize=8.8,fontweight="bold")
    ax.set(xlim=(.20,1.33),ylim=(.20,1.33),xticks=np.arange(.25,1.3,.25),yticks=np.arange(.25,1.3,.25),
           xlabel="Underlying episode rate ratio",ylabel="Attended-crisis rate ratio")
    axb.add_patch(Rectangle((.2,-1.55),.55,6.55,facecolor="#DAEFE7",zorder=0))
    axb.axhline(5,c=TEAL,lw=.9,ls="--")
    axb.axvline(.75,c=TEAL,lw=.9,ls="--")
    for sel,c,a,sz in ((~g.joint,BLUE,.30,7),(g.joint,TEAL,.9,15)):
        axb.scatter(g.rate_ratio[sel],g.excess_signal_pp[sel],s=sz,color=c,alpha=a,ec="none")
    axb.text(.045,.94,f"{int(g.joint.sum())} of {len(g):,} draws\nmet both thresholds",va="top",
             transform=axb.transAxes,fontsize=8.8,fontweight="bold",color=TEAL)
    axb.set(xlim=(.20,1.27),ylim=(-1.55,57.0),yticks=[0,10,20,30,40,50],xticks=np.arange(.25,1.26,.25),
            xlabel="Attended-crisis rate ratio",ylabel="Excess signal (percentage points)")
    label(fig,.014,.39,"C   Fraction meeting both thresholds")
    ax=fig.add_axes([.097,.113,.88,.211])
    shade=[MUTED,TEAL,PLUM]
    for j,(risk,frame) in enumerate(grid.groupby("limit_pp")):
        frame=frame.sort_values("limit_rr")
        vals=frame.fraction.to_numpy()*100.
        rects=ax.bar(np.arange(3)+(j-1)*.22,vals,.19,color=shade[j],label=f"≤{risk:g} points")
        labels=[str((Decimal(100*int(r.hits))/int(r.draws)).quantize(Decimal(".01"),rounding=ROUND_HALF_UP))
                for r in frame.itertuples()]
        ax.bar_label(rects,labels=labels,padding=2,fontsize=8.5,color=shade[j])
    ax.set(xticks=[0,1,2],xticklabels=["≤0.65","≤0.75","≤0.85"],ylabel="Draws (%)",
           xlabel="Attended-crisis rate ratio threshold",ylim=(0,9.4),yticks=[0,2,4,6,8])
    ax.grid(axis="y")
    ax.legend(ncols=3,loc="upper left",bbox_to_anchor=(-.015,1.08),handlelength=1.,columnspacing=1.)
    return fig


VARIANTS = [
    ("Mechanism", None),
    ("no_effect","No direct benefit"),
    ("biomarker_only","Biomarker only"),
    ("pain_only","Care seeking only"),
    ("vascular","Vascular only"),
    ("strong_care","Stronger care shift"),
    ("no_membrane","No membrane activity"),
    ("strong_membrane","Strong membrane activity"),
    ("Marrow and monitoring",None),
    ("marrow_none","No add-on suppression"),
    ("marrow_double","Double add-on slopes"),
    ("visit_variation","Extra visit variation"),
    ("HU and reticulocytes",None),
    ("old_model","Earlier model"),
    ("old_mcv","Earlier MCV curve"),
    ("delayed_release","Delayed release"),
    ("variable_residence","Variable residence"),
    ("low_hu_response","Lower HU response"),
    ("high_hu_response","Higher HU response"),
    ("Exposure and dosing",None),
    ("once_daily","Once daily"),
    ("pm_independent","Independent doses"),
    ("pm_identical","Linked doses"),
    ("nonlinear_binding","Nonlinear binding")]


def matched_plot(folder):
    delta=pd.read_csv(folder/"paired_changes.csv")
    joint=pd.read_csv(folder/"sensitivity_summary.csv").set_index("variant")
    n=joint.loc["reference","n"]
    if set(joint.index)-{"reference","fine_grid"}!={k for k,v in VARIANTS if v}:
        raise ValueError("Missing contrast")
    fig=plt.figure(figsize=(W,6.53))
    y=len(VARIANTS)
    start,span=.094,.812
    centers=[.404,.709]
    label(fig,.01,.962,"Alternative")
    label(fig,.265,.962,"A   Change in rate ratio")
    label(fig,.575,.962,"B   Change in risk excess")
    fig.text(.938,.962,"Joint",ha="center",va="center",fontsize=10.3,fontweight="bold")
    fig.text(.938,.923,f"n / {n}",ha="center",va="center",fontsize=8.7,color=MUTED)
    for j,(key,shade) in enumerate((("rate_ratio",BLUE),("excess_signal_pp",GOLD))):
        ax=fig.add_axes([centers[j]-.125,start,.25,span])
        df=delta[delta.endpoint.eq(key)].set_index("variant")
        ax.set_ylim(-.5,y-.5)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.grid(axis="x")
        ax.axvline(0.,color=MUTED,linewidth=.82)
        for i,(k,title) in enumerate(VARIANTS):
            line=y-1-i
            fy=start+span*(line+.5)/y
            if title is None:
                if not j:
                    fig.add_artist(Rectangle((.005,fy-span/y*.44),.99,span/y*.88,
                                   fc="#EFF3F6",ec="none",transform=fig.transFigure,zorder=4))
                    fig.text(.011,fy,k,fontweight="bold",fontsize=8.8,va="center",zorder=6)
                continue
            if not j:
                fig.text(.012,fy,title,ha="left",va="center",fontsize=8.6)
                fig.text(.938,fy,str(int(joint.loc[k,"joint_hits"])),ha="center",va="center",fontsize=8.7)
            v=df.loc[k]
            ax.hlines(line,v.draw_p025,v.draw_p975,color=shade,alpha=.77,lw=1.3)
            ax.scatter(v.median_change,line,c=shade,s=26,edgecolors="white",linewidth=.4,zorder=3)
        ax.margins(x=.075)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5,steps=[1,2,2.5,5,10]))
        ax.set_xlabel("Rate ratio units" if not j else "Percentage points")
    return fig


def mechanism():
    p=model()
    fig=plt.figure(figsize=(W,3.42))
    label(fig,.015,.943,"A   Band 3 turnover over four hours")
    label(fig,.519,.943,"B   Partition and potency")
    ax=fig.add_axes([.094,.169,.371,.675])
    h=np.linspace(.0,4.,81)
    for free,speed,shade,tag_text in [(5.,6.,GOLD,"5 µmol/L, 6× turnover"),
                              (5.,1.,BLUE,"5 µmol/L, reference"),
                              (.04,1.,TEAL,"0.04 µmol/L, reference")]:
        x=signal(p,free,h[1:],speed=speed)[0]
        ax.plot(h,100*np.r_[0.,x],color=shade,lw=1.7,label=tag_text)
    ax.plot(h,100*ceiling(h,1.),color=MUTED,ls="--",lw=1.25,label="Ceiling, reference")
    ax.set(xlim=(0,4.06),ylim=(-.8,35.),xticks=[0,1,2,3,4],xlabel="Time (hours)",
           ylabel="Decrease from vehicle (%)")
    ax.grid()
    handles,labels=ax.get_legend_handles_labels()
    ax.legend(handles,labels,loc="upper left",bbox_to_anchor=(-.02,1.03),
              fontsize=8.05,handlelength=1.32,labelspacing=.35)
    bx=fig.add_axes([.611,.169,.278,.675])
    k=np.geomspace(.5,20.,240)
    potency=np.geomspace(.2,20.,240)
    ratio=k[None,:]*.04/potency[:,None]
    effect=100*p["mem.emax"]*ratio/(1+ratio)
    colors=mpl.colors.LinearSegmentedColormap.from_list("strength",
        ["#F5F8F9","#A7D3D8","#348C9B","#185D79","#142E4A"])
    mesh=bx.pcolormesh(k,potency,effect,cmap=colors,shading="auto",rasterized=True)
    bx.plot(k,2*k/3,color=INK,ls="--",lw=1.)
    bx.scatter([1.,3.,9.],[2./3.,2.,6.],color=GOLD,s=30,zorder=3,ec="white",lw=.7)
    bx.set(xscale="log",yscale="log",xlim=(.5,20),ylim=(.2,20),
           xlabel="Red-cell partition coefficient",ylabel="EC$_{50}$ (µmol/L)")
    bx.set_xticks([.5,1.,3.,10.,20.],labels=["0.5","1","3","10","20"])
    bx.set_yticks([.2,.5,1.,2.,5.,10.,20.],labels=["0.2","0.5","1","2","5","10","20"])
    bx.minorticks_off()
    cax=fig.add_axes([.912,.169,.018,.675])
    cb=fig.colorbar(mesh,cax=cax,ticks=[1,20,40,60])
    cb.ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    cb.ax.tick_params(labelsize=8.05)
    return fig


def main(numbers):
    figures={1:diagram,2:lab_comparisons,3:historical_arc,4:lambda:primary_plots(RESULT),
             5:lambda:matched_plot(RESULT),6:mechanism}
    for i in numbers or figures:
        save(figures[i](),i)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers",nargs="*",type=int)
    main(parser.parse_args().numbers)
