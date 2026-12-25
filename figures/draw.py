"""Redraw PM10 Figures 2 and 3. Only the CSV tables and the color scale are inputs."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Rectangle
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "rendered"
OUT.mkdir(exist_ok=True)
from matplotlib import font_manager as fm
FONT = "Times New Roman"
# Fail early if a required face is missing. Do not substitute a generic serif.
for weight in ("normal", "bold"):
    face = fm.findfont(fm.FontProperties(family=FONT,weight=weight),fallback_to_default=False)
    if fm.get_font(face).family_name != FONT:
        raise RuntimeError("Install Times New Roman regular and bold before drawing.")
mpl.rcParams.update({"font.family": FONT, "mathtext.fontset":"custom",
    "mathtext.rm":FONT, "mathtext.it":FONT+":italic", "mathtext.bf":FONT+":bold",
    "mathtext.sf":FONT, "mathtext.tt":FONT, "mathtext.cal":FONT,
    "mathtext.fallback":None,
    "axes.linewidth":.7,"xtick.major.size":3,"ytick.major.size":3,
    "xtick.major.width":.7,"ytick.major.width":.7,"pdf.fonttype":42,"savefig.bbox":None})
models = ["tabpfn","rf","catboost","xgboost"]
model_names = ["TabPFN-3","RF","CatBoost","XGBoost"]
sources = ["Sea-salt","Crustal","Secondary sulfate","Road traffic","Heavy fuel oil",
           "Biomass burning","Secondary nitrate","Industrial"]
names = ["Sea salt","Crustal dust","Sulfate-rich particles","Road traffic","Heavy fuel oil",
         "Biomass burning","Nitrate-rich particles","Industrial emissions"]
pct = [10,30,50,70,100]
def table(name,keys):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    data = {tuple(r[k] for k in keys):r for r in rows}
    assert len(data)==len(rows)
    return data

def canvas(h):
    f=plt.figure(figsize=(7,h/600),dpi=600,facecolor="white")
    def axes(x,y,right,bottom):
        return f.add_axes([x/4200,1-bottom/h,(right-x)/4200,(bottom-y)/h])
    def label(x,y,s,fs,ha="center",va="center",weight="bold",**kw):
        return f.text(x/4200,1-y/h,s,fontsize=fs,weight=weight,ha=ha,va=va,**kw)
    return f,axes,label

def save(fig,num):
    # The plotted 7-inch canvas is placed at 5.7667 inches in Word.
    fig.canvas.draw()
    visible=[t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    renderer=fig.canvas.get_renderer()
    boxes=[]
    for t in visible:
        font=fm.get_font(fm.findfont(t.get_fontproperties(),fallback_to_default=False))
        assert font.family_name==FONT and t.get_fontsize()>=10
        assert all(font.get_char_index(ord(ch)) for ch in t.get_text() if not ch.isspace())
        x0,y0,x1,y1=t.get_window_extent(renderer).extents
        assert x0>=0 and x1<=fig.bbox.width and y0>=0 and y1<=fig.bbox.height,(t.get_text(),x0,y0,x1,y1)
        boxes.append([t.get_text(),t.get_fontsize(),x0,fig.bbox.height-y1,x1,fig.bbox.height-y0])
    print("Figure",num,"labels",len(visible),"minimum at 5.7667 inches",min(t.get_fontsize() for t in visible)*5.76666667/7)
    if __import__('os').environ.get('FIG_VERIFY'):
        import json
        (OUT/f'boxes{num}.json').write_text(json.dumps(boxes),encoding='utf8')
    fig.savefig(OUT/f"Figure{num}_TNR_10pt_600dpi.png",dpi=600,facecolor="white")
    plt.close(fig)

def matrix(ax,values,cmap,top,xlabels,ylabels,xf,yf,grid=1.2):
    nr,nc=values.shape
    im=ax.imshow(values,aspect="auto",interpolation="nearest",cmap=cmap,vmin=0,vmax=top)
    ax.set_xticks(range(nc),xlabels,fontsize=xf,weight="bold")
    ax.set_yticks(range(nr),ylabels,fontsize=yf,weight="bold")
    ax.set_xticks(np.arange(.5,nc-1),minor=True)
    ax.set_yticks(np.arange(.5,nr-1),minor=True)
    ax.tick_params(which="minor",length=0)
    ax.grid(which="minor",color="white",lw=grid)
    return im

def bar(f,axes,rect,im,ticks,fmt,fs=10,ext=False):
    cb=f.colorbar(im,cax=axes(*rect),orientation="horizontal",ticks=ticks,format=fmt,
                  extend="max" if ext else "neither",extendfrac=.08)
    cb.ax.tick_params(labelsize=fs,length=2.3,pad=1.6)
    return cb

def figure3():
    data=table("Fig3",["source","k"])
    order=[4,0,2,6,5,1,3,7]
    rows=[[data[sources[i],str(k)] for k in range(1,6)] for i in order]
    def values(key):
        return np.array([[float(v[key]) for v in row] for row in rows])
    def rounded(arr,places):
        return np.vectorize(lambda v:float(f"{v:.{places}f}"))(arr)
    delta=values("tabpfn_delta")
    a_values=rounded(delta,2)
    b_values=rounded(values("avg_species"),1)
    c_values=rounded(np.stack([values(m+"_delta")[:,-1] for m in models],axis=1),2)
    stars=values("tabpfn_mean")>.20
    baseline=values("tabpfn_mean")[:,0]-delta[:,0]
    boxes=[(r,int(np.argmax(row))) for r,row in enumerate(stars) if row.any() and baseline[r]<=.2]
    labels=[f"{names[i]} (n = {row[0]['n']})" for i,row in zip(order,rows)]
    labels[1]=labels[1][:-1]+f"; {rows[1][-1]['affected']} eff.)"
    # Ion components: upright formula, subscript, superscript.
    ions={"Ca2+":("Ca","","2+"),"Na+":("Na","","+"),"Cl-":("Cl","","−"),
          "NH4+":("NH","4","+"),"SO42-":("SO","4","2−"),
          "NO3-":("NO","3","−"),"Mg2+":("Mg","","2+"),"K+":("K","","+")}
    f,axes,label=canvas(3930)
    a=axes(1210,158,4090,1502)
    b=axes(1210,2250,2470,3360)
    c=axes(2610,2250,4090,3360)
    over=plt.get_cmap("OrRd").copy()
    over.set_over("#3f114b")
    ia=matrix(a,a_values,"OrRd",.45,[f"k = {i}" for i in range(1,6)],labels,10.2,10)
    ib=matrix(b,b_values,"Blues",5,[f"k={i}" for i in range(1,6)],labels,10.2,10)
    ic=matrix(c,c_values,over,.70,model_names,[""]*8,10,10)
    for ax in [a,b,c]:
        ax.tick_params(pad=2.5)
    for x,y,s in [(1080,110,"a"),(1080,2190,"b"),(2550,2190,"c")]:
        label(x,y,s,13,va="baseline")
    label(2650,84,"TabPFN-3 ΔnMAE & masked species",11)
    label(1840,2170,"Actual masked species",11)
    label(3350,2170,"Four-model ΔnMAE at k = 5",11)
    label(2650,1690,"Cumulative masking step (species added per step)",10.3)
    label(1840,3540,"Nominal step k",10.3)
    label(3350,3540,"Model at k = 5: ΔnMAE",10.3)
    def ink(im,val):
        return "white" if np.dot(im.cmap(im.norm(val))[:3],[.299,.587,.114])<.5 else "#111111"
    def cell(ax,im,r,j,val,s,bold=True,fs=10.6):
        ax.text(j,r-(.0 if ax is a else .005),s,ha="center",va="center",fontsize=fs,
                weight="bold" if bold else "normal",color=ink(im,val))
    def species_text(r,j,s,starred):
        # Place scripts in points so that tall mathtext boxes cannot cross the grid.
        base,sub,sup=ions.get(s,(s,"",""))
        bold="bold" if starred or s in ions else "normal"
        color=ink(ia,a_values[r,j])
        fs=11
        small=10
        def width(txt,size,weight):
            prop=fm.FontProperties(family=FONT,weight=weight,size=size)
            return f.canvas.get_renderer().get_text_width_height_descent(
                txt,prop,ismath=False)[0]*72/f.dpi if txt else 0
        main=width(base,fs,bold)
        side=max(width(sub,small,"bold"),width(sup,small,"bold"))
        offset=-(main+side+(width("*",small,"normal")+.35 if starred else 0))/2
        def put(txt,dx,dy,size,weight):
            if txt:
                a.annotate(txt,(j,r),xytext=(offset+dx,dy),textcoords="offset points",
                           ha="left",va="baseline",fontsize=size,weight=weight,color=color)
        put(base,0,-3.6,fs,bold)
        put(sub,main,-7.36,small,"bold")
        put(sup,main,1.59 if sub else 1.10,small,"bold")
        if starred:
            put("*",main+side+.35,.55,small,"normal")
    for r,j in np.ndindex(a_values.shape):
        species_text(r,j,rows[r][j]["species"],stars[r,j])
        cell(b,ib,r,j,b_values[r,j],f"{b_values[r,j]:.1f}")
    for r,j in np.ndindex(c_values.shape):
        cell(c,ic,r,j,c_values[r,j],f"{c_values[r,j]:+.2f}",fs=10.4)
    for r,j in boxes:
        a.add_patch(Rectangle((j-.47,r-.46),.94,.92,fill=False,ec="#111111",lw=1.4,zorder=5))
    c.axvline(.5,color="#111111",lw=1.5,zorder=6)
    bar(f,axes,(1430,1768,3870,1828),ia,np.linspace(0,.45,10),"%.2f")
    bar(f,axes,(1210,3632,2470,3692),ib,range(6),"%d")
    bar(f,axes,(2610,3632,4090,3692),ic,np.linspace(0,.7,8),"%.1f",ext=True)
    label(2650,2000,"TabPFN-3 ΔnMAE (* = mean nMAE > 0.20; box = first crossing)",10)
    label(1840,3856,"Mean actual masked species (0–5)",10)
    label(3350,3856,"k = 5 ΔnMAE (purple > 0.70)",10)
    save(f,3)

def figure2():
    totals=table("Fig2a",["model","percent"])
    bysource=table("Fig2bc",["source","percent"])
    def summary(model,key="mean"):
        return np.array([float(totals[model,str(p)][key]) for p in pct])
    def field(key,dtype):
        return np.array([[dtype(bysource[s,str(p)][key]) for p in pct] for s in sources])
    y=field("mean",float)
    n=field("n",int)[:,0]
    counts=np.column_stack((field("passed",int),[int(bysource[s,"100"]["xgb100_passed"]) for s in sources]))
    ratios=counts/n[:,None]
    x=np.arange(5)
    xt=[f"{p}%" for p in pct]
    xt[-1]+="*"
    f,axes,label=canvas(4500)
    a=axes(360,195,2015,1350)
    b=axes(2440,195,4080,1350)
    red="#b22222"
    for ax,high in [(a,.68),(b,.55)]:
        ax.spines[["top","right"]].set_visible(False)
        ax.set(xlim=(-.32,4.32),ylim=(0,high))
        ax.set_xticks(x,xt,weight="bold",fontsize=10)
        ax.set_yticks(np.arange(0,high,.1))
        ax.tick_params(axis="y",labelsize=10)
        ax.tick_params(pad=2.65)
        ax.axvspan(.81,1.19,fc="#eef3f8",ec="none",zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.grid(color="#e6e6e6",lw=.65)
        ax.axhline(.2,color=red,lw=1.05,ls="--",zorder=2)
    for px,py,s in [(80,130,"a"),(2175,130,"b"),(670,2080,"c")]:
        label(px,py,s,16 if s=="c" else 14.5,va="baseline")
    for px,title in [(1188,"Overall (16 sites, 4 models)"),(3260,"TabPFN-3 by source")]:
        label(px,108,title,11.5)
        label(px,1550,"Historical PMF labels retained (%)",10.2)
    label(92,775,"Prediction error (nMAE)",10.3,rotation=90)
    label(2170,775,"TabPFN-3 mean nMAE",10.3,rotation=90)
    for m,alpha in [("xgboost",.10),("tabpfn",.19)]:
        a.fill_between(x,summary(m,"ci_low"),summary(m,"ci_high"),color="#4c4c4c",alpha=alpha,lw=0,zorder=1.7)
    for i,col,ls,marker in [(1,"#8c564b","-.","D"),(2,"#3b7ea1",":","^"),
                             (3,"#555555","--","s"),(0,"#111111","-","o")]:
        a.plot(x,summary(models[i]),label=model_names[i],c=col,ls=ls,lw=1.6 if i else 2.1,
               marker=marker,ms=4.7 if i else 5.5,mfc="white" if i else col,mew=1.2,zorder=4)
    a.legend(loc="upper right",fontsize=10,borderpad=.27,labelspacing=.13,handlelength=1.7,
             handletextpad=.46,framealpha=1,edgecolor="#cfcfcf")
    label(390,1125,"Threshold\n(0.20)",10,ha="left",color=red,linespacing=1.02)
    label(2557,930,"0.20",10,color=red,bbox=dict(fc="white",ec="none",pad=.2))
    def arrow(ax,xy,start,col,rad=0):
        ax.annotate("",xy=xy,xytext=(start[0]/4200,1-start[1]/4500),textcoords=f.transFigure,
                    arrowprops=dict(arrowstyle="-|>",lw=.95,color=col,connectionstyle=f"arc3,rad={rad}",
                                    mutation_scale=7.0,shrinkB=2.7,shrinkA=0),zorder=6)
    small,full=summary("tabpfn")[[1,4]]
    arrow(a,(1,small),(1055,1141),"#222222")
    label(1240,1237,f"30% TabPFN-3: {small:.3f}\n({(small/full-1):+.0%} vs. 100%: {full:.3f})",
          10,linespacing=1.02,bbox=dict(boxstyle="round,pad=.22",fc="white",ec="#8f8f8f",lw=.7))
    lines=[]
    for i,(marker,col) in enumerate(zip("o^PDXsvh",
               ["#009e73","#cc79a7","#0072b2","#56b4e9","#882255","#d55e00","#e69f00","#7f7f00"])):
        line,=b.plot(x,y[i],label=f"{names[i]} (n = {n[i]})",color=col,marker=marker,
                    lw=[2.0,1.4,1.4,1.4,1.4,1.85,1.85,1.85][i],mew=1.2,mfc="white",ms=4.7,zorder=4)
        lines.append(line)
    arrow(b,(1,y[0,1]),(3100,1254),"#007a58")
    label(3370,1297,f"Sea salt: {y[0,1]:.3f} at 30%",10,color="#007a58")
    arrow(b,(4,y[-1,4]),(3620,475),"#7f7f00",-.2)
    label(3075,376,f"Industrial (n = {n[-1]}):\nmean > 0.20 at 100%",10,ha="left",color="#555500",
          linespacing=1.1,bbox=dict(boxstyle="round,pad=.22",fc="white",ec="#bfb970",lw=.7))
    f.legend(handles=lines,loc="center",ncol=4,bbox_to_anchor=(43/4200,1-1780/4500,4114/4200,0),
             mode="expand",borderaxespad=0,fontsize=10,handlelength=.84,handletextpad=.24,
             borderpad=.25,labelspacing=.3,framealpha=1,edgecolor="#cfcfcf")
    c=axes(1510,2152,4080,3720)
    short=["Sea salt","Crustal dust","Sulfate-rich","Road traffic","Heavy fuel oil",
           "Biomass burning","Nitrate-rich","Industrial"]
    palette=colors.ListedColormap((ROOT/"Fig2_palette.txt").read_text().split())
    im=matrix(c,ratios*100,palette,100,xt+["XGB\n100%*"],
              [f"{s} (n={num})" for s,num in zip(short,n)],10,10.2,1.45)
    c.tick_params(axis="y",pad=3.5)
    c.tick_params(axis="x",pad=3.3)
    c.axvline(4.5,color="#111111",lw=1.7)
    c.add_patch(Rectangle((.52,-.47),.96,7.94,ls="--",lw=1.35,fill=False,ec="#111111",zorder=5))
    for i,j in np.ndindex(counts.shape):
        c.text(j,i,f"{counts[i,j]}/{n[i]}",ha="center",va="center",fontsize=12.2,
               weight="bold" if j in (1,4,5) else "normal",color="white" if ratios[i,j]>=.73 else "#1a1a1a")
    label(2795,2067,"Sites meeting nMAE ≤ 0.20",12)
    label(2795,4018,"TabPFN-3 (%)   |   Full XGB",10.3)
    bar(f,axes,(1510,4110,4080,4190),im,range(0,101,20),"%d",10)
    label(2795,4385,"Sites meeting nMAE ≤ 0.20 (%)",11)
    save(f,2)

if __name__=="__main__":
    figure2()
    figure3()

