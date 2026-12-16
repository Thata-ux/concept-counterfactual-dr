"""Recreate Figures 1-4 from the files in results/."""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager
from common import ROOT, STAGE2 as Z, STAGE3 as M
FONT = next((f for f in ('Liberation Sans', 'Arial', 'Helvetica') if f in {x.name for x in font_manager.fontManager.ttflist}), 'DejaVu Sans')
O = str(ROOT / "figures") + "/"
(ROOT / "figures").mkdir(exist_ok=True)
C = {"resnet50": "#257de0", "densenet121": "#f47230"}; L = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121"}; MK = {"resnet50": "o", "densenet121": "s"}
ink,sec,grid='#191919','#555555','#e7e7e7';mm=1/25.4
plt.rcParams.update({'font.family':FONT,'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'text.color':ink,'axes.labelcolor':ink,'xtick.color':sec,'ytick.color':sec,'axes.edgecolor':'#999999','axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':.6,'ytick.major.width':.6})
def save(f,n): f.savefig(O+n+'.pdf');f.savefig(O+n+'.png',dpi=600 if n!='Figure_2' else 400);plt.close(f)
# ---------- Figure 1
f=plt.figure(figsize=(190*mm,91*mm));ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,190),ylim=(13,104));ax.axis('off')
def box(x,y,w,h,t,b,fc='#f4f6f9',ec='#8a94a3',ls='-'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.6',fc=fc,ec=ec,lw=.8,ls=ls));ax.text(x+w/2,y+h-3,t,ha='center',va='top',weight='bold',fontsize=8);ax.text(x+w/2,y+h-8.2,b,ha='center',va='top',fontsize=7.2,linespacing=1.35,color=ink)
def arr(a,b,ls='-',cs='arc3'): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,lw=.9,color='#4a5462',ls=ls,connectionstyle=cs,shrinkA=0,shrinkB=0))
ax.text(4,100,'Explanation pipeline',weight='bold',fontsize=9,va='top');y,h=64,29
box(4,y,33,h,'Classifier','EyePACS, split by patient\nResNet-50 (primary)\nDenseNet-121\n5 seeds each\nGAP + linear layer')
box(43,y,31,h,'Concepts','NMF on last\nconvolutional layer\nK = 8 (primary)\nK = 5, 16, 32\n(robustness)')
box(80,y,46,h,'Counterfactuals','FCCE-proj: projection\nFCCE-inst: centroid direction\nCF-S: exact, source statistics\nCF-T: exact, unlabelled\ntarget statistics',fc='#e9f1fc',ec='#257de0')

for yy,t,b in ((79.2,'Realism','Distance to real images\nMessidor-2, DDR grading'),(63.6,'Lesion alignment','AUROC against lesion masks\nDDR segmentation')):
    ax.add_patch(FancyBboxPatch((133,yy),53,14.2,boxstyle='round,pad=0,rounding_size=1.6',fc='#f4f6f9',ec='#8a94a3',lw=.8)); ax.text(159.5,yy+12.4,t,ha='center',va='top',weight='bold',fontsize=8); ax.text(159.5,yy+8.2,b,ha='center',va='top',fontsize=7.2,linespacing=1.25)
arr((37,77.5),(43,77.5));arr((74,77.5),(80,77.5));arr((126,80),(133,86.2));arr((126,75),(133,70.2))
ax.text(4,53,'Study stages',weight='bold',fontsize=9,va='top');y,h=17,29
box(4,y,54,h,'Stage 1: exploratory pilot','APTOS 2019, IDRiD\nResNet-50, 3 seeds\n\nForms the hypotheses\nResults reported as exploratory',ls='--')
box(68,y,54,h,'Stage 2: confirmation','Messidor-2, DDR grading,\nDDR segmentation\n\nFive prespecified hypotheses\n(H1–H5), 99% CI',fc='#e9f1fc',ec='#257de0')
box(132,y,54,h,'Stage 3: mechanism','DDR segmentation\nProposition on evidence maps\n\nTwo predictions (M1, M2), 97.5% CI\nComparison with lesion probes')
arr((58,31.5),(68,31.5));arr((122,31.5),(132,31.5));save(f,'Figure_1')
# ---------- Figure 2
import cv2
D = np.load(ROOT / 'results/figure2_idrid.npz')
cw = 44; H = 3 * (cw + 5.5) + 16; f = plt.figure(figsize=(190 * mm, H * mm))
for r in range(3):
    for c, (t, k) in enumerate((('Image and lesion masks', None), ('Grad-CAM', 'Grad-CAM'), ('FCCE-inst', 'FCCE-inst'), ('CF-T', 'CF-T'))):
        x, y = 6 + c * (cw + 2), H - 6 - (r + 1) * cw - r * 5.5
        a = f.add_axes([x / 190, y / H, cw / 190, cw / H]); a.imshow(D['image'][r], interpolation='lanczos')
        if k:
            m = cv2.resize(np.maximum(D['map_' + k][r], 0).astype(np.float32), (512, 512)); inside = D['image'][r].max(2) > 15
            m = np.where(inside, (m - m[inside].min()) / max(np.ptp(m[inside]), 1e-9), np.nan); hm = a.imshow(m, cmap='magma', alpha=.5, vmin=0, vmax=1)
            f.text((x + cw / 2) / 190, (y - 2.3) / H, f"AUROC {D['auc_' + k][r]:.2f}", ha='center', va='center', fontsize=7.5)
        a.contour(D['mask'][r], [.5], colors='cyan', linewidths=.3); a.axis('off')
        if r == 0: f.text((x + cw / 2) / 190, (H - 3) / H, t, ha='center', va='center', weight='bold', fontsize=8)
        if c == 0: f.text(2.6 / 190, (y + cw / 2) / H, 'abc'[r], weight='bold', fontsize=9, ha='center', va='center')
bar = f.add_axes([60 / 190, 5.2 / H, 110 / 190, 2 / H]); cb = f.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), 'magma'), cax=bar, orientation='horizontal'); cb.set_ticks([0, 1], labels=['Lowest', 'Highest']); cb.outline.set_linewidth(.4); cb.ax.tick_params(labelsize=7.5, length=0, pad=1.5)
f.text(57 / 190, 6.2 / H, 'Evidence for referable DR (within map)', ha='right', va='center', fontsize=7.5)
save(f, 'Figure_2')
# ---------- Figure 3
f,ax=plt.subplots(figsize=(140*mm,92*mm));ax.axhspan(-.02,.02,color='#f0f2f5',lw=0,zorder=0);ax.axhline(0,color='#999999',lw=.7,zorder=1)
for a in C:
    for k in(5,8,16,32):
        q=lambda d:[(np.nanmean(zz[f'knn|{d}|CF-T|{k}'])/np.nanmean(zz[f'knn|{d}|FCCE-inst|{k}'])-1)*-100 for zz in Z[a]]
        x=(np.array(q('MESS'))+np.array(q('DDR')))/2;y=np.array([np.nanmean(zz[f'les|DDRSEG|CF-T|{k}']-zz[f'les|DDRSEG|FCCE-inst|{k}']) for zz in Z[a]])
        ax.scatter(x,y,s=13,marker=MK[a],color=C[a],alpha=.35,lw=0,zorder=2);ax.scatter(x.mean(),y.mean(),s=52,marker=MK[a],color=C[a],edgecolor='white',lw=1.1,zorder=4)
        T={('resnet50',5):(1.9,.0115),('resnet50',8):(3.9,.0115),('resnet50',16):(5.9,.0115),('resnet50',32):(7.9,.0115),('densenet121',5):(18.1,-.0065),('densenet121',8):(13.6,.0095),('densenet121',16):(15.3,.0145),('densenet121',32):(18.5,.0096)}[a,k]
        ax.annotate(f'K = {k}',(x.mean(),y.mean()),xytext=T,ha='center',va='center',fontsize=7.5,zorder=3,arrowprops=dict(arrowstyle='-',lw=.6,color='#8a94a3',shrinkA=1,shrinkB=4))
ax.text(.4,.0187,'Equivalence margin (±0.02)',fontsize=7.5,color=sec,va='top');ax.set(xlim=(0,25),ylim=(-.03,.032),xlabel='Gain in realism: reduction in distance to real images (%)',ylabel='Change in lesion alignment (AUROC)')
ax.set_yticks([-.03,-.02,-.01,0,.01,.02,.03],['−0.03','−0.02','−0.01','0','0.01','0.02','0.03'])
h=[plt.Line2D([],[],ls='',marker=MK[a],color=C[a],ms=6.5,mec='white',label=L[a]+' (mean)') for a in C]+[plt.Line2D([],[],ls='',marker='o',color='#777777',alpha=.5,ms=3.6,mew=0,label='Single seed')]
ax.legend(handles=h,frameon=False,loc='lower right',fontsize=7.5,handletextpad=.3);f.tight_layout(pad=.6);save(f,'Figure_3')
# ---------- Figure 4
def hb(X,B=5000):
    r=np.random.default_rng(0);X=X[:,np.isfinite(X).any(0)];S,n=X.shape;o=[np.mean([np.nanmean(X[j][i]) for j in r.integers(0,S,S)]) for i in(r.integers(0,n,n) for _ in range(B))];return np.mean(np.nanmean(X,1)),*np.percentile(o,[2.5,97.5])
f,axs=plt.subplots(1,2,figsize=(190*mm,78*mm),sharex=True,sharey=True);
G=[('CF-T','CF-T','D','#191919'),('α seragam','Equal α','^','#7a8494'),('α acak','Random α','o','#6a4ce2')]
for ax,a in zip(axs,C):
    ax.axvspan(-.02,.02,color='#f0f2f5',lw=0,zorder=0);ax.axvline(0,color='#999999',lw=.7,zorder=1)
    for i,k in enumerate((5,8,16,32)):
        for j,(key,lab,mk,col) in enumerate(G):
            m,l,u=hb(np.stack([zz[f'auc|{key}|{k}']-zz[f'auc|FCCE-inst|{k}'] for zz in M[a]]));y=-i+(1-j)*.24;ax.plot([l,u],[y,y],color=col,lw=1.5,solid_capstyle='round',zorder=3);ax.plot(m,y,mk,color=col,ms=5.4,mec='white',mew=.8,zorder=4,label=lab if i==0 else None)
    ax.set_title(f"({'ab'[list(C).index(a)]}) {L[a]}",loc='left',fontsize=8.5,weight='bold');ax.set_yticks([0,-1,-2,-3],['K = 5','K = 8','K = 16','K = 32']);ax.tick_params(axis='y',length=0);ax.set_xlim(-.026,.026);ax.set_ylim(-3.5,.5);ax.set_xticks([-.02,-.01,0,.01,.02],['−0.02','−0.01','0','0.01','0.02']);ax.spines['left'].set_visible(False);ax.set_xlabel('Difference in lesion AUROC from FCCE-inst')
h,l=axs[0].get_legend_handles_labels();f.legend(h,l,frameon=False,loc='upper center',ncol=3,fontsize=8);f.tight_layout(pad=.6,rect=(0,0,1,.93),w_pad=2);save(f,'Figure_4')
