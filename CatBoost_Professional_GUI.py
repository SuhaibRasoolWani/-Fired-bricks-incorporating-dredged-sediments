import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

MODEL_DIR = Path(r'D:\2027 Work\Amani Adra Abdallah\Models\CatBoost\Models')
DATA_PATH = Path(r'D:\2027 Work\Amani Adra Abdallah\Data\Data.csv')
TARGET = 'Compressive_strength_MPa'

class App:
    def __init__(self, root):
        self.root = root
        root.title('XAI-CatBoost | Concrete Strength Predictor')
        root.geometry('1450x880')
        self.model = CatBoostRegressor()
        self.model.load_model(str(MODEL_DIR / 'final_model.cbm'))
        self.features = list(self.model.feature_names_)
        if self.model.get_cat_feature_indices():
            raise ValueError('This GUI expects the numeric-only model in your supplied pipeline.')
        self.train = None
        self.reference_error = ''
        try:
            try: data = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
            except UnicodeDecodeError: data = pd.read_csv(DATA_PATH, encoding='latin-1')
            data.columns = data.columns.str.strip()
            split = pd.read_csv(MODEL_DIR.parent / 'Tables' / 'split_indices.csv')
            ids = split.loc[split.Partition.eq('train'), 'Row_Index'].astype(int)
            self.train = data.loc[ids, self.features].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan)
            if self.train.empty: raise ValueError('Empty training partition')
        except Exception as e:
            self.train = None
            self.reference_error = str(e)
        BG, PANEL, FG, MUTED, ACCENT = '#0b1220', '#162338', '#f1f5f9', '#94a3b8', '#22d3ee'
        root.configure(bg=BG); root.minsize(900,650)
        style=ttk.Style(root); style.theme_use('clam')
        style.configure('.', background=BG, foreground=FG, font=('Segoe UI',10))
        style.configure('TFrame',background=BG)
        style.configure('Panel.TFrame',background=PANEL)
        style.configure('Panel.TLabel',background=PANEL,foreground=FG)
        style.configure('Muted.TLabel',background=PANEL,foreground=MUTED)
        style.configure('TEntry',fieldbackground='#22334a',foreground=FG,insertcolor=FG,padding=7)
        style.configure('TCombobox',fieldbackground='#22334a',foreground=FG,padding=7)
        style.map('TCombobox',fieldbackground=[('readonly','#22334a')],foreground=[('readonly',FG)])
        style.configure('TButton',background='#22334a',foreground=FG,padding=9,borderwidth=0)
        style.map('TButton',background=[('active','#334b68')])
        style.configure('Accent.TButton',background='#0891b2',foreground='white',font=('Segoe UI',11,'bold'),padding=12)
        style.map('Accent.TButton',background=[('active','#0e7490')])
        header=ttk.Frame(root,padding=(22,16)); header.pack(fill='x')
        ttk.Label(header,text='CONCRETE INTELLIGENCE',font=('Segoe UI',23,'bold'),foreground=ACCENT).pack(anchor='w')
        ttk.Label(header,text='Explainable CatBoost  /  Compressive strength prediction  /  Research edition',foreground=MUTED).pack(anchor='w')
        body=ttk.Frame(root); body.pack(fill='both',expand=True,padx=16,pady=(0,12))
        nav=ttk.Frame(body,style='Panel.TFrame',padding=12); nav.pack(side='left',fill='y',padx=(0,12))
        ttk.Label(nav,text='WORKSPACE',style='Muted.TLabel').pack(anchor='w',pady=(4,16))
        host=ttk.Frame(body); host.pack(side='left',fill='both',expand=True)
        pred,glob,pdp,info,batch=[ttk.Frame(host) for _ in range(5)]
        pages=[(pred,'01   Predict & explain'),(glob,'02   Global SHAP'),(pdp,'03   PDP & ICE'),(info,'04   Model information'),(batch,'05   Batch prediction')]
        def show(page):
            for frame,_ in pages: frame.pack_forget()
            page.pack(fill='both',expand=True)
        for page,name in pages: ttk.Button(nav,text=name,command=lambda p=page:show(p)).pack(fill='x',pady=4)
        ttk.Label(nav,text='CATBOOST  /  READY',style='Muted.TLabel',wraplength=160).pack(side='bottom',pady=12)
        left=ttk.Frame(pred,style='Panel.TFrame',padding=12); left.pack(side='left',fill='y',padx=(0,10))
        right=ttk.Frame(pred); right.pack(side='left',fill='both',expand=True)
        ttk.Label(left,text='Material parameters',style='Panel.TLabel',font=('Segoe UI',14,'bold')).pack(anchor='w',pady=(0,10))
        scrollbox=ttk.Frame(left,style='Panel.TFrame'); scrollbox.pack(fill='both',expand=True)
        cv=tk.Canvas(scrollbox,bg=PANEL,highlightthickness=0,width=285); cv.pack(side='left',fill='both',expand=True)
        sb=ttk.Scrollbar(scrollbox,orient='vertical',command=cv.yview); sb.pack(side='right',fill='y'); cv.configure(yscrollcommand=sb.set)
        fields=ttk.Frame(cv,style='Panel.TFrame'); win=cv.create_window((0,0),window=fields,anchor='nw')
        fields.bind('<Configure>',lambda e:cv.configure(scrollregion=cv.bbox('all')))
        cv.bind('<Configure>',lambda e:cv.itemconfigure(win,width=e.width))
        self.entries={}
        for i,f in enumerate(self.features):
            ttk.Label(fields,text=f,style='Panel.TLabel',wraplength=265).pack(anchor='w',pady=(7,2))
            v=tk.StringVar(value=str(self.train[f].median()) if self.train is not None and self.train[f].notna().any() else '')
            ttk.Entry(fields,textvariable=v).pack(fill='x',padx=(0,8)); self.entries[f]=v
        def reset():
            for f,v in self.entries.items(): v.set(str(self.train[f].median()) if self.train is not None and self.train[f].notna().any() else '')
            self.result.set('Awaiting prediction'); self.warning.set(''); self.localfig.clear(); self.localcanvas.draw()
        ttk.Button(left,text='Predict & explain',style='Accent.TButton',command=lambda:self.safe(self.predict)).pack(fill='x',pady=(12,4))
        ttk.Button(left,text='Reset inputs',command=reset).pack(fill='x')
        hero=ttk.Frame(right,style='Panel.TFrame',padding=16); hero.pack(fill='x',pady=(0,10))
        ttk.Label(hero,text='PREDICTED COMPRESSIVE STRENGTH',style='Muted.TLabel').pack(anchor='w')
        self.result=tk.StringVar(value='Awaiting prediction')
        ttk.Label(hero,textvariable=self.result,style='Panel.TLabel',foreground=ACCENT,font=('Segoe UI',24,'bold'),wraplength=650).pack(anchor='w',pady=5)
        self.warning=tk.StringVar(); ttk.Label(hero,textvariable=self.warning,style='Muted.TLabel',wraplength=650).pack(anchor='w')
        self.localfig,self.localcanvas=self.chart(right)
        ttk.Label(glob,text='Global model interpretation',font=('Segoe UI',18,'bold')).pack(anchor='w',pady=8)
        ttk.Button(glob,text='Calculate global SHAP',style='Accent.TButton',command=lambda:self.safe(self.global_shap)).pack(anchor='w',pady=5)
        self.globalfig,self.globalcanvas=self.chart(glob)
        ttk.Label(pdp,text='Feature response analysis',font=('Segoe UI',18,'bold')).pack(anchor='w',pady=8)
        controls=ttk.Frame(pdp); controls.pack(fill='x',pady=5)
        self.selected=tk.StringVar(value=self.features[0]); ttk.Combobox(controls,textvariable=self.selected,values=self.features,state='readonly',width=30).pack(side='left',padx=(0,10))
        ttk.Button(controls,text='Calculate PDP & ICE',style='Accent.TButton',command=lambda:self.safe(self.dependence)).pack(side='left')
        self.pdpfig,self.pdpcanvas=self.chart(pdp)
        ttk.Label(info,text='Model performance & provenance',font=('Segoe UI',18,'bold')).pack(anchor='w',pady=8)
        txt=tk.Text(info,wrap='word',bg=PANEL,fg=FG,font=('Consolas',11),padx=16,pady=16,relief='flat'); txt.pack(fill='both',expand=True)
        for name in ['combined_summary.txt','best_hyperparameters.json']:
            p=MODEL_DIR.parent/'Results'/name
            if p.exists(): txt.insert('end',p.read_text(encoding='utf-8')+'\n\n')
        txt.insert('end','Model: '+str(MODEL_DIR/'final_model.cbm')+'\nFeatures: '+', '.join(self.features)+'\n'+('Training reference loaded' if self.train is not None else 'Training reference unavailable: '+self.reference_error)); txt.config(state='disabled')
        ttk.Label(batch,text='Batch prediction',font=('Segoe UI',18,'bold')).pack(anchor='w',pady=8)
        ttk.Label(batch,text='Upload a CSV containing all trained feature columns.').pack(anchor='w',pady=12)
        ttk.Button(batch,text='Select CSV and export predictions',style='Accent.TButton',command=lambda:self.safe(self.batch)).pack(anchor='w')
        ttk.Label(root,text='Native TreeSHAP  |  No model retraining  |  Research use — not a structural design certification',foreground=MUTED).pack(pady=(0,8))
        show(pred)
    def safe(self, fn):
        try: fn()
        except Exception as e: messagebox.showerror('Error',str(e),parent=self.root)
    def chart(self,parent):
        fig=Figure(figsize=(8,6),dpi=100,facecolor='white'); canvas=FigureCanvasTkAgg(fig,master=parent)
        ttk.Button(parent,text='Export figure (600 DPI)',command=lambda:self.safe(lambda:self.export(fig))).pack(side='bottom',anchor='e',pady=4)
        canvas.get_tk_widget().pack(fill='both',expand=True)
        return fig,canvas
    def export(self,fig):
        if not fig.axes: raise ValueError('Generate a plot first.')
        p=filedialog.asksaveasfilename(defaultextension='.png',filetypes=[('PNG','*.png'),('PDF','*.pdf'),('SVG','*.svg')]);
        if p: fig.savefig(p,dpi=600,bbox_inches='tight')
    def shap(self,x):
        return self.model.get_feature_importance(Pool(x),type='ShapValues')
    def predict(self):
        x=pd.DataFrame([[float(self.entries[f].get()) for f in self.features]],columns=self.features)
        if not np.isfinite(x.to_numpy()).all(): raise ValueError('Enter finite numeric inputs.')
        y=float(self.model.predict(x)[0]); s=self.shap(x)[0]; vals=s[:-1]; base=s[-1]
        self.result.set(f'Predicted strength: {y:.3f} MPa')
        warnings=[]
        if self.train is not None:
            for f in self.features:
                lo,hi=self.train[f].min(),self.train[f].max()
                if not np.isfinite(lo) or not lo<=x[f].iloc[0]<=hi: warnings.append(f)
        self.warning.set(('Outside training range: '+', '.join(warnings)) if warnings else ('Within marginal training ranges (not a joint-domain guarantee).' if self.train is not None else 'Training ranges unavailable.'))
        self.localfig.clear(); a,b=self.localfig.subplots(1,2); order=np.argsort(abs(vals)); colors=np.where(vals[order]>=0,'#b83250','#2676b8')
        a.barh(np.array(self.features)[order],vals[order],color=colors); a.axvline(0,color='gray'); a.set_xlabel('SHAP contribution (MPa)'); a.set_title('Local contributions')
        order=order[::-1]; running=base
        for i,j in enumerate(order):
            v=vals[j]; b.barh(i,abs(v),left=min(running,running+v),color='#b83250' if v>=0 else '#2676b8'); running+=v
        b.set_yticks(range(len(order)),[self.features[j] for j in order]); b.invert_yaxis(); b.axvline(base,ls='--',color='gray'); b.axvline(y,color='black'); b.set_xlabel('Strength (MPa)'); b.set_title(f'Waterfall: {base:.2f} → {y:.2f}')
        self.localfig.suptitle(f'SHAP additivity residual: {y-base-vals.sum():.2e} MPa'); self.localfig.tight_layout(); self.localcanvas.draw()
    def reference(self):
        if self.train is None: raise ValueError('Training reference unavailable: '+self.reference_error)
        return self.train
    def global_shap(self):
        x=self.reference(); s=self.shap(x)[:,:-1]; order=np.argsort(np.abs(s).mean(axis=0)); self.globalfig.clear(); a,b=self.globalfig.subplots(1,2)
        a.barh(np.array(self.features)[order],np.abs(s).mean(axis=0)[order]); a.set_xlabel('Mean |SHAP| (MPa)'); a.set_title('Global importance')
        rng=np.random.default_rng(42)
        for i,j in enumerate(order):
            v=x.iloc[:,j].to_numpy(); finite=np.isfinite(v); c=np.full(len(v),.5)
            if finite.any():
                lo,hi=np.min(v[finite]),np.max(v[finite]); c[finite]=(v[finite]-lo)/max(hi-lo,1e-12)
            sc=b.scatter(s[:,j],i+rng.uniform(-.22,.22,len(v)),c=c,cmap='coolwarm',vmin=0,vmax=1,s=12,alpha=.7)
        b.set_yticks(range(len(order)),np.array(self.features)[order]); b.axvline(0,color='gray'); b.set_xlabel('SHAP (MPa)'); b.set_title('SHAP summary'); self.globalfig.colorbar(sc,ax=b,label='Relative feature value'); self.globalfig.tight_layout(); self.globalcanvas.draw()
    def dependence(self):
        x=self.reference(); f=self.selected.get(); v=x[f].dropna(); grid=np.unique(np.quantile(v,np.linspace(.05,.95,35))); curves=[]
        for z in grid:
            modified=x.copy(); modified[f]=z; curves.append(self.model.predict(modified))
        curves=np.asarray(curves); self.pdpfig.clear(); a=self.pdpfig.add_subplot(111); ids=np.random.default_rng(42).choice(len(x),min(40,len(x)),replace=False)
        a.plot(grid,curves[:,ids],color='gray',alpha=.2); a.plot(grid,curves.mean(axis=1),color='#2676b8',lw=3,label='PDP'); a.set(xlabel=f,ylabel='Predicted strength (MPa)',title='PDP and sampled ICE | correlated inputs may yield unrealistic combinations'); a.legend(); self.pdpfig.tight_layout(); self.pdpcanvas.draw()
    def batch(self):
        p=filedialog.askopenfilename(filetypes=[('CSV','*.csv')]);
        if not p:return
        d=pd.read_csv(p); d.columns=d.columns.str.strip(); x=d[self.features].apply(pd.to_numeric,errors='raise');
        if not np.isfinite(x.to_numpy()).all(): raise ValueError('Batch inputs must be finite numeric values.')
        d['Predicted_strength_MPa']=self.model.predict(x); out=filedialog.asksaveasfilename(defaultextension='.csv');
        if out: d.to_csv(out,index=False); messagebox.showinfo('Export','Predictions saved.')

def main():
    root=tk.Tk()
    try: App(root)
    except Exception as e: messagebox.showerror('Startup error',str(e),parent=root); root.destroy(); return
    root.mainloop()

if __name__=='__main__': main()
