/* Kerzenwerk Profi-KI: Merkmale, Trade-Management und Trade-Simulation.
   Wird im Browser UND beim Training (Node) benutzt – Labels, Backtest und Live-Handel rechnen exakt gleich.
   Idee: Die KI sagt nicht „steigt/fällt“ voraus, sondern den erwarteten Gewinn eines kompletten Trades
   (in R = Vielfachen des Risikos, nach Gebühren), so wie ein Profi-Trader ihn managen würde:
   Stop 1,5 ATR, bei +1 R Hälfte schließen und Stop auf Einstand, Rest-Ziel 2,5 R, Zeitlimit. */
(function(root){
const KWF=typeof module!=='undefined'&&module.exports?require('./features.js'):root.KWF;
const XN=['Markttyp','Rendite 100 Kerzen','Abstand zu EMA 600 (höherer Trend)','Steigung EMA 200','RSI höherer Zeitrahmen','RSI viel höherer Zeitrahmen',
  'Volatilitäts-Kompression','Abstand 200-Kerzen-Hoch (ATR)','Abstand 200-Kerzen-Tief (ATR)','Ausbruch über 20-Kerzen-Hoch','Ausbruch unter 20-Kerzen-Tief',
  'Rücksetzer im Trend','Z-Score 20','Z-Score 100','Volumen-Z-Score','Käufer-Anteil kurz','Käufer-Anteil lang','Käufer-Druck Trend','Käufer-Daten vorhanden',
  'Abstand Vortageshoch (ATR)','Abstand Vortagestief (ATR)','Abstand Tageseröffnung (ATR)','Abstand Tages-VWAP (ATR)','Abstand runde Marke (ATR)',
  'Kerzen seit Swing-Hoch','Kerzen seit Swing-Tief','Kurslücke (ATR)','Trend-Effizienz 20','Trend-Effizienz 100'];
const NAMES=KWF.NAMES.concat(XN),F=NAMES.length,WARM=400;
const CLS={crypto:0,stock:1,cmd:2,fx:3};
// Trade-Management (für alle Märkte gleich, Zeitlimit je Kerzengröße)
const M={slAtr:1.5,be:1,part:.5,tp:2.5,cost:.0005};       // cost = Gebühr+Slippage je Seite (Anteil am Kurs)
const TMAX={300:48,900:48,3600:48,14400:30,86400:20};
const tmax=tf=>TMAX[tf]||48;
function ema(x,p){const n=x.length,o=new Float64Array(n),a=2/(p+1);o[0]=x[0];for(let i=1;i<n;i++)o[i]=o[i-1]+a*(x[i]-o[i-1]);return o;}
function rsi(c,p){const n=c.length,o=new Float64Array(n).fill(50);let g=0,l=0;
  for(let i=1;i<n;i++){const d=c[i]-c[i-1],up=d>0?d:0,dn=d<0?-d:0;
    if(i<=p){g+=up/p;l+=dn/p;}else{g=(g*(p-1)+up)/p;l=(l*(p-1)+dn)/p;}
    if(i>=p)o[i]=l===0?(g===0?50:100):100-100/(1+g/l);}return o;}
function rmean(x,p){const n=x.length,o=new Float64Array(n);let s=0;for(let i=0;i<n;i++){s+=x[i];if(i>=p)s-=x[i-p];o[i]=s/Math.min(i+1,p);}return o;}
function rstd(x,p){const n=x.length,o=new Float64Array(n);let s=0,q=0;
  for(let i=0;i<n;i++){s+=x[i];q+=x[i]*x[i];if(i>=p){s-=x[i-p];q-=x[i-p]*x[i-p];}const m=Math.min(i+1,p),mu=s/m;o[i]=Math.sqrt(Math.max(0,q/m-mu*mu));}return o;}
/* ATR (Mittel der Kerzenspanne über 14 Kerzen) – Grundlage für Stop und Ziel */
function atrArr(h,l){const n=h.length,r=new Float64Array(n);for(let i=0;i<n;i++)r[i]=h[i]-l[i];return rmean(r,14);}
/* Merkmale: o,h,l,c,v,tb (Käufervolumen, NaN wenn unbekannt), t (Unix-Sekunden), tf (Sekunden), cls ('crypto'|'stock'|'cmd'|'fx') */
function compute(o,h,l,c,v,tb,t,tf,cls){
  const n=c.length,X=new Float32Array(n*F),B=KWF.F;if(n<=WARM)return X;
  const base=KWF.compute(o,h,l,c,v,tf,t,cls!=='crypto');
  const lr=new Float64Array(n);for(let i=1;i<n;i++)lr[i]=Math.log(c[i]/c[i-1])||0;
  const sd100=rstd(lr,100),e20=ema(c,20),e50=ema(c,50),e200=ema(c,200),e600=ema(c,600),r56=rsi(c,56),r224=rsi(c,224);
  const atr=atrArr(h,l),rg=new Float64Array(n);for(let i=0;i<n;i++)rg[i]=h[i]-l[i];const atr100=rmean(rg,100);
  const m20=rmean(c,20),s20=rstd(c,20),m100=rmean(c,100),s100=rstd(c,100);
  const vv=new Float64Array(n);for(let i=0;i<n;i++)vv[i]=v[i]>0?v[i]:0;const vm=rmean(vv,50),vs=rstd(vv,50);
  const tbr=new Float64Array(n);let hasTb=0;for(let i=0;i<n;i++){const ok=tb&&tb[i]===tb[i]&&vv[i]>0;tbr[i]=ok?tb[i]/vv[i]:.5;if(ok)hasTb++;}
  const tbOk=hasTb>n*.5?1:0,tb5=ema(tbr,5),tb50=ema(tbr,50);
  const alr=new Float64Array(n);for(let i=0;i<n;i++)alr[i]=Math.abs(lr[i]);const sa20=rmean(alr,20),sa100=rmean(alr,100);
  // Tageswerte (Vortages-Hoch/Tief, Tageseröffnung, Tages-VWAP)
  const pdh=new Float64Array(n),pdl=new Float64Array(n),dop=new Float64Array(n),vwap=new Float64Array(n);
  let day=-1,dh=0,dl=0,ph=NaN,pl=NaN,od=0,pv=0,vsum=0,cnt=0,psum=0;
  for(let i=0;i<n;i++){const d=tf>=86400?Math.floor(t[i]/604800):Math.floor(t[i]/86400);
    if(d!==day){if(day>=0){ph=dh;pl=dl;}day=d;dh=h[i];dl=l[i];od=o[i];pv=0;vsum=0;cnt=0;psum=0;}
    else{if(h[i]>dh)dh=h[i];if(l[i]<dl)dl=l[i];}
    const tp=(h[i]+l[i]+c[i])/3;pv+=tp*vv[i];vsum+=vv[i];psum+=tp;cnt++;
    pdh[i]=ph===ph?ph:dh;pdl[i]=pl===pl?pl:dl;dop[i]=od;vwap[i]=vsum>0?pv/vsum:psum/cnt;}
  const ci=x=>x>10?10:x<-10?-10:(x===x?x:0),cc=CLS[cls]||0;
  for(let i=WARM;i<n;i++){
    const b=i*F,cl=c[i],s=Math.max(sd100[i],1e-6),cs=cl*s,A=Math.max(atr[i],cl*1e-6);
    for(let k=0;k<B;k++)X[b+k]=base[i*B+k];
    let hi200=-Infinity,lo200=Infinity,ihi=0,ilo=0,hi20=-Infinity,lo20=Infinity;
    for(let j=i-199;j<=i;j++){if(h[j]>hi200)hi200=h[j];if(l[j]<lo200)lo200=l[j];}
    let hi50=-Infinity,lo50=Infinity;for(let j=i-49;j<=i;j++){if(h[j]>=hi50){hi50=h[j];ihi=j;}if(l[j]<=lo50){lo50=l[j];ilo=j;}}
    for(let j=i-20;j<i;j++){if(h[j]>hi20)hi20=h[j];if(l[j]<lo20)lo20=l[j];}
    const tr=e50[i]>e200[i]?1:-1,step=Math.pow(10,Math.floor(Math.log10(cl))),md=cl%step,rd=Math.min(md,step-md);
    let net20=Math.abs(Math.log(cl/c[i-20])),net100=Math.abs(Math.log(cl/c[i-100]));
    const f=[cc,Math.log(cl/c[i-100])/(s*10),(cl-e600[i])/cs,(e200[i]/e200[i-20]-1)/s,r56[i]/100-.5,r224[i]/100-.5,
      Math.log(Math.max(atr[i],1e-12)/Math.max(atr100[i],1e-12)),(hi200-cl)/A,(cl-lo200)/A,(cl-hi20)/A,(lo20-cl)/A,
      (cl-e20[i])/A*tr,s20[i]>0?(cl-m20[i])/s20[i]:0,s100[i]>0?(cl-m100[i])/s100[i]:0,vs[i]>0?(vv[i]-vm[i])/vs[i]:0,
      tbOk?(tb5[i]-.5)*10:0,tbOk?(tb50[i]-.5)*10:0,tbOk?(tb5[i]-tb50[i])*10:0,tbOk,
      (pdh[i]-cl)/A,(cl-pdl[i])/A,(cl-dop[i])/A,(cl-vwap[i])/A,rd/A,(i-ihi)/50,(i-ilo)/50,(o[i]-c[i-1])/A,
      sa20[i]>0?net20/(sa20[i]*20):0,sa100[i]>0?net100/(sa100[i]*100):0];
    for(let k=0;k<f.length;k++)X[b+B+k]=ci(f[k]);
  }
  return X;
}
/* Trade-Plan ab Kerze i (Einstieg zum Schlusskurs): Stop, Teilgewinn-Marke, Ziel */
function plan(side,entry,atr){const d=M.slAtr*atr;return {side,entry,d,sl:entry-side*d,be:entry+side*M.be*d,tp:entry+side*M.tp*d};}
/* Exit-Taktiken (Stop immer 1,5 ATR = 1 R, Gebühren abgezogen):
   pbe   = bei +1 R Hälfte schließen, Stop auf Einstand, Rest-Ziel 2,5 R
   trail = bei +1 R Hälfte schließen, Stop auf Einstand, Rest läuft mit Trailing-Stop 1 R hinter dem besten Kurs (kein festes Ziel)
   run   = nichts teilen: bei +1 R Stop auf Einstand, danach Trailing-Stop 1,5 R hinter dem besten Kurs (Gewinner laufen lassen)
   tx = Zeitlimit-Faktor (Trailing-Trades dürfen länger laufen). */
const MODES={pbe:{part:.5,tp:2.5,trail:0,tx:1},trail:{part:.5,tp:0,trail:1,tx:1.5},run:{part:0,tp:0,trail:1.5,tx:1.5}};
const MODE_NAMES=Object.keys(MODES);
const tmaxM=(tf,mode)=>Math.round(tmax(tf)*MODES[mode||'pbe'].tx);
/* Trade simulieren (vorsichtig: berührt eine Kerze Stop und Ziel, zählt der Stop; ein nachgezogener Stop gilt erst ab der nächsten Kerze).
   Ergebnis in R nach Kosten. T = Grund-Zeitlimit in Kerzen (wird mit tx der Taktik multipliziert). */
function simTrade(o,h,l,c,i,side,atr,T,mode){
  const md=MODES[mode||'pbe'],n=c.length,P=plan(side,c[i],atr),d=P.d;if(!(d>0))return null;
  T=Math.round(T*md.tx);
  const tpPx=md.tp?P.entry+side*md.tp*d:0;
  let stop=P.sl,rest=1,R=0,part=false,j=i+1,why='time',ext=0;
  for(;j<n&&j<=i+T;j++){
    const lo=l[j],hi=h[j],op=o[j];
    const hitStop=side>0?lo<=stop:hi>=stop;
    if(hitStop){const px=side>0?Math.min(op,stop):Math.max(op,stop);R+=rest*side*(px-P.entry)/d;rest=0;why=!part?'sl':side*(stop-P.entry)>d*1e-9?'trail':'be';break;}
    if(!part&&(side>0?hi>=P.be:lo<=P.be)){
      if(md.part>0){const px=side>0?Math.max(op,P.be):Math.min(op,P.be);R+=md.part*side*(px-P.entry)/d;rest-=md.part;}
      part=true;stop=P.entry;ext=side>0?hi:lo;
      if(md.trail){const ts=ext-side*md.trail*d;if(side*(ts-stop)>0)stop=ts;}
      continue;}
    if(part){
      if(tpPx&&(side>0?hi>=tpPx:lo<=tpPx)){const px=side>0?Math.max(op,tpPx):Math.min(op,tpPx);R+=rest*side*(px-P.entry)/d;rest=0;why='tp';break;}
      if(md.trail){ext=side>0?Math.max(ext,hi):Math.min(ext,lo);const ts=ext-side*md.trail*d;if(side*(ts-stop)>0)stop=ts;}
    }
  }
  if(rest>0){const k=Math.min(j,n-1,i+T);if(k<=i)return null;R+=rest*side*(c[k]-P.entry)/d;j=k;}
  R-=2*M.cost*P.entry/d;
  return {R,j:Math.min(j,n-1),why,part,stop};
}
/* LightGBM-Regression auswerten (erwartetes R) – NaN kommt nie vor (Merkmale sind bereinigt) */
function predict(model,X,row){const b=row*model.F;let z=model.init||0;
  for(const t of model.trees){let nd=0;while(nd>=0){nd=X[b+t.f[nd]]<=t.th[nd]?t.l[nd]:t.r[nd];}z+=t.v[~nd];}return z;}
function explain(model,X,row){const b=row*model.F,out=new Float64Array(model.F);
  for(const t of model.trees){let nd=0;while(nd>=0){const f=t.f[nd],nx=X[b+f]<=t.th[nd]?t.l[nd]:t.r[nd];out[f]+=(nx<0?t.v[~nx]:t.nv[nx])-t.nv[nd];nd=nx;}}return out;}
function prepare(m){for(const t of m.trees)t.th=Float32Array.from(t.th);return m;}
const api={NAMES,F,WARM,M,TMAX,tmax,MODES,MODE_NAMES,tmaxM,CLS,compute,atrArr,plan,simTrade,predict,explain,prepare};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.KWP=api;
})(this);
