/* Kerzenwerk – Merkmale für die KI. Wird im Browser UND beim Training (Node) benutzt,
   damit beide exakt gleich rechnen. Alle Merkmale sind skalenfrei (in Volatilitäts-Einheiten). */
(function(root){
const NAMES=['Zeitrahmen','Aktie oder Krypto','Tageszeit (sin)','Tageszeit (cos)','Wochentag (sin)','Wochentag (cos)','Rendite 1 Kerze','Rendite 2 Kerzen','Rendite 3 Kerzen','Rendite 5 Kerzen','Rendite 10 Kerzen','Rendite 20 Kerzen','Rendite 50 Kerzen',
  'Volatilität kurz/lang','Volatilität absolut','RSI 14','RSI 7','MACD-Histogramm','Position im Bollinger-Band','Abstand zu EMA 20','Abstand zu EMA 50','Abstand zu EMA 200',
  'Steigung EMA 20','Lage im 20-Kerzen-Bereich','Lage im 100-Kerzen-Bereich','Kerzenkörper','oberer Docht','unterer Docht','Kerzenspanne','Durchschnittliche Spanne (ATR)',
  'Volumen vs. Durchschnitt','Volumen-Trend','Serie gleicher Kerzen','volumengewichtete Rendite','Anteil grüner Kerzen','Abstand zum 50-Kerzen-Hoch','Abstand zum 50-Kerzen-Tief'];
const F=NAMES.length,WARM=250;
function emaArr(x,p){const n=x.length,o=new Float64Array(n),a=2/(p+1);o[0]=x[0];for(let i=1;i<n;i++)o[i]=o[i-1]+a*(x[i]-o[i-1]);return o;}
function rsiArr(c,p){const n=c.length,o=new Float64Array(n).fill(50);let g=0,l=0;
  for(let i=1;i<n;i++){const d=c[i]-c[i-1],up=d>0?d:0,dn=d<0?-d:0;
    if(i<=p){g+=up/p;l+=dn/p;}else{g=(g*(p-1)+up)/p;l=(l*(p-1)+dn)/p;}
    if(i>=p)o[i]=l===0?(g===0?50:100):100-100/(1+g/l);}
  return o;}
function rollStd(x,p){const n=x.length,o=new Float64Array(n);let s=0,q=0;
  for(let i=0;i<n;i++){s+=x[i];q+=x[i]*x[i];if(i>=p){s-=x[i-p];q-=x[i-p]*x[i-p];}
    const m=Math.min(i+1,p),mu=s/m;o[i]=Math.sqrt(Math.max(0,q/m-mu*mu));}
  return o;}
function rollMean(x,p){const n=x.length,o=new Float64Array(n);let s=0;
  for(let i=0;i<n;i++){s+=x[i];if(i>=p)s-=x[i-p];o[i]=s/Math.min(i+1,p);}return o;}
/* o,h,l,c,v: Arrays gleicher Länge; tfSec: Kerzenlänge in Sekunden; t: Startzeit je Kerze in Unix-Sekunden; stock: Aktie?
   Gibt Float32Array (n*F) zurück; Zeilen < WARM sind 0 und nicht zu verwenden. */
const TAU=2*Math.PI;
function compute(o,h,l,c,v,tfSec,t,stock){
  const n=c.length,X=new Float32Array(n*F);if(n<=WARM)return X;
  const lr=new Float64Array(n);for(let i=1;i<n;i++)lr[i]=Math.log(c[i]/c[i-1])||0;
  const sd20=rollStd(lr,20),sd100=rollStd(lr,100),r14=rsiArr(c,14),r7=rsiArr(c,7);
  const e12=emaArr(c,12),e26=emaArr(c,26),mac=new Float64Array(n);for(let i=0;i<n;i++)mac[i]=e12[i]-e26[i];
  const sig=emaArr(mac,9),e20=emaArr(c,20),e50=emaArr(c,50),e200=emaArr(c,200),m20=rollMean(c,20),s20=rollStd(c,20);
  const rng=new Float64Array(n);for(let i=0;i<n;i++)rng[i]=h[i]-l[i];const atr=rollMean(rng,14);
  const vv=new Float64Array(n);for(let i=0;i<n;i++)vv[i]=v[i]>0?v[i]:0;
  const v5=rollMean(vv,5),v20=rollMean(vv,20),v50=rollMean(vv,50),ltf=Math.log10(tfSec);
  const cl=x=>x>10?10:x<-10?-10:(x===x?x:0);
  for(let i=WARM;i<n;i++){
    const ci=c[i],s=Math.max(sd100[i],1e-6),cs=ci*s,R=rng[i]||1e-12,b=i*F;
    let hi20=-Infinity,lo20=Infinity,hi50=-Infinity,lo50=Infinity,hi100=-Infinity,lo100=Infinity,ups=0;
    for(let j=i-99;j<=i;j++){const hj=h[j],lj=l[j];if(hj>hi100)hi100=hj;if(lj<lo100)lo100=lj;
      if(j>i-50){if(hj>hi50)hi50=hj;if(lj<lo50)lo50=lj;}
      if(j>i-20){if(hj>hi20)hi20=hj;if(lj<lo20)lo20=lj;if(c[j]>c[j-1])ups++;}}
    let st=0;for(let j=i;j>i-10;j--){const d=c[j]-c[j-1];if(d>0&&st>=0)st++;else if(d<0&&st<=0)st--;else break;}
    let vw=0,vs=0;for(let j=i-9;j<=i;j++){vw+=lr[j]*vv[j];vs+=vv[j];}
    const vwr=vs>0?vw/vs*10/s/Math.sqrt(10):0;
    const te=t[i]+tfSec,hr=tfSec<86400?(te%86400)/86400:0,dw=tfSec<604800?((Math.floor(te/86400)+3)%7)/7:0;
    const f=[ltf,stock?1:0,hr?Math.sin(TAU*hr):0,hr?Math.cos(TAU*hr):0,tfSec<604800?Math.sin(TAU*dw):0,tfSec<604800?Math.cos(TAU*dw):0,
      lr[i]/s,Math.log(ci/c[i-2])/(s*Math.SQRT2),Math.log(ci/c[i-3])/(s*Math.sqrt(3)),Math.log(ci/c[i-5])/(s*Math.sqrt(5)),
      Math.log(ci/c[i-10])/(s*Math.sqrt(10)),Math.log(ci/c[i-20])/(s*Math.sqrt(20)),Math.log(ci/c[i-50])/(s*Math.sqrt(50)),
      Math.log(Math.max(sd20[i],1e-7)/s),Math.log10(s),
      r14[i]/100-.5,r7[i]/100-.5,(mac[i]-sig[i])/cs,
      s20[i]>0?(ci-m20[i])/(4*s20[i]):0,
      (ci-e20[i])/cs,(ci-e50[i])/cs,(ci-e200[i])/cs,(e20[i]/e20[i-5]-1)/s,
      hi20>lo20?(ci-lo20)/(hi20-lo20)-.5:0,hi100>lo100?(ci-lo100)/(hi100-lo100)-.5:0,
      (ci-o[i])/R,(h[i]-Math.max(o[i],ci))/R,(Math.min(o[i],ci)-l[i])/R,rng[i]/cs,atr[i]/cs,
      v20[i]>0?Math.log((vv[i]+v20[i]*0.01)/v20[i]):0,v50[i]>0&&v5[i]>0?Math.log(v5[i]/v50[i]):0,
      st,vwr,ups/20-.5,(hi50-ci)/cs,(ci-lo50)/cs];
    for(let k=0;k<F;k++)X[b+k]=cl(f[k]);
  }
  return X;
}
/* LightGBM-Bäume (kompaktes Format) auswerten -> Wahrscheinlichkeit */
function predict(model,X,row){
  const b=row*model.F;let z=model.init||0;
  for(const t of model.trees){let nd=0;
    while(nd>=0){const x=X[b+t.f[nd]];nd=x<=t.th[nd]?t.l[nd]:t.r[nd];}
    z+=t.v[~nd];}
  return 1/(1+Math.exp(-z));
}
/* Beitrag jedes Merkmals (Pfad-Zuordnung, „Saabas“) für die Begründung */
function explain(model,X,row){
  const b=row*model.F,out=new Float64Array(model.F);
  for(const t of model.trees){let nd=0;
    while(nd>=0){const f=t.f[nd],x=X[b+f],nx=x<=t.th[nd]?t.l[nd]:t.r[nd];
      const vn=nx<0?t.v[~nx]:t.nv[nx];out[f]+=vn-t.nv[nd];nd=nx;}}
  return out;
}
/* Schwellen exakt als 32-Bit-Zahlen (wie die Merkmale) – einmal nach dem Laden aufrufen */
function prepare(model){for(const t of model.trees)t.th=Float32Array.from(t.th);return model;}
const api={NAMES,F,WARM,compute,predict,explain,prepare};
if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.KWF=api;
})(this);
