// Profi-Datensatz: Merkmale + Trade-Ergebnisse (Long und Short, in R nach Kosten) mit DERSELBEN pro.js wie die Website.
// node build_pro.js <datenordner> <pro.js>   -> Datenstrom auf stdout
// Je Zeile: sid, tf-Index, Zeit, Klasse, je Exit-Taktik (R long, R short, Dauer long, Dauer short), Schlusskurs
const fs=require('fs'),path=require('path');
const [,,DATA,PRO]=process.argv;const P=require(path.resolve(PRO));
function out(buf){let o=0;while(o<buf.length){try{o+=fs.writeSync(1,buf,o,buf.length-o);}catch(e){if(e.code!=='EAGAIN')throw e;}}}
function readNpy(f){const b=fs.readFileSync(f),hl=b.readUInt16LE(8),hdr=b.toString('latin1',10,10+hl);
  const sh=hdr.match(/'shape': \((\d+), (\d+)\)/);const n=+sh[1],m=+sh[2],off=10+hl;
  return {n,m,a:new Float64Array(b.buffer.slice(b.byteOffset+off,b.byteOffset+off+n*m*8))};}
function cols(r){const {n,m,a}=r,s={n,t:new Float64Array(n),o:new Float64Array(n),h:new Float64Array(n),l:new Float64Array(n),c:new Float64Array(n),v:new Float64Array(n),tb:new Float64Array(n)};
  for(let i=0;i<n;i++){s.t[i]=a[i*m];s.o[i]=a[i*m+1];s.h[i]=a[i*m+2];s.l[i]=a[i*m+3];s.c[i]=a[i*m+4];s.v[i]=a[i*m+5];s.tb[i]=m>6?a[i*m+6]:NaN;}return s;}
function resample(s,sec){const k=[];let cur=-1;
  for(let i=0;i<s.n;i++){const b=Math.floor(s.t[i]/sec)*sec;
    if(b!==cur){cur=b;k.push([b,s.o[i],s.h[i],s.l[i],s.c[i],s.v[i],s.tb[i]]);}
    else{const x=k[k.length-1];if(s.h[i]>x[2])x[2]=s.h[i];if(s.l[i]<x[3])x[3]=s.l[i];x[4]=s.c[i];x[5]+=s.v[i];x[6]+=s.tb[i];}}
  const n=k.length,r={n,t:new Float64Array(n),o:new Float64Array(n),h:new Float64Array(n),l:new Float64Array(n),c:new Float64Array(n),v:new Float64Array(n),tb:new Float64Array(n)};
  k.forEach((x,i)=>{r.t[i]=x[0];r.o[i]=x[1];r.h[i]=x[2];r.l[i]=x[3];r.c[i]=x[4];r.v[i]=x[5];r.tb[i]=x[6];});return r;}
// Fehlerhafte Kerzen (h<l, 0-Kurse, extreme Ausreißer) entfernen
function clean(s){const keep=[];for(let i=0;i<s.n;i++){const ok=s.c[i]>0&&s.o[i]>0&&s.h[i]>=Math.max(s.o[i],s.c[i])*0.999999&&s.l[i]<=Math.min(s.o[i],s.c[i])*1.000001&&s.l[i]>0;
    if(ok&&(!keep.length||s.t[i]>s.t[keep[keep.length-1]]))keep.push(i);}
  const r={n:keep.length};for(const k of ['t','o','h','l','c','v','tb']){r[k]=new Float64Array(keep.length);keep.forEach((i,j)=>r[k][j]=s[k][i]);}return r;}
const TFS=[300,900,3600,14400,86400];
const series=[];let total=0;const stats={};
function emit(name,cls,tf,s,stride){
  if(s.n<P.WARM+100)return;
  const X=P.compute(s.o,s.h,s.l,s.c,s.v,s.tb,s.t,tf,cls),atr=P.atrArr(s.h,s.l),T=P.tmax(tf),F=P.F,sid=series.length;
  series.push({name,cls,tf,n:s.n,t0:s.t[P.WARM],t1:s.t[s.n-1]});
  const idx=[],meta=[],TX=Math.ceil(T*Math.max(...P.MODE_NAMES.map(m=>P.MODES[m].tx)));
  for(let i=P.WARM;i+TX<s.n;i++){
    if(stride>1&&i%stride)continue;
    const row=[sid,TFS.indexOf(tf),s.t[i],P.CLS[cls]];let ok=true;
    for(const m of P.MODE_NAMES){const a=P.simTrade(s.o,s.h,s.l,s.c,i,1,atr[i],T,m),b=P.simTrade(s.o,s.h,s.l,s.c,i,-1,atr[i],T,m);
      if(!a||!b){ok=false;break;}row.push(a.R,b.R,s.t[a.j]-s.t[i],s.t[b.j]-s.t[i]);}
    if(!ok)continue;row.push(s.c[i]);idx.push(i);meta.push(...row);}
  if(!idx.length)return;
  const xb=new Float32Array(idx.length*F);idx.forEach((i,k)=>xb.set(X.subarray(i*F,(i+1)*F),k*F));
  out(Buffer.from(Int32Array.from([5+4*P.MODE_NAMES.length,idx.length,F]).buffer));out(Buffer.from(xb.buffer));out(Buffer.from(Float64Array.from(meta).buffer));
  total+=idx.length;stats[cls+' '+tf]=(stats[cls+' '+tf]||0)+idx.length;
}
const files=fs.readdirSync(DATA).filter(f=>f.endsWith('.npy')).sort();
for(const f of files){
  const p=f.replace('.npy','').split('_'),cls=p[0],tf=p[p.length-1],name=p.slice(1,-1).join('_');
  let s=clean(cols(readNpy(path.join(DATA,f))));
  // Yahoo-Forex-Tageskerzen: „Schluss“ ist dort fast der Eröffnungskurs, Hoch/Tief gelten aber für den ganzen Tag (Zukunftsblick!).
  // Echte Tageskerze: Schluss = Eröffnung des nächsten Tages.
  if(cls==='fx'&&tf==='1d'){const n=s.n-1;for(let i=0;i<n;i++){s.c[i]=s.o[i+1];if(s.c[i]>s.h[i])s.h[i]=s.c[i];if(s.c[i]<s.l[i])s.l[i]=s.c[i];}
    for(const k of ['t','o','h','l','c','v','tb'])s[k]=s[k].subarray(0,n);s.n=n;}
  if(cls==='crypto'&&tf==='5m'){emit(name,cls,300,s,3);emit(name,cls,900,resample(s,900),2);emit(name,cls,3600,resample(s,3600),1);emit(name,cls,14400,resample(s,14400),1);}
  else if(tf==='1d')emit(name,cls,86400,s,1);
  else if(tf==='1h'){emit(name,cls,3600,s,1);emit(name,cls,14400,resample(s,14400),1);}
  process.stderr.write('.');
}
const mj=Buffer.from(JSON.stringify({MODES:P.MODE_NAMES,MC:5+4*P.MODE_NAMES.length,F:P.F,names:P.NAMES,TFS,series,total,stats,M:P.M,TMAX:P.TMAX}));
out(Buffer.from(Int32Array.from([99,mj.length,0]).buffer));out(mj);
process.stderr.write('\n'+JSON.stringify(stats)+'\n');
