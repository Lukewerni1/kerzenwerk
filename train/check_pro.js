// Prüft, dass die Website (pro.js im Browser) exakt dieselben Vorhersagen rechnet wie LightGBM beim Training.
// node check_pro.js <ausgabeordner> <pro.js>   -> Exit-Code 1 bei Abweichung
const fs=require('fs'),path=require('path');const [,,OUT,PRO]=process.argv;const P=require(path.resolve(PRO));
const m=JSON.parse(fs.readFileSync(path.join(OUT,'pro_model.json'),'utf8'));
const xb=fs.readFileSync(path.join(OUT,'chk_X.f32')),X=new Float32Array(xb.buffer,xb.byteOffset,xb.length/4);
const pb=fs.readFileSync(path.join(OUT,'chk_P.f64')),PP=new Float64Array(pb.buffer,pb.byteOffset,pb.length/8);
const n=X.length/m.F;let worst=0;
m.modes.forEach((md,k)=>['long','short'].forEach((sd,s)=>{const t=P.prepare(m.models[md][sd]);
  for(let i=0;i<n;i++){const d=Math.abs(P.predict(t,X,i)-PP[(k*2+s)*n+i]);if(d>worst)worst=d;}}));
console.log(`Paritäts-Test: ${n} Zeilen x ${m.modes.length*2} Modelle, größte Abweichung ${worst.toExponential(2)}`);
process.exit(worst<1e-4?0:1);
