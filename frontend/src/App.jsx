import { useMemo, useState } from "react";
import { ArrowRight, Github, RotateCcw } from "lucide-react";

const examples = [{x:[0,0],y:0},{x:[0,1],y:1},{x:[1,0],y:1},{x:[1,1],y:0}];
const sigmoid = z => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
function makeNetwork() {
  let seed=17;
  const random=()=>{seed=(seed*1664525+1013904223)>>>0;return(seed/4294967296-.5)*1.8;};
  return {w1:Array.from({length:2},()=>Array.from({length:4},random)),b1:[0,0,0,0],w2:Array.from({length:4},()=>[random()]),b2:[0]};
}
function predict(m,x) {
  const h=m.b1.map((b,j)=>Math.tanh(x[0]*m.w1[0][j]+x[1]*m.w1[1][j]+b));
  return sigmoid(h.reduce((s,v,j)=>s+v*m.w2[j][0],m.b2[0]));
}
function NetworkDiagram({trained}) {
  const inputs=[104,196], hidden=[64,112,160,208];
  return <svg className="network-diagram" viewBox="0 0 440 270" role="img" aria-label="Two input neurons, four hidden neurons and one output neuron">
    {inputs.flatMap((y,i)=>hidden.map((hy,j)=><line key={"a"+i+j} x1="75" y1={y} x2="218" y2={hy} className={trained?"connection learned":"connection"}/>))}
    {hidden.map((y,j)=><line key={j} x1="250" y1={y} x2="365" y2="150" className={trained?"connection learned":"connection"}/>)}
    {inputs.map((y,i)=><g key={i}><circle cx="75" cy={y} r="22" className="neuron input-neuron"/><text x="75" y={y+4} className="neuron-text">{i+1}</text></g>)}
    {hidden.map((y,i)=><g key={i}><circle cx="234" cy={y} r="16" className={trained?"neuron hidden-neuron trained":"neuron hidden-neuron"}/><text x="234" y={y+4} className="neuron-text small">{i+1}</text></g>)}
    <circle cx="365" cy="150" r="23" className="neuron output-neuron"/><text x="365" y="155" className="neuron-text">ŷ</text>
    <g className="layer-labels"><text x="75" y="252" textAnchor="middle">INPUT</text><text x="234" y="252" textAnchor="middle">HIDDEN</text><text x="365" y="252" textAnchor="middle">OUTPUT</text></g>
  </svg>;
}
function LossLine({history}) {
  if(!history.length)return <div className="chart-placeholder">The learning curve appears after training.</div>;
  const max=Math.max(...history.map(v=>v.loss),.1),w=520,h=116,p=8;
  const d=history.map((v,i)=>(i?"L":"M")+" "+(p+i/Math.max(1,history.length-1)*(w-2*p))+" "+(h-p-v.loss/max*(h-2*p))).join(" ");
  return <svg viewBox={"0 0 "+w+" "+h} className="loss-line"><path d={d} fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round"/></svg>;
}
export default function App() {
 const [model,setModel]=useState(null),[history,setHistory]=useState([]),[progress,setProgress]=useState(0),[training,setTraining]=useState(false),[input,setInput]=useState([0,1]);
 const rows=useMemo(()=>examples.map(({x,y})=>({x,y,p:model?predict(model,x):null})),[model]);
 const train=()=>{
  const m=makeNetwork(),epochs=3000,rate=.3;let epoch=0;
  setModel(null);setHistory([]);setProgress(0);setTraining(true);
  const step=()=>{
   const end=Math.min(epoch+60,epochs);
   for(;epoch<end;epoch++)for(const {x,y} of examples){
    const h=m.b1.map((b,j)=>Math.tanh(x[0]*m.w1[0][j]+x[1]*m.w1[1][j]+b));
    const out=sigmoid(h.reduce((s,v,j)=>s+v*m.w2[j][0],m.b2[0])),error=out-y,old=m.w2.map(v=>v[0]);
    m.w2.forEach((v,j)=>v[0]-=rate*error*h[j]);m.b2[0]-=rate*error;
    m.b1.forEach((_,j)=>{const delta=error*old[j]*(1-h[j]*h[j]);m.w1[0][j]-=rate*delta*x[0];m.w1[1][j]-=rate*delta*x[1];m.b1[j]-=rate*delta;});
   }
   const loss=examples.reduce((s,{x,y})=>{const p=Math.max(1e-8,Math.min(1-1e-8,predict(m,x)));return s-y*Math.log(p)-(1-y)*Math.log(1-p);},0)/4;
   setHistory(old=>[...old,{epoch,loss}]);setProgress(Math.round(epoch/epochs*100));
   if(epoch<epochs)requestAnimationFrame(step);else{setModel(m);setTraining(false);}
  };
  requestAnimationFrame(step);
 };
 const reset=()=>{setModel(null);setHistory([]);setProgress(0);setInput([0,1]);};
 const current=model?predict(model,input):null;
 return <div className="site-shell">
  <header className="topbar"><a className="wordmark" href="#"><span className="brand-symbol">n</span> neural<span>note</span></a><div className="topbar-right"><span className="browser-label"><i/> Runs in your browser</span><a className="github-link" href="https://github.com/Moizzshahid/Neural-Network" target="_blank" rel="noreferrer"><Github size={16}/> Source</a></div></header>
  <main>
   <section className="intro-section"><div className="eyebrow">A SMALL, REAL NEURAL NETWORK</div><h1>So, how does a neural<br className="desktop-break"/> network <em>learn?</em></h1><p className="intro-copy">It makes a guess, measures its mistake, and adjusts itself. Try a real neural network below — no code or setup needed.</p></section>
   <section className="experiment-card"><div className="experiment-heading"><div><div className="eyebrow">YOUR FIRST EXPERIMENT</div><h2>Teach it XOR</h2></div><span className="experiment-type">BINARY CLASSIFICATION</span></div><p className="experiment-description">It learns to output 1 when the two inputs are different, and 0 when they are the same.</p>
    <div className="experiment-layout"><div className="network-area"><NetworkDiagram trained={!!model}/><div className="diagram-caption"><span>2 inputs</span><span>4 hidden neurons</span><span>1 output</span></div></div>
     <div className="experiment-side"><div className="side-title">EXAMPLES IT MUST LEARN</div><div className="truth-table"><div className="truth-row truth-head"><span>INPUT A</span><span>INPUT B</span><span>ANSWER</span></div>{examples.map(({x,y})=><div className="truth-row" key={x.join("")}><span>{x[0]}</span><span>{x[1]}</span><strong>{y}</strong></div>)}</div><p className="side-note">It starts with random numbers. Training changes its weights and biases until its predictions match these examples.</p><button className="train-button" onClick={train} disabled={training}>{training?"Learning…":model?"Train again":"Train the network"} <ArrowRight size={16}/></button>{model&&<button className="reset-button" onClick={reset}><RotateCcw size={14}/> Start over</button>}{training&&<div className="progress-wrap"><div className="progress-meta"><span>Adjusting weights</span><strong>{progress}%</strong></div><div className="progress-track"><span style={{width:progress+"%"}}/></div></div>}{model&&<div className="trained-note">✓ Training complete — 17 parameters learned from examples.</div>}</div>
    </div>
   </section>
   <section className="learn-section"><div className="section-heading"><div className="eyebrow">THE IDEA, IN THREE STEPS</div><h2>Learning is a loop.</h2></div><div className="steps-grid">
    <article className="step-card"><span className="step-number">01</span><h3>Forward pass</h3><p>Inputs travel through connected neurons. Each connection has a <b>weight</b>; each neuron adds a <b>bias</b> and applies an activation function.</p><div className="step-equation">input × weight + bias</div></article>
    <article className="step-card"><span className="step-number">02</span><h3>Measure the error</h3><p>The output is compared with the correct answer. The difference becomes a <b>loss</b> — a number that tells the network how wrong it was.</p><div className="step-equation">prediction → loss</div></article>
    <article className="step-card"><span className="step-number">03</span><h3>Backpropagation</h3><p>The error travels backwards. Calculus works out how each weight contributed, then the network nudges those weights to improve.</p><div className="step-equation">weights ← adjusted</div></article>
   </div></section>
   <section className="results-section"><div className="results-heading"><div><div className="eyebrow">SEE WHAT IT LEARNED</div><h2>Test the network</h2></div><span className={model?"model-status ready":"model-status"}>{model?"TRAINED MODEL":"WAITING FOR TRAINING"}</span></div><p className="results-copy">Choose two inputs. After training, the network predicts using its learned weights.</p>
    <div className="test-panel"><div className="input-controls">{[0,1].map(i=><div className="input-control" key={i}><label>INPUT {i===0?"A":"B"}</label><div className="toggle-pair">{[0,1].map(v=><button key={v} className={input[i]===v?"selected":""} onClick={()=>setInput(old=>old.map((n,j)=>j===i?v:n))}>{v}</button>)}</div></div>)}</div><div className="prediction-result"><span>PREDICTED OUTPUT</span><strong>{current===null?"—":current.toFixed(3)}</strong><small>{current===null?"Train the network first":current>=.5?"The network predicts 1":"The network predicts 0"}</small></div></div>
    <div className="learned-table"><div className="learned-title">TRAINING EXAMPLES <span>EXPECTED vs PREDICTED</span></div>{rows.map(({x,y,p})=><div className="learned-row" key={x.join("")}><code>{x[0]} , {x[1]}</code><span>{y}</span><strong>{p===null?"—":p.toFixed(3)}</strong><span className={p===null?"pending":(p>=.5)===!!y?"match":"miss"}>{p===null?"NOT TRAINED":(p>=.5)===!!y?"MATCH":"LEARNING"}</span></div>)}</div>
    <div className="loss-panel"><div><b>Learning curve</b><span>{history.length?"Loss during training":"Appears after training"}</span></div><LossLine history={history}/></div>
   </section>
   <section className="takeaway"><span className="takeaway-mark">“</span><p>A neural network isn't magic. It's a mathematical system that learns useful patterns by adjusting numbers based on examples.</p></section>
  </main><footer><span>NEURALNOTE · LEARN BY EXPERIMENTING</span><a href="https://github.com/Moizzshahid/Neural-Network" target="_blank" rel="noreferrer">Explore the code <ArrowRight size={13}/></a></footer>
 </div>;
}
