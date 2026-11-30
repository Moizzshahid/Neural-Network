import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, ArrowUpRight, BrainCircuit, ChevronDown, CircleHelp, Code2,
  Cpu, FlaskConical, Github, GraduationCap, Layers3, Menu, Pause, Play,
  RotateCcw, Settings2, Sparkles, Terminal, Zap
} from "lucide-react";

const API = import.meta.env.VITE_API_URL || "";
const DATASETS = {
  xor: { label: "XOR · Non-linear", points: [[0,0,0],[0,1,1],[1,0,1],[1,1,0]], description: "The classic problem a single neuron cannot solve." },
  and: { label: "AND · Linear", points: [[0,0,0],[0,1,0],[1,0,0],[1,1,1]], description: "A simple linearly separable classification task." },
  or: { label: "OR · Linear", points: [[0,0,0],[0,1,1],[1,0,1],[1,1,1]], description: "Learn when at least one input is active." }
};
const sigmoid = x => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, x))));
function makeModel(hidden, seed=17) {
  let s=seed; const rand=()=>{s=(s*1664525+1013904223)>>>0;return s/4294967296-.5};
  return { w1:Array.from({length:2},()=>Array.from({length:hidden},()=>rand()*1.8)), b1:Array(hidden).fill(0),
    w2:Array.from({length:hidden},()=>[rand()*1.8]), b2:[0] };
}
function forward(model, x) {
  const h=model.b1.map((b,j)=>Math.tanh(x[0]*model.w1[0][j]+x[1]*model.w1[1][j]+b));
  return sigmoid(h.reduce((sum,v,j)=>sum+v*model.w2[j][0],model.b2[0]));
}
async function trainLocal(dataset, epochs, hidden, rate, onProgress, isCancelled) {
  const data=DATASETS[dataset].points, model=makeModel(hidden), history=[];
  for(let epoch=1;epoch<=epochs;epoch++){
    if(isCancelled()) return null;
    for(const [a,b,target] of data){
      const x=[a,b], h=model.b1.map((v,j)=>Math.tanh(x[0]*model.w1[0][j]+x[1]*model.w1[1][j]+v));
      const p=sigmoid(h.reduce((sum,v,j)=>sum+v*model.w2[j][0],model.b2[0]));
      const dz=p-target;
      const old=model.w2.map(v=>v[0]);
      model.w2.forEach((v,j)=>v[0]-=rate*dz*h[j]);
      model.b2[0]-=rate*dz;
      model.b1.forEach((v,j)=>{const dh=dz*old[j]*(1-h[j]*h[j]);model.w1[0][j]-=rate*dh*x[0];model.w1[1][j]-=rate*dh*x[1];model.b1[j]-=rate*dh;});
    }
    if(epoch===1 || epoch%Math.max(1,Math.floor(epochs/80))===0 || epoch===epochs){
      const loss=data.reduce((sum,[a,b,y])=>{const p=Math.max(1e-8,Math.min(1-1e-8,forward(model,[a,b])));return sum-(y*Math.log(p)+(1-y)*Math.log(1-p));},0)/data.length;
      const accuracy=data.filter(([a,b,y])=>(forward(model,[a,b])>=.5)===!!y).length/data.length;
      history.push({epoch,loss,accuracy});
      onProgress?.(epoch,epochs,loss,accuracy);
    }
    if(epoch%25===0) await new Promise(resolve=>setTimeout(resolve,0));
  }
  return {model,history,predictions:data.map(([a,b])=>forward(model,[a,b]))};
}
function MiniChart({history}) {
  if(!history.length) return <div className="chart-empty">Train a network to plot its learning curve.</div>;
  const w=560,h=150,p=12, max=Math.max(...history.map(v=>v.loss),.1);
  const path=history.map((v,i)=>`${i===0?"M":"L"} ${p+i/(Math.max(1,history.length-1))*(w-2*p)} ${h-p-(v.loss/max)*(h-2*p)}`).join(" ");
  return <svg viewBox={`0 0 ${w} ${h}`} className="loss-chart" role="img" aria-label="Training loss curve">
    {[.25,.5,.75].map(v=><line key={v} x1={p} x2={w-p} y1={p+(h-2*p)*v} y2={p+(h-2*p)*v} stroke="currentColor" opacity=".10" strokeDasharray="3 5"/>)}
    <path d={path} fill="none" stroke="#a4e6c4" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"/>
    <circle cx={w-p} cy={h-p-(history.at(-1).loss/max)*(h-2*p)} r="4" fill="#a4e6c4"/>
  </svg>;
}
function NetworkViz({hidden,trained}) {
  const xs=[54,206,358], ys=n=>Array.from({length:n},(_,i)=>150-(i-(n-1)/2)*Math.min(28,120/n));
  const input=ys(2), middle=ys(hidden), output=[150];
  return <svg viewBox="0 0 412 300" className="network-svg" role="img" aria-label="Two layer neural network diagram">
    {input.flatMap((y,i)=>middle.map((my,j)=><line key={`a${i}-${j}`} x1={xs[0]} y1={y} x2={xs[1]} y2={my} stroke={trained?"#a4e6c4":"#59636b"} opacity=".5" strokeWidth="1.2"/>))}
    {middle.map((y,j)=><line key={`b${j}`} x1={xs[1]} y1={y} x2={xs[2]} y2={150} stroke={trained?"#a4e6c4":"#59636b"} opacity=".5" strokeWidth="1.2"/>)}
    {input.map((y,i)=><g key={i}><circle cx={xs[0]} cy={y} r="16" fill="#20282b" stroke="#8b9994"/><text x={xs[0]} y={y+4} textAnchor="middle" fill="#f2f3ef" fontSize="11">{i+1}</text></g>)}
    {middle.map((y,i)=><g key={i}><circle cx={xs[1]} cy={y} r="11" fill={trained?"#26483a":"#242e32"} stroke={trained?"#a4e6c4":"#66757a"}/></g>)}
    <circle cx={xs[2]} cy={150} r="17" fill="#2e5141" stroke="#a4e6c4"/><text x={xs[2]} y="154" textAnchor="middle" fill="#fff" fontSize="11">ŷ</text>
    <g fill="#818d8c" fontSize="10" textAnchor="middle"><text x="54" y="258">INPUT</text><text x="206" y="258">HIDDEN · TANH</text><text x="358" y="258">OUTPUT</text></g>
  </svg>;
}
export default function App(){
  const [dataset,setDataset]=useState("xor"),[hidden,setHidden]=useState(8),[epochs,setEpochs]=useState(1200),[rate,setRate]=useState(.8);
  const [running,setRunning]=useState(false),[progress,setProgress]=useState(0),[history,setHistory]=useState([]),[predictions,setPredictions]=useState([]),[model,setModel]=useState(null),[error,setError]=useState(""),[backend,setBackend]=useState("checking"),[tab,setTab]=useState("overview");
  const cancel=useRef(false);
  useEffect(()=>{if(!API){setBackend("local");return;}fetch(API+"/health").then(r=>r.ok?setBackend("connected"):setBackend("local")).catch(()=>setBackend("local"));},[]);
  const latest=history.at(-1),params=hidden*2+hidden+hidden+1;
  const run=async()=>{
    setError("");setRunning(true);setProgress(0);setHistory([]);setPredictions([]);cancel.current=false;
    try{
      if(backend==="connected"){
        const response=await fetch(API+"/api/train",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({dataset,epochs,learning_rate:rate,hidden_size:hidden,batch_size:4})});
        if(!response.ok) throw new Error("Training API returned an error.");
        const result=await response.json();setHistory(result.history);setPredictions(result.predictions);setModel(result.model);setProgress(100);
      }else{
        const result=await trainLocal(dataset,epochs,hidden,rate,(epoch,total,loss,accuracy)=>{if(!cancel.current){setProgress(Math.round(epoch/total*100));setHistory(h=>[...h,{epoch,loss,accuracy}]);}},()=>cancel.current);
        if(result && !cancel.current){setPredictions(result.predictions);setModel(result.model);setProgress(100);}
      }
    }catch(e){setError(e.message||"Could not complete training.");}
    setRunning(false);
  };
  const reset=()=>{cancel.current=true;setRunning(false);setProgress(0);setHistory([]);setPredictions([]);setModel(null);setError("");};
  const predictionRows=DATASETS[dataset].points.map(([a,b,y],i)=>({input:`[${a}, ${b}]`,target:y,pred:predictions[i]}));
  const accuracy=latest?Math.round(latest.accuracy*100):0;
  return <div className="app-shell">
    <aside className="sidebar">
      <a className="brand" href="#"><span className="brand-mark"><BrainCircuit size={20}/></span><span>neural<span className="brand-light">lab</span><small>LEARNING ENVIRONMENT</small></span></a>
      <div className="side-label">WORKSPACE</div>
      <button className={tab==="overview"?"nav-item active":"nav-item"} onClick={()=>setTab("overview")}><Activity size={17}/> Overview</button>
      <button className={tab==="playground"?"nav-item active":"nav-item"} onClick={()=>setTab("playground")}><FlaskConical size={17}/> Playground <span className="nav-count">01</span></button>
      <button className="nav-item muted" onClick={()=>setTab("architecture")}><Layers3 size={17}/> Architecture</button>
      <button className="nav-item muted" onClick={()=>setTab("learn")}><GraduationCap size={17}/> Learn</button>
      <div className="side-label side-label-bottom">RESOURCES</div>
      <a className="nav-item" href="https://github.com/Moizzshahid/Neural-Network" target="_blank" rel="noreferrer"><Github size={17}/> Source code <ArrowUpRight size={13} className="nav-external"/></a>
      <div className="sidebar-bottom"><div className="engine-indicator"><span className={backend==="connected"?"status-dot online":"status-dot"}/><span>{backend==="connected"?"Python engine connected":backend==="checking"?"Checking engine":"Browser engine active"}</span></div><div className="version">NEURAL LAB <span>v0.1.0</span></div></div>
    </aside>
    <main className="main">
      <header className="topbar"><div className="breadcrumbs">Workspace <span>/</span> <strong>{tab==="overview"?"Overview":tab==="playground"?"Playground":tab==="architecture"?"Architecture":"Learn"}</strong></div><div className="top-actions"><span className="top-status"><span className="status-dot online"/> SYSTEM OPERATIONAL</span><a className="icon-button" href="https://github.com/Moizzshahid/Neural-Network" target="_blank" rel="noreferrer" aria-label="GitHub"><Github size={17}/></a></div></header>
      <div className="content">
        <section className="welcome-row"><div><div className="eyebrow"><span/> YOUR EXPERIMENT SPACE</div><h1>Understand intelligence.<br/><span>One neuron at a time.</span></h1><p className="intro">Build a network, train it on real examples, and see how learning happens under the hood.</p></div><div className="welcome-art"><div className="art-ring ring-one"/><div className="art-ring ring-two"/><BrainCircuit size={58} strokeWidth={1}/><span className="art-node node-a"/><span className="art-node node-b"/><span className="art-node node-c"/></div></section>
        <div className="section-heading"><div><span className="eyebrow">01 / EXPERIMENT</span><h2>Training workspace</h2></div><span className="live-tag"><span className="status-dot online"/> INTERACTIVE</span></div>
        <div className="workspace-grid">
          <section className="panel controls-panel"><div className="panel-head"><div className="panel-icon"><Settings2 size={17}/></div><div><h3>Experiment setup</h3><p>Configure your learning task</p></div><span className="step-number">01</span></div>
            <label className="field-label">DATASET <span className="info-dot" title="Small logical datasets for learning">i</span></label>
            <div className="dataset-select">{Object.entries(DATASETS).map(([key,item])=><button key={key} onClick={()=>{setDataset(key);reset();}} className={dataset===key?"dataset-option selected":"dataset-option"}><span className="radio-dot"/><span>{item.label}</span></button>)}</div>
            <p className="field-hint">{DATASETS[dataset].description}</p>
            <div className="field-row"><label className="field-label" htmlFor="hidden">HIDDEN NEURONS</label><strong>{hidden}</strong></div><input id="hidden" type="range" min="2" max="16" value={hidden} onChange={e=>{setHidden(+e.target.value);reset();}}/>
            <div className="range-ends"><span>2 neurons</span><span>16 neurons</span></div>
            <div className="field-row"><label className="field-label" htmlFor="epochs">TRAINING EPOCHS</label><strong>{epochs.toLocaleString()}</strong></div><input id="epochs" type="range" min="100" max="5000" step="100" value={epochs} onChange={e=>setEpochs(+e.target.value)}/>
            <div className="range-ends"><span>100</span><span>5,000</span></div>
            <div className="field-row"><label className="field-label" htmlFor="rate">LEARNING RATE</label><strong>{rate.toFixed(2)}</strong></div><input id="rate" type="range" min=".05" max="1.5" step=".05" value={rate} onChange={e=>setRate(+e.target.value)}/>
            <div className="range-ends"><span>0.05 · slow</span><span>1.50 · fast</span></div>
            <div className="setup-summary"><div><span>Architecture</span><strong>2 — {hidden} — 1</strong></div><div><span>Parameters</span><strong>{params}</strong></div><div><span>Optimizer</span><strong>SGD</strong></div></div>
            <button className="train-button" onClick={running?()=>{cancel.current=true;setRunning(false);}:run} disabled={running&&backend==="connected"}>{running?<><Pause size={16}/> Stop training</>:<><Play size={16} fill="currentColor"/> Train network <ArrowUpRight size={16}/></>}</button>
            <button className="reset-button" onClick={reset}><RotateCcw size={14}/> Reset experiment</button>
          </section>
          <div className="right-column">
            <section className="panel network-panel"><div className="panel-head"><div className="panel-icon"><NetworkIcon/></div><div><h3>Network architecture</h3><p>Live structure · Fully connected</p></div><span className="panel-tag">DENSE NN</span></div><NetworkViz hidden={hidden} trained={!!model}/><div className="network-legend"><span><i className="legend-input"/> Input layer · 2</span><span><i className="legend-hidden"/> Hidden layer · {hidden}</span><span><i className="legend-output"/> Output · 1</span></div></section>
            <section className="panel progress-panel"><div className="panel-head compact"><div><h3>Training progress</h3><p>{running?"Updating weights and biases":model?"Experiment completed":"Ready when you are"}</p></div><strong className="progress-number">{progress}%</strong></div><div className="progress-track"><span style={{width:progress+"%"}}/></div><div className="progress-meta"><span>{latest?`Epoch ${latest.epoch.toLocaleString()} / ${epochs.toLocaleString()}`:"No active training run"}</span><span>{running?"IN PROGRESS":model?"COMPLETED":"IDLE"}</span></div>{error&&<p className="error-message">{error}</p>}</section>
          </div>
        </div>
        <section className="section-heading results-heading"><div><span className="eyebrow">02 / OBSERVABILITY</span><h2>Inside the learning process</h2></div><span className="muted-caption">METRICS UPDATE AFTER TRAINING</span></section>
        <div className="metrics-grid"><div className="metric-card"><span>TRAINING LOSS</span><strong>{latest?latest.loss.toFixed(4):"—"}</strong><small><Activity size={13}/> Cross-entropy</small></div><div className="metric-card"><span>ACCURACY</span><strong>{latest?accuracy+"%":"—"}</strong><small><Zap size={13}/> Training accuracy</small></div><div className="metric-card"><span>PARAMETERS</span><strong>{params.toLocaleString()}</strong><small><Cpu size={13}/> Trainable weights</small></div><div className="metric-card"><span>TRAINING STEPS</span><strong>{latest?latest.epoch.toLocaleString():"—"}</strong><small><Layers3 size={13}/> Completed epochs</small></div></div>
        <div className="analysis-grid"><section className="panel chart-panel"><div className="panel-head"><div><h3>Loss over time</h3><p>How prediction error changes during learning</p></div><span className="chart-key"><i/> LOSS</span></div><MiniChart history={history}/><div className="chart-axis"><span>START</span><span>TRAINING EPOCHS</span><span>END</span></div></section>
          <section className="panel prediction-panel"><div className="panel-head"><div><h3>Model predictions</h3><p>Predicted output vs expected output</p></div><span className="panel-tag">LIVE DATA</span></div><div className="prediction-table"><div className="prediction-row table-head"><span>INPUT</span><span>EXPECTED</span><span>PREDICTED</span><span>RESULT</span></div>{predictionRows.map((r,i)=><div className="prediction-row" key={i}><code>{r.input}</code><span>{r.target}</span><strong>{r.pred===undefined?"—":r.pred.toFixed(3)}</strong><span className={r.pred===undefined?"result-pending":(r.pred>=.5)===!!r.target?"result-good":"result-bad"}>{r.pred===undefined?"WAITING":(r.pred>=.5)===!!r.target?"MATCH":"CHECK"}</span></div>)}</div></section></div>
        <section className="learning-strip"><div className="learning-icon"><GraduationCap size={21}/></div><div><span className="eyebrow">THE IDEA BEHIND THE EXPERIMENT</span><h3>Learning is a loop, not a magic trick.</h3><p>The network makes a prediction, measures its error, then uses backpropagation to adjust its weights. Repeat that process and the predictions improve.</p></div><a href="https://en.wikipedia.org/wiki/Backpropagation" target="_blank" rel="noreferrer">Explore backpropagation <ArrowUpRight size={14}/></a></section>
        <footer><span>NEURAL LAB <span className="footer-muted">· BUILT FOR CURIOSITY</span></span><span>FROM-SCRATCH ENGINE · NUMPY + JAVASCRIPT</span></footer>
      </div>
    </main>
  </div>;
}
function NetworkIcon(){return <Layers3 size={17}/>;}
