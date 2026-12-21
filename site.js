const $ = id => document.getElementById(id), ns="http://www.w3.org/2000/svg";
function shape(parent,tag,attrs,label) { const e=document.createElementNS(ns,tag); Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,String(v))); if(label!==undefined)e.textContent=label; parent.appendChild(e); return e; }
const valid = p => p && Number.isFinite(p.mean_cost) && p.mean_cost>=0 && Number.isFinite(p.accuracy) && p.accuracy>=0 && p.accuracy<=1;
function draw(points) {
  const svg=$("chart"); svg.replaceChildren(); const max=Math.max(1,...points.map(p=>p.mean_cost)); const X=v=>50+400*v/max, Y=v=>250-210*v;
  for(let i=0;i<=4;i++){const v=i/4;shape(svg,"line",{x1:50,x2:450,y1:Y(v),y2:Y(v),stroke:"#d8e1e8"});shape(svg,"text",{x:12,y:Y(v)+4,fill:"#566775","font-size":11},v.toFixed(2));shape(svg,"text",{x:50+400*v,y:275,fill:"#566775","font-size":11,"text-anchor":"middle"},(v*max).toFixed(2));}
  if(points.length){shape(svg,"polyline",{points:points.map(p=>`${X(p.mean_cost)},${Y(p.accuracy)}`).join(" "),fill:"none",stroke:"#2958a5","stroke-width":3});points.forEach(p=>{const dot=shape(svg,"circle",{cx:X(p.mean_cost),cy:Y(p.accuracy),r:6,fill:"#2958a5"});shape(dot,"title",{},`cost ${p.mean_cost.toFixed(3)}, accuracy ${p.accuracy.toFixed(3)}, threshold ${p.threshold}`);});}
}
function render(r){
  if(r.schema_version!==1 || !Array.isArray(r.validation_frontier) || !r.validation_frontier.length || r.validation_frontier.some(p=>!valid(p)) || !valid(r.validation_choice) || !valid(r.test_selected) || !valid(r.test_small) || !valid(r.test_large)) throw Error("Invalid replay report");
  if (!Number.isInteger(r.test_selected.n) || !Number.isInteger(r.validation_choice.n)
      || !Number.isFinite(r.budget) || !Number.isFinite(r.validation_choice.threshold)
      || !Number.isFinite(r.test_selected.large_fraction) || r.test_selected.large_fraction < 0
      || r.test_selected.large_fraction > 1) throw Error("Missing replay settings");
  draw(r.validation_frontier); const m=$("metrics");m.replaceChildren();
  [["Validation threshold",r.validation_choice.threshold.toFixed(3)],["Test accuracy",r.test_selected.accuracy.toFixed(3)],["Test mean cost",r.test_selected.mean_cost.toFixed(3)],["Test large fraction",r.test_selected.large_fraction.toFixed(3)],["Test small accuracy",r.test_small.accuracy.toFixed(3)],["Test large accuracy",r.test_large.accuracy.toFixed(3)]].forEach(([label,value])=>{const card=document.createElement("div"),n=document.createElement("strong"),t=document.createElement("small");card.className="metric";n.textContent=value;t.textContent=label;card.append(n,t);m.append(card);});
  if(valid(r.test_capped)){
    const info=document.createElement("p");
    info.textContent="With the batch cap, accuracy is "+r.test_capped.accuracy.toFixed(3)+", mean cost "+r.test_capped.mean_cost.toFixed(3);
    m.append(info);
  }
  $("status").textContent=`Validation n=${r.validation_choice.n}; test n=${r.test_selected.n}; validation budget ${r.budget}. Scores shown are from the selected report.`;
}
draw([]);
$("file").addEventListener("change",async e=>{const file=e.target.files[0];if(!file)return;try{if(file.size>10000000)throw Error("Report exceeds 10 MB");render(JSON.parse(await file.text()));}catch(err){$("status").textContent="Could not read report: "+err.message;$("metrics").replaceChildren();draw([]);}});
