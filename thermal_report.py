"""
HTML report generation for ThermalSim.

This module generates a compact, printable HTML report summarizing the
thermal simulation results, including static images and an interactive
heatmap viewer for the final temperature field.
"""

import html
import json
import os
import re


REPORT_STYLE = """
<style>
  :root{color-scheme:light;--bg:#f4f6f8;--panel:#fff;--alt:#f8fafc;--ink:#17202a;--muted:#5f6b76;--line:#d7dee5;--strong:#b9c3ce;--accent:#1f5f8b;--accent-soft:#e8f1f7;--danger:#9b2c2c;--shadow:0 10px 28px rgba(23,32,42,.08);--radius:14px;--mono:"Cascadia Mono","SFMono-Regular",Consolas,"Liberation Mono",monospace;--sans:"Segoe UI",Tahoma,Geneva,Verdana,sans-serif}
  *{box-sizing:border-box} body{margin:0;font-family:var(--sans);background:linear-gradient(180deg,#eef3f6 0%,var(--bg) 220px);color:var(--ink);line-height:1.5}
  .report-shell{max-width:1380px;margin:0 auto;padding:24px}.report-header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin-bottom:22px}.report-title{margin:0;font-size:2rem;line-height:1.1}.report-subtitle{margin:8px 0 0;color:var(--muted);max-width:760px}.report-meta{color:var(--muted);font-size:.94rem;text-align:right;white-space:nowrap}
  .section-card{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:18px 20px;margin-bottom:18px;break-inside:avoid}.section-card.compact{padding:14px 16px}.section-title{margin:0 0 12px;font-size:1.15rem;display:flex;align-items:center;justify-content:space-between;gap:10px}.section-note,.small{color:var(--muted);font-size:.92rem}.section-note{margin:0 0 14px}.print-only{display:none!important}
  .summary-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px}.metric-card{border:1px solid var(--line);border-radius:12px;background:linear-gradient(180deg,#fff 0%,var(--alt) 100%);padding:12px 14px;min-height:88px}.metric-card.metric-card--featured{border-color:#adc7da;background:linear-gradient(180deg,#f8fcff 0%,#edf6fc 100%)}.metric-label{margin:0 0 6px;font-size:.8rem;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}.metric-value{margin:0;font-size:1.2rem;font-weight:700}.metric-card--featured .metric-value{font-size:1.35rem}.metric-detail{margin:6px 0 0;font-size:.85rem;color:var(--muted)}
  .details-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.image-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.image-card{border:1px solid var(--line);border-radius:12px;padding:12px;background:#fff}.image-card h3{margin:0 0 6px;font-size:1rem}.image-caption{margin:0 0 10px;color:var(--muted);font-size:.9rem}.image-link{display:block}.image-link img{width:100%;height:auto;border:1px solid var(--line);border-radius:10px;background:#fff;display:block}.image-actions{margin-top:8px}.image-actions a,.snapshot-link,.inline-link{color:var(--accent);font-size:.9rem;text-decoration:none}.image-actions a:hover,.snapshot-link:hover,.inline-link:hover{text-decoration:underline}
  .table-wrap{overflow-x:auto} table{width:100%;border-collapse:collapse;margin:0;font-size:.95rem} th,td{border:1px solid var(--line);padding:8px 10px;text-align:left;vertical-align:top} th{background:#eef3f7;font-weight:700} tbody tr:nth-child(even) td{background:#fbfcfd}.mono{font-family:var(--mono);font-size:.88rem}
  .warning-list{border:1px solid #e2b4b4;background:#fff7f7;color:var(--danger);border-radius:12px;padding:12px 14px;margin:0 0 12px}.warning-list ul{margin:6px 0 0 18px;padding:0}.warning-list li{margin:3px 0}
  details{border:1px solid var(--line);border-radius:12px;background:#fff;margin-top:12px;overflow:hidden} details summary{cursor:pointer;list-style:none;padding:12px 14px;font-weight:700;background:#f5f8fb;border-bottom:1px solid transparent} details[open] summary{border-bottom-color:var(--line)} details summary::-webkit-details-marker{display:none}.details-body{padding:14px}
  pre{margin:0;padding:12px;background:#0f1720;color:#dde7ef;border-radius:10px;overflow-x:auto;font-size:.83rem;white-space:pre-wrap;word-break:break-word}.spacer{height:16px}.spacer-sm{height:12px}
  .viewer-shell{display:grid;grid-template-columns:1fr;gap:16px}.viewer-panel{border:1px solid var(--line);border-radius:12px;padding:14px;background:linear-gradient(180deg,#fff 0%,#f9fbfd 100%)}.viewer-controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:10px}.viewer-controls label{font-size:.92rem;color:var(--muted)}.viewer-controls select,.viewer-controls button{font:inherit;border:1px solid var(--strong);border-radius:9px;background:#fff;color:var(--ink);padding:7px 10px}.viewer-controls button{cursor:pointer}.viewer-controls button:hover{background:var(--accent-soft);border-color:var(--accent)}.viewer-toggle{display:inline-flex;align-items:center;gap:8px;padding:7px 10px;border:1px solid var(--line);border-radius:10px;background:#fff;color:var(--ink)}.viewer-toggle input{margin:0}
  .viewer-help{margin:0 0 12px;color:var(--muted);font-size:.92rem}.legend-row{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px}.legend-bar{flex:1;height:12px;border-radius:999px;border:1px solid var(--line);background:linear-gradient(90deg,#0b0c32 0%,#420a68 18%,#781c6d 36%,#bb3754 56%,#ec6824 76%,#f6d645 100%)}.legend-labels{display:flex;justify-content:space-between;gap:12px;color:var(--muted);font-size:.84rem;min-width:140px}
  .viewer-canvas-wrap{position:relative;border-radius:12px;overflow:hidden;border:1px solid var(--line);background:linear-gradient(45deg,#eef2f6 25%,transparent 25%),linear-gradient(-45deg,#eef2f6 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#eef2f6 75%),linear-gradient(-45deg,transparent 75%,#eef2f6 75%);background-size:20px 20px;background-position:0 0,0 10px,10px -10px,-10px 0;min-height:260px}.viewer-canvas-wrap canvas{display:block;width:100%;height:auto;image-rendering:pixelated}#roi-overlay{position:absolute;inset:0;pointer-events:none}
  .viewer-tooltip{position:fixed;z-index:50;pointer-events:none;min-width:170px;padding:8px 10px;border-radius:10px;background:rgba(15,23,32,.92);color:#f3f7fa;box-shadow:0 8px 26px rgba(0,0,0,.25);font-size:.84rem;display:none;white-space:nowrap}.roi-table-caption{margin:0 0 10px;color:var(--muted);font-size:.92rem}.roi-table-wrap{overflow-x:auto}.roi-table tr.roi-table__group-start td{border-top:2px solid #c6d8e7}.delete-btn{border:1px solid #d9a8a8;color:var(--danger);background:#fff6f6;border-radius:8px;padding:4px 8px;cursor:pointer;font-size:.83rem}.delete-btn:hover{background:#ffe7e7}.roi-action-col,.print-hide-col{white-space:nowrap}
  .snapshot-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}.snapshot-card{border:1px solid var(--line);border-radius:12px;padding:10px;background:#fff}.snapshot-card img{width:100%;height:auto;display:block;border-radius:10px;border:1px solid var(--line)}.snapshot-card figcaption{color:var(--muted);font-size:.88rem;margin-top:8px}.empty-state{border:1px dashed var(--strong);border-radius:12px;padding:16px;color:var(--muted);background:#fafcfd}.diagnostics-section{margin-bottom:10px}
  @media (max-width:1080px){.details-grid,.image-grid{grid-template-columns:1fr}.report-header{flex-direction:column}.report-meta{text-align:left;white-space:normal}}
  @media print{@page{size:auto;margin:11mm}:root{--bg:#fff;--panel:#fff;--alt:#fff;--ink:#000;--muted:#444;--line:#bdbdbd;--strong:#969696;--shadow:none}body{background:#fff;font-size:10pt}.report-shell{max-width:none;padding:0}.section-card,.image-card,.viewer-panel,.snapshot-card,details{box-shadow:none;break-inside:avoid}.summary-grid{grid-template-columns:repeat(3,minmax(0,1fr))}.image-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.details-grid{grid-template-columns:1fr}.viewer-controls,.viewer-help,.viewer-tooltip,.delete-btn,.interactive-heatmap-panel,.diagnostics-section,.print-hide-col{display:none!important}.interactive-report{break-before:page}.report-header,.section-card,.image-card,.snapshot-card{page-break-inside:avoid}.print-only{display:block!important}.image-actions a,.snapshot-link{color:inherit;text-decoration:underline}.image-link{break-inside:avoid}.viewer-panel{padding:10px 12px}.viewer-shell{gap:12px}.roi-table-wrap{overflow:visible}.roi-table-wrap table{font-size:.82rem}a{color:inherit;text-decoration:none}}
</style>
"""


REPORT_SCRIPT = """
<script>
(()=>{function c(v,min,max){return Math.max(min,Math.min(max,v));}function l(a,b,t){return a+(b-a)*t;}function h(hex){hex=hex.replace('#','');return{r:parseInt(hex.slice(0,2),16),g:parseInt(hex.slice(2,4),16),b:parseInt(hex.slice(4,6),16)};}function esc(s){return String(s==null?'':s).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&#34;',"'":'&#39;'})[ch]);}const INFERNO_STOPS=[{t:0,c:h('#0b0c32')},{t:.18,c:h('#420a68')},{t:.36,c:h('#781c6d')},{t:.56,c:h('#bb3754')},{t:.76,c:h('#ec6824')},{t:1,c:h('#f6d645')}];const PLASMA_STOPS=[{t:0,c:h('#0d0887')},{t:.2,c:h('#6a00a8')},{t:.4,c:h('#b12a90')},{t:.6,c:h('#e16462')},{t:.8,c:h('#fca636')},{t:1,c:h('#f0f921')}];function colorWith(val,vmin,vmax,stops,maskZero){if(val===null||val===undefined||!isFinite(val))return maskZero?{r:243,g:244,b:246,a:255}:{r:220,g:226,b:232,a:255};if(maskZero&&val<=0)return{r:243,g:244,b:246,a:255};const norm=vmax<=vmin?0:c((val-vmin)/(vmax-vmin),0,1);for(let i=1;i<stops.length;i++){if(norm<=stops[i].t){const p=stops[i-1],n=stops[i],t=(norm-p.t)/Math.max(n.t-p.t,1e-9);return{r:Math.round(l(p.c.r,n.c.r,t)),g:Math.round(l(p.c.g,n.c.g,t)),b:Math.round(l(p.c.b,n.c.b,t)),a:255};}}const end=stops[stops.length-1].c;return{r:end.r,g:end.g,b:end.b,a:255};}function fmt(v,d){if(v===null||v===undefined||!isFinite(v))return'n/a';return Number(v).toFixed(d);}function rect(a,b,layer){if(!a||!b||!layer)return null;return{col0:c(Math.min(a.col,b.col),0,layer.cols-1),col1:c(Math.max(a.col,b.col),0,layer.cols-1),row0:c(Math.min(a.row,b.row),0,layer.rows-1),row1:c(Math.max(a.row,b.row),0,layer.rows-1)};}
document.addEventListener('DOMContentLoaded',()=>{const node=document.getElementById('interactive-heatmap-data');if(!node)return;let payload=null;try{payload=JSON.parse(node.textContent);}catch(err){console.error('Failed to parse interactive heatmap payload',err);return;}if(!payload||!payload.layers||!payload.layers.length)return;
const sel=document.getElementById('heatmap-layer-select'),modeSel=document.getElementById('heatmap-mode-select'),legendBar=document.getElementById('heatmap-legend-bar'),canvas=document.getElementById('heatmap-canvas'),overlay=document.getElementById('roi-overlay'),tip=document.getElementById('heatmap-tooltip'),tbody=document.getElementById('roi-table-body'),empty=document.getElementById('roi-empty-state'),clearCurrent=document.getElementById('clear-current-rois'),clearAll=document.getElementById('clear-all-rois'),active=document.getElementById('active-layer-name'),legendMin=document.getElementById('legend-min'),legendMax=document.getElementById('legend-max'),roiToggle=document.getElementById('roi-apply-all-layers');
const state={rois:[],dragStart:null,dragCurrent:null,dragLayerIndex:null,nextRoiId:1,currentLayerIndex:payload.layers[0].index,currentMode:modeSel?modeSel.value:'temperature',applyToAllLayers:roiToggle?roiToggle.checked:true};const ctx=canvas.getContext('2d'),octx=overlay.getContext('2d');
function getLayer(idx){return payload.layers.find(layer=>layer.index===idx)||payload.layers[0];}function currentLayer(){return getLayer(state.currentLayerIndex);}function layerPosition(layer){const pos=payload.layers.indexOf(layer);return pos>=0?pos:0;}function setSizes(layer){canvas.width=layer.cols;canvas.height=layer.rows;overlay.width=layer.cols;overlay.height=layer.rows;}
function normalizeGrid(raw,rows,cols){if(!raw)return null;if(Array.isArray(raw[0])){const flat=new Array(rows*cols);let k=0;for(let r=0;r<raw.length;r++){const rowArr=raw[r];for(let c0=0;c0<rowArr.length;c0++)flat[k++]=rowArr[c0];}return flat;}return raw;}
function modeMeta(){if(state.currentMode==='current_density'&&payload.current_density_layers&&payload.current_density_layers.length){const p99=Number(payload.current_density_p99||0),mx=Number(payload.current_density_max||0);return{key:'current_density_layers',label:'Current Density',unit:'A/mm\\u00b2',vmin:0,vmax:p99>0?p99:(mx>0?mx:1),maxVal:mx,stops:PLASMA_STOPS,grad:'linear-gradient(90deg,#0d0887 0%,#6a00a8 20%,#b12a90 40%,#e16462 60%,#fca636 80%,#f0f921 100%)',maskZero:true,decimals:2};}if(state.currentMode==='joule_loss'&&payload.joule_loss_layers&&payload.joule_loss_layers.length){const p99=Number(payload.joule_loss_p99||0),mx=Number(payload.joule_loss_max||0);return{key:'joule_loss_layers',label:'Joule Loss',unit:'mW/mm\\u00b2',vmin:0,vmax:p99>0?p99:(mx>0?mx:1),maxVal:mx,stops:INFERNO_STOPS,grad:'linear-gradient(90deg,#0b0c32 0%,#420a68 18%,#781c6d 36%,#bb3754 56%,#ec6824 76%,#f6d645 100%)',maskZero:true,decimals:3};}return{key:null,label:'Temp',unit:'C',vmin:payload.vmin_c,vmax:payload.vmax_c,maxVal:payload.vmax_c,stops:INFERNO_STOPS,grad:'linear-gradient(90deg,#0b0c32 0%,#420a68 18%,#781c6d 36%,#bb3754 56%,#ec6824 76%,#f6d645 100%)',maskZero:false,decimals:2};}
function activeLayerData(layer){const meta=modeMeta();if(!meta.key)return layer.data;const list=payload[meta.key],pos=layerPosition(layer);if(!list||pos>=list.length)return layer.data;return normalizeGrid(list[pos],layer.rows,layer.cols)||layer.data;}
function cellValue(layer,row,col){const arr=activeLayerData(layer);return arr[row*layer.cols+col];}function tempValue(layer,row,col){return layer.data[row*layer.cols+col];}
function buildOptions(){sel.innerHTML='';payload.layers.forEach(layer=>{const opt=document.createElement('option');opt.value=String(layer.index);opt.textContent=layer.name;if(layer.index===state.currentLayerIndex)opt.selected=true;sel.appendChild(opt);});}
function drawHeatmap(){const layer=currentLayer(),meta=modeMeta(),arr=activeLayerData(layer);setSizes(layer);const img=ctx.createImageData(layer.cols,layer.rows);for(let i=0;i<arr.length;i++){const rgba=colorWith(arr[i],meta.vmin,meta.vmax,meta.stops,meta.maskZero),off=i*4;img.data[off]=rgba.r;img.data[off+1]=rgba.g;img.data[off+2]=rgba.b;img.data[off+3]=rgba.a;}ctx.putImageData(img,0,0);active.textContent=layer.name;if(legendBar)legendBar.style.background=meta.grad;const ld=meta.key?meta.decimals:1;legendMin.textContent=fmt(meta.vmin,ld)+' '+meta.unit;legendMax.textContent=meta.maskZero&&meta.maxVal>meta.vmax*1.05?fmt(meta.vmax,ld)+' '+meta.unit+' (P99; peak '+fmt(meta.maxVal,ld)+')':fmt(meta.vmax,ld)+' '+meta.unit;drawOverlay();}
function canvasCell(evt){const layer=currentLayer(),r=canvas.getBoundingClientRect();if(!r.width||!r.height)return null;const x=c(evt.clientX-r.left,0,r.width-.0001),y=c(evt.clientY-r.top,0,r.height-.0001);return{col:c(Math.floor(x/r.width*layer.cols),0,layer.cols-1),row:c(Math.floor(y/r.height*layer.rows),0,layer.rows-1)};}
function showTip(evt,cell){const layer=currentLayer();if(!cell){tip.style.display='none';return;}const meta=modeMeta(),value=cellValue(layer,cell.row,cell.col),tVal=tempValue(layer,cell.row,cell.col),xMm=payload.x_min_mm+(cell.col+0.5)*payload.res_mm,yMm=payload.y_min_mm+(cell.row+0.5)*payload.res_mm;const metricLine=meta.key?esc(meta.label)+': '+fmt(value,meta.decimals)+' '+esc(meta.unit)+'<br>Temp: '+fmt(tVal,2)+' C':'Temp: '+fmt(value,2)+' C';tip.innerHTML='<strong>'+esc(layer.name)+'</strong><br>'+metricLine+'<br>Row/Col: '+cell.row+' / '+cell.col+'<br>X/Y: '+fmt(xMm,3)+' / '+fmt(yMm,3)+' mm';tip.style.left=(evt.clientX+16)+'px';tip.style.top=(evt.clientY+16)+'px';tip.style.display='block';}
function drawRect(r,stroke,fill,dashed){const w=r.col1-r.col0+1,h=r.row1-r.row0+1;octx.save();octx.strokeStyle=stroke;octx.fillStyle=fill;octx.lineWidth=1.25;octx.setLineDash(dashed?[3,2]:[]);octx.fillRect(r.col0,r.row0,w,h);octx.strokeRect(r.col0+.5,r.row0+.5,Math.max(w-1,1),Math.max(h-1,1));octx.restore();}
function roiMatchesLayer(roi,layerIndex){return roi.mode==='all_layers'||roi.layerIndex===layerIndex;}
function drawOverlay(){const layer=currentLayer();octx.clearRect(0,0,overlay.width,overlay.height);state.rois.forEach(roi=>{if(!roiMatchesLayer(roi,layer.index))return;drawRect(roi,'rgba(12,92,152,.95)','rgba(31,95,139,.18)',false);});if(state.dragStart&&state.dragCurrent&&state.dragLayerIndex===layer.index){const draft=rect(state.dragStart,state.dragCurrent,layer);if(draft)drawRect(draft,'rgba(155,44,44,.95)','rgba(155,44,44,.16)',true);}}
function stats(layer,roi){let min=Infinity,max=-Infinity,sum=0,count=0;for(let row=roi.row0;row<=roi.row1;row++){for(let col=roi.col0;col<=roi.col1;col++){const value=cellValue(layer,row,col);if(value===null||value===undefined||!isFinite(value))continue;min=Math.min(min,value);max=Math.max(max,value);sum+=value;count++;}}return{min:count?min:null,max:count?max:null,avg:count?sum/count:null,cells:count};}
function renderTable(){const meta=modeMeta();tbody.innerHTML='';if(!state.rois.length){empty.style.display='block';return;}empty.style.display='none';state.rois.forEach((roi,index)=>{const layers=roi.mode==='all_layers'?payload.layers:[getLayer(roi.layerIndex)];layers.forEach((layer,layerPos)=>{const s=stats(layer,roi),row=document.createElement('tr');if(layerPos===0)row.classList.add('roi-table__group-start');row.innerHTML='<td>ROI '+(index+1)+(roi.mode==='all_layers'?' (all layers)':'')+'</td><td>'+esc(layer.name)+'</td><td>'+roi.col0+', '+roi.row0+'</td><td>'+roi.col1+', '+roi.row1+'</td><td>'+(roi.col1-roi.col0+1)+' x '+(roi.row1-roi.row0+1)+'</td><td>'+s.cells+'</td><td>'+fmt(s.min,meta.decimals)+' '+esc(meta.unit)+'</td><td>'+fmt(s.max,meta.decimals)+' '+esc(meta.unit)+'</td><td>'+fmt(s.avg,meta.decimals)+' '+esc(meta.unit)+'</td><td class=\"roi-action-col print-hide-col\"><button class=\"delete-btn\" data-roi-id=\"'+roi.id+'\">Delete</button></td>';tbody.appendChild(row);});});}
function finishDrag(){if(!state.dragStart||!state.dragCurrent){state.dragStart=null;state.dragCurrent=null;state.dragLayerIndex=null;drawOverlay();return;}const layer=getLayer(state.dragLayerIndex),r=rect(state.dragStart,state.dragCurrent,layer);if(r){r.id=state.nextRoiId++;r.mode=state.applyToAllLayers?'all_layers':'single_layer';r.layerIndex=state.applyToAllLayers?null:layer.index;state.rois.push(r);renderTable();}state.dragStart=null;state.dragCurrent=null;state.dragLayerIndex=null;drawOverlay();}
sel.addEventListener('change',()=>{state.currentLayerIndex=parseInt(sel.value,10);drawHeatmap();});if(modeSel){modeSel.addEventListener('change',()=>{state.currentMode=modeSel.value;drawHeatmap();renderTable();});}if(roiToggle){roiToggle.addEventListener('change',()=>{state.applyToAllLayers=roiToggle.checked;});}canvas.addEventListener('mousedown',evt=>{const cell=canvasCell(evt);state.dragStart=cell;state.dragCurrent=cell;state.dragLayerIndex=state.currentLayerIndex;drawOverlay();});canvas.addEventListener('mousemove',evt=>{const cell=canvasCell(evt);showTip(evt,cell);if(!state.dragStart)return;state.dragCurrent=cell;drawOverlay();});canvas.addEventListener('mouseleave',()=>{tip.style.display='none';});window.addEventListener('mouseup',()=>{if(state.dragStart)finishDrag();});tbody.addEventListener('click',evt=>{if(!evt.target.classList.contains('delete-btn'))return;const roiId=parseInt(evt.target.getAttribute('data-roi-id'),10);state.rois=state.rois.filter(roi=>roi.id!==roiId);renderTable();drawOverlay();});clearCurrent.addEventListener('click',()=>{state.rois=state.rois.filter(roi=>roi.mode==='all_layers'||roi.layerIndex!==state.currentLayerIndex);renderTable();drawOverlay();});clearAll.addEventListener('click',()=>{state.rois=[];renderTable();drawOverlay();});buildOptions();drawHeatmap();renderTable();});})();
</script>
"""


def _fmt(val, suffix=""):
    """Format a value for display in the report."""
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.4f}{suffix}"
    return f"{val}{suffix}"


def _esc(text):
    """HTML-escape a text value."""
    return html.escape(text if text is not None else "")


def _json_for_script(data):
    """Serialize JSON for safe embedding in a script tag."""
    return (
        json.dumps(data, separators=(",", ":"), ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _table_html(headers, rows, empty_text="n/a", table_class=""):
    """Render a simple HTML table."""
    class_attr = f" class='{_esc(table_class)}'" if table_class else ""
    thead = "".join(f"<th>{_esc(str(header))}</th>" for header in headers)
    if rows:
        body = "\n".join(
            "<tr>" + "".join(f"<td>{_esc(str(cell))}</td>" for cell in row) + "</tr>"
            for row in rows
        )
    else:
        body = f"<tr><td colspan='{len(headers)}'>{_esc(empty_text)}</td></tr>"
    return (
        f"<div class='table-wrap'><table{class_attr}>"
        f"<thead><tr>{thead}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def _mapping_table_html(mapping, empty_text="n/a", key_label="Key", value_label="Value"):
    """Render a mapping as a two-column HTML table."""
    rows = [(str(key), _fmt(value)) for key, value in mapping.items()]
    return _table_html([key_label, value_label], rows, empty_text=empty_text)


def _details_block(title, body_html, open_by_default=False):
    """Render a collapsible details block."""
    open_attr = " open" if open_by_default else ""
    return (
        f"<details{open_attr}>"
        f"<summary>{_esc(title)}</summary>"
        f"<div class='details-body'>{body_html}</div>"
        f"</details>"
    )


def _build_snapshot_items(out_dir, snapshot_files):
    """Normalize snapshot metadata."""
    snapshot_items = []
    if snapshot_files is not None:
        for item in snapshot_files:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                t_val, fname = item
            else:
                fname = os.path.basename(str(item))
                match = re.search(r"_t([0-9.]+)", fname)
                t_val = float(match.group(1)) if match else None
            snapshot_items.append((t_val, os.path.basename(fname)))
    else:
        try:
            import glob
            for path in glob.glob(os.path.join(out_dir, "snap_*.png")):
                fname = os.path.basename(path)
                match = re.search(r"_t([0-9.]+)", fname)
                t_val = float(match.group(1)) if match else None
                snapshot_items.append((t_val, fname))
        except Exception:
            snapshot_items = []
    snapshot_items.sort(key=lambda item: (item[0] if item[0] is not None else 1e9, item[1]))
    return snapshot_items


def _build_summary_metrics(settings, interactive_heatmap, k_norm_info, snapshot_debug):
    """Build top-level summary metrics."""
    layers = (interactive_heatmap or {}).get("layers", [])
    top_layer = layers[0] if layers else None
    bottom_layer = layers[-1] if layers else None
    layer_max_values = [layer.get("max_c") for layer in layers if layer.get("max_c") is not None]
    overall_peak = max(layer_max_values) if layer_max_values else None
    grid_label = "n/a"
    if layers:
        grid_rows = (interactive_heatmap or {}).get("original_rows", layers[0].get("rows", 0))
        grid_cols = (interactive_heatmap or {}).get("original_cols", layers[0].get("cols", 0))
        grid_label = f"{grid_rows} x {grid_cols}"
    actual_res = (k_norm_info or {}).get("grid_res_mm")
    if actual_res is None:
        actual_res = (interactive_heatmap or {}).get("original_res_mm")
    if actual_res is None:
        actual_res = (interactive_heatmap or {}).get("res_mm")
    requested_res = (k_norm_info or {}).get("grid_requested_res_mm", settings.get("res"))
    res_detail = grid_label
    detail_level = str((k_norm_info or {}).get("grid_detail_level", "") or "")
    node_budget = (k_norm_info or {}).get("grid_node_budget")
    if detail_level and detail_level != "legacy":
        detail_label = detail_level.replace("_", " ").title()
        limit_mode = f"{detail_label} compute budget"
        if node_budget is not None:
            limit_mode += f" ({int(node_budget):,} nodes)"
    else:
        limit_mode = (
            "expert grid limits enabled"
            if (k_norm_info or {}).get("grid_expert_limits")
            else "default grid limits"
        )
    max_cells = (k_norm_info or {}).get("grid_max_cells")
    target_cells = (k_norm_info or {}).get("grid_target_cells")
    if actual_res is not None and requested_res is not None:
        try:
            if abs(float(actual_res) - float(requested_res)) > 1e-9:
                limit_detail = ""
                if not detail_level and max_cells is not None and target_cells is not None:
                    limit_detail = f"; limit: {int(max_cells)} -> {int(target_cells)} cells"
                res_detail = (
                    f"requested: {float(requested_res):.3f} mm; "
                    f"auto-coarsened to {float(actual_res):.3f} mm; "
                    f"grid: {grid_label}{limit_detail}; {limit_mode}"
                )
            else:
                res_detail = f"{grid_label}; {limit_mode}"
        except Exception:
            pass
    area_fraction = (k_norm_info or {}).get("area_fraction")
    if area_fraction is not None:
        try:
            res_detail += f"; simulation area: {float(area_fraction) * 100.0:.0f}% of board"
        except Exception:
            pass
    uniform_nodes = (k_norm_info or {}).get("equivalent_uniform_nodes") or (k_norm_info or {}).get("N")
    mesh_value = "Uniform"
    mesh_detail = f"{int(uniform_nodes):,} nodes" if uniform_nodes is not None else None
    metrics = [
        ("Duration", f"{float(settings.get('time', 0.0)):.2f} s" if "time" in settings else "n/a", None),
        ("Ambient", f"{float(settings.get('amb', 0.0)):.2f} C" if "amb" in settings else "n/a", None),
        ("Resolution", f"{float(actual_res):.3f} mm" if actual_res is not None else "n/a", res_detail),
        ("Visible Layers", str(len(layers)), ", ".join(layer.get("name", "") for layer in layers) if layers else None),
        ("Top Peak", f"{float(top_layer.get('max_c')):.2f} C" if top_layer and top_layer.get("max_c") is not None else "n/a", top_layer.get("name") if top_layer else None),
        ("Bottom Peak", f"{float(bottom_layer.get('max_c')):.2f} C" if bottom_layer and bottom_layer.get("max_c") is not None else "n/a", bottom_layer.get("name") if bottom_layer else None),
        ("Overall Peak", f"{float(overall_peak):.2f} C" if overall_peak is not None else "n/a", None),
        ("Solver", str((k_norm_info or {}).get("backend", "n/a")), f"steps: {(k_norm_info or {}).get('steps_total', 'n/a')}"),
        ("Mesh", mesh_value, mesh_detail),
        ("Input Power", f"{float((k_norm_info or {}).get('pin_w')):.3f} W" if (k_norm_info or {}).get("pin_w") is not None else "n/a", None),
        ("Final Cooling", f"{float((k_norm_info or {}).get('pout_final_w')):.3f} W" if (k_norm_info or {}).get("pout_final_w") is not None else "n/a", None),
        ("Snapshots", "enabled" if settings.get("snapshots") else "disabled", f"target: {settings.get('snap_count', 0)}"),
        ("Output Folder", os.path.basename(str((snapshot_debug or {}).get("run_dir", ""))) or "n/a", None),
    ]
    if (k_norm_info or {}).get("heatsink_enabled") and (k_norm_info or {}).get("heatsink_temp_c") is not None:
        t_hs = k_norm_info.get("heatsink_temp_c")
        rise = k_norm_info.get("heatsink_temp_rise_c")
        if rise is None and "amb" in settings:
            try:
                rise = float(t_hs) - float(settings.get("amb"))
            except Exception:
                rise = None
        tau = k_norm_info.get("heatsink_tau_s")
        detail_parts = []
        if rise is not None:
            detail_parts.append(f"+{_fmt_num(rise, 1, ' K')}")
        if tau is not None:
            try:
                tau_val = float(tau)
                detail_parts.append("instantaneous" if tau_val <= 0.0 else f"tau {_fmt_num(tau_val, 1, ' s')}")
            except Exception:
                pass
        metrics.append((
            "Heatsink Temp",
            _fmt_num(t_hs, 2, " C"),
            " · ".join(detail_parts) if detail_parts else None,
        ))

        p_hs = k_norm_info.get("heatsink_power_w")
        p_air = k_norm_info.get("pcb_convection_power_w")
        frac = k_norm_info.get("heatsink_power_fraction")
        if frac is None and p_hs is not None and p_air is not None:
            try:
                total_p = float(p_hs) + float(p_air)
                frac = float(p_hs) / total_p if total_p > 1e-12 else 0.0
            except Exception:
                frac = None
        if frac is not None:
            hs_pct = float(frac) * 100.0
            air_pct = max(0.0, 100.0 - hs_pct)
            split_value = f"{_fmt_num(p_hs, 2, ' W')} ({hs_pct:.1f}%)"
            split_detail = f"PCB air: {_fmt_num(p_air, 2, ' W')} ({air_pct:.1f}%)" if p_air is not None else None
        else:
            split_value = _fmt_num(p_hs, 2, " W")
            split_detail = f"PCB air: {_fmt_num(p_air, 2, ' W')}" if p_air is not None else None
        metrics.append(("Heat Removal Split", split_value, split_detail))

    featured_labels = {"Overall Peak", "Input Power", "Resolution", "Solver", "Mesh", "Heatsink Temp"}
    cards = []
    for label, value, detail in metrics:
        detail_html = f"<p class='metric-detail'>{_esc(detail)}</p>" if detail else ""
        card_class = "metric-card metric-card--featured" if label in featured_labels else "metric-card"
        cards.append(
            f"<article class='{card_class}'>"
            f"<p class='metric-label'>{_esc(label)}</p>"
            f"<p class='metric-value'>{_esc(value)}</p>"
            f"{detail_html}"
            "</article>"
        )
    return "<div class='summary-grid'>" + "".join(cards) + "</div>"


def _build_image_card(title, path, empty_message):
    """Render an image card for a static result image."""
    if path:
        src = _esc(os.path.basename(path))
        content = (
            f"<a class='image-link' href='{src}' target='_blank' rel='noopener'>"
            f"<img src='{src}' alt='{_esc(title)}'>"
            "</a>"
            "<div class='image-actions'>"
            f"<a href='{src}' target='_blank' rel='noopener'>Open full-size image</a>"
            "</div>"
        )
    else:
        content = f"<div class='empty-state'>{_esc(empty_message)}</div>"
    if title == "Geometry Preview":
        caption = "Inspect the mapped board geometry used for the simulation."
    elif title == "Joule Loss Map":
        caption = "Static per-layer map of current-induced copper losses."
    elif title == "Current Density Map":
        caption = "Static per-layer map of DC current density (A/mm^2) with peak-preserving pooling."
    else:
        caption = "Static export of the final multilayer temperature field."
    return (
        "<article class='image-card'>"
        f"<h3>{_esc(title)}</h3>"
        f"<p class='image-caption'>{_esc(caption)}</p>"
        f"{content}"
        "</article>"
    )


def _build_interactive_viewer(interactive_heatmap):
    """Render the interactive heatmap viewer block."""
    if not interactive_heatmap or not interactive_heatmap.get("layers"):
        return "<div class='empty-state'>Interactive heatmap data is not available for this run.</div>"
    payload_json = _json_for_script(interactive_heatmap)
    has_j = bool(interactive_heatmap.get("current_density_layers"))
    has_q = bool(interactive_heatmap.get("joule_loss_layers"))
    mode_select_html = ""
    if has_j or has_q:
        mode_options = ["<option value='temperature' selected>Temperature (°C)</option>"]
        if has_j:
            mode_options.append("<option value='current_density'>Current Density (A/mm²)</option>")
        if has_q:
            mode_options.append("<option value='joule_loss'>Joule Loss (mW/mm²)</option>")
        mode_select_html = (
            "<label for='heatmap-mode-select'>Display</label>"
            f"<select id='heatmap-mode-select' aria-label='Active display mode'>{''.join(mode_options)}</select>"
        )
    downsample_note_html = ""
    if interactive_heatmap.get("downsampled"):
        first_layer = interactive_heatmap["layers"][0]
        stride = int(interactive_heatmap.get("downsample_stride", 1) or 1)
        disp_rows = int(first_layer.get("rows", 0))
        disp_cols = int(first_layer.get("cols", 0))
        orig_rows = int(interactive_heatmap.get("original_rows", disp_rows))
        orig_cols = int(interactive_heatmap.get("original_cols", disp_cols))
        note_text = (
            f"Interactive preview downsampled {stride}x "
            f"({disp_rows}x{disp_cols} from {orig_rows}x{orig_cols}, "
            "hotspot-preserving peak pooling) for browser responsiveness."
        )
        downsample_note_html = f"<p class='viewer-help viewer-downsample-note'>{_esc(note_text)}</p>"
    return (
        "<div class='viewer-shell'>"
        "<div class='viewer-panel interactive-heatmap-panel'>"
        "<div class='viewer-controls'>"
        "<label for='heatmap-layer-select'>Layer</label>"
        "<select id='heatmap-layer-select' aria-label='Active heatmap layer'></select>"
        f"{mode_select_html}"
        "<label class='viewer-toggle' for='roi-apply-all-layers'>"
        "<input id='roi-apply-all-layers' type='checkbox' checked>"
        "<span>Apply ROI to all layers</span>"
        "</label>"
        "<button id='clear-current-rois' type='button'>Clear current layer</button>"
        "<button id='clear-all-rois' type='button'>Clear all</button>"
        "</div>"
        "<p class='viewer-help'>Hover to inspect cell values. Drag to create ROI rectangles. With the checkbox enabled, the same ROI is evaluated on every visible layer.</p>"
        f"{downsample_note_html}"
        "<div class='legend-row'><div id='heatmap-legend-bar' class='legend-bar' aria-hidden='true'></div>"
        "<div class='legend-labels'><span id='legend-min'>n/a</span><span id='legend-max'>n/a</span></div></div>"
        "<div class='viewer-canvas-wrap'><canvas id='heatmap-canvas'></canvas><canvas id='roi-overlay'></canvas></div>"
        "<p class='small'>Active layer: <strong id='active-layer-name'>n/a</strong></p>"
        "</div>"
        "<div class='viewer-panel roi-summary-panel'>"
        "<h3 class='section-title'>ROI Statistics</h3>"
        "<p class='roi-table-caption'>Global ROIs render one statistics row per visible layer. Current-layer clear leaves synced ROIs untouched.</p>"
        "<p class='print-only small'>Interactive canvas omitted in PDF. The table below captures the ROI rows present at print time.</p>"
        "<div id='roi-empty-state' class='empty-state'>No ROI selected yet.</div>"
        "<div class='roi-table-wrap'><table id='roi-table'><thead><tr>"
        "<th>ROI</th><th>Layer</th><th>Start</th><th>End</th><th>Size</th><th>Cells</th>"
        "<th>Min</th><th>Max</th><th>Avg</th><th class='print-hide-col'>Action</th>"
        "</tr></thead><tbody id='roi-table-body'></tbody></table></div>"
        "</div></div>"
        "<div id='heatmap-tooltip' class='viewer-tooltip'></div>"
        f"<script id='interactive-heatmap-data' type='application/json'>{payload_json}</script>"
    )


try:
    from .thermal_solver import resolve_heatsink_cp as _resolve_heatsink_cp
except ImportError:
    _HEATSINK_MATERIAL_CP = {
        "aluminium": 897.0,
        "copper": 385.0,
        "steel": 490.0,
        "magnesium": 1020.0,
    }

    def _resolve_heatsink_cp(settings):
        """Resolve specific heat capacity (J/(kg*K)) for the heatsink material."""
        mat = str((settings or {}).get("heatsink_material", "aluminium") or "aluminium").strip().lower()
        if mat == "custom":
            val = (settings or {}).get("heatsink_cp_j_kgk", 897.0)
            return max(0.0, float(897.0 if val is None else val))
        return float(_HEATSINK_MATERIAL_CP.get(mat, _HEATSINK_MATERIAL_CP["aluminium"]))


def _build_solver_physics_rows(settings, k_norm_info):
    """Build resolved convection and via-barrel parameter rows for report tables."""
    settings = settings or {}
    k_norm_info = k_norm_info or {}

    raw_top = k_norm_info.get("h_top")
    if raw_top is None:
        raw_top = settings.get("h_conv", 10.0)
    h_top = max(0.0, float(10.0 if raw_top is None else raw_top))

    raw_bot = k_norm_info.get("h_air_bottom")
    if raw_bot is None:
        raw_bot = settings.get("h_conv_bottom")
    h_bottom = h_top if raw_bot is None else max(0.0, float(raw_bot))

    raw_fill = k_norm_info.get("via_fill", settings.get("via_fill", "plated"))
    fill_norm = str(raw_fill or "plated").strip().lower().replace("-", "_")
    is_copper = fill_norm in {"copper", "copper_filled"}
    fill_label = "Copper-filled" if is_copper else "Plated (standard)"

    raw_plating = k_norm_info.get("via_plating_um", settings.get("via_plating_um", 25.0))
    via_plating_um = 25.0 if raw_plating is None else float(raw_plating)
    plating_label = (
        f"{_fmt_num(via_plating_um, 1, ' um')} (unused; copper-filled)"
        if is_copper
        else _fmt_num(via_plating_um, 1, " um")
    )

    return [
        ("Convection Top", _fmt_num(h_top, 1, " W/(m^2*K)")),
        ("Convection Bottom", _fmt_num(h_bottom, 1, " W/(m^2*K)")),
        ("Via Fill", fill_label),
        ("Via Plating", plating_label),
    ]


def _build_thermal_pad_section(settings, k_norm_info):
    """Render Thermal Pad settings and dynamic heatsink details when relevant."""
    settings = settings or {}
    k_norm_info = k_norm_info or {}
    inactive_reason = k_norm_info.get("heatsink_inactive_reason")
    heatsink_enabled = bool(k_norm_info.get("heatsink_enabled"))
    if not settings.get("use_heatsink") and not heatsink_enabled and not inactive_reason:
        return ""

    raw_mode = k_norm_info.get("heatsink_mode") or settings.get("pad_sink_mode") or "fixed"
    mode = str(raw_mode).strip().lower()
    contact_factor = settings.get("pad_contact_factor", k_norm_info.get("pad_contact_factor", 0.2))
    rows = []

    if mode == "heatsink" or heatsink_enabled:
        rows.append(("Thermal Pad Mode", "Dynamic heatsink (0D)"))
        rth = k_norm_info.get("heatsink_rth_kw", settings.get("heatsink_rth_kw"))
        mat_raw = str(settings.get("heatsink_material", "aluminium") or "aluminium").strip().lower()
        cp_val = _resolve_heatsink_cp(settings)
        mass_g = settings.get("heatsink_mass_g")
        c_hs = k_norm_info.get("heatsink_capacity_j_k")
        if c_hs is None and mass_g is not None and cp_val is not None:
            try:
                c_hs = max(0.0, float(mass_g)) * 1e-3 * max(0.0, float(cp_val))
            except Exception:
                c_hs = None
        tau_s = k_norm_info.get("heatsink_tau_s")
        if tau_s is None and c_hs is not None and rth is not None:
            try:
                tau_s = max(0.0, float(c_hs)) * max(0.0, float(rth))
            except Exception:
                tau_s = None

        mat_label = mat_raw.title()
        if cp_val is not None:
            mat_label = f"{mat_label} (c_p = {_fmt_num(cp_val, 1, ' J/kg·K')})"
        rows.append(("Heatsink R_th", _fmt_num(rth, 2, " K/W")))
        rows.append(("Heatsink Material", mat_label))
        rows.append(("Heatsink Mass", _fmt_num(mass_g, 1, " g")))
        rows.append(("Heatsink Capacity (C_hs)", _fmt_num(c_hs, 2, " J/K")))
        if tau_s is not None:
            try:
                tau_num = float(tau_s)
                tau_label = f"{_fmt_num(tau_num, 1, ' s')} (instantaneous)" if tau_num <= 0.0 else _fmt_num(tau_num, 1, " s")
            except Exception:
                tau_label = _fmt(tau_s, " s")
        else:
            tau_label = "n/a"
        rows.append(("Heatsink Time Constant (tau)", tau_label))
        rows.append(("Contact Factor", _fmt_num(contact_factor, 2)))
    else:
        rows.append(("Thermal Pad Mode", "Fixed temperature"))
        use_amb = bool(settings.get("pad_sink_temp_use_ambient", True))
        if use_amb or settings.get("pad_sink_temp_c") is None:
            sink_label = f"{_fmt_num(settings.get('amb'), 2, ' C')} (ambient)" if "amb" in settings else "Ambient"
        else:
            sink_label = _fmt_num(settings.get("pad_sink_temp_c"), 2, " C")
        rows.append(("Sink Temperature", sink_label))
        rows.append(("Contact Factor", _fmt_num(contact_factor, 2)))

    if inactive_reason:
        rows.append(("Thermal Pad Status", str(inactive_reason)))

    return (
        "<div class='spacer-sm'></div>"
        "<h3 class='section-title'>Thermal Pad</h3>"
        f"{_table_html(['Parameter', 'Value'], rows)}"
    )


def _build_snapshot_stats_table(snapshot_debug):
    """Render Snapshot Statistics table when snapshot stats are recorded."""
    stats = (snapshot_debug or {}).get("stats") or []
    if not isinstance(stats, list) or not stats:
        return ""
    has_heatsink = any(
        isinstance(entry, dict) and entry.get("heatsink_temp_c") is not None
        for entry in stats
    )
    headers = ["Time", "Top Max", "Bottom Max"]
    if has_heatsink:
        headers.append("Heatsink Temp")
    headers.extend(["P_in", "P_out", "Energy", "Rel Error"])

    rows = []
    for entry in stats:
        if not isinstance(entry, dict):
            continue
        row = [
            _fmt_num(entry.get("t"), 2, " s"),
            _fmt_num(entry.get("max_top"), 2, " C"),
            _fmt_num(entry.get("max_bottom"), 2, " C"),
        ]
        if has_heatsink:
            row.append(_fmt_num(entry.get("heatsink_temp_c"), 2, " C"))
        row.extend([
            _fmt_num(entry.get("pin"), 3, " W"),
            _fmt_num(entry.get("pout"), 3, " W"),
            _fmt_num(entry.get("energy"), 3, " J"),
            _fmt_compact(entry.get("eps_rel")),
        ])
        rows.append(row)
    if not rows:
        return ""
    return (
        "<div class='spacer-sm'></div>"
        "<h3 class='section-title'>Snapshot Statistics</h3>"
        f"{_table_html(headers, rows)}"
    )


def _format_snapshot_time(t_val):
    """Format snapshot timestamp cleanly without collapsing sub-second runs."""
    val = float(t_val)
    if abs(val) < 1.0 and val != 0.0:
        return f"t = {val:.3g} s"
    if abs(val - round(val, 1)) < 1e-6:
        return f"t = {val:.1f} s"
    return f"t = {val:.3g} s" if abs(val) < 10.0 else f"t = {val:.4g} s"


def _build_snapshot_gallery(snapshot_items):
    """Render snapshot gallery HTML."""
    if not snapshot_items:
        return "<div class='empty-state'>No snapshots captured.</div>"
    cards = []
    for t_val, fname in snapshot_items:
        label = _format_snapshot_time(t_val) if t_val is not None else fname
        cards.append(
            "<figure class='snapshot-card'>"
            f"<a class='image-link' href='{_esc(fname)}' target='_blank' rel='noopener'>"
            f"<img src='{_esc(fname)}' alt='{_esc(label)}'>"
            "</a>"
            f"<figcaption>{_esc(label)}</figcaption>"
            f"<div class='image-actions'><a class='snapshot-link' href='{_esc(fname)}' target='_blank' rel='noopener'>Open snapshot</a></div>"
            "</figure>"
        )
    return "<div class='snapshot-grid'>" + "".join(cards) + "</div>"


def _fmt_num(value, digits=4, suffix=""):
    """Format a numeric value with explicit precision."""
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except Exception:
        return _fmt(value, suffix)


def _fmt_compact(value, suffix=""):
    """Format very small and very large numbers compactly."""
    if value is None:
        return "n/a"
    try:
        val = float(value)
    except Exception:
        return _fmt(value, suffix)
    if val == 0.0:
        return f"0{suffix}"
    if abs(val) < 1e-3 or abs(val) >= 1e4:
        return f"{val:.4e}{suffix}"
    return f"{val:.4f}{suffix}"


def _build_cards(rows):
    """Render compact metric cards."""
    cards = []
    for label, value, detail in rows:
        detail_html = f"<p class='metric-detail'>{_esc(detail)}</p>" if detail else ""
        cards.append(
            "<article class='metric-card metric-card--featured'>"
            f"<p class='metric-label'>{_esc(label)}</p>"
            f"<p class='metric-value'>{_esc(value)}</p>"
            f"{detail_html}</article>"
        )
    return "<div class='summary-grid'>" + "".join(cards) + "</div>"


def _current_path_warnings(electrical_summary, k_norm_info):
    """Collect prominent current-path report warnings."""
    warnings = list((electrical_summary or {}).get("warnings", []) or [])
    if (k_norm_info or {}).get("grid_auto_coarsened"):
        warnings.append(
            "Grid resolution was auto-coarsened from "
            f"{_fmt_num((k_norm_info or {}).get('grid_requested_res_mm'), 3, ' mm')} to "
            f"{_fmt_num((k_norm_info or {}).get('grid_res_mm'), 3, ' mm')}."
        )
    for net in (electrical_summary or {}).get("nets", []) or []:
        net_name = net.get("net", net.get("net_name", "n/a"))
        try:
            if int(net.get("connected_component_count", 0)) > 1:
                warnings.append(f"Net {net_name} has {net.get('connected_component_count')} mapped copper islands.")
        except Exception:
            pass
        terminals = net.get("terminal_diagnostics", []) or []
        sources = [t for t in terminals if float(t.get("current_a", 0.0) or 0.0) > 0.0]
        sinks = [t for t in terminals if float(t.get("current_a", 0.0) or 0.0) < 0.0]
        if terminals and (len(sources) != 1 or len(sinks) != 1):
            warnings.append(f"Net {net_name}: multiple terminals configured; single pad-to-pad resistance is not shown.")
        for term in terminals:
            if int(term.get("cell_count", 0) or 0) <= 0:
                warnings.append(f"{term.get('name', 'Terminal')}: no mapped copper cells under terminal.")
    unique = []
    seen = set()
    for item in warnings:
        text = str(item)
        if text not in seen:
            unique.append(text)
            seen.add(text)
    return unique


def _build_warning_block(warnings):
    """Render a warning block."""
    if not warnings:
        return "<div class='empty-state'>No current path diagnostics warnings.</div>"
    items = "".join(f"<li>{_esc(str(item))}</li>" for item in warnings)
    return f"<div class='warning-list'><strong>Warnings</strong><ul>{items}</ul></div>"


def _build_pad_rth_section(pad_power, pad_rth_metrics=None):
    """Render Heat Source Pad Thermal Resistance table or fallback Power per Pad table."""
    if not pad_rth_metrics:
        pad_rows = [(str(name), _fmt(power, " W")) for name, power in pad_power]
        return (
            "<h3 class='section-title'>Power per Pad</h3>"
            f"{_table_html(['Pad', 'Power'], pad_rows, empty_text='No pad power recorded.')}"
        )

    is_transient = any(
        str(item.get("metric_kind", "")).startswith("Z_th")
        for item in pad_rth_metrics
    )
    has_to_sink = any(item.get("rth_to_sink_k_w") is not None for item in pad_rth_metrics)
    has_tim_split = any(
        item.get("rth_top_to_bottom_k_w") is not None or item.get("rth_tim_k_w") is not None
        for item in pad_rth_metrics
    )
    is_multi_source = len(pad_rth_metrics) > 1 or any(
        item.get("is_isolated") is False for item in pad_rth_metrics
    )
    has_self = is_multi_source and any(
        item.get("rth_self_k_w") is not None for item in pad_rth_metrics
    )

    rth_prefix = "Z_th" if is_transient else "R_th"
    eff_header = "Z_th(t)" if is_transient else "R_th,eff"
    peak_header = "Z_th,peak(t)" if is_transient else "R_th,peak"
    headers = ["Pad", "Power", "T_avg", "T_max", "ΔT_avg", eff_header, peak_header]
    if has_to_sink:
        headers.append("R_th,pad->sink")
    if has_tim_split:
        headers.extend([f"{rth_prefix},Top→Bot", f"{rth_prefix},TIM"])
    if has_self:
        headers.extend(["R_th,self", "Coupling ΔT"])

    rows = []
    for item in pad_rth_metrics:
        pwr_val = item.get("power_w")
        power_str = (
            _fmt_num(pwr_val, 3, " W")
            if pwr_val is not None
            else str(item.get("power_label") or "n/a")
        )
        row = [
            str(item.get("name", "")),
            power_str,
            _fmt_num(item.get("t_avg_c"), 2, " C"),
            _fmt_num(item.get("t_max_c"), 2, " C"),
            _fmt_num(item.get("delta_t_avg_c"), 2, " K"),
            _fmt_num(item.get("rth_eff_k_w"), 2, " K/W"),
            _fmt_num(item.get("rth_peak_k_w"), 2, " K/W"),
        ]
        if has_to_sink:
            row.append(_fmt_num(item.get("rth_to_sink_k_w"), 2, " K/W"))
        if has_tim_split:
            top_bot_val = item.get("rth_top_to_bottom_k_w")
            tim_val = item.get("rth_tim_k_w")
            row.append(f"{float(top_bot_val):.3f} K/W" if top_bot_val is not None else "—")
            row.append(f"{float(tim_val):.3f} K/W" if tim_val is not None else "—")
        if has_self:
            row.append(_fmt_num(item.get("rth_self_k_w"), 2, " K/W"))
            row.append(_fmt_num(item.get("coupling_delta_t_c"), 2, " K"))
        rows.append(row)

    note_text = (
        "R_th,eff = (T_avg - T_amb) / P equals exact isolated board R_th for a single heat source "
        "and reflects loaded operating R_th (including thermal crosstalk) when multiple heat sources "
        "or Joule heating are active."
    )
    if has_tim_split:
        note_text += (
            " R_th,Top→Bot = (T_pad − T_bot) / P is the through-PCB resistance under the pad "
            "(vias + FR4; 0.000 K/W for bottom pads), R_th,TIM = (T_bot − T_sink) / P is the "
            "effective bottom-to-housing TIM resistance including bottom copper spreading, and "
            "R_th,pad→sink = R_th,Top→Bot + R_th,TIM for housing-cooled pads (non-TIM pads show —)."
        )
    note = f"<p class='section-note'>{_esc(note_text)}</p>"
    return (
        "<h3 class='section-title'>Heat Source Pad Thermal Resistance</h3>"
        f"{_table_html(headers, rows, empty_text='No pad thermal resistance recorded.')}"
        f"{note}"
    )


def _build_current_path_diagnostics(
    electrical_summary,
    k_norm_info,
    joule_map_path,
    current_density_path=None,
):
    """Render current-path diagnostics for the report."""
    if not electrical_summary or not electrical_summary.get("nets"):
        warnings = list((electrical_summary or {}).get("warnings", []) or [])
        if warnings:
            return _build_warning_block(warnings)
        return "<div class='empty-state'>No current path diagnostics recorded.</div>"

    nets = electrical_summary.get("nets", []) or []
    total_loss = electrical_summary.get("total_loss_w")
    total_source = sum(float(net.get("source_current_a", 0.0) or 0.0) for net in nets)
    total_sink = sum(float(net.get("sink_current_a", 0.0) or 0.0) for net in nets)
    max_cell = max((float(net.get("max_node_power_w", 0.0) or 0.0) for net in nets), default=0.0)
    max_j = max((float(net.get("max_current_density_a_mm2", 0.0) or 0.0) for net in nets), default=0.0)
    p99_j = max((float(net.get("p99_current_density_a_mm2", 0.0) or 0.0) for net in nets), default=0.0)
    max_via_i = max((float(net.get("max_via_current_a", 0.0) or 0.0) for net in nets), default=0.0)
    first_net = nets[0] if len(nets) == 1 else {}
    actual_res = (k_norm_info or {}).get("grid_res_mm")

    card_items = [
        ("Copper Loss", _fmt_compact(total_loss, " W"), "all active nets"),
        ("R_eff", _fmt_compact(first_net.get("effective_resistance_ohm"), " ohm") if first_net else "see table", "P / I_source^2"),
        ("V_eq", _fmt_compact(first_net.get("equivalent_voltage_drop_v"), " V") if first_net else "see table", "P / I_source"),
        ("Source/Sink Current", f"{_fmt_num(total_source, 4, ' A')} / {_fmt_num(total_sink, 4, ' A')}", "sum over active nets"),
        ("Max Cell Loss", _fmt_compact(max_cell, " W"), None),
        ("Actual Resolution", _fmt_num(actual_res, 3, " mm"), "used by electrical grid"),
    ]
    et_passes = electrical_summary.get("electro_thermal_passes")
    if et_passes is not None:
        init_loss = electrical_summary.get("initial_loss_w")
        coup_loss = electrical_summary.get("coupled_loss_w")
        pass_label = f"{int(et_passes)} pass" if int(et_passes) == 1 else f"{int(et_passes)} passes"
        detail_label = (
            f"{_fmt_compact(init_loss, ' W')} -> {_fmt_compact(coup_loss, ' W')}"
            if init_loss is not None and coup_loss is not None
            else "rho_cu(T)"
        )
        card_items.append(("Electro-Thermal Coupling", pass_label, detail_label))
    if max_j > 0.0:
        j_detail = f"P99: {p99_j:.2f} A/mm^2 | peak across nets" if p99_j > 0.0 else "peak across nets"
        card_items.append(("Max Current Density", f"{max_j:.2f} A/mm^2", j_detail))
    if max_via_i > 0.0:
        card_items.append(("Peak Via Current", f"{max_via_i:.3f} A", "highest loaded via"))

    cards = _build_cards(card_items)

    net_rows = []
    for net in nets:
        source_current = net.get("source_current_a")
        sink_current = net.get("sink_current_a")
        try:
            src = float(source_current or 0.0)
            snk = float(sink_current or 0.0)
            path_current = min(src, snk) if src > 0.0 and snk > 0.0 else max(src, snk)
        except Exception:
            path_current = None
        net_p99_j = net.get("p99_current_density_a_mm2")
        net_peak_j = net.get("max_current_density_a_mm2")
        net_rows.append((
            net.get("net", net.get("net_name", "")),
            net.get("terminal_count", ""),
            _fmt_num(path_current, 4, " A"),
            f"{_fmt_num(source_current, 4, ' A')} / {_fmt_num(sink_current, 4, ' A')}",
            _fmt_compact(net.get("current_balance_a"), " A"),
            _fmt_compact(net.get("total_loss_w"), " W"),
            _fmt_compact(net.get("effective_resistance_ohm"), " ohm"),
            _fmt_compact(net.get("equivalent_voltage_drop_v"), " V"),
            _fmt_compact(net.get("pad_resistance_ohm"), " ohm"),
            f"{float(net_p99_j):.2f} A/mm²" if net_p99_j is not None else "n/a",
            f"{float(net_peak_j):.2f} A/mm²" if net_peak_j is not None else "n/a",
            net.get("copper_cell_count", ""),
            net.get("edge_count", ""),
            net.get("via_edge_count", ""),
            net.get("connected_component_count", ""),
        ))

    terminal_rows = []
    for net in nets:
        for term in net.get("terminal_diagnostics", []) or []:
            current_val = float(term.get("current_a", 0.0) or 0.0)
            bus_name = term.get("bus_name")
            if bus_name:
                role_label = str(bus_name)
            elif current_val > 0.0:
                role_label = "Source (Fixed)"
            elif current_val < 0.0:
                role_label = "Sink (Fixed)"
            else:
                role_label = "Terminal"
            share_pct = term.get("share_pct")
            share_label = f"{float(share_pct):.1f}%" if share_pct is not None else "n/a"
            mean_v = term.get("mean_potential_v")
            mv_label = f"{float(mean_v) * 1000.0:.3f} mV" if mean_v is not None else "n/a"
            comps = term.get("component_ids", [])
            terminal_rows.append((
                term.get("name", ""),
                net.get("net", net.get("net_name", "")),
                role_label,
                _fmt_num(term.get("current_a"), 4, " A"),
                share_label,
                mv_label,
                term.get("layer", ""),
                f"{_fmt_num(term.get('x_mm'), 3)}, {_fmt_num(term.get('y_mm'), 3)} mm",
                term.get("cell_count", ""),
                ", ".join(str(comp) for comp in comps) if comps else "n/a",
            ))

    top_via_rows = []
    all_vias = []
    for net in nets:
        net_label = net.get("net", net.get("net_name", ""))
        for via in net.get("top_vias", []) or []:
            all_vias.append((float(via.get("current_a", 0.0) or 0.0), net_label, via))
    all_vias.sort(key=lambda item: item[0], reverse=True)
    for _, net_label, via in all_vias[:15]:
        pwr_w = via.get("power_w")
        pwr_mw = f"{float(pwr_w) * 1000.0:.3f} mW" if pwr_w is not None else "n/a"
        barrel_j = via.get("current_density_a_mm2")
        if barrel_j is not None:
            barrel_j_val = float(barrel_j)
            barrel_j_label = f"{barrel_j_val:.2f} A/mm²"
            status_label = "High (>100 A/mm²)" if barrel_j_val > 100.0 else "OK"
        else:
            barrel_j_label = "n/a"
            status_label = "n/a"
        top_via_rows.append((
            via.get("net_name") or net_label,
            f"{_fmt_num(via.get('x_mm'), 3)}, {_fmt_num(via.get('y_mm'), 3)} mm",
            _fmt_num(via.get("drill_mm"), 3, " mm"),
            via.get("layers", ""),
            via.get("peak_gap") or "—",
            _fmt_num(via.get("current_a"), 4, " A"),
            barrel_j_label,
            pwr_mw,
            status_label,
        ))

    layer_diag_rows = []
    for net in nets:
        net_label = net.get("net", net.get("net_name", ""))
        for ld in net.get("layer_diagnostics", []) or []:
            loss_w = ld.get("loss_w")
            loss_mw_label = f"{float(loss_w) * 1000.0:.2f} mW" if loss_w is not None else "—"
            share_pct = ld.get("loss_share_pct")
            share_label = f"{float(share_pct):.1f}%" if share_pct is not None else "—"
            is_via_vertical = bool(ld.get("is_via_vertical", False))
            p99_val = ld.get("p99_current_density_a_mm2")
            p99_label = (
                "—"
                if is_via_vertical or p99_val is None
                else f"{float(p99_val):.2f} A/mm²"
            )
            max_j_val = ld.get("max_current_density_a_mm2")
            if is_via_vertical:
                peak_j_label = (
                    f"{float(max_j_val):.2f} A/mm² (barrel)"
                    if max_j_val is not None and float(max_j_val) > 0.0
                    else "—"
                )
            else:
                peak_j_label = (
                    f"{float(max_j_val):.2f} A/mm²" if max_j_val is not None else "—"
                )
            cell_count = ld.get("copper_cell_count")
            cells_label = int(cell_count) if cell_count is not None else "—"
            layer_diag_rows.append((
                net_label,
                str(ld.get("layer", "")),
                loss_mw_label,
                share_label,
                p99_label,
                peak_j_label,
                cells_label,
            ))

    primitive_rows = []
    for net in nets:
        for prim in net.get("primitive_diagnostics", []) or []:
            width_label = "n/a"
            if prim.get("track_width_avg_mm") is not None:
                width_label = (
                    f"{_fmt_num(prim.get('track_width_min_mm'), 3)} / "
                    f"{_fmt_num(prim.get('track_width_avg_mm'), 3)} / "
                    f"{_fmt_num(prim.get('track_width_max_mm'), 3)} mm"
                )
            primitive_rows.append((
                net.get("net", net.get("net_name", "")),
                prim.get("primitive_type", ""),
                prim.get("layer", ""),
                prim.get("count", ""),
                _fmt_num(prim.get("track_length_mm"), 3, " mm") if prim.get("track_length_mm") else "n/a",
                width_label,
                _fmt_num(prim.get("bbox_area_mm2"), 3, " mm^2"),
                prim.get("mapped_cell_count", ""),
            ))

    image_cards = []
    if joule_map_path:
        image_cards.append(
            _build_image_card('Joule Loss Map', os.path.basename(joule_map_path), 'Joule loss map not available.')
        )
    if current_density_path:
        image_cards.append(
            _build_image_card('Current Density Map', os.path.basename(current_density_path), 'Current density map not available.')
        )
    image_html = ""
    if image_cards:
        if len(image_cards) > 1:
            image_html = f"<div class='spacer-sm'></div><div class='image-grid'>{''.join(image_cards)}</div>"
        else:
            image_html = f"<div class='spacer-sm'></div>{image_cards[0]}"

    primitives_table = _table_html(
        ['Net', 'Type', 'Layer', 'Count', 'Track Length', 'Width min/avg/max', 'BBox Area', 'Mapped Cells'],
        primitive_rows,
        empty_text='No primitive diagnostics recorded.',
    )

    layer_diag_html = ""
    if layer_diag_rows:
        layer_diag_html = (
            "<div class='spacer-sm'></div><h3 class='section-title'>Current Path Loss &amp; Density by Copper Layer</h3>"
            f"{_table_html(['Net', 'Layer', 'Joule Loss', 'Loss Share', 'P99 J', 'Peak J', 'Cells'], layer_diag_rows)}"
        )

    return (
        f"{cards}<div class='spacer-sm'></div>"
        f"{_build_warning_block(_current_path_warnings(electrical_summary, k_norm_info))}"
        "<h3 class='section-title'>Net Path Metrics</h3>"
        f"{_table_html(['Net', 'Terminals', 'Path Current', 'Source/Sink', 'Balance', 'Loss', 'R_eff', 'V_eq', 'Pad R', 'P99 J', 'Peak J', 'Cells', 'Edges', 'Via Edges', 'Islands'], net_rows, empty_text='No net path metrics recorded.')}"
        f"{layer_diag_html}"
        "<div class='spacer-sm'></div><h3 class='section-title'>Terminal Current Sharing &amp; Voltage</h3>"
        f"{_table_html(['Pad', 'Net', 'Bus / Role', 'Solved Current', 'Share (%)', 'Potential', 'Layer', 'Position', 'Cells', 'Island'], terminal_rows, empty_text='No terminal diagnostics recorded.')}"
        "<div class='spacer-sm'></div><h3 class='section-title'>Top Vias by Current</h3>"
        f"{_table_html(['Net', 'Coordinates', 'Drill', 'Layers', 'Peak Gap', 'Current', 'Barrel J', 'Joule Power', 'Status'], top_via_rows, empty_text='No via current diagnostics recorded.')}"
        f"{_details_block(f'Mapped KiCad Primitives ({len(primitive_rows)})', primitives_table, open_by_default=False)}"
        f"{image_html}"
    )


def write_html_report(
    settings,
    stack_info,
    stackup_derived,
    pad_power,
    layer_names,
    preview_path,
    heatmap_path,
    k_norm_info=None,
    out_dir=None,
    snapshot_debug=None,
    snapshot_files=None,
    interactive_heatmap=None,
    electrical_summary=None,
    joule_map_path=None,
    current_density_path=None,
    pad_rth_metrics=None,
):
    """Generate an HTML report for the thermal simulation."""
    out_dir = out_dir or os.path.dirname(__file__)
    report_path = os.path.join(out_dir, "thermal_report.html")
    settings = settings or {}
    stack_info = stack_info or {}
    stackup_derived = stackup_derived or {}
    k_norm_info = k_norm_info or {}
    snapshot_debug = snapshot_debug or {}
    interactive_heatmap = interactive_heatmap or {}
    electrical_summary = electrical_summary or {}

    total_thick_mm = stackup_derived.get("total_thick_mm_used")
    board_thick_mm = stackup_derived.get("stack_board_thick_mm")
    copper_thicknesses = stackup_derived.get("copper_thickness_mm_used", [])
    gaps_used = stackup_derived.get("gap_mm_used", [])
    gap_fallback_used = stackup_derived.get("gap_fallback_used", False)
    snapshot_items = _build_snapshot_items(out_dir, snapshot_files)
    preview_rel = os.path.basename(preview_path) if preview_path else ""
    heatmap_rel = os.path.basename(heatmap_path) if heatmap_path else ""

    copper_rows = []
    for i, thickness in enumerate(copper_thicknesses):
        copper_rows.append((layer_names[i] if i < len(layer_names) else f"Layer {i}", _fmt(thickness, " mm")))
    gap_rows = []
    for i, gap in enumerate(gaps_used):
        src = layer_names[i] if i < len(layer_names) else f"Layer {i}"
        dst = layer_names[i + 1] if (i + 1) < len(layer_names) else f"Layer {i + 1}"
        gap_rows.append((f"{src} -> {dst}", _fmt(gap, " mm")))
    fr4_eff_rows = []
    for i, value in enumerate(k_norm_info.get("t_fr4_eff_per_plane_mm") or []):
        fr4_eff_rows.append((layer_names[i] if i < len(layer_names) else f"Layer {i}", _fmt(value, " mm")))

    settings_rows = [(str(key), str(value)) for key, value in settings.items()]
    thickness_summary_rows = [
        ("Board thickness (stackup)", _fmt(board_thick_mm, " mm")),
        ("Total thickness used", _fmt(total_thick_mm, " mm")),
        ("Custom stackup override", "Yes" if stackup_derived.get("custom_stackup_used") else "No"),
        ("Uniform gap fallback used", str(bool(gap_fallback_used))),
        ("Layer names", ", ".join(layer_names) if layer_names else "n/a"),
    ]

    physics_rows = _build_solver_physics_rows(settings, k_norm_info)
    solver_summary = {
        "strategy": k_norm_info.get("strategy"),
        "backend": k_norm_info.get("backend"),
        "multi_phase": k_norm_info.get("multi_phase"),
        "N": k_norm_info.get("N"),
        "nnz_K": k_norm_info.get("nnz_K"),
        "steps_total": k_norm_info.get("steps_total"),
        "factorizations": k_norm_info.get("factorizations"),
        "avg_solve_s": k_norm_info.get("avg_solve_s"),
        "pin_w": k_norm_info.get("pin_w"),
        "pout_final_w": k_norm_info.get("pout_final_w"),
        "steady_rel_diff": k_norm_info.get("steady_rel_diff"),
    }
    for label, val in physics_rows:
        solver_summary[label] = val
    if k_norm_info.get("heatsink_enabled"):
        solver_summary.update({
            "Heatsink Temp": _fmt_num(k_norm_info.get("heatsink_temp_c"), 2, " C"),
            "Heatsink Power": _fmt_num(k_norm_info.get("heatsink_power_w"), 4, " W"),
            "Pad-to-Heatsink Flux": _fmt_num(k_norm_info.get("heatsink_pad_flux_w"), 4, " W"),
            "PCB Convection Power": _fmt_num(k_norm_info.get("pcb_convection_power_w"), 4, " W"),
            "Heatsink Time Constant (tau)": _fmt_num(k_norm_info.get("heatsink_tau_s"), 2, " s"),
        })
    if k_norm_info.get("heatsink_inactive_reason"):
        solver_summary["Heatsink Status"] = k_norm_info.get("heatsink_inactive_reason")
    solver_summary = {key: value for key, value in solver_summary.items() if value is not None}

    images_html = "<div class='image-grid'>" \
        f"{_build_image_card('Geometry Preview', preview_rel, 'Preview image not available.')}" \
        f"{_build_image_card('Final Heatmap', heatmap_rel, 'Heatmap image not available.')}" \
        "</div>"

    results_overview_html = (
        "<section class='section-card'>"
        "<h2 class='section-title'>Results Overview</h2>"
        "<p class='section-note'>Static deliverables are embedded here and stay useful in browser and PDF exports. Open each image directly for a larger view.</p>"
        f"{images_html}"
        "</section>"
    )

    interactive_results_html = (
        "<section class='section-card interactive-report'>"
        "<h2 class='section-title'>Interactive Analysis</h2>"
        "<p class='section-note'>Use the browser view for exploration. The PDF keeps the static heatmap above and a compact ROI summary only.</p>"
        f"{_build_interactive_viewer(interactive_heatmap)}"
        "</section>"
    )

    details_html = (
        "<section class='section-card'>"
        "<h2 class='section-title'>Details</h2>"
        "<div class='details-grid'><div>"
        "<h3 class='section-title'>Stackup</h3>"
        f"{_table_html(['Metric', 'Value'], thickness_summary_rows)}<div class='spacer-sm'></div>"
        f"{_table_html(['Layer', 'Thickness'], copper_rows)}<div class='spacer-sm'></div>"
        f"{_table_html(['Interface', 'Gap'], gap_rows)}<div class='spacer-sm'></div>"
        "<h3 class='section-title'>Effective Dielectric Thickness</h3>"
        f"{_table_html(['Plane', 't_fr4_eff'], fr4_eff_rows)}"
        "</div><div>"
        "<h3 class='section-title'>Simulation Inputs</h3>"
        f"{_table_html(['Setting', 'Value'], settings_rows, empty_text='No settings recorded.')}"
        "<div class='spacer-sm'></div><h3 class='section-title'>Boundary &amp; Via Model</h3>"
        f"{_table_html(['Parameter', 'Value'], physics_rows)}"
        f"{_build_thermal_pad_section(settings, k_norm_info)}<div class='spacer-sm'></div>"
        f"{_build_pad_rth_section(pad_power, pad_rth_metrics=pad_rth_metrics)}"
        "<div class='spacer-sm'></div><h3 class='section-title'>Current Path Diagnostics</h3>"
        f"{_build_current_path_diagnostics(electrical_summary, k_norm_info, joule_map_path, current_density_path=current_density_path)}"
        "</div></div>"
        f"{_details_block('Snapshots', _build_snapshot_gallery(snapshot_items) + _build_snapshot_stats_table(snapshot_debug), open_by_default=False)}"
        "</section>"
    )

    diagnostics_html = (
        "<section class='section-card compact diagnostics-section'>"
        "<h2 class='section-title'>Diagnostics</h2>"
        "<p class='section-note'>Debug data is kept for troubleshooting, but collapsed by default.</p>"
        f"{_details_block('Solver Summary', _mapping_table_html(solver_summary), open_by_default=False)}"
        f"{_details_block('Solver Normalization and Debug', _mapping_table_html(k_norm_info), open_by_default=False)}"
        f"{_details_block('Snapshot Debug', _mapping_table_html(snapshot_debug), open_by_default=False)}"
        f"{_details_block('Raw Electrical JSON', '<pre>' + _esc(json.dumps(electrical_summary, indent=2, sort_keys=True)) + '</pre>', open_by_default=False)}"
        f"{_details_block('Raw Solver JSON', '<pre>' + _esc(json.dumps(k_norm_info, indent=2, sort_keys=True)) + '</pre>', open_by_default=False)}"
        f"{_details_block('Raw Snapshot JSON', '<pre>' + _esc(json.dumps(snapshot_debug, indent=2, sort_keys=True)) + '</pre>', open_by_default=False)}"
        "</section>"
    )

    html_body = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>KiCad Thermal Sim Report</title>"
        f"{REPORT_STYLE}</head><body><div class='report-shell'>"
        "<header class='report-header'><div><h1 class='report-title'>KiCad Thermal Sim Report</h1>"
        "<p class='report-subtitle'>Compact summary, print-friendly layout, static deliverables, and an interactive final heatmap.</p>"
        "</div><div class='report-meta'>"
        f"<div>Layers: {_esc(', '.join(layer_names) if layer_names else 'n/a')}</div>"
        f"<div>Report file: {_esc(os.path.basename(report_path))}</div>"
        "</div></header>"
        "<section class='section-card'><h2 class='section-title'>Summary</h2>"
        f"{_build_summary_metrics(settings, interactive_heatmap, k_norm_info, snapshot_debug)}</section>"
        f"{results_overview_html}{interactive_results_html}{details_html}{diagnostics_html}</div>{REPORT_SCRIPT}</body></html>"
    )

    try:
        with open(report_path, "w", encoding="utf-8") as file_obj:
            file_obj.write(html_body)
    except Exception:
        return None
    return report_path
