import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "mcts_results"

def list_result_folders():
    """列出mcts_results下的所有子文件夹（实验/运行）"""
    if not RESULTS_DIR.exists():
        return []
    folders = []
    for item in RESULTS_DIR.iterdir():
        if item.is_dir():
            folders.append(item.name)
    folders.sort()
    return folders

def list_files_in_folder(folder_name: str):
    """列出指定文件夹内的所有json文件"""
    if not folder_name:
        return []
    folder_path = RESULTS_DIR / folder_name
    if not folder_path.exists() or not folder_path.is_dir():
        return []
    files = []
    for json_file in folder_path.rglob("*.json"):
        if json_file.is_file():
            # 返回相对路径：folder_name/xxx.json
            rel_path = json_file.relative_to(RESULTS_DIR).as_posix()
            files.append(rel_path)
    files.sort()
    return files

def load_result_file(filepath: str):
    if not filepath:
        return None
    try:
        file_path = (RESULTS_DIR / filepath).resolve()
        file_path.relative_to(RESULTS_DIR.resolve())
    except (ValueError, RuntimeError):
        return None
    if not file_path.exists() or not file_path.is_file():
        return None
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None

INDEX_HTML = r"""
<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MCTS 可视化</title>
  <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
  <style>
    :root { --bg:#0f172a; --panel:#111827; --text:#e5e7eb; --muted:#94a3b8; --border:#1f2937; }
    *{box-sizing:border-box}
    body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial;background:var(--bg);color:var(--text);height:100vh;display:flex;flex-direction:column}
    header{padding:12px 16px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--border)}
    header h1{margin:0;font-size:16px;font-weight:600}
    .container{flex:1;display:grid;grid-template-columns:260px 1fr 300px;gap:12px;padding:12px;min-height:0}
    .panel{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:10px;min-height:0}
    .panel-title{font-size:12px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
    select,input[type="range"]{width:100%;background:#0b1220;border:1px solid var(--border);color:var(--text);padding:8px 10px;border-radius:8px;outline:none}
    .graph-wrapper{background:var(--panel);border:1px solid var(--border);border-radius:10px;position:relative;overflow:hidden;min-height:0}
    #network{width:100%;height:100%;min-height:0;cursor:grab}
    #network:active{cursor:grabbing}
    .btn{padding:6px 10px;background:#0b1220;border:1px solid var(--border);color:var(--text);border-radius:8px;cursor:pointer;font-size:12px}
    .row{display:flex;gap:8px;align-items:center}
    @media (max-width:1100px){.container{grid-template-columns:1fr}.panel,.graph-wrapper{min-height:240px}}
  </style>
</head>
<body>
  <header>
    <h1>MCTS 树形知识图谱</h1>
    <div style="display:flex;gap:10px;width:520px;">
      <select id="folderSelect" style="width:45%;"><option value="">-- 选择实验文件夹 --</option></select>
      <select id="fileSelect" style="width:55%;"><option value="">-- 选择数据文件 --</option></select>
    </div>
  </header>
  <div class="container">
    <div class="panel">
      <div class="panel-title">控制台</div>
      <div>
        <label>颜色</label>
        <select id="colorMetric">
          <option value="visits">访问次数</option>
          <option value="q_value">价值</option>
        </select>
      </div>
      <div>
        <label>展示深度</label>
        <input type="range" id="depthRange" min="0" max="1" value="1" />
        <div id="depthValue" style="font-size:12px;color:var(--muted)"></div>
      </div>
      <div>
        <label>迭代步</label>
        <div class="row">
          <input type="range" id="iterRange" min="0" max="1" value="0" />
          <button class="btn" id="playBtn">播放</button>
          <button class="btn" id="pauseBtn">暂停</button>
        </div>
        <div id="iterValue" style="font-size:12px;color:var(--muted)"></div>
      </div>
      <div>
        <label>视图</label>
        <div class="row">
          <button class="btn" id="fitBtn">重置视图</button>
          <button class="btn" id="hierarchyBtn">切换布局</button>
        </div>
      </div>
      <div style="margin-top:12px;padding-top:12px;border-top:1px solid var(--border)">
        <div class="panel-title" style="margin-bottom:8px">🔍 节点分析模式</div>
        <div>
          <label>分析模式</label>
          <select id="analysisMode">
            <option value="critical">🔮 关键决策点</option>
            <option value="backtrack">↩️ 回溯节点</option>
          </select>
        </div>
        <div id="criticalControls">
          <div style="margin-top:10px">
            <label>Alpha深度衰减 (0.5-1.0)</label>
            <input type="range" id="alphaRange" min="50" max="100" value="90" />
            <div id="alphaValue" style="font-size:12px;color:var(--muted)">0.90</div>
          </div>
        </div>
        <div id="backtrackControls" style="display:none">
          <div style="margin-top:10px">
            <label>Beta失败权重 (0.3-0.7)</label>
            <input type="range" id="betaRange" min="30" max="70" value="50" />
            <div id="betaValue" style="font-size:12px;color:var(--muted)">0.50</div>
          </div>
        </div>
        <div style="margin-top:10px">
          <label>显示Top-K节点</label>
          <input type="range" id="topKRange" min="0" max="20" value="10" />
          <div id="topKValue" style="font-size:12px;color:var(--muted)">Top 10</div>
        </div>
        <div id="analysisNodesInfo" style="margin-top:8px;font-size:11px;color:#a78bfa"></div>
      </div>
      <div style="margin-top:auto;padding-top:12px;border-top:1px solid var(--border);font-size:11px;color:var(--muted)">
        <div>🖱️ 拖拽画布移动视图</div>
        <div>🔍 滚轮缩放</div>
        <div>👆 点击节点查看详情</div>
        <div>⌨️ R键重置视图</div>
        <div style="color:#a855f7;margin-top:4px;font-weight:600">💜 紫色=关键决策点</div>
        <div style="color:#06b6d4;margin-top:4px;font-weight:600">🩵 青色=回溯节点</div>
      </div>
    </div>
    <div class="graph-wrapper"><div id="network"></div></div>
    <div class="panel">
      <div class="panel-title">节点详情</div>
      <div id="nodeDetails" style="flex:1;overflow:auto"></div>
    </div>
  </div>
  <script>
    const state = {
      data:null,nodesById:new Map(),displayIdByNodeId:new Map(),parentById:new Map(),goldenPathIds:new Set(),selectedNodesPerIter:[],
      maxDepth:0,currentDepth:0,maxIter:0,currentIter:0,isPlaying:false,timer:null,metric:"visits",
      network:null,
      analysisMode:"critical",  // 分析模式: "critical" | "backtrack"
      alpha:0.90,  // 深度衰减系数（默认0.90，扩大alpha影响）
      beta:0.50,   // 回溯评分失败权重
      topK:10,     // 显示Top-K节点
      highlightedNodes:new Set()  // 当前高亮节点集合
    }
    function getSelectedNodeAtIter(iter){
      const entry=state.selectedNodesPerIter.find(x=>x[0]===iter);
      return entry?entry[1]:null
    }
    function getSelectionTypeAtIter(iter){
      const entry=state.selectedNodesPerIter.find(x=>x[0]===iter);
      return entry?entry[2]:""
    }
    function fetchFolders(){return fetch("/folders").then(r=>r.json())}
    function fetchFiles(folder){return fetch("/files?folder="+encodeURIComponent(folder)).then(r=>r.json())}
    function fetchData(filename){return fetch("/data?file="+encodeURIComponent(filename)).then(r=>r.json())}
    function getParentId(nodeId){const parts=nodeId.split("_");if(parts.length===1)return null;parts.pop();return parts.join("_")}
    function buildIndex(data){
      state.nodesById=new Map();state.displayIdByNodeId=new Map();state.parentById=new Map();
      state.goldenPathIds=new Set(data.golden_path_ids||[]);
      state.selectedNodesPerIter=data.selected_nodes_per_iteration||[];
      let nextId=1;
      data.nodes.forEach(n=>{state.nodesById.set(n.node_id,n);const p=getParentId(n.node_id);if(p)state.parentById.set(n.node_id,p)})
      data.nodes.forEach(n=>{if(n.node_id==="0"){state.displayIdByNodeId.set(n.node_id,0)}})
      data.nodes.forEach(n=>{if(!state.displayIdByNodeId.has(n.node_id)){state.displayIdByNodeId.set(n.node_id,nextId);nextId+=1}})
      state.maxDepth=Math.max(...data.nodes.map(n=>n.depth||0),0)
      const iterValues=data.nodes.map(n=>n.created_at||0)
      const maxSelIter=state.selectedNodesPerIter.length>0?Math.max(...state.selectedNodesPerIter.map(x=>x[0])):0;
      state.maxIter=Math.max(...iterValues,data.root_visits||0,maxSelIter)
      state.currentDepth=state.maxDepth
      state.currentIter=state.maxIter
      const dr=document.getElementById("depthRange");dr.max=state.maxDepth;dr.value=state.currentDepth
      document.getElementById("depthValue").textContent=`0 - ${state.currentDepth}`
      const ir=document.getElementById("iterRange");ir.max=state.maxIter;ir.value=state.currentIter
      document.getElementById("iterValue").textContent=`${state.currentIter} / ${state.maxIter}`
      // 初始化高亮节点
      updateHighlightedNodes();
    }
    function visibleNodes(){
      return state.data.nodes.filter(n=>{
        const depthOk=(n.depth||0)<=state.currentDepth
        const iter=n.created_at||0
        const iterOk=iter===0||iter<=state.currentIter
        return depthOk&&iterOk
      })
    }
    function colorForValue(value,min,max){
      if(max===min)return "hsl(200,45%,78%)"
      const t=(value-min)/(max-min)
      const hue=210-140*t
      return `hsl(${hue},45%,78%)`
    }
    function calculateCriticalScore(node, alpha){
      // 极简关键决策点评分（增强alpha影响）
      const visitCount = node.visit_count || 0;
      if(visitCount < 3) return 0.0;
      const children = node.children || [];
      if(children.length < 2) return 0.0;
      const qValue = node.q_value || 0;
      const uncertainty = 1 - Math.abs(2 * qValue - 1);
      // 增强alpha的影响：alpha越小，浅层节点优势越明显
      const depth = node.depth || 0;
      const depthFactor = Math.pow(alpha, depth * 2);  // depth*2增强深度影响
      return uncertainty * depthFactor;
    }
    function calculateBacktrackScore(node, beta){
      // 回溯评分：识别"选错路"的节点
      const parentId = getParentId(node.node_id);
      if(!parentId || !state.nodesById.has(parentId)) return 0.0;

      const parent = state.nodesById.get(parentId);
      const siblings = (parent.children || []).filter(c => c.child_id !== node.node_id);
      if(siblings.length < 1) return 0.0;

      const visitCount = node.visit_count || 0;
      if(visitCount < 2) return 0.0;

      // 自身失败程度
      const selfFailure = 1 - Math.min(1.0, Math.max(0.0, node.q_value || 0));

      // 兄弟成功程度
      let bestSiblingScore = 0.0;
      for(const s of siblings){
        const sNode = state.nodesById.get(s.child_id);
        if(!sNode) continue;
        let sScore = sNode.q_value || 0;
        if(sNode.is_success) sScore = 1.0;
        else if(sNode.is_terminal && !sNode.is_success) sScore = 0.0;
        bestSiblingScore = Math.max(bestSiblingScore, sScore);
      }

      if(selfFailure < 0.1 || bestSiblingScore < 0.1) return 0.0;

      // 加权几何平均
      return Math.pow(selfFailure, beta) * Math.pow(bestSiblingScore, 1 - beta);
    }
    function updateHighlightedNodes(){
      // 根据当前模式和参数更新高亮节点集合
      if(!state.data) return;
      const topK = state.topK;
      let scoredNodes = [];

      if(state.analysisMode === "critical"){
        const alpha = state.alpha;
        scoredNodes = state.data.nodes.map(n => ({
          nodeId: n.node_id,
          score: calculateCriticalScore(n, alpha),
          qValue: n.q_value || 0,
          depth: n.depth || 0,
          mode: "critical"
        })).filter(n => n.score > 0.01);
      } else {
        const beta = state.beta;
        scoredNodes = state.data.nodes.map(n => ({
          nodeId: n.node_id,
          score: calculateBacktrackScore(n, beta),
          qValue: n.q_value || 0,
          depth: n.depth || 0,
          mode: "backtrack"
        })).filter(n => n.score > 0.01);
      }

      // 按评分排序
      scoredNodes.sort((a, b) => b.score - a.score);
      // 取Top-K
      state.highlightedNodes = new Set(scoredNodes.slice(0, topK).map(n => n.nodeId));

      // 更新信息显示
      const infoDiv = document.getElementById("analysisNodesInfo");
      if(scoredNodes.length > 0 && topK > 0){
        const topNode = scoredNodes[0];
        const modeText = state.analysisMode === "critical" ? "关键决策" : "回溯";
        infoDiv.innerHTML = `
          <div>已高亮 ${state.highlightedNodes.size} 个${modeText}节点</div>
          <div>最高分: ${topNode.score.toFixed(3)} (深度${topNode.depth}, Q=${topNode.qValue.toFixed(2)})</div>
        `;
      } else {
        infoDiv.innerHTML = `<div>无符合条件的节点</div>`;
      }
    }
    function parseThoughtAction(raw){
      if(!raw) return { thought:"", action:"" }
      const thoughtMatch = raw.match(/Thought:\s*([\s\S]*?)(?:\n\s*Action:|$)/)
      const actionMatch = raw.match(/Action:\s*([\s\S]*)/)
      return {
        thought: thoughtMatch ? thoughtMatch[1].trim() : "",
        action: actionMatch ? actionMatch[1].trim() : ""
      }
    }
    function buildGraphData(){
      const nodes=visibleNodes()
      const metricValues=nodes.map(n=>state.metric==="visits"?(n.visit_count||0):(n.q_value||0))
      const minVal=Math.min(...metricValues,0)
      const maxVal=Math.max(...metricValues,1)

      // 计算黄金轨迹节点的层级映射
      // 黄金轨迹节点：level = depth（垂直排列）
      // 其他节点：需要计算相对于黄金轨迹的偏移，使其横向展开
      const goldenPathLevels = new Map();
      const goldenPathDepths = new Map();

      // 首先为黄金轨迹节点分配层级
      state.goldenPathIds.forEach(id=>{
        const node = state.nodesById.get(id);
        if(node){
          const depth = node.depth || 0;
          goldenPathLevels.set(id, depth);
          goldenPathDepths.set(id, depth);
        }
      });

      // 计算节点的层级（使用BFS）
      function calculateLevel(nodeId){
        if(goldenPathLevels.has(nodeId)){
          return goldenPathLevels.get(nodeId);
        }

        const node = state.nodesById.get(nodeId);
        if(!node) return 0;

        const parentId = getParentId(nodeId);
        if(!parentId) return node.depth || 0;

        // 如果父节点在黄金轨迹上，使用父节点的层级 + 1
        if(state.goldenPathIds.has(parentId)){
          const parentLevel = goldenPathLevels.get(parentId);
          goldenPathLevels.set(nodeId, parentLevel + 1);
          return parentLevel + 1;
        }

        // 否则递归计算父节点的层级
        const parentLevel = calculateLevel(parentId);
        goldenPathLevels.set(nodeId, parentLevel + 1);
        return parentLevel + 1;
      }

      // 获取当前迭代选择的节点
      const selectedNodeAtIter = getSelectedNodeAtIter(state.currentIter);
      const selectionType = getSelectionTypeAtIter(state.currentIter);

      const visNodes=nodes.map(n=>{
        const value=state.metric==="visits"?(n.visit_count||0):(n.q_value||0)
        const displayId=state.displayIdByNodeId.get(n.node_id)??n.node_id
        const isGolden = state.goldenPathIds.has(n.node_id);
        const isSuccess = n.is_success;  // 成功终止节点
        const isSelectedAtIter = (n.node_id === selectedNodeAtIter);  // 当前迭代选择的节点

        // 计算节点的层级
        const level = calculateLevel(n.node_id);

        // 节点颜色优先级：当前迭代选择（红色/橙色高亮）> 关键决策点（紫色）> 黄金轨迹（金色）> 成功节点（绿色边框）> 普通节点
        let nodeColor, borderWidth, borderWidthSelected, shadow;
        if(isSelectedAtIter){
          // 当前迭代选择的节点 - 使用醒目的红色/橙色高亮
          const highlightColor = selectionType === "global" ? "#ef4444" : "#f97316";  // 全局选择=红色，局部选择=橙色
          nodeColor = {background:"#fecaca",border:highlightColor,highlight:{background:"#fee2e2",border:"#dc2626"},hover:{background:"#fee2e2",border:"#dc2626"}};
          borderWidth = 4;
          borderWidthSelected = 5;
          shadow = {enabled:true,color:"rgba(239,68,68,0.6)",size:15,x:0,y:0};
        } else if(state.highlightedNodes.has(n.node_id)){
          // 分析模式高亮节点
          if(state.analysisMode === "critical"){
            // 关键决策点 - 紫色
            nodeColor = {background:"#a855f7",border:"#7c3aed",highlight:{background:"#c4b5fd",border:"#6d28d9"},hover:{background:"#c4b5fd",border:"#6d28d9"}};
            borderWidth = 5;
            borderWidthSelected = 6;
            shadow = {enabled:true,color:"rgba(139,92,246,0.7)",size:16,x:0,y:0};
          } else {
            // 回溯节点 - 青色
            nodeColor = {background:"#06b6d4",border:"#0891b2",highlight:{background:"#67e8f9",border:"#0e7490"},hover:{background:"#67e8f9",border:"#0e7490"}};
            borderWidth = 5;
            borderWidthSelected = 6;
            shadow = {enabled:true,color:"rgba(6,182,212,0.7)",size:16,x:0,y:0};
          }
        } else if(isGolden){
          nodeColor = {background:"#fbbf24",border:"#d97706",highlight:{background:"#fcd34d",border:"#b45309"},hover:{background:"#fcd34d",border:"#b45309"}};
          borderWidth = 3;
          borderWidthSelected = 4;
          shadow = {enabled:true,color:"rgba(251,191,36,0.5)",size:12,x:2,y:3};
        } else if(isSuccess){
          nodeColor = {background:colorForValue(value,minVal,maxVal),border:"#22c55e",highlight:{background:colorForValue(value,minVal,maxVal),border:"#16a34a"},hover:{background:colorForValue(value,minVal,maxVal),border:"#16a34a"}};
          borderWidth = 3;
          borderWidthSelected = 4;
          shadow = {enabled:true,color:"rgba(34,197,94,0.5)",size:12,x:2,y:3};
        } else {
          nodeColor = {background:colorForValue(value,minVal,maxVal),border:"#1e293b",highlight:{background:colorForValue(value,minVal,maxVal),border:"#0f172a"},hover:{background:colorForValue(value,minVal,maxVal),border:"#0f172a"}};
          borderWidth = 1;
          borderWidthSelected = 2;
          shadow = {enabled:true,color:"rgba(15,23,42,0.35)",size:8,x:2,y:3};
        }

        return{
          id:n.node_id,
          label:`#${displayId}`,
          title:`#${displayId}`,
          level: level,  // 设置层级以实现垂直/横向布局
          color: nodeColor,
          borderWidth: borderWidth,
          borderWidthSelected: borderWidthSelected,
          shadow: shadow
        }
      })
      const visEdges=[]
      nodes.forEach(n=>{
        const parentId=getParentId(n.node_id)
        if(parentId&&state.nodesById.has(parentId)){
          const isGoldenEdge = state.goldenPathIds.has(n.node_id) && state.goldenPathIds.has(parentId);
          const isSelectedEdge = (n.node_id === selectedNodeAtIter);  // 指向当前迭代选择的节点的边
          const isSuccessEdge = n.is_success;  // 指向成功终止节点的边

          // 边的优先级：当前迭代选择 > 黄金轨迹 > 成功节点 > 普通
          let edgeColor, edgeWidth;
          if(isSelectedEdge){
            edgeColor = {color:"#ef4444",highlight:"#dc2626",hover:"#dc2626"};
            edgeWidth = 3;
          } else if(isGoldenEdge){
            edgeColor = {color:"#fbbf24",highlight:"#fbbf24",hover:"#fbbf24"};
            edgeWidth = 3;
          } else if(isSuccessEdge){
            edgeColor = {color:"#22c55e",highlight:"#16a34a",hover:"#16a34a"};
            edgeWidth = 2;
          } else {
            edgeColor = {color:"#334155",highlight:"#334155",hover:"#334155"};
            edgeWidth = 1;
          }

          visEdges.push({
            from:parentId,
            to:n.node_id,
            arrows:"to",
            color: edgeColor,
            width: edgeWidth,
            smooth:{type:"cubicBezier",roundness:0.4}
          })
        }
      })
      return{nodes:new vis.DataSet(visNodes),edges:new vis.DataSet(visEdges)}
    }
    function dynamicSpacing(){
      const count=visibleNodes().length||1
      const iter=state.currentIter||0
      const base=82
      const factor=Math.min(1.35,1.0+Math.log10(count+iter+1)*0.6)
      const levelSep=Math.round(base*factor*0.8)
      const nodeSpacing=Math.round(base*factor*0.82)
      return{levelSep,nodeSpacing}
    }
    function renderGraph(){
      const container=document.getElementById("network")
      const hasNetwork = !!state.network
      const prevScale = hasNetwork ? state.network.getScale() : null
      const prevPos = hasNetwork ? state.network.getViewPosition() : null
      const data=buildGraphData()
      const sp=dynamicSpacing()
      const options={
        layout:{
          hierarchical:{
            enabled:true,
            direction:"UD",
            sortMethod:"directed",
            nodeSpacing:sp.nodeSpacing,
            levelSeparation:sp.levelSep,
            // 确保层级严格按level属性排列
            treeSpacing:200,
            blockShifting:false,
            edgeMinimization:false,
            parentCentralization:false
          }
        },
        physics:{
          enabled:false  // 禁用物理模拟，但允许手动拖拽
        },
        interaction:{
          hover:true,
          dragView:true,        // 拖拽画布移动
          dragNodes:true,       // 拖拽节点
          zoomView:true,        // 滚轮缩放
          navigationButtons:false,  // 禁用导航箭头按钮，使用拖拽代替
          keyboard:false        // 禁用键盘导航，使用拖拽代替
        },
        nodes:{shape:"circle",font:{color:"#000000",size:15,face:"monospace"},size:76,scaling:{min:76,max:76}},
        edges:{smooth:{type:"cubicBezier",roundness:0.4}},
        manipulation:{enabled:false}
      }
      if(!hasNetwork){
        state.network=new vis.Network(container,data,options)
        state.network.on("dragStart",function(){container.style.cursor="grabbing"})
        state.network.on("dragEnd",function(){container.style.cursor="grab"})
        state.network.on("click",params=>{
          if(params.nodes.length===0)return
          const nodeId=params.nodes[0]
          showDetails(nodeId)
        })
        state.network.fit({animation:{duration:500,easingFunction:"easeInOutQuad"}})
        setTimeout(()=>{
          const currentScale=state.network.getScale()
          if(currentScale<0.85){
            state.network.moveTo({scale:0.85, animation:{duration:280,easingFunction:"easeInOutQuad"}})
          }
        },520)
      } else {
        state.network.setData(data)
        state.network.setOptions(options)
        if(prevScale!=null && prevPos!=null){
          state.network.moveTo({scale:prevScale, position:prevPos, animation:false})
        }
      }
    }
    function showDetails(nodeId){
      const node=state.nodesById.get(nodeId)
      if(!node)return
      const parentId=getParentId(nodeId)
      const parent=parentId?state.nodesById.get(parentId):null
      const q=node.q_value||0
      const n=node.visit_count||0
      const N=parent?(parent.visit_count||1):1
      const ucb=n===0?Infinity:(q+Math.sqrt(2*Math.log(N)/n))
      const children=(node.children||[]).map(c=>c.child_id).join(", ")
      const displayId=state.displayIdByNodeId.get(nodeId)??nodeId
      const parsed = parseThoughtAction(node.raw_action || "")
      const thoughtText = parsed.thought || "无"
      const actionText = parsed.action || (node.action || "无")
      const envStateText = node.observation || node.state || "无"
      const availableActionsText = (node.available_actions && node.available_actions.length>0) ? node.available_actions.join("\n") : "无"
      // 计算 PUCT 分数
      const parentVisits = parent ? (parent.visit_count || 1) : 1;
      const cPuct = 1.414;  // 默认 c_puct 值
      const prior = node.prior || 0;
      const puct = q + cPuct * prior * Math.sqrt(parentVisits) / (1 + n);

      const detail=document.getElementById("nodeDetails")
      detail.innerHTML =
        `<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
           <div><strong>ID</strong><div>#${displayId}</div></div>
           <div><strong>访问次数</strong><div>${n}</div></div>
           <div><strong>价值 (Q)</strong><div>${q.toFixed(4)}</div></div>
           <div><strong>UCB</strong><div>${Number.isFinite(ucb)?ucb.toFixed(4):"∞"}</div></div>
           <div><strong>先验概率 (P)</strong><div>${prior.toFixed(4)}</div></div>
           <div><strong>熵 (Entropy)</strong><div>${(node.entropy||0).toFixed(4)}</div></div>
           <div><strong>PUCT 分数</strong><div style="color:#fbbf24;font-weight:600">${puct.toFixed(4)}</div></div>
           <div><strong>深度</strong><div>${node.depth||0}</div></div>
           <div><strong>创建迭代</strong><div>${node.created_at||0}</div></div>
           <div><strong>子节点</strong><div>${(node.children||[]).length}</div></div>
         </div>
         <div style="margin-top:10px"><strong>环境状态</strong><div style="font-size:12px;white-space:pre-wrap;max-height:220px;overflow:auto;background:#0b1220;border:1px solid #1f2937;border-radius:8px;padding:8px">${envStateText||"无"}</div></div>
         <div style="margin-top:10px"><strong>可用动作</strong><div style="font-size:12px;white-space:pre-wrap;max-height:160px;overflow:auto;background:#0b1220;border:1px solid #1f2937;border-radius:8px;padding:8px">${availableActionsText}</div></div>
         <div style="margin-top:10px"><strong>Thought</strong><div style="font-size:12px;white-space:pre-wrap">${thoughtText||"无"}</div></div>
         <div style="margin-top:10px"><strong>Action</strong><div style="font-size:12px;white-space:pre-wrap">${actionText||"无"}</div></div>
         <div style="margin-top:10px"><strong>黄金轨迹</strong><div style="font-size:12px">${node.is_golden_path?"<span style='color:#fbbf24'>★ 是</span>":"否"}</div></div>
         <div style="margin-top:10px"><strong>成功终止</strong><div style="font-size:12px">${node.is_success?"<span style='color:#22c55e'>✓ 是</span>":"否"}</div></div>
         <div style="margin-top:10px"><strong>关键决策评分</strong><div style="font-size:12px">${node.critical_score?node.critical_score.toFixed(3):"N/A"}</div></div>
         <div style="margin-top:10px"><strong>回溯评分</strong><div style="font-size:12px">${node.backtrack_score?node.backtrack_score.toFixed(3):"N/A"}</div></div>
         <div style="margin-top:10px"><strong>当前迭代选中</strong><div style="font-size:12px">${nodeId===getSelectedNodeAtIter(state.currentIter)?"<span style='color:#ef4444'>● 是"+(getSelectionTypeAtIter(state.currentIter)==="global"?" (全局选择)":" (局部选择)")+"</span>":"否"}</div></div>
         <div style="margin-top:10px"><strong>子节点列表</strong><div style="font-size:12px;color:#94a3b8">${children||"无"}</div></div>`
    }
    function bindControls(){
      document.getElementById("colorMetric").addEventListener("change",e=>{state.metric=e.target.value;renderGraph()})
      document.getElementById("depthRange").addEventListener("input",e=>{
        state.currentDepth=parseInt(e.target.value,10)
        document.getElementById("depthValue").textContent=`0 - ${state.currentDepth}`
        renderGraph()
      })
      document.getElementById("iterRange").addEventListener("input",e=>{
        state.currentIter=parseInt(e.target.value,10)
        document.getElementById("iterValue").textContent=`${state.currentIter} / ${state.maxIter}`
        renderGraph()
      })
      document.getElementById("playBtn").addEventListener("click",()=>{
        if(state.isPlaying)return
        state.isPlaying=true
        if(state.timer)clearInterval(state.timer)
        state.timer=setInterval(()=>{
          if(state.currentIter>=state.maxIter){clearInterval(state.timer);state.isPlaying=false;return}
          state.currentIter+=1
          const ir=document.getElementById("iterRange");ir.value=state.currentIter
          document.getElementById("iterValue").textContent=`${state.currentIter} / ${state.maxIter}`
          renderGraph()
        },350)
      })
      document.getElementById("pauseBtn").addEventListener("click",()=>{state.isPlaying=false;if(state.timer)clearInterval(state.timer)})

      // 重置视图按钮
      document.getElementById("fitBtn").addEventListener("click",()=>{
        if(state.network){
          state.network.fit({animation:{duration:500,easingFunction:"easeInOutQuad"}})
        }
      })

      // 切换布局按钮（禁用/启用层级布局以允许自由拖拽）
      document.getElementById("hierarchyBtn").addEventListener("click",()=>{
        if(!state.network)return
        const options=state.network.options
        const isHierarchical=options.layout&&options.layout.hierarchical&&options.layout.hierarchical.enabled
        state.network.setOptions({
          layout:{
            hierarchical:{
              enabled:!isHierarchical
            }
          }
        })
      })

      // 分析模式切换
      document.getElementById("analysisMode").addEventListener("change",e=>{
        state.analysisMode = e.target.value;
        // 显示/隐藏对应控制面板
        document.getElementById("criticalControls").style.display = state.analysisMode === "critical" ? "block" : "none";
        document.getElementById("backtrackControls").style.display = state.analysisMode === "backtrack" ? "block" : "none";
        updateHighlightedNodes();
        renderGraph();
      })

      // Alpha深度衰减系数调节
      document.getElementById("alphaRange").addEventListener("input",e=>{
        const alphaValue = parseInt(e.target.value,10) / 100;
        state.alpha = alphaValue;
        document.getElementById("alphaValue").textContent = alphaValue.toFixed(2);
        updateHighlightedNodes();
        renderGraph();
      })

      // Beta失败权重调节
      document.getElementById("betaRange").addEventListener("input",e=>{
        const betaValue = parseInt(e.target.value,10) / 100;
        state.beta = betaValue;
        document.getElementById("betaValue").textContent = betaValue.toFixed(2);
        updateHighlightedNodes();
        renderGraph();
      })

      // Top-K节点数量调节
      document.getElementById("topKRange").addEventListener("input",e=>{
        const topK = parseInt(e.target.value,10);
        state.topK = topK;
        document.getElementById("topKValue").textContent = topK > 0 ? `Top ${topK}` : "关闭";
        updateHighlightedNodes();
        renderGraph();
      })

      // 键盘快捷键
      document.addEventListener("keydown",e=>{
        if(e.key==="r"||e.key==="R"){
          if(state.network){
            state.network.fit({animation:{duration:300,easingFunction:"easeInOutQuad"}})
          }
        }
      })
    }
    async function loadFolderFiles(folder){
      const files=await fetchFiles(folder)
      const fileSelect=document.getElementById("fileSelect")
      if(files.length===0){
        fileSelect.innerHTML='<option value="">-- 该文件夹无数据文件 --</option>'
        return
      }
      fileSelect.innerHTML=files.map(f=>`<option value="${f}" title="${f}">${f.split('/').pop()}</option>`).join("")
      // 自动加载第一个文件
      const data=await fetchData(files[0])
      state.data=data;buildIndex(data);renderGraph();showDetails("0")
    }
    async function init(){
      const folders=await fetchFolders()
      const folderSelect=document.getElementById("folderSelect")
      const fileSelect=document.getElementById("fileSelect")
      if(folders.length===0){
        folderSelect.innerHTML='<option value="">-- 无实验文件夹 --</option>'
        return
      }
      folderSelect.innerHTML='<option value="">-- 选择实验文件夹 --</option>'+folders.map(f=>`<option value="${f}">${f}</option>`).join("")
      // 文件夹选择事件
      folderSelect.addEventListener("change",async e=>{
        const folder=e.target.value
        if(!folder){
          fileSelect.innerHTML='<option value="">-- 先选择文件夹 --</option>'
          return
        }
        await loadFolderFiles(folder)
      })
      // 文件选择事件
      fileSelect.addEventListener("change",async e=>{
        const filename=e.target.value
        if(!filename)return
        const data=await fetchData(filename)
        state.data=data;buildIndex(data);renderGraph();showDetails("0")
      })
      // 如果有文件夹，自动选择第一个并加载其文件
      if(folders.length>0){
        folderSelect.value=folders[0]
        await loadFolderFiles(folders[0])
      }
      bindControls()
    }
    init()
  </script>
</body>
</html>
"""

class MCTSHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html, status=200):
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/":
            self._send_html(INDEX_HTML)
            return
        if parsed.path == "/folders":
            self._send_json(list_result_folders())
            return
        if parsed.path == "/files":
            folder = query.get("folder", [None])[0]
            self._send_json(list_files_in_folder(folder))
            return
        if parsed.path == "/data":
            filename = query.get("file", [None])[0]
            data = load_result_file(filename)
            if data is None:
                self._send_json({"error": "file not found"}, status=404)
                return
            self._send_json(data)
            return
        self._send_json({"error": "not found"}, status=404)

def main():
    host = os.environ.get("MCTS_VIS_HOST", "0.0.0.0")
    port = int(os.environ.get("MCTS_VIS_PORT", "8509"))
    server = HTTPServer((host, port), MCTSHandler)
    print(f"MCTS visualizer running at http://{host}:{port}")
    server.serve_forever()

if __name__ == "__main__":
    main()
