(function () {
  const data = window.__OKF_GRAPH__ || { nodes: [], links: [] };
  const container = document.getElementById("graph");
  const panel = document.getElementById("panel");

  // Every bundle field is set as text, never parsed as HTML.
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function showEmpty() {
    panel.replaceChildren(el("p", "empty", "Click a node to see its body."));
  }

  function renderPanel(d) {
    const chip = el("span", "type-chip", d.type || "");
    chip.style.background = d.color || "#94a3b8";
    chip.style.color = "#0d1f17";

    const tags = el("div", "tags");
    if ((d.tags || []).length) {
      for (const tag of d.tags) tags.appendChild(el("span", "tag", tag));
    } else {
      tags.appendChild(el("span", "empty", "no tags"));
    }

    panel.replaceChildren(
      el("h2", "", d.label || d.id),
      chip,
      tags,
      el("div", "body", d.body || ""),
    );
  }

  // Cytoscape sized nodes in pixels (30 to 90); keep the same proportions.
  const radius = (node) => (node.size || 30) / 6;
  let selected = null;

  function drawNode(node, ctx, scale) {
    const r = radius(node);
    ctx.beginPath();
    ctx.arc(node.x, node.y, r, 0, 2 * Math.PI);
    ctx.fillStyle = node.color || "#94a3b8";
    ctx.fill();
    if (node === selected) {
      ctx.lineWidth = 3 / scale;
      ctx.strokeStyle = "#D4A843";
      ctx.stroke();
    }
    const fontSize = 10 / scale;
    ctx.font = fontSize + "px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.lineWidth = 2 / scale;
    ctx.strokeStyle = "#0d1f17";
    ctx.fillStyle = "#f1e8d1";
    const label = node.label || node.id;
    ctx.strokeText(label, node.x, node.y + r + 2 / scale);
    ctx.fillText(label, node.x, node.y + r + 2 / scale);
  }

  const graph = ForceGraph()(container)
    .width(container.clientWidth)
    .height(container.clientHeight)
    .cooldownTicks(150)
    .graphData(data)
    .backgroundColor("#0d1f17")
    .nodeId("id")
    .nodeLabel(() => "")
    .nodeCanvasObject(drawNode)
    .nodePointerAreaPaint((node, colour, ctx) => {
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius(node) + 2, 0, 2 * Math.PI);
      ctx.fill();
    })
    .linkColor(() => "rgba(31, 62, 48, 0.9)")
    .linkWidth(1)
    .linkDirectionalArrowLength(4)
    .linkDirectionalArrowRelPos(1)
    .onNodeClick((node) => {
      selected = node;
      renderPanel(node);
    })
    .onBackgroundClick(() => {
      selected = null;
      showEmpty();
    });

  function fit() {
    graph.width(container.clientWidth).height(container.clientHeight);
  }
  window.addEventListener("resize", fit);
  fit();
  graph.onEngineStop(() => graph.zoomToFit(400, 80));

  showEmpty();
})();
