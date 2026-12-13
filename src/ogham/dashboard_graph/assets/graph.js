(function () {
  "use strict";

  const GROUND = "#0d1117";
  const INK = "#c9d1d9";
  const GOLD = "#c8a84e";
  const CONTRADICTS = "235, 98, 99";
  const LINK = "201, 209, 217";
  // Assigned to profiles in a fixed order: the dashboard's own profile first,
  // then by name. Red is left out because it marks "contradicts" links.
  const PROFILE_COLOURS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef"];
  const OTHER_COLOUR = "#8b949e";
  const ENTITY_COLOUR = "#8b949e";
  // "Colour by" a number runs one hue from dim to bright; each measure has
  // its own hue, so the two are never mistaken for one another.
  const RAMPS = {
    confidence: { low: [66, 46, 26], high: [246, 208, 112] },
    importance: { low: [42, 40, 78], high: [176, 164, 255] },
  };
  const DAY = 86400000;
  // The dashboard's own chart colours, kept apart from the profile colours.
  const SOURCE_COLOURS = ["#c8a84e", "#6b8e6b", "#6e7681", "#b08fd8", "#d9d2c0", "#4f6d7a"];
  // A memory shows its first line inside the dot once the dot is this many
  // pixels across on screen.
  const PREVIEW_PIXELS = 40;
  const LABEL_ZOOM = 1.8;
  const MAX_FIT_ZOOM = 2;
  const MAX_TAGS = 12;
  const TOP_PROFILES = 3;
  const TOP_SOURCES = 3;
  // Above this many memories the graph settles and stops instead of drifting.
  const MAX_AMBIENT_NODES = 1500;
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const motion = reducedMotion ? 0 : 400;

  const $ = (id) => document.getElementById(id);
  const number = (n) => n.toLocaleString();
  const plural = (n, one, many) => number(n) + " " + (n === 1 ? one : many);

  const state = {
    profiles: [], // every profile: {name, count}
    shown: new Set(), // names of the profiles in the graph
    nodes: new Map(), // id -> node, for the profiles shown
    links: [], // {source, target, type, strength} with ids as ends
    minStrength: 0,
    local: null, // {root, depth} when only one neighbourhood is shown
    selected: null,
    hovered: null,
    matches: null, // Set of ids matching the search, or null
    neighbours: new Map(), // id -> [{id, type, strength}]
    fitted: false,
    colourBy: "profile", // or "confidence", "importance"
    span: null, // {min, max}: first and last day a shown memory was created
    until: null, // ISO date: memories created later are hidden; null shows all
    entities: new Map(), // id -> entity node, filled while the layer is on
    entityEdges: [], // typed edges between two entities
    view: { nodes: [], links: [] }, // what the graph was last given
  };

  const colours = new Map();
  const colourOf = (profile) => colours.get(profile) || OTHER_COLOUR;
  const endId = (end) => (typeof end === "object" ? end.id : end);
  const isEntity = (node) => node.kind === "entity";
  const nodeOf = (id) => state.nodes.get(id) || state.entities.get(id);
  const radius = (node) =>
    isEntity(node)
      ? Math.min(2 + Math.sqrt(node.degree) * 0.6, 9)
      : Math.min(2.5 + Math.sqrt(node.degree) * 0.9, 14);
  const day = (date) => Math.floor(Date.parse(date) / DAY);

  // A memory is hidden while the timeline sits before the day it was made;
  // an entity is shown while any memory that mentions it is.
  function visible(node) {
    if (isEntity(node)) {
      return node.memories.some((id) => state.nodes.has(id) && visible(state.nodes.get(id)));
    }
    return !state.until || !node.created || node.created <= state.until;
  }

  // Where a memory sits between low (0) and high (1) on the chosen measure,
  // or null when it has no value for it.
  function level(node) {
    const value = node[state.colourBy];
    return typeof value === "number" ? Math.max(0, Math.min(1, value)) : null;
  }

  function fill(node) {
    if (state.colourBy === "profile") return colourOf(node.profile);
    const at = level(node);
    if (at === null) return OTHER_COLOUR;
    const { low, high } = RAMPS[state.colourBy];
    const mix = low.map((from, i) => Math.round(from + (high[i] - from) * at));
    return "rgb(" + mix.join(", ") + ")";
  }

  function linkVisible(link) {
    const from = nodeOf(endId(link.source));
    const to = nodeOf(endId(link.target));
    if (!from || !to || !visible(from) || !visible(to)) return false;
    return link.strength === undefined || link.strength >= state.minStrength;
  }

  const graph = ForceGraph()($("graph"))
    .backgroundColor(GROUND)
    .nodeId("id")
    .nodeLabel(() => "")
    .nodeCanvasObject(drawNode)
    .nodePointerAreaPaint((node, colour, ctx) => {
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius(node) + 2, 0, 2 * Math.PI);
      ctx.fill();
    })
    .linkColor(linkColour)
    .linkWidth((link) => (link.type === "contradicts" ? 1.5 : 0.7))
    .linkVisibility(linkVisible)
    .nodeVisibility(visible)
    .warmupTicks(80)
    .cooldownTime(6000)
    .onNodeHover(hover)
    .onNodeClick((node) => select(node.id, false))
    .onBackgroundClick(() => select(null))
    .onEngineStop(() => {
      if (!state.fitted) {
        state.fitted = true;
        fit();
      }
    });
  // A gentle pull to the middle keeps unlinked memories near the rest.
  function gravity(alpha) {
    for (const node of gravity.nodes) {
      node.vx -= node.x * 0.05 * alpha;
      node.vy -= node.y * 0.05 * alpha;
    }
  }
  gravity.initialize = (nodes) => {
    gravity.nodes = nodes;
  };
  graph.d3Force("gravity", gravity);

  // Ambient motion: once the layout has settled, a slow wave rolls through
  // the graph, so memories near each other sway together. Each memory is
  // held to the place it settled in by a soft spring, so the layout keeps its
  // shape however long the page stays open.
  function drift(alpha) {
    if (!drift.on) return;
    const settled = alpha < 0.05;
    const t = performance.now() / 1000;
    for (const node of drift.nodes) {
      if (!settled || node.homeX === undefined) {
        node.homeX = node.x;
        node.homeY = node.y;
        continue;
      }
      node.vx += Math.sin(t * 0.35 + node.homeY * 0.012) * 0.05 + (node.homeX - node.x) * 0.01;
      node.vy += Math.cos(t * 0.28 + node.homeX * 0.012) * 0.05 + (node.homeY - node.y) * 0.01;
    }
  }
  drift.initialize = (nodes) => {
    drift.nodes = nodes;
  };
  graph.d3Force("drift", drift);

  function setAmbient() {
    const small = graph.graphData().nodes.length <= MAX_AMBIENT_NODES;
    $("freeze-row").hidden = reducedMotion || !small;
    drift.on = !reducedMotion && small && !$("freeze").checked;
    // With no lower bound on its heat the layout never stops ticking, which
    // is what keeps the wave moving.
    graph
      .d3AlphaMin(drift.on ? 0 : 0.001)
      .cooldownTime(drift.on ? Infinity : 6000)
      .d3ReheatSimulation();
  }
  // Strong links pull memories together; weak ones barely move them, so the
  // clusters come from the relationships that matter.
  graph.d3Force("charge").strength(-110).distanceMax(260);
  graph
    .d3Force("link")
    .distance(34)
    .strength((link) => {
      const strength = link.strength === undefined ? 0.3 : link.strength;
      return 0.015 + 0.5 * strength * strength;
    });

  // Bring the whole view on screen, without blowing a small one up.
  function fit() {
    graph.zoomToFit(motion, 80);
    setTimeout(() => {
      if (graph.zoom() > MAX_FIT_ZOOM) graph.zoom(MAX_FIT_ZOOM, motion);
    }, motion + 50);
  }

  // Counts as a ring, one arc per [name, count] entry, starting at twelve
  // o'clock. `colourAt` gives the colour of the entry at an index.
  function donut(sources, colourAt, description) {
    const svgNode = (tag, attrs) => {
      const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
      return node;
    };
    const radius = 38;
    const around = 2 * Math.PI * radius;
    const total = sources.reduce((sum, source) => sum + source[1], 0) || 1;
    const gap = sources.length > 1 ? 2 : 0;
    const svg = svgNode("svg", { viewBox: "0 0 100 100", role: "img" });
    svg.setAttribute("aria-label", description);
    let start = 0;
    sources.forEach(([name, count], index) => {
      const length = (count / total) * around;
      const arc = svgNode("circle", {
        cx: 50,
        cy: 50,
        r: radius,
        fill: "none",
        stroke: colourAt(index),
        "stroke-width": 16,
        "stroke-dasharray": Math.max(length - gap, 0.5) + " " + around,
        "stroke-dashoffset": -start,
        transform: "rotate(-90 50 50)",
      });
      const title = svgNode("title", {});
      title.textContent = name + ": " + number(count);
      arc.append(title);
      svg.append(arc);
      start += length;
    });
    return svg;
  }

  function sourceKey(sources) {
    const list = Object.assign(document.createElement("ul"), { className: "source-list" });
    sources.forEach(([name, count], index) => {
      const item = document.createElement("li");
      item.title = name;
      const swatch = Object.assign(document.createElement("span"), { className: "swatch" });
      swatch.style.background = SOURCE_COLOURS[index] || OTHER_COLOUR;
      const label = Object.assign(document.createElement("span"), { className: "name", textContent: name });
      const figure = Object.assign(document.createElement("span"), {
        className: "count",
        textContent: number(count),
      });
      item.append(swatch, label, figure);
      list.append(item);
    });
    return list;
  }

  const json = (url) =>
    fetch(url).then((response) => (response.ok ? response.json() : Promise.reject(response.status)));
  // Search and entities take a JSON body, which no other web page can send here.
  const post = (url, body) =>
    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((response) => (response.ok ? response.json() : Promise.reject(response.status)));
  const text = (tag, className, value) =>
    Object.assign(document.createElement(tag), { className, textContent: value });
  const failed = (id) => () =>
    $(id).replaceChildren(text("p", "empty", "Could not be loaded. Reload the page to try again."));

  // The dashboard's own profile: its sources and latest memories.
  function loadOverview() {
    const stats = json("/api/stats")
      .then((stats) => {
        const sources = Object.entries(stats.sources || {}).sort((a, b) => b[1] - a[1]);
        $("sources-ring").replaceChildren(
          donut(sources, (index) => SOURCE_COLOURS[index] || OTHER_COLOUR, "Share of memories by source")
        );
        $("sources").replaceChildren(sourceKey(sources.slice(0, TOP_SOURCES)));
        $("sources-all").replaceChildren(sourceKey(sources));
        $("sources-more").hidden = sources.length <= TOP_SOURCES;
        if (!sources.length) $("sources").replaceChildren(text("p", "empty", "No memories yet."));
      })
      .catch(failed("sources"));

    const recent = loadRecent();

    const activity = json("/api/audit?limit=50")
      .then((events) => {
        $("activity").replaceChildren(
          ...events.map((event) => {
            const button = document.createElement("button");
            button.type = "button";
            if (event.resource_id) button.dataset.id = event.resource_id;
            const outcome = event.outcome && event.outcome !== "success" ? " (" + event.outcome + ")" : "";
            const when = String(event.created_at || "").slice(0, 16).replace("T", " ");
            const what = event.resource_id ? String(event.resource_id).slice(0, 8) : "";
            button.append(
              text("span", "first", String(event.operation || "event") + outcome),
              text("span", "when", [when, what].filter(Boolean).join(", "))
            );
            button.addEventListener("click", () => select(event.resource_id));
            const item = document.createElement("li");
            item.append(button);
            return item;
          })
        );
        if (!events.length) $("activity").replaceChildren(text("li", "empty", "No activity recorded yet."));
        markRecent();
      })
      .catch(failed("activity"));
    return Promise.all([stats, recent, activity]);
  }

  // Recent memories arrive a batch at a time: the first on load, the next
  // each time the window is scrolled to its end.
  const recentState = { loaded: 0, total: Infinity, busy: false };
  function loadRecent() {
    if (recentState.busy || recentState.loaded >= recentState.total) return Promise.resolve();
    recentState.busy = true;
    return fetch("/api/graph/recent?offset=" + recentState.loaded + "&limit=50")
      .then((response) => (response.ok ? response.json() : Promise.reject(response.status)))
      .then((data) => {
        recentState.total = data.total;
        recentState.loaded += data.memories.length;
        if (!data.memories.length) recentState.total = recentState.loaded;
        $("recent").append(
          ...data.memories.map((memory) => {
            const button = document.createElement("button");
            button.type = "button";
            button.dataset.id = memory.id;
            button.title = memory.label;
            const when = String(memory.created_at || "").slice(0, 16).replace("T", " ");
            button.append(
              text("span", "first", memory.label),
              text("span", "when", [when, memory.source].filter(Boolean).join(", "))
            );
            button.addEventListener("click", () => select(memory.id));
            const item = document.createElement("li");
            item.append(button);
            return item;
          })
        );
        if (!recentState.total) $("recent").replaceChildren(text("li", "empty", "No memories yet."));
        markRecent();
      })
      .catch(() => {
        if (!recentState.loaded) failed("recent")();
      })
      .finally(() => {
        recentState.busy = false;
      });
  }
  $("recent").parentElement.addEventListener("scroll", (event) => {
    const box = event.currentTarget;
    if (box.scrollTop + box.clientHeight >= box.scrollHeight - 80) loadRecent();
  });

  // A row in Recent memories or Activity opens its memory, which it can do
  // only while that memory is in the graph.
  function markRecent() {
    for (const button of $("side").querySelectorAll("button")) {
      button.disabled = !state.nodes.has(button.dataset.id);
    }
  }

  // The graph gives up the width of the panel while a memory is open.
  function resize() {
    const panel = $("panel");
    const taken = panel.hidden || window.innerWidth < 900 ? 0 : panel.offsetWidth;
    graph.width(window.innerWidth - taken).height(window.innerHeight);
  }

  function redraw() {
    graph
      .nodeCanvasObject(graph.nodeCanvasObject())
      .nodeVisibility(graph.nodeVisibility())
      .linkColor(graph.linkColor())
      .linkVisibility(graph.linkVisibility());
  }

  // The memory whose links are emphasised, if any: hover wins over selection.
  function centre() {
    return state.hovered || state.selected;
  }

  // Ids that stay bright; everything else dims. Null means nothing is dimmed.
  function focus() {
    const id = centre();
    if (id && nodeOf(id)) {
      const ids = new Set([id]);
      for (const other of state.neighbours.get(id) || []) ids.add(other.id);
      return ids;
    }
    return state.matches;
  }

  function drawNode(node, ctx, scale) {
    const lit = focus();
    const dim = lit && !lit.has(node.id);
    const r = radius(node);
    ctx.globalAlpha = dim ? 0.12 : 1;
    ctx.beginPath();
    if (isEntity(node)) {
      // Entities are hollow diamonds, so they never read as memories.
      ctx.moveTo(node.x, node.y - r);
      ctx.lineTo(node.x + r, node.y);
      ctx.lineTo(node.x, node.y + r);
      ctx.lineTo(node.x - r, node.y);
      ctx.closePath();
      ctx.fillStyle = GROUND;
      ctx.fill();
      ctx.lineWidth = (node.id === state.selected ? 2.5 : 1.2) / scale;
      ctx.strokeStyle = node.id === state.selected ? GOLD : ENTITY_COLOUR;
    } else {
      ctx.arc(node.x, node.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = fill(node);
      ctx.fill();
      ctx.lineWidth = (node.id === state.selected ? 2.5 : 1.5) / scale;
      ctx.strokeStyle = node.id === state.selected ? GOLD : GROUND;
    }
    ctx.stroke();

    const preview = !isEntity(node) && 2 * r * scale >= PREVIEW_PIXELS;
    if (preview) drawPreview(node, ctx, r);
    const named =
      node.id === state.selected ||
      node.id === state.hovered ||
      (scale >= LABEL_ZOOM && !dim) ||
      (state.matches && state.matches.size <= 12 && state.matches.has(node.id));
    if (named && !preview) {
      const size = 11 / scale;
      ctx.font = size + "px Arial, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const text = node.label.length > 44 ? node.label.slice(0, 43) + "…" : node.label;
      ctx.lineWidth = 3 / scale;
      ctx.strokeStyle = GROUND;
      ctx.strokeText(text, node.x, node.y + r + 2 / scale);
      ctx.fillStyle = INK;
      ctx.fillText(text, node.x, node.y + r + 2 / scale);
    }
    ctx.globalAlpha = 1;
  }

  // The first line of a memory, wrapped to the shape of its dot. Type is
  // sized from the dot, so the wrapping is worked out once and kept.
  function drawPreview(node, ctx, r) {
    const size = r * 0.16;
    const lineHeight = size * 1.2;
    ctx.font = "500 " + size + "px Arial, sans-serif";
    if (!node.preview) {
      const rows = 7;
      const words = node.label.split(/\s+/);
      const lines = [];
      for (let row = 0; row < rows && words.length; row++) {
        const y = (row - (rows - 1) / 2) * lineHeight;
        const room = 2 * Math.sqrt(r * r - y * y) * 0.86;
        let line = words.shift();
        while (words.length && ctx.measureText(line + " " + words[0]).width <= room) {
          line += " " + words.shift();
        }
        if (row === rows - 1 && words.length) line += "\u2026";
        while (line.length > 1 && ctx.measureText(line).width > room) {
          line = line.slice(0, -2) + "\u2026";
        }
        lines.push(line);
      }
      node.preview = lines;
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    // Dark type on the bright end of a ramp, white everywhere else.
    ctx.fillStyle = state.colourBy !== "profile" && level(node) > 0.5 ? GROUND : "#ffffff";
    node.preview.forEach((line, row) => {
      ctx.fillText(line, node.x, node.y + (row - (node.preview.length - 1) / 2) * lineHeight);
    });
  }

  function linkColour(link) {
    const rgb = link.type === "contradicts" ? CONTRADICTS : LINK;
    const base =
      link.type === "contradicts" ? 0.85 : link.strength === undefined ? 0.14 : 0.05 + 0.3 * link.strength;
    const id = centre();
    if (id && nodeOf(id)) {
      const touches = endId(link.source) === id || endId(link.target) === id;
      return "rgba(" + rgb + ", " + (touches ? Math.max(base, 0.6) : base * 0.25) + ")";
    }
    if (state.matches) return "rgba(" + rgb + ", " + base * 0.4 + ")";
    return "rgba(" + rgb + ", " + base + ")";
  }

  function indexNeighbours() {
    state.neighbours = new Map();
    const add = (from, to, link) => {
      if (!state.neighbours.has(from)) state.neighbours.set(from, []);
      state.neighbours.get(from).push({ id: to, type: link.type, strength: link.strength });
    };
    for (const link of state.links) {
      if (link.strength < state.minStrength) continue;
      add(link.source, link.target, link);
      add(link.target, link.source, link);
    }
    for (const link of entityLinks()) {
      add(link.source, link.target, link);
      add(link.target, link.source, link);
    }
  }

  // The entity layer's links: one per mention of an entity by a memory in the
  // graph, plus the typed edges between entities. Empty while the layer is off.
  function entityLinks() {
    const links = [];
    for (const entity of state.entities.values()) {
      for (const id of entity.memories) {
        if (state.nodes.has(id)) links.push({ source: id, target: entity.id, type: "mentions" });
      }
    }
    for (const edge of state.entityEdges) {
      if (state.entities.has(edge.source) && state.entities.has(edge.target)) links.push({ ...edge });
    }
    return links;
  }

  // Ids within `depth` hops of `root`, following the links currently visible.
  function neighbourhood(root, depth) {
    const ids = new Set([root]);
    let edge = [root];
    for (let hop = 0; hop < depth; hop++) {
      const next = [];
      for (const id of edge) {
        for (const other of state.neighbours.get(id) || []) {
          if (!ids.has(other.id)) {
            ids.add(other.id);
            next.push(other.id);
          }
        }
      }
      edge = next;
    }
    return ids;
  }

  // Hand force-graph the nodes and links of the current view. Node objects
  // are reused so that memories keep their position between views.
  function rebuild() {
    indexNeighbours();
    if (state.local && !nodeOf(state.local.root)) state.local = null;
    const ids = state.local ? neighbourhood(state.local.root, state.local.depth) : null;
    const nodes = [];
    for (const node of state.nodes.values()) if (!ids || ids.has(node.id)) nodes.push(node);
    for (const entity of state.entities.values()) {
      entity.degree = entity.memories.filter((id) => state.nodes.has(id)).length;
      if (entity.degree && (!ids || ids.has(entity.id))) nodes.push(entity);
    }
    const links = [];
    for (const link of state.links.concat(entityLinks())) {
      if (!ids || (ids.has(link.source) && ids.has(link.target))) links.push({ ...link });
    }
    state.fitted = false;
    state.view = { nodes, links };
    graph.graphData({ nodes, links });
    setAmbient();
    setTimeout(fit, 300);
    setTimeout(fit, 2500);
    describe();
  }

  // The counts under the header: the memories on screen, the connections
  // between them and, while the layer is on, the entities. Mentions of an
  // entity are not counted as connections.
  function describe() {
    const shown = new Set();
    for (const node of state.view.nodes) if (!isEntity(node) && visible(node)) shown.add(node.id);
    let linkCount = 0;
    for (const link of state.view.links) {
      if (link.strength !== undefined && shown.has(endId(link.source)) && shown.has(endId(link.target))) {
        linkCount++;
      }
    }
    const lines = [
      plural(shown.size, "memory", "memories"),
      plural(linkCount, "connection", "connections"),
    ];
    // The third line appears while the entity layer is on.
    if ($("entities").checked) {
      const entities = state.view.nodes.filter((node) => isEntity(node) && visible(node)).length;
      lines.push(plural(entities, "entity", "entities"));
    }
    $("summary").textContent = lines.join("\n");

    const local = $("local");
    local.hidden = !state.local;
    if (state.local) {
      const root = nodeOf(state.local.root);
      $("local-text").textContent =
        plural(state.local.depth, "hop", "hops") + " around “" + root.label + "”";
    }
    for (const button of $("depth").children) {
      const on = !!state.local && String(state.local.depth) === button.dataset.depth;
      button.setAttribute("aria-pressed", String(on));
    }

    let notice = "";
    if (state.shown.size === 0) notice = "Turn on a profile to see its memories.";
    else if (state.nodes.size === 0) notice = "No memories here yet. Store one and it appears in this graph.";
    else if (state.truncated)
      notice =
        "Showing the " + number(state.nodes.size) + " best-connected of " +
        number(state.totalNodes) + " memories.";
    else if (state.links.length === 0) notice = "None of these memories are connected to each other yet.";
    $("notice").textContent = notice;
    $("notice").hidden = !notice;
  }

  function hover(node) {
    state.hovered = node ? node.id : null;
    $("graph").style.cursor = node ? "pointer" : "";
    const tip = $("tip");
    tip.hidden = !node;
    if (node) {
      const links = (state.neighbours.get(node.id) || []).length;
      tip.replaceChildren(
        document.createTextNode(node.label),
        Object.assign(document.createElement("span"), {
          className: "where",
          textContent: isEntity(node)
            ? "Entity (" + node.entityType + "), mentioned by " + plural(links, "memory", "memories")
            : node.profile + ", " + plural(links, "connection", "connections"),
        })
      );
    }
    redraw();
  }

  document.addEventListener("mousemove", (event) => {
    const tip = $("tip");
    if (tip.hidden) return;
    const x = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    const y = Math.min(event.clientY + 16, window.innerHeight - tip.offsetHeight - 8);
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  });

  // Select a memory and open its panel; null clears the selection.
  function select(id, moveTo = true) {
    state.selected = id && nodeOf(id) ? id : null;
    const panel = $("panel");
    panel.hidden = !state.selected;
    resize();
    if (!state.selected) return redraw();

    const node = nodeOf(id);
    if (state.local && !neighbourhood(state.local.root, state.local.depth).has(id)) {
      state.local.root = id;
      rebuild();
    }
    if (moveTo && node.x !== undefined) graph.centerAt(node.x, node.y, motion);

    const dot = Object.assign(document.createElement("span"), { className: "dot" });
    dot.style.setProperty("--dot", isEntity(node) ? ENTITY_COLOUR : colourOf(node.profile));
    $("panel-meta").replaceChildren(
      dot,
      document.createTextNode(isEntity(node) ? "Entity, " + node.entityType : node.profile)
    );
    $("panel-summaries").replaceChildren();
    const tags = node.tags.slice(0, MAX_TAGS);
    if (node.tags.length > MAX_TAGS) tags.push("and " + (node.tags.length - MAX_TAGS) + " more");
    $("panel-tags").replaceChildren(
      ...tags.map((tag) => Object.assign(document.createElement("span"), { textContent: tag }))
    );
    $("panel-content").textContent = "Loading";
    panel.scrollTop = 0;

    const linked = (state.neighbours.get(id) || []).slice().sort((a, b) => b.strength - a.strength);
    $("panel-links-title").textContent = linked.length
      ? plural(linked.length, "connection", "connections")
      : "No connections";
    $("panel-links").replaceChildren(
      ...linked.map((other) => {
        const button = document.createElement("button");
        button.type = "button";
        const kind = Object.assign(document.createElement("span"), {
          className: "kind" + (other.type === "contradicts" ? " contradicts" : ""),
          textContent:
            other.strength === undefined
              ? isEntity(nodeOf(other.id))
                ? "entity, " + nodeOf(other.id).entityType
                : other.type.replace(/_/g, " ")
              : other.type.replace(/_/g, " ") + ", strength " + other.strength.toFixed(2),
        });
        button.append(nodeOf(other.id).label, kind);
        button.addEventListener("click", () => select(other.id));
        const item = document.createElement("li");
        item.append(button);
        return item;
      })
    );
    redraw();

    if (isEntity(node)) {
      $("panel-content").textContent =
        node.label + " is mentioned by " + plural(linked.length, "memory", "memories") + " in this graph.";
      return;
    }

    const url = "/api/graph/memory/" + encodeURIComponent(id) +
      "?profile=" + encodeURIComponent(node.profile);
    loadSummaries(id, node.profile);
    fetch(url)
      .then((response) => (response.ok ? response.json() : Promise.reject(response.status)))
      .then((memory) => {
        if (state.selected !== id) return;
        const facts = [node.profile];
        if (memory.source) facts.push(memory.source);
        if (memory.created_at) facts.push(String(memory.created_at).slice(0, 10));
        $("panel-meta").replaceChildren(dot, document.createTextNode(facts.join(", ")));
        $("panel-content").replaceChildren(renderMarkdown(memory.content));
      })
      .catch(() => {
        if (state.selected === id)
          $("panel-content").textContent =
            "The text of this memory could not be loaded. Reload the page and select it again.";
      });
  }

  // Topic summaries that cite the selected memory, each folded shut.
  function loadSummaries(id, profile) {
    const url = "/api/graph/memory/" + encodeURIComponent(id) +
      "/summaries?profile=" + encodeURIComponent(profile);
    const heading = Object.assign(document.createElement("h2"), { textContent: "Topic summaries" });
    const note = (message) =>
      $("panel-summaries").replaceChildren(
        heading,
        Object.assign(document.createElement("p"), { className: "empty", textContent: message })
      );
    fetch(url)
      .then((response) => (response.ok ? response.json() : Promise.reject(response.status)))
      .then((summaries) => {
        if (state.selected !== id) return;
        if (!summaries.length) return note("No topic summary cites this memory.");
        $("panel-summaries").replaceChildren(
          heading,
          ...summaries.map((summary) => {
            const title = document.createElement("summary");
            const facts = [summary.status, summary.updated].filter(Boolean).join(", ");
            title.append(
              summary.topic || "Untitled topic",
              Object.assign(document.createElement("span"), { textContent: facts ? "  " + facts : "" })
            );
            const body = Object.assign(document.createElement("div"), { className: "markdown" });
            body.append(renderMarkdown(summary.content));
            const item = document.createElement("details");
            item.append(title, body);
            return item;
          })
        );
      })
      .catch(() => {
        if (state.selected === id) note("The topic summaries could not be loaded.");
      });
  }

  function profileItem(profile) {
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-pressed", String(state.shown.has(profile.name)));
    button.style.setProperty("--dot", colourOf(profile.name));
    for (const [className, text] of [
      ["dot", ""],
      ["name", profile.name],
      ["count", number(profile.count)],
    ]) {
      button.append(Object.assign(document.createElement("span"), { className, textContent: text }));
    }
    button.title = (state.shown.has(profile.name) ? "Hide " : "Show ") + profile.name;
    button.addEventListener("click", () => {
      const shown = new Set(state.shown);
      if (shown.has(profile.name)) shown.delete(profile.name);
      else shown.add(profile.name);
      load(state.profiles.map((p) => p.name).filter((name) => shown.has(name)));
    });
    const item = document.createElement("li");
    item.append(button);
    return item;
  }

  // The window lists the profiles with the most memories; the rest are one
  // click away in a dialog that lists them all.
  function renderProfiles() {
    const bySize = state.profiles.slice().sort((a, b) => b.count - a.count);
    const filled = bySize.filter((profile) => profile.count > 0);
    $("profiles").replaceChildren(...bySize.slice(0, TOP_PROFILES).map(profileItem));
    $("profiles-all").replaceChildren(...bySize.map(profileItem));
    $("profiles-more").hidden = bySize.length <= TOP_PROFILES;
    $("profile-ring").replaceChildren(
      donut(
        filled.map((profile) => [profile.name, profile.count]),
        (index) => colourOf(filled[index].name),
        "Share of memories by profile"
      )
    );
    const every = $("profiles-every");
    every.checked = state.profiles.every((profile) => state.shown.has(profile.name));
    every.indeterminate = !every.checked && state.shown.size > 0;
  }

  // "Select all" in the window that lists every profile shows them all, or
  // none. Nothing but this click reads every profile at once.
  $("profiles-every").addEventListener("change", (event) => {
    load(event.target.checked ? state.profiles.map((profile) => profile.name) : []);
  });

  // Fetch the graph of the given profiles; null means the dashboard's own.
  // Only the answer to the latest request is used: a slow earlier one must
  // not replace what was asked for after it.
  let requested = 0;
  function load(names) {
    const turn = ++requested;
    const query = names ? "?profiles=" + names.map(encodeURIComponent).join(",") : "";
    if (names) history.replaceState(null, "", location.pathname + query);
    return fetch("/api/graph" + query)
      .then((response) => (response.ok ? response.json() : Promise.reject(response.status)))
      .then((data) => {
        if (turn !== requested) return;
        state.profiles = data.profiles;
        state.profiles.forEach((profile, index) => {
          colours.set(profile.name, PROFILE_COLOURS[index] || OTHER_COLOUR);
        });
        state.shown = new Set(data.shown);
        const known = state.nodes;
        state.nodes = new Map();
        for (const node of data.nodes) {
          const old = known.get(node.id);
          state.nodes.set(node.id, old ? Object.assign(old, node) : node);
        }
        state.links = data.links;
        state.truncated = data.truncated;
        state.totalNodes = data.total_nodes;
        setSpan();
        renderProfiles();
        markRecent();
        rebuild();
        search();
        if (state.selected && !nodeOf(state.selected)) select(null);
        progress(40);
        if ($("entities").checked) return loadEntities();
      })
      .catch((error) => {
        console.error(error);
        if (turn !== requested) return;
        $("summary").textContent = "The graph could not be loaded";
        $("notice").textContent =
          "The dashboard did not answer. Check that it is still running, then reload the page.";
        $("notice").hidden = false;
      });
  }

  // As you type: an instant filter on first lines and tags, done in the page.
  function search() {
    const query = $("search").value.trim().toLowerCase();
    if (!query) {
      state.matches = null;
      $("search-count").textContent = "";
    } else {
      state.matches = new Set();
      for (const node of state.nodes.values()) {
        const hit =
          node.label.toLowerCase().includes(query) ||
          node.tags.some((tag) => tag.toLowerCase().includes(query));
        if (hit) state.matches.add(node.id);
      }
      $("search-count").textContent = state.matches.size
        ? plural(state.matches.size, "first line or tag matches", "first lines or tags match")
        : "No first line or tag matches";
    }
    redraw();
  }

  // Hybrid search has its own window, opened by the tick box: Ogham's search
  // by meaning and keywords over the profiles in the graph. The matches
  // light up and are listed best first.
  // The button at the end of the box asks the question (an arrow) or, once
  // that question has been asked, clears it (a cross).
  let question = null;
  function setAsked(query) {
    question = query;
    const clear = question !== null && $("hybrid-query").value.trim() === question;
    $("hybrid-go").classList.toggle("asked", clear);
    $("hybrid-go").setAttribute("aria-label", clear ? "Clear the question" : "Ask");
  }

  // Back to the dashboard as it was before the question: no results, nothing
  // lit up, and the filter box in charge of the highlights again.
  function clearQuestion() {
    $("hybrid-query").value = "";
    $("search-status").textContent = "";
    $("search-results").replaceChildren();
    setAsked(null);
    search();
  }

  function hybridSearch() {
    const query = $("hybrid-query").value.trim();
    if (!query) return;
    setAsked(query);
    $("search-status").textContent = "Searching";
    $("search-results").replaceChildren();
    const shown = state.profiles.map((p) => p.name).filter((name) => state.shown.has(name));
    post("/api/graph/search", { q: query, profiles: shown })
      .then((results) => {
        if (!$("hybrid").checked || question !== query) return;
        state.matches = new Set(results.map((r) => r.id).filter((id) => state.nodes.has(id)));
        $("search-status").textContent = results.length
          ? plural(results.length, "best match", "best matches") + ", best first"
          : "Nothing matches";
        $("search-results").replaceChildren(
          ...results.map((result) => {
            const button = Object.assign(document.createElement("button"), {
              type: "button",
              title: result.label,
              disabled: !state.nodes.has(result.id),
            });
            button.append(
              text("span", "first", result.label),
              text("span", "when", result.profile || "")
            );
            button.addEventListener("click", () => select(result.id));
            const item = document.createElement("li");
            item.append(button);
            return item;
          })
        );
        $("search-results").scrollTop = 0;
        redraw();
      })
      .catch(() => {
        $("search-status").textContent =
          "The search failed. Check that the embedding provider is reachable, then press Enter again.";
      });
  }

  $("search").addEventListener("input", search);
  $("search").addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || !state.matches || !state.matches.size) return;
    select(state.matches.values().next().value);
  });
  $("hybrid-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (question !== null && $("hybrid-query").value.trim() === question) clearQuestion();
    else hybridSearch();
  });
  // Pressing Enter always asks; only the button clears.
  $("hybrid-query").addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    hybridSearch();
  });
  // Editing the question turns the cross back into the arrow.
  $("hybrid-query").addEventListener("input", () => setAsked(question));
  $("hybrid").addEventListener("change", (event) => {
    $("finder").hidden = !event.target.checked;
    if (event.target.checked) {
      $("hybrid-query").value = $("search").value;
      $("hybrid-query").focus();
    } else {
      clearQuestion();
    }
  });

  // Colour by: profile, or a ramp over one number. Chosen in its own window.
  function setColourBy(value) {
    state.colourBy = value;
    for (const button of $("colour-options").querySelectorAll("button")) {
      const on = button.dataset.colour === value;
      button.setAttribute("aria-pressed", String(on));
      if (on) $("colour-more").textContent = button.firstChild.textContent.trim();
    }
    redraw();
  }
  $("colour-options").addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button) return;
    setColourBy(button.dataset.colour);
    $("colour-dialog").close();
  });
  setColourBy("profile");

  // Timeline: the slider counts days from the first memory to the last.
  function setSpan() {
    const days = [];
    for (const node of state.nodes.values()) if (node.created) days.push(day(node.created));
    state.span = days.length ? { min: Math.min(...days), max: Math.max(...days) } : null;
    const length = state.span ? state.span.max - state.span.min : 0;
    const slider = $("until");
    const atEnd = !state.until;
    slider.max = length;
    if (atEnd) slider.value = length;
    slider.disabled = $("play").disabled = length === 0;
    setUntil();
  }

  function setUntil() {
    const slider = $("until");
    const atEnd = !state.span || Number(slider.value) >= Number(slider.max);
    state.until = atEnd
      ? null
      : new Date((state.span.min + Number(slider.value)) * DAY).toISOString().slice(0, 10);
    // At the right-hand end the label is the day of the newest memory.
    $("until-value").textContent =
      state.until || (state.span ? new Date(state.span.max * DAY).toISOString().slice(0, 10) : "");
    describe();
    redraw();
  }

  let playing = null;
  function stopPlaying() {
    clearInterval(playing);
    playing = null;
    $("play").textContent = "Play";
  }
  $("until").addEventListener("input", () => {
    stopPlaying();
    setUntil();
  });
  // Play grows the graph from its first day to its last in about eight
  // seconds, however many days that is.
  $("play").addEventListener("click", () => {
    if (playing) return stopPlaying();
    const slider = $("until");
    const length = Number(slider.max);
    if (Number(slider.value) >= length) slider.value = 0;
    const step = Math.max(1, Math.ceil(length / 130));
    $("play").textContent = "Pause";
    playing = setInterval(() => {
      slider.value = Math.min(length, Number(slider.value) + step);
      setUntil();
      if (Number(slider.value) >= length) stopPlaying();
    }, Math.max(60, Math.min(600, (8000 * step) / length)));
  });

  // Entity layer: the people, tools and files that two or more memories share.
  function loadEntities() {
    const shown = state.profiles.map((p) => p.name).filter((name) => state.shown.has(name));
    const count = $("entities-count");
    count.hidden = true;
    // The page names the memories it shows, so the server need not work them out again.
    return post("/api/graph/entities", { profiles: shown, memory_ids: [...state.nodes.keys()] })
      .then((data) => {
        if (!$("entities").checked) return;
        const known = state.entities;
        state.entities = new Map();
        for (const entity of data.entities) {
          const node = {
            id: entity.id,
            kind: "entity",
            label: entity.name,
            entityType: entity.type,
            memories: entity.memories,
            tags: [],
            degree: entity.memories.length,
          };
          const old = known.get(entity.id);
          state.entities.set(entity.id, old ? Object.assign(old, node) : node);
        }
        state.entityEdges = data.edges;
        // The header carries the count; this line is only for trouble.
        count.hidden = true;
        rebuild();
      })
      .catch(() => {
        count.hidden = false;
        count.textContent = "The entities could not be loaded. Untick and tick the box to try again.";
      });
  }

  $("entities").addEventListener("change", (event) => {
    if (event.target.checked) return loadEntities();
    state.entities = new Map();
    state.entityEdges = [];
    $("entities-count").hidden = true;
    if (state.selected && !nodeOf(state.selected)) select(null);
    rebuild();
  });

  $("strength").addEventListener("input", (event) => {
    state.minStrength = Number(event.target.value);
    $("strength-value").textContent = state.minStrength.toFixed(2);
    if (state.local) rebuild();
    else {
      indexNeighbours();
      redraw();
    }
  });

  $("depth").addEventListener("click", (event) => {
    const depth = Number(event.target.dataset.depth);
    if (!depth || !state.selected) return;
    state.local = { root: state.selected, depth };
    rebuild();
  });

  $("local-exit").addEventListener("click", () => {
    state.local = null;
    rebuild();
  });

  // "Show all" opens a window in the middle of the page. It closes on its
  // Close button, on Escape, or on a click on the dimmed area around it.
  for (const name of ["profiles", "sources", "colour"]) {
    const dialog = $(name + "-dialog");
    const opener = $(name + "-more");
    if (opener) opener.addEventListener("click", () => dialog.showModal());
    dialog.querySelector(".close").addEventListener("click", () => dialog.close());
    dialog.addEventListener("click", (event) => {
      if (event.target === dialog) dialog.close();
    });
  }
  $("freeze").addEventListener("change", setAmbient);
  $("panel-close").addEventListener("click", () => select(null));
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") select(null);
  });
  window.addEventListener("resize", resize);

  // The loading screen: a bar that fills as each part arrives, and a tip that
  // changes every few seconds, starting from a random one.
  const TIPS = [
    "Click a memory to read it and see what it is connected to.",
    "Bigger bubbles are memories with more connections.",
    "Red connections join memories that contradict each other.",
    "Press Enter in “Search memories” to open the first match.",
    "Hybrid search finds memories by meaning as well as by keywords.",
    "Raise “Minimum connection strength” to hide weak connections.",
    "Press Play to watch your memories arrive in the order they were stored.",
    "Open a memory and choose 1, 2 or 3 hops to see only its neighbourhood.",
    "Click a profile in the Profiles window to hide or show its memories.",
    "“Colour by” can show the confidence or the importance of each memory.",
    "“Freeze Graph” stops the slow drift of the bubbles.",
    "Press Escape to close the memory you have open.",
    "The earlier statistics page is still at /overview.",
    "“ogham dashboard --profile NAME” opens the dashboard on another profile.",
    "“ogham search \"your question\"” runs a hybrid search from the terminal.",
    "“ogham hooks install” makes your AI client recall memories when a session starts.",
    "Ogham's hooks mask API keys, tokens and passwords before anything is stored.",
    "store_decision keeps the reasoning and the alternatives next to the decision.",
    "reinforce_memory raises a memory's confidence; contradict_memory lowers it.",
    "Pass several names in “profiles” to hybrid_search to search them together.",
    "link_unlinked connects memories that have no connections yet.",
    "suggest_connections finds memories that mention the same entities.",
    "compile_wiki turns the memories of one tag into a single summary page.",
    "set_profile_ttl makes the memories of a profile expire after a number of days.",
    "“ogham health” scores your memory store on eight dimensions.",
    "“ogham export --format okf” writes a profile as a folder of Markdown files.",
  ];
  let tipAt = Math.floor(Math.random() * TIPS.length);
  function nextTip() {
    $("loading-tip").textContent = "Tip: " + TIPS[tipAt % TIPS.length];
    tipAt += 1;
  }
  nextTip();
  const tips = setInterval(nextTip, 5000);

  let filled = 0;
  function progress(add) {
    if (!document.body.classList.contains("loading")) return;
    filled = Math.min(100, filled + add);
    $("loading-fill").style.width = filled + "%";
    $("loading-bar").setAttribute("aria-valuenow", String(filled));
  }
  progress(5);

  const asked = new URLSearchParams(location.search).get("profiles");
  // Everything is fetched and laid out behind the loading screen, then shown
  // at once. The short wait lets the graph settle into view and the bar fill.
  Promise.all([
    load(asked === null ? null : asked.split(",").filter(Boolean)).then(() => progress(25)),
    loadOverview().then(() => progress(20)),
  ]).then(() => {
    progress(100);
    setTimeout(() => {
      clearInterval(tips);
      document.body.classList.remove("loading");
    }, 800);
  });
})();
