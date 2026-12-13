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
  // A memory shows its first line inside the dot once the dot is this many
  // pixels across on screen.
  const PREVIEW_PIXELS = 40;
  const LABEL_ZOOM = 1.8;
  const MAX_FIT_ZOOM = 2;
  const TOP_PROFILES = 3;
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
    selected: null,
    hovered: null,
    matches: null, // Set of ids matching the search, or null
    neighbours: new Map(), // id -> [{id, type, strength}]
    fitted: false,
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

  function linkVisible(link) {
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

  // Search and entities take a JSON body, which no other web page can send here.
  const post = (url, body) =>
    fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then((response) => (response.ok ? response.json() : Promise.reject(response.status)));
  const text = (tag, className, value) =>
    Object.assign(document.createElement(tag), { className, textContent: value });

  function resize() {
    graph.width(window.innerWidth).height(window.innerHeight);
  }

  function redraw() {
    graph
      .nodeCanvasObject(graph.nodeCanvasObject())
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
      ctx.fillStyle = colourOf(node.profile);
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
    ctx.fillStyle = "#ffffff";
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

  // Hand force-graph the nodes and links of the current view. Node objects
  // are reused so that memories keep their position between views.
  function rebuild() {
    indexNeighbours();
    const nodes = [...state.nodes.values()];
    for (const entity of state.entities.values()) {
      entity.degree = entity.memories.filter((id) => state.nodes.has(id)).length;
      if (entity.degree) nodes.push(entity);
    }
    const links = state.links.concat(entityLinks()).map((link) => ({ ...link }));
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
    const memories = state.view.nodes.filter((node) => !isEntity(node)).length;
    const linkCount = state.view.links.filter((link) => link.strength !== undefined).length;
    const lines = [
      plural(memories, "memory", "memories"),
      plural(linkCount, "connection", "connections"),
    ];
    // The third line appears while the entity layer is on.
    if ($("entities").checked) {
      lines.push(plural(state.view.nodes.length - memories, "entity", "entities"));
    }
    $("summary").textContent = lines.join("\n");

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

  // Select a memory, which keeps it and its connections lit; null clears
  // the selection.
  function select(id, moveTo = true) {
    state.selected = id && nodeOf(id) ? id : null;
    const node = state.selected && nodeOf(id);
    if (node && moveTo && node.x !== undefined) graph.centerAt(node.x, node.y, motion);
    redraw();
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
        renderProfiles();
        rebuild();
        search();
        if (state.selected && !nodeOf(state.selected)) select(null);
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
    indexNeighbours();
    redraw();
  });

  // "Show all" opens a window in the middle of the page. It closes on its
  // Close button, on Escape, or on a click on the dimmed area around it.
  const dialog = $("profiles-dialog");
  $("profiles-more").addEventListener("click", () => dialog.showModal());
  dialog.querySelector(".close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  $("freeze").addEventListener("change", setAmbient);
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") select(null);
  });
  window.addEventListener("resize", resize);

  const asked = new URLSearchParams(location.search).get("profiles");
  // Everything is fetched and laid out behind "Loading dashboard...", then
  // shown at once. The short wait lets the graph settle into view first.
  load(asked === null ? null : asked.split(",").filter(Boolean)).then(() =>
    setTimeout(() => document.body.classList.remove("loading"), 800)
  );
})();
