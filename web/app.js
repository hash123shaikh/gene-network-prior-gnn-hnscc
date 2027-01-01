const $ = id => document.getElementById(id);
const NETS = ["real", "shuffled", "none"], NET = { real: "Real network", shuffled: "Shuffled network", none: "No network" };
const MODEL = { gcn: "GCN", gat: "GAT", sage: "GraphSAGE", gcnpool: "Pooled GCN", gcn_reactome: "GCN with Reactome", eplasso: "Gene-pair Cox model" };
const SIZES = [330, 1000, 3000, 6000];
const HELP = { helps: ["✓", "helps", "real"], partly: ["~", "sometimes", "ink"], "no help": ["✗", "no help", "none"] };
const signed = (v, d = 3) => { const s = Math.abs(v).toFixed(d); return (Number(s) === 0 ? "" : v < 0 ? "−" : "+") + s; };
const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
const press = (box, key, name = "key") => { for (const b of box.querySelectorAll("button")) if (b.dataset[name]) b.setAttribute("aria-pressed", b.dataset[name] === String(key)); };
const phone = matchMedia("(max-width: 700px)");
const many = (n, word) => `${n || "no"} ${word}${n === 1 ? "" : "s"}`;

const root = document.documentElement, themeButton = $("theme");
const nameTheme = () => { themeButton.textContent = root.dataset.theme === "dark" ? "Light mode" : "Dark mode"; };
nameTheme();
themeButton.onclick = () => { localStorage.setItem("theme", root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark"); nameTheme(); };

let study, G, partners, order, visible = [], gene, net = "real";
const now = { model: "gcn", time: "before", signal: "pairs", genes: "2000", training: "main", size: 0, gnn: "gcn", axis: "links" };

// ---- 1: the list of genes ------------------------------------------------------------------------------------------
function showList() {
  const text = $("find").value.trim().toUpperCase();
  visible = order[$("sort").value].filter(i => G.names[i].toUpperCase().includes(text));
  $("count").textContent = visible.length ? `${visible.length.toLocaleString("en")} gene${visible.length > 1 ? "s" : ""}, with their number of links` : "This gene is not among the 2,000 that the models use. Try another name.";
  $("list").innerHTML = visible.map(i => `<li><button type="button" data-id="${i}"><span>${G.names[i]}</span><span>${G.links[i]}</span></button></li>`).join("");
  mark();
}
function mark() {
  const list = $("list");
  list.querySelector("[aria-current]")?.removeAttribute("aria-current");
  const b = list.querySelector(`[data-id="${gene}"]`);
  if (!b) return;
  b.setAttribute("aria-current", "true");
  const y = b.parentElement.offsetTop;
  if (y < list.scrollTop || y + b.offsetHeight > list.scrollTop + list.clientHeight) list.scrollTop = y - list.clientHeight / 2;
}
addEventListener("step", () => { if (visible.length) mark(); });   // steps.js: the list is on screen again

function choose(i) {
  gene = i;
  history.replaceState(null, "", `?gene=${encodeURIComponent(G.names[i])}${location.hash}`);
  if ($("find").value && !visible.includes(i)) { $("find").value = ""; showList(); }
  mark(); showNet(); showImportant();
}

// ---- 2: the network around one gene --------------------------------------------------------------------------------
function around(i, kind) {           // partners, in an order that keeps linked partners side by side
  const left = new Set(partners[kind][i]), out = [], ties = [];
  const inside = j => [...partners[kind][j]].filter(k => partners[kind][i].has(k));
  while (left.size) {
    let next = [...left].sort((a, b) => inside(b).length - inside(a).length || a - b)[0];
    while (next !== undefined) {
      left.delete(next); out.push(next);
      const tail = out.slice(-4), near = j => tail.filter(k => partners[kind][j].has(k)).length;
      next = inside(next).filter(k => left.has(k)).sort((a, b) => near(b) - near(a) || a - b)[0];
    }
  }
  for (const a of out) for (const b of inside(a)) if (a < b) ties.push([a, b]);
  return { out, ties };
}
function setNet(n) { net = n; for (const box of document.querySelectorAll(".nets")) press(box, n, "net"); showNet(); showPrediction(); showImportant(); }

function showNet() {
  const name = G.names[gene], n = G.links[gene], real = around(gene, "real"), copy = around(gene, "shuffled"), none = net === "none" || !n;
  const { out, ties } = none ? { out: [], ties: [] } : net === "real" ? real : copy;
  $("net-text").textContent = !n ? `${name} has no link to the other genes at this confidence, like 646 of the 2,000. The network can tell the model nothing about it.`
    : net === "none" ? `No links at all. The model sees only how active each gene is.`
    : net === "real" ? `${name} has ${many(n, "real partner")}.${n > 1 ? ` Among these partners, there ${ties.length === 1 ? "is" : "are"} ${many(ties.length, "further link")}: ${ties.length >= n ? "many of them belong together." : "some know each other, many do not."}` : ""}`
    : `${name} still has ${many(n, "link")}, but the partners are random.${n > 1 ? ` Links among them: ${ties.length}, against ${real.ties.length} in the real network.` : ""} The biology is gone; the number of links is the same.`;
  if (n > 1 && net === "real" && !ties.length) $("net-text").textContent = `${name} has ${n} real partners. They are not linked to each other.`;
  const W = 760, H = 560, few = out.length <= 16, r = few ? 190 : 205, c = `var(--${net})`, at = {};
  out.forEach((g, k) => { const a = 2 * Math.PI * k / out.length - Math.PI / 2; at[g] = [W / 2 + r * Math.cos(a), H / 2 + r * Math.sin(a), a]; });
  const size = out.length > 60 ? 11.5 : phone.matches ? 17 : few ? 15 : 13;
  $("net").innerHTML = `<svg viewBox="${few ? 90 : 60} ${few ? 40 : 0} ${few ? 580 : 640} ${few ? 480 : H}" role="group" aria-label="${name} and its partners. ${NET[net]}.">
    ${ties.map(([a, b]) => `<path d="M${at[a][0].toFixed(1)} ${at[a][1].toFixed(1)}Q${W / 2} ${H / 2} ${at[b][0].toFixed(1)} ${at[b][1].toFixed(1)}" fill="none" stroke="${c}" stroke-width="1.3" opacity="${ties.length > 200 ? .16 : .38}"/>`).join("")}
    ${out.map(g => `<line x1="${W / 2}" y1="${H / 2}" x2="${at[g][0].toFixed(1)}" y2="${at[g][1].toFixed(1)}" stroke="${c}" stroke-width="${few ? 2.5 : 1.5}" opacity="${few ? 1 : .6}"/>`).join("")}
    ${out.map(g => { const [x, y, a] = at[g], right = Math.cos(a) > -.01, up = Math.abs(Math.cos(a)) < .2, deg = a * 180 / Math.PI;
      const label = few ? `<text class="ink" style="font-size:${size}px" x="${x + (up ? 0 : right ? 14 : -14)}" y="${y + (up ? (Math.sin(a) < 0 ? -15 : 26) : 5)}" text-anchor="${up ? "middle" : right ? "start" : "end"}">${G.names[g]}</text>`
        : `<text class="ink" style="font-size:${size}px;stroke-width:2px" transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${(right ? deg : deg + 180).toFixed(1)})" x="${right ? 9 : -9}" y="4" text-anchor="${right ? "start" : "end"}">${G.names[g]}</text>`;
      return `<g data-gene="${g}" role="button" tabindex="0" aria-label="Go to ${G.names[g]}"><circle cx="${x}" cy="${y}" r="${few ? 9 : 5}" fill="${c}" stroke="var(--page)" stroke-width="1.5"/>${label}</g>`; }).join("")}
    <circle cx="${W / 2}" cy="${H / 2}" r="${Math.max(38, name.length * 6.2)}" fill="var(--page)" stroke="${none ? "var(--none)" : c}" stroke-width="3"/><text class="strong" style="font-size:18px;stroke:none" x="${W / 2}" y="${H / 2 + 6}" text-anchor="middle">${name}</text></svg>`;
}

// ---- 3: the prediction ---------------------------------------------------------------------------------------------
function showPrediction() {
  const after = now.time === "after";
  for (const b of $("model").children) b.disabled = after && b.dataset.key === "gcn_reactome";
  if (after && now.model === "gcn_reactome") now.model = "gcn";
  press($("model"), now.model); press($("time"), now.time);
  const rows = after ? study.swap[now.model] : study.models[now.model].rounds, m = rows.map(mean), name = MODEL[now.model];
  const gain = study.models[now.model].gain;
  $("pred-text").textContent = after
    ? `We trained ${name} with the real network, then took the network away without training again. On average the C-index changed by ${Math.abs(m[0] - m[1]).toFixed(3)} (shuffled) and ${Math.abs(m[0] - m[2]).toFixed(3)} (no network). The model had hardly used its network.`
    : `${name}: ${m[0].toFixed(3)} with the real network, ${m[1].toFixed(3)} with a shuffled one and ${m[2].toFixed(3)} with none. ${gain.every(g => g.cv[1] < 0 && g.cv[2] > 0) ? "Both differences are small next to their uncertainty: no clear gain from the biology." : "At least one difference is clear."}`;
  const small = phone.matches, W = small ? 480 : 900, left = small ? 14 : 190, right = W - (small ? 20 : 90), row = small ? 78 : 56, H = 20 + 3 * row;
  const all = rows.flat(), low = Math.min(.45, Math.floor(Math.min(...all) * 20) / 20), high = Math.max(.7, Math.ceil(Math.max(...all) * 20) / 20), X = v => left + (v - low) / (high - low) * (right - left);
  const Y = i => 20 + i * row + (small ? 48 : 28), jit = j => (j * 7 % 11) * 2.2 - 11, ticks = [];
  for (let v = low; v < high + .001; v += .05) ticks.push(v);
  $("pred-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H + 46}" role="img" aria-label="C-index of ${name}: ${NETS.map((n, i) => `${NET[n]} ${m[i].toFixed(3)}`).join(", ")}">
    ${NETS.map((n, i) => n === net ? `<rect x="0" y="${20 + i * row + 1}" width="${W}" height="${row - 2}" rx="6" fill="var(--sunk)"/>` : "").join("")}
    <line x1="${X(.5)}" x2="${X(.5)}" y1="18" y2="${H}" stroke="var(--rest)" stroke-dasharray="5 4"/><text x="${X(.5)}" y="12" text-anchor="middle">coin toss</text>
    ${after ? rows[0].map((_, j) => `<polyline points="${rows.map((r, i) => `${X(r[j])},${Y(i)}`).join(" ")}" fill="none" stroke="var(--rest)" stroke-width="1.5"/>`).join("") : ""}
    ${NETS.map((n, i) => `<text class="strong" x="${left - (small ? 6 : 176)}" y="${Y(i) + (small ? -25 : 5)}" style="stroke:none">${NET[n]}</text>
      <g fill="var(--${n})" opacity=".55">${rows[i].map((v, j) => `<circle cx="${X(v).toFixed(1)}" cy="${Y(i) + (after ? 0 : jit(j))}" r="${after ? 6 : 4.5}"/>`).join("")}</g>
      <rect x="${X(m[i]) - 3}" y="${Y(i) - 17}" width="6" height="34" rx="2" fill="var(--ink)" stroke="var(--page)" stroke-width="1.5"/><text class="strong" x="${small ? W - 10 : W - 14}" y="${Y(i) + (small ? -25 : 5)}" text-anchor="end" style="font-size:17px;stroke:none">${m[i].toFixed(3)}</text>`).join("")}
    <line x1="${left}" x2="${right}" y1="${H + 2}" y2="${H + 2}" stroke="var(--rest)"/>${ticks.filter((_, i) => !small || ticks.length < 9 || i % 2 === 0).map(v => `<text x="${X(v)}" y="${H + 20}" text-anchor="middle">${v.toFixed(2)}</text>`).join("")}
    <text x="${(left + right) / 2}" y="${H + 41}" text-anchor="middle">C-index</text></svg>`;
  $("pred-note").textContent = after ? "Each dot is one of five trained models, scored on the 104 test patients; a line joins the same model. Thick mark: average."
    : `Each dot is one of 25 cross-validation rounds in the 415 development patients; the thick mark is the average. Below: filled dot, average difference; line, 95% confidence interval${gain.some(g => g.test !== null) ? "; open dot, difference in the 104 test patients" : " (this model was not scored on the test patients)"}. If the line crosses 0, we cannot say that the network helped.`;
  $("gain").hidden = after;
  const gl = small ? 14 : 190, gr = W - (small ? 20 : 220), g0 = -.13, g1 = .13, GX = v => gl + (v - g0) / (g1 - g0) * (gr - gl), gr0 = small ? 76 : 46, GH = 20 + 2 * gr0;
  $("gain-chart").innerHTML = `<svg viewBox="0 0 ${W} ${GH + 26}" role="img" aria-label="Difference in C-index with 95% confidence interval">
    <line x1="${GX(0)}" x2="${GX(0)}" y1="18" y2="${GH}" stroke="var(--rest)" stroke-dasharray="5 4"/><text x="${GX(0) - 8}" y="12" text-anchor="end">other better</text><text x="${GX(0) + 8}" y="12">real network better</text>
    ${gain.map((g, i) => { const y = 20 + i * gr0 + (small ? 46 : 24), [d, a, b] = g.cv, text = `<tspan class="strong">${signed(d)}</tspan> (${signed(a)} to ${signed(b)})`;
      return `<text class="strong" x="${small ? 8 : 14}" y="${y + (small ? -22 : 5)}">${i ? "minus none" : "minus shuffled"}</text><text x="${small ? W - 10 : W - 14}" y="${y + (small ? -22 : 5)}" text-anchor="end">${text}</text>
        <line x1="${GX(a)}" x2="${GX(b)}" y1="${y}" y2="${y}" stroke="var(--real)" stroke-width="3" stroke-linecap="round"/>${g.test === null ? "" : `<circle cx="${GX(g.test)}" cy="${y}" r="6" fill="var(--page)" stroke="var(--real)" stroke-width="2.5"/>`}<circle cx="${GX(d)}" cy="${y}" r="7" fill="var(--real)" stroke="var(--page)" stroke-width="2"/>`; }).join("")}
    <line x1="${gl}" x2="${gr}" y1="${GH}" y2="${GH}" stroke="var(--rest)"/>${[-.1, -.05, 0, .05, .1].map(v => `<text x="${GX(v)}" y="${GH + 18}" text-anchor="middle">${v ? signed(v, 2) : "0"}</text>`).join("")}</svg>`;
}

// ---- when a network helps ------------------------------------------------------------------------------------------
function showWhen() {
  const sum = now.signal === "sum", few = now.genes === "30", size = sum ? 330 : SIZES[now.size];
  for (const id of ["signal", "genes", "training"]) press($(id), sum && id === "genes" ? "2000" : sum && id === "training" ? "main" : now[id]);
  for (const id of ["genes", "training"]) for (const b of $(id).children) b.disabled = sum;
  $("patients").disabled = sum; $("patients").value = sum ? 0 : now.size;
  $("patients-out").textContent = size.toLocaleString("en"); $("patients").setAttribute("aria-valuetext", `${size} patients`);
  const find = (model, hnsc) => study.simulations.find(s => s.model === model && s.genes === (few ? 30 : 2000) && s.patients === size && s.hnsc === hnsc && (s.training === null || s.training === now.training));
  const rows = sum ? [["gcn", { ...study.additive, verdict: "no help", hnsc: true }]]
    : [...(few ? [] : ["eplasso"]), "gcn", "gcnpool", "sage", "gat"].map(m => [m, find(m, false) || find(m, true)]);
  const ran = rows.filter(r => r[1]), gnn = ran.filter(r => r[0] !== "eplasso"), good = gnn.filter(r => r[1].verdict === "helps").length, some = gnn.filter(r => r[1].verdict === "partly").length;
  $("when-text").textContent = sum ? `When genes simply add up, the network brings nothing: the model reaches ${study.additive.real.toFixed(2)} with the real links and the same with shuffled ones. It can just add the genes itself.`
    : !gnn.length ? `The GNNs were not run in this setting.${ran.length ? " The gene-pair model, which reads linked pairs directly, gains clearly." : " Move the slider or change a choice."}`
    : (good ? `The network helps ${good === gnn.length ? "every GNN tested here" : `${good} of the ${gnn.length} GNNs tested here`}${some ? `, and ${some} more in some simulations` : ""}.` : some ? `The network helps ${some} of the ${gnn.length} GNNs, and only in some simulations.` : `The network does not help ${gnn.length === 1 ? "the GNN tested here" : `any of the ${gnn.length} GNNs`}.`) +
      (few ? (good ? " Once a model has the right genes, it can learn from their links." : " Even with the right genes, a model can be held back too firmly or have too few patients.") : good ? " This is the only setting where a GNN found the signal among 2,000 genes." : " They cannot find the 30 genes that matter among 2,000.") +
      (!few && ran.some(r => r[0] === "eplasso") ? " The gene-pair model, which reads linked pairs directly, does gain." : "");
  const small = phone.matches, W = small ? 480 : 900, left = small ? 14 : 200, right = W - (small ? 20 : 260), row = small ? 72 : 46, H = 22 + rows.length * row, low = -.2, high = .4;
  const X = v => left + (Math.min(high, Math.max(low, v)) - low) / (high - low) * (right - left);
  $("when-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H + 46}" role="img" aria-label="Gain of the real over the shuffled network in simulations: ${ran.map(([m, s]) => `${MODEL[m]} ${signed(s.gain)}, ${HELP[s.verdict][1]}`).join("; ")}">
    <line x1="${X(0)}" x2="${X(0)}" y1="18" y2="${H}" stroke="var(--rest)" stroke-dasharray="5 4"/><text x="${X(0) - 8}" y="12" text-anchor="end">shuffled better</text><text x="${X(0) + 8}" y="12">real better</text>
    ${small ? "" : `<text x="${W - 150}" y="12" text-anchor="end">gain</text><text x="${W - 14}" y="12" text-anchor="end">real network helps?</text>`}
    ${rows.map(([m, s], i) => { const y = 22 + i * row + (small ? 46 : 24), ty = y + (small ? -23 : 5), name = `<text class="strong" x="${small ? 8 : 14}" y="${ty}">${MODEL[m]}${s?.hnsc && !sum ? "*" : ""}</text>`;
      if (!s) return `${name}<text x="${small ? W - 10 : W - 14}" y="${ty}" text-anchor="end">not run</text>`;
      const [icon, word, color] = HELP[s.verdict], c = `var(--${color})`;
      return `${name}<rect x="${Math.min(X(0), X(s.gain))}" y="${y - 7}" width="${Math.abs(X(s.gain) - X(0))}" height="14" rx="3" fill="${c}" opacity=".8"/>
        ${s.runs.map(v => `<circle cx="${X(v)}" cy="${y}" r="4.5" fill="var(--page)" stroke="${c}" stroke-width="2"/>`).join("")}
        <text class="strong" x="${small ? W - 130 : W - 150}" y="${ty}" text-anchor="end">${signed(s.gain)}</text><text class="ink" x="${small ? W - 10 : W - 14}" y="${ty}" text-anchor="end">${icon} ${word}</text>`; }).join("")}
    <line x1="${left}" x2="${right}" y1="${H}" y2="${H}" stroke="var(--rest)"/>${[-.2, -.1, 0, .1, .2, .3, .4].map(v => `<text x="${X(v)}" y="${H + 18}" text-anchor="middle">${v ? signed(v, 1) : "0"}</text>`).join("")}
    <text x="${(left + right) / 2}" y="${H + 40}" text-anchor="middle">gain in C-index</text></svg>`;
  const out = ran.some(([, s]) => s.runs.some(v => v > high || v < low)) ? " Dots beyond the scale are drawn at its edge." : "";
  $("when-note").textContent = `Bar: average gain. Open dots: single simulations.${out} "Helps" means a gain of at least 0.02 that is positive in at least 80% of the simulations. ` +
    (sum ? "Additive signals were tested with a cohort of the size of this study: 330 training patients and the GCN." : `${ran.some(([, s]) => s.hnsc) ? "* Simulated on the head and neck patients of the study; the others on patients with many types of cancer. " : ""}With only three simulations in most settings, read this as exploration.`);
}

// ---- important genes -----------------------------------------------------------------------------------------------
function showImportant() {
  const gat = now.gnn === "gat", kind = gat && net === "none" ? "real" : net;
  press($("gnn"), now.gnn); press($("axis"), now.axis); press($("trained"), kind, "net");
  $("trained").querySelector("[data-net=none]").disabled = gat;
  const v = `${now.gnn}_${{ real: "string", shuffled: "shuffled", none: "empty" }[kind]}`, imp = G.importance[v], [rl, ra, alone] = G.summary[v], links = now.axis === "links";
  const name = MODEL[now.gnn], rho = links ? rl : ra;
  $("imp-text").textContent = links
    ? (kind === "none" ? `Without a network, importance has almost nothing to do with the number of links (correlation ${signed(rho, 2)}).`
      : `${name} with the ${NET[kind].toLowerCase()}: importance ${rho < 0 ? "falls" : "rises"} with the number of links (correlation ${signed(rho, 2)}). ${alone} of its 100 most important genes ${alone === 1 ? "has" : "have"} no links at all.${kind === "shuffled" ? " The links are random here, so this pattern cannot come from biology." : " Now try the shuffled network: the pattern stays."}`)
    : `Importance has little to do with how strongly each gene is linked to progression on its own (correlation ${signed(rho, 2)}).`;
  const small = phone.matches, W = small ? 480 : 900, H = small ? 420 : 430, left = small ? 50 : 70, right = W - 14, top = 14, bottom = H - 52, lo = Math.log(.019), hi = Math.log(7);
  const x = links ? G.links : G.p.map(p => -Math.log10(p)), T = links ? d => Math.log2(1 + d) : d => d, xm = links ? T(90) : 4.2, X = d => left + 16 + T(Math.min(d, links ? 90 : 4.2)) / xm * (right - left - 30), Y = s => bottom - (Math.log(s) - lo) / (hi - lo) * (bottom - top);
  const jit = i => links ? ((i * 7919) % 101 / 101 - .5) * (G.links[i] ? 9 : 26) : 0;
  const bins = links ? [[0, 0], [1, 1], [2, 2], [3, 4], [5, 7], [8, 12], [13, 20], [21, 35], [36, 88]] : [[0, .2], [.2, .4], [.4, .7], [.7, 1], [1, 1.5], [1.5, 2], [2, 5]];
  const line = bins.map(([a, b]) => { const k = imp.map((_, i) => i).filter(i => links ? x[i] >= a && x[i] <= b : x[i] >= a && x[i] < b).map(i => imp[i]).sort((p, q) => p - q);
    return k.length ? `${X(links ? Math.sqrt((a + 1) * (b + 1)) - 1 : Math.min(3, (a + b) / 2)).toFixed(1)},${Y(k[k.length >> 1]).toFixed(1)}` : ""; }).filter(Boolean).join(" ");
  const gx = X(x[gene]) + jit(gene), gy = Y(imp[gene]), end = gx > W - 150;
  $("imp-chart").innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Importance of 2,000 genes against ${links ? "their number of links" : "their own link to progression"}">
    ${[.05, .2, 1, 5].map(s => `<line x1="${left}" x2="${right}" y1="${Y(s)}" y2="${Y(s)}" stroke="var(--line)"/><text x="${left - 8}" y="${Y(s) + 5}" text-anchor="end">${s}×</text>`).join("")}
    <g fill="var(--${kind})" opacity=".38">${imp.map((s, i) => `<circle data-id="${i}" cx="${(X(x[i]) + jit(i)).toFixed(1)}" cy="${Y(s).toFixed(1)}" r="3.4"/>`).join("")}</g>
    <polyline points="${line}" fill="none" stroke="var(--page)" stroke-width="7" stroke-linejoin="round" pointer-events="none"/><polyline points="${line}" fill="none" stroke="var(--ink)" stroke-width="3" stroke-linejoin="round" pointer-events="none"/>
    <circle cx="${gx}" cy="${gy}" r="8" fill="var(--${kind})" stroke="var(--ink)" stroke-width="3"/><text class="strong" style="font-size:16px" x="${gx + (end ? -14 : 14)}" y="${gy + (gy < 30 ? 14 : -9)}" text-anchor="${end ? "end" : "start"}">${G.names[gene]}</text>
    <line x1="${left}" x2="${right}" y1="${bottom}" y2="${bottom}" stroke="var(--rest)"/>
    ${(links ? [0, 1, 3, 10, 30, 80] : [0, 1, 2, 3, 4]).map(d => `<text x="${X(d)}" y="${bottom + 20}" text-anchor="middle">${links ? d : d ? (10 ** -d).toFixed(d) : 1}</text>`).join("")}
    <text x="${(left + right) / 2}" y="${bottom + 44}" text-anchor="middle">${links ? "number of links" : small ? "p value on its own (right: stronger)" : "p value of the gene on its own (further right: stronger link to progression)"}</text></svg>`;
  const rank = 1 + imp.filter(s => s > imp[gene]).length, p = G.p[gene], hr = G.hr[gene], i = imp[gene];
  $("imp-gene").textContent = `${G.names[gene]}: ${many(G.links[gene], "link")}, rank ${rank.toLocaleString("en")} of 2,000, with ${i.toFixed(i < .1 ? 2 : 1)} times the importance of the average gene. ` +
    (p >= .05 ? "On its own, it shows no clear link to progression." : `On its own, higher activity went with a ${hr > 1 ? "higher" : "lower"} risk of progression (hazard ratio ${hr.toFixed(2)}, p ${p < .001 ? "below 0.001" : `= ${p.toFixed(3)}`})${G.fdr[gene] >= .05 ? ", but this is not clear any more once we allow for testing 2,000 genes." : ", also after allowing for testing 2,000 genes."}`) + " The black line is the typical importance.";
}

// ---- start ---------------------------------------------------------------------------------------------------------
try {
  const [s, links] = await Promise.all(["data/study.json", "data/network.json"].map(async f => (await fetch(f)).json()));
  study = s; G = s.genes; partners = {};
  for (const kind of ["real", "shuffled"]) {
    partners[kind] = G.names.map(() => new Set());
    for (const [a, b] of links[kind]) { partners[kind][a].add(b); partners[kind][b].add(a); }
  }
  const all = G.names.map((_, i) => i), byName = (a, b) => G.names[a].localeCompare(G.names[b], "en", { numeric: true });
  order = { name: [...all].sort(byName), links: [...all].sort((a, b) => G.links[b] - G.links[a] || byName(a, b)) };
  const buttons = list => list.map(k => `<button type="button" data-key="${k}">${MODEL[k]}</button>`).join("");
  $("model").innerHTML = buttons(["gcn", "gat", "sage", "gcnpool", "gcn_reactome"]);
  $("gnn").innerHTML = buttons(["gcn", "gat", "sage"]);
  for (const [ids, show] of [[["model", "time"], showPrediction], [["signal", "genes", "training"], showWhen], [["gnn", "axis"], showImportant]])
    for (const id of ids) $(id).onclick = e => { const b = e.target.closest("button"); if (b && !b.disabled) { now[id] = b.dataset.key; show(); } };
  for (const b of document.querySelectorAll("[data-net]")) b.onclick = () => setNet(b.dataset.net);
  $("patients").oninput = e => { now.size = Number(e.target.value); showWhen(); };
  $("sort").onchange = showList; $("find").oninput = showList;
  $("find").onkeydown = e => { if (e.key === "Enter" && visible.length) { choose(visible.find(i => G.names[i].toUpperCase() === $("find").value.trim().toUpperCase()) ?? visible[0]); $("find").value = ""; showList(); } };
  $("list").onclick = e => { const b = e.target.closest("button"); if (b) choose(Number(b.dataset.id)); };
  $("list").onkeydown = e => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const at = visible.indexOf(gene), to = at < 0 ? 0 : Math.min(visible.length - 1, Math.max(0, at + (e.key === "ArrowDown" ? 1 : -1)));
    choose(visible[to]); $("list").querySelector("[aria-current]")?.focus({ preventScroll: true });
  };
  const go = e => { const g = e.target.closest("[data-gene]"); if (g) { choose(Number(g.dataset.gene)); return true; } };
  $("net").onclick = go;
  $("net").onkeydown = e => { if ((e.key === "Enter" || e.key === " ") && go(e)) e.preventDefault(); };
  $("random").onclick = () => { const linked = all.filter(i => G.links[i] > 2 && i !== gene); choose(linked[Math.floor(Math.random() * linked.length)]); };
  $("imp-chart").onclick = e => { if (e.target.dataset.id) choose(Number(e.target.dataset.id)); };
  const asked = (new URLSearchParams(location.search).get("gene") || "").toUpperCase(), found = G.names.findIndex(n => n.toUpperCase() === asked);
  gene = found >= 0 ? found : G.names.indexOf("KRT14");
  showList(); setNet("real"); showWhen();
  phone.onchange = () => { showNet(); showPrediction(); showWhen(); showImportant(); };
} catch (error) {
  console.error(error);
  $("net-text").textContent = "The data could not be loaded. Please reload the page.";
}
