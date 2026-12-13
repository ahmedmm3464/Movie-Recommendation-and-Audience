/* NETMINE Frontend — talks to FastAPI Backend via clean fetch() calls */

const PRESETS = {
  scifi: [
    { movieId: 2571, title: "Matrix, The (1999)", rating: 5.0 },
    { movieId: 79132, title: "Inception (2010)", rating: 5.0 },
    { movieId: 58559, title: "Dark Knight, The (2008)", rating: 5.0 },
    { movieId: 260, title: "Star Wars: Episode IV - A New Hope (1977)", rating: 4.5 },
  ],
  drama: [
    { movieId: 318, title: "Shawshank Redemption, The (1994)", rating: 5.0 },
    { movieId: 858, title: "Godfather, The (1972)", rating: 5.0 },
    { movieId: 527, title: "Schindler's List (1993)", rating: 4.5 },
    { movieId: 356, title: "Forrest Gump (1994)", rating: 4.5 },
  ],
  family: [
    { movieId: 1, title: "Toy Story (1995)", rating: 5.0 },
    { movieId: 6377, title: "Finding Nemo (2003)", rating: 5.0 },
    { movieId: 364, title: "Lion King, The (1994)", rating: 4.5 },
    { movieId: 4306, title: "Shrek (2001)", rating: 4.5 },
  ],
  cold: [{ movieId: 296, title: "Pulp Fiction (1994)", rating: 5.0 }],
  clear: [],
};

const state = {
  myRatings: new Map(), // movieId -> { movieId, title, rating }
  activeUserId: null,
  clustersLoaded: false,
  evalLoaded: false,
  latestPersona: null,
};

function escapeHtml(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function setPreset(name) {
  state.myRatings.clear();
  state.activeUserId = null;
  document.getElementById("user-id-input").value = "";
  const items = PRESETS[name] || [];
  for (const item of items) {
    state.myRatings.set(item.movieId, { ...item });
  }
  renderMyListBar();
  fetchRecommendations();
}

function renderMyListBar() {
  const bar = document.getElementById("my-list-bar");
  if (state.activeUserId !== null) {
    bar.innerHTML = `<span class="rated-chip">Viewing MovieLens Profile <b>#${state.activeUserId}</b> (${state.myRatings.size} rated movies)</span>`;
    return;
  }
  if (state.myRatings.size === 0) {
    bar.innerHTML = `<span class="rated-chip">Cold-Start Mode: 0 movies rated — add a movie or click a Quick Taste above.</span>`;
    return;
  }
  let html = "";
  for (const [mid, item] of state.myRatings.entries()) {
    html += `
      <span class="rated-chip">
        <span>${escapeHtml(item.title)}</span>
        <span class="star">${item.rating.toFixed(1)}★</span>
        <button onclick="removeRating(${mid})" title="Remove">✕</button>
      </span>
    `;
  }
  bar.innerHTML = html;
}

function addRating(movieId, title, rating) {
  state.activeUserId = null;
  state.myRatings.set(Number(movieId), { movieId: Number(movieId), title, rating: Number(rating) });
  renderMyListBar();
  fetchRecommendations();
}

function removeRating(movieId) {
  state.myRatings.delete(Number(movieId));
  renderMyListBar();
  fetchRecommendations();
}

function buildPosterCardHtml(card) {
  const poster = card.poster_url
    ? `<img src="${escapeHtml(card.poster_url)}" alt="${escapeHtml(card.title)}" loading="lazy" />`
    : `<div class="poster-fallback"><div style="font-size:2rem;color:#e50914;">▶</div><div style="font-weight:700;font-size:0.84rem;margin-top:6px;">${escapeHtml(card.title)}</div></div>`;

  const pills = (card.genres || [])
    .slice(0, 3)
    .map((g) => `<span class="genre-pill">${escapeHtml(g)}</span>`)
    .join("");

  const safeTitleArg = escapeHtml(card.title).replaceAll("'", "\\'");

  return `
    <div class="movie-card">
      <div class="poster-box">
        ${poster}
        <div class="top-badge">TOP ${card.rank}</div>
        <div class="match-badge">${card.match_pct}% Match</div>
      </div>
      <div class="card-info">
        <div class="card-title">${escapeHtml(card.title)}</div>
        <div>${pills}</div>
        <div class="card-reason">${escapeHtml(card.explanation)}</div>
        <div class="card-actions">
          <button onclick="addRating(${card.movieId}, '${safeTitleArg}', 5.0)">👍 5★</button>
          <button onclick="openSimilar(${card.movieId})">More Like</button>
        </div>
      </div>
    </div>
  `;
}

function renderHero(hero, modelName) {
  const box = document.getElementById("hero-spotlight");
  if (!hero) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  const img = hero.poster_url
    ? `<img src="${escapeHtml(hero.poster_url)}" alt="${escapeHtml(hero.title)}" />`
    : `<div class="poster-fallback"><div style="font-size:2.4rem;color:#e50914;">▶</div></div>`;
  const pills = (hero.genres || [])
    .slice(0, 4)
    .map((g) => `<span class="genre-pill">${escapeHtml(g)}</span>`)
    .join("");
  const safeTitleArg = escapeHtml(hero.title).replaceAll("'", "\\'");

  box.innerHTML = `
    <div class="hero-poster">${img}</div>
    <div>
      <div class="hero-badge">#1 Top Pick For You • ${escapeHtml(modelName)}</div>
      <div class="hero-title">${escapeHtml(hero.title)}</div>
      <div>
        <span class="match-text">${hero.match_pct}% Match</span>
        <span style="color:#b3b3b3;margin-right:10px;">Est. ${hero.score.toFixed(2)}★</span>
        ${pills}
      </div>
      <div class="hero-reason">${escapeHtml(hero.explanation)}</div>
      <div class="hero-actions">
        <button class="btn-primary" onclick="openSimilar(${hero.movieId})">▶ More Like This</button>
        <button class="btn-secondary" onclick="addRating(${hero.movieId}, '${safeTitleArg}', 5.0)">👍 Rate 5★</button>
      </div>
    </div>
  `;
}

async function fetchRecommendations() {
  const loading = document.getElementById("loading-bar");
  loading.classList.remove("hidden");

  const ratingsPayload = {};
  for (const [mid, item] of state.myRatings.entries()) {
    ratingsPayload[String(mid)] = item.rating;
  }

  const selectedGenre = document.getElementById("genre-select").value;
  const payload = {
    model: document.getElementById("model-select").value,
    ratings: ratingsPayload,
    user_id: state.activeUserId,
    top_n: Number(document.getElementById("top-n").value),
    genres: selectedGenre ? [selectedGenre] : [],
    min_year: Number(document.getElementById("min-year").value || 1930),
    max_year: 2018,
    fetch_posters: true,
  };

  try {
    const resp = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    state.latestPersona = data.persona;

    // Persona strip
    const topGenres = (data.persona.top_genres || []).join(", ") || "General";
    document.getElementById("persona-strip").innerHTML = `
      <span class="persona-tag">AUDIENCE PERSONA</span>
      <b>${escapeHtml(data.persona.persona)}</b>
      <span style="color:#b3b3b3;"> (${escapeHtml(topGenres)}) — ${escapeHtml(data.persona.description)}</span>
    `;

    renderHero(data.hero, data.model);

    document.getElementById("recs-heading").textContent = `Top Picks For You (${data.model})`;
    document.getElementById("recs-grid").innerHTML = data.recommendations.length
      ? data.recommendations.map(buildPosterCardHtml).join("")
      : `<p style="color:#b3b3b3;">No titles match your current filters.</p>`;

    document.getElementById("trending-grid").innerHTML = data.trending
      .map(buildPosterCardHtml)
      .join("");

    const bcHead = document.getElementById("because-heading");
    const bcGrid = document.getElementById("because-grid");
    if (data.because_title && data.because_you_watched.length) {
      bcHead.classList.remove("hidden");
      bcHead.textContent = `Because You Watched ${data.because_title}`;
      bcGrid.innerHTML = data.because_you_watched.map(buildPosterCardHtml).join("");
    } else {
      bcHead.classList.add("hidden");
      bcGrid.innerHTML = "";
    }
  } finally {
    loading.classList.add("hidden");
  }
}

async function openSimilar(movieId) {
  const drawer = document.getElementById("similar-drawer");
  const resp = await fetch(`/api/similar/${movieId}?n=5`);
  const data = await resp.json();
  document.getElementById("similar-heading").textContent = `More Like "${data.seed_title}"`;
  document.getElementById("similar-grid").innerHTML = data.similar.map(buildPosterCardHtml).join("");
  drawer.classList.remove("hidden");
  drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function buildHtmlTable(rows) {
  if (!rows || !rows.length) return "";
  const cols = Object.keys(rows[0]);
  const head = cols.map((c) => `<th>${escapeHtml(c)}</th>`).join("");
  const body = rows
    .map((r) => `<tr>${cols.map((c) => `<td>${escapeHtml(r[c])}</td>`).join("")}</tr>`)
    .join("");
  return `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

async function loadClustersTab() {
  if (state.clustersLoaded) return;
  const resp = await fetch("/api/clusters");
  const data = await resp.json();
  state.clustersLoaded = true;

  document.getElementById("cluster-table-wrap").innerHTML = buildHtmlTable(data.summary);

  // Group scatter points by persona
  const grouped = {};
  for (let i = 0; i < data.scatter.userId.length; i++) {
    const p = data.scatter.persona[i];
    if (!grouped[p]) grouped[p] = { x: [], y: [], text: [] };
    grouped[p].x.push(data.scatter.pc1[i]);
    grouped[p].y.push(data.scatter.pc2[i]);
    grouped[p].text.push(`User ${data.scatter.userId[i]} (Avg ${data.scatter.rating_mean[i]}★)`);
  }

  const traces = Object.keys(grouped).map((name) => ({
    name,
    mode: "markers",
    type: "scatter",
    x: grouped[name].x,
    y: grouped[name].y,
    text: grouped[name].text,
    marker: { size: 7, opacity: 0.8 },
  }));

  if (state.latestPersona && state.latestPersona.cluster >= 0) {
    traces.push({
      name: "YOU",
      mode: "markers+text",
      type: "scatter",
      x: [state.latestPersona.pc1],
      y: [state.latestPersona.pc2],
      text: ["YOU"],
      textposition: "top center",
      marker: { size: 16, color: "#e50914", symbol: "star" },
    });
  }

  Plotly.newPlot("cluster-scatter-chart", traces, {
    title: "2D PCA Projection of Audience Personas",
    paper_bgcolor: "#1c1c1c",
    plot_bgcolor: "#1c1c1c",
    font: { color: "#ffffff" },
    xaxis: { title: "PC1", gridcolor: "#333" },
    yaxis: { title: "PC2", gridcolor: "#333" },
  });

  Plotly.newPlot(
    "cluster-heatmap-chart",
    [{ type: "heatmap", x: data.heatmap.x, y: data.heatmap.y, z: data.heatmap.z, colorscale: "Reds" }],
    {
      title: "Genre Affinity Share by Persona",
      paper_bgcolor: "#1c1c1c",
      plot_bgcolor: "#1c1c1c",
      font: { color: "#ffffff" },
      margin: { l: 170, t: 50, b: 80, r: 20 },
    }
  );
}

async function loadEvaluationAndEdaTabs() {
  if (state.evalLoaded) return;
  const resp = await fetch("/api/evaluation");
  const data = await resp.json();
  state.evalLoaded = true;

  document.getElementById("eval-table-wrap").innerHTML = buildHtmlTable(data.comparison);

  const models = data.comparison.map((r) => r.Model);
  Plotly.newPlot(
    "eval-error-chart",
    [
      { name: "RMSE", type: "bar", x: models, y: data.comparison.map((r) => r.RMSE), marker: { color: "#e50914" } },
      { name: "MAE", type: "bar", x: models, y: data.comparison.map((r) => r.MAE), marker: { color: "#46d369" } },
    ],
    {
      title: "Rating Prediction Error (Lower is Better)",
      barmode: "group",
      paper_bgcolor: "#1c1c1c",
      plot_bgcolor: "#1c1c1c",
      font: { color: "#ffffff" },
    }
  );

  Plotly.newPlot(
    "eval-diversity-chart",
    [{
      mode: "markers+text",
      type: "scatter",
      x: data.comparison.map((r) => r.Diversity_ILD),
      y: data.comparison.map((r) => r["Precision@10"]),
      text: models,
      textposition: "top center",
      marker: { size: data.comparison.map((r) => Math.max(12, r.Coverage_pct * 5)), color: "#e50914" },
    }],
    {
      title: "Accuracy vs. Diversity (Size = Catalog Coverage %)",
      paper_bgcolor: "#1c1c1c",
      plot_bgcolor: "#1c1c1c",
      font: { color: "#ffffff" },
      xaxis: { title: "Intra-List Diversity (ILD)", gridcolor: "#333" },
      yaxis: { title: "Precision@10", gridcolor: "#333" },
    }
  );

  const buckets = data.cold_start.map((r) => r.item_bucket);
  const rmseCols = Object.keys(data.cold_start[0]).filter((k) => k.endsWith("_RMSE"));
  const csTraces = rmseCols.map((col) => ({
    name: col.replace("_RMSE", ""),
    mode: "lines+markers",
    x: buckets,
    y: data.cold_start.map((r) => r[col]),
  }));
  Plotly.newPlot("cold-start-chart", csTraces, {
    title: "Cold-Start & Long-Tail Analysis: RMSE by Training Item Popularity",
    paper_bgcolor: "#1c1c1c",
    plot_bgcolor: "#1c1c1c",
    font: { color: "#ffffff" },
    yaxis: { title: "RMSE", gridcolor: "#333" },
  });

  // EDA Tab
  const eda = data.eda;
  document.getElementById("eda-kpis").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Mean Rating</div><div class="kpi-value">${eda.mean_rating} ★</div></div>
    <div class="kpi-card"><div class="kpi-label">Median Ratings / User</div><div class="kpi-value">${eda.median_user_ratings}</div></div>
    <div class="kpi-card"><div class="kpi-label">Median Ratings / Movie</div><div class="kpi-value">${eda.median_movie_ratings}</div></div>
    <div class="kpi-card"><div class="kpi-label">Matrix Sparsity</div><div class="kpi-value">${eda.sparsity_pct}%</div></div>
  `;

  Plotly.newPlot(
    "eda-rating-chart",
    [{ type: "bar", x: eda.rating_distribution.ratings, y: eda.rating_distribution.counts, marker: { color: "#e50914" } }],
    { title: "Rating Distribution", paper_bgcolor: "#1c1c1c", plot_bgcolor: "#1c1c1c", font: { color: "#ffffff" } }
  );

  Plotly.newPlot(
    "eda-genre-chart",
    [{
      type: "bar",
      orientation: "h",
      y: [...eda.top_genres.genres].reverse(),
      x: [...eda.top_genres.counts].reverse(),
      marker: { color: "#e50914" },
    }],
    { title: "Top 12 Genres in Catalog", paper_bgcolor: "#1c1c1c", plot_bgcolor: "#1c1c1c", font: { color: "#ffffff" }, margin: { l: 110 } }
  );
}

async function initApp() {
  // 1. Load metadata from /api/health
  const resp = await fetch("/api/health");
  const info = await resp.json();
  const rep = info.cleaning_report;
  document.getElementById("dataset-badge").textContent =
    `${rep.clean_ratings.toLocaleString()} ratings • ${rep.unique_users} users • ${rep.sparsity_pct}% sparse`;

  const modelSel = document.getElementById("model-select");
  modelSel.innerHTML = info.models.map((m) => `<option value="${escapeHtml(m)}">${escapeHtml(m)}</option>`).join("");

  const genreSel = document.getElementById("genre-select");
  for (const g of info.genres) {
    const opt = document.createElement("option");
    opt.value = g;
    opt.textContent = g;
    genreSel.appendChild(opt);
  }

  // 2. Wire up navigation tabs
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.tab;
      document.getElementById(`tab-${target}`).classList.add("active");
      if (target === "clusters") loadClustersTab();
      if (target === "evaluation" || target === "eda") loadEvaluationAndEdaTabs();
    });
  });

  // 3. Wire up filters & controls
  ["model-select", "genre-select", "min-year", "top-n"].forEach((id) => {
    document.getElementById(id).addEventListener("change", fetchRecommendations);
  });

  document.querySelectorAll(".chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => setPreset(btn.dataset.preset));
  });

  document.getElementById("close-similar-btn").addEventListener("click", () => {
    document.getElementById("similar-drawer").classList.add("hidden");
  });

  // Load existing MovieLens user
  document.getElementById("load-user-btn").addEventListener("click", async () => {
    const uid = Number(document.getElementById("user-id-input").value);
    if (!uid || uid < 1 || uid > 610) return alert("Enter a valid MovieLens User ID (1–610).");
    const r = await fetch(`/api/users/${uid}`);
    if (!r.ok) return alert("User not found.");
    const udata = await r.json();
    state.myRatings.clear();
    state.activeUserId = uid;
    for (const [mid, val] of Object.entries(udata.ratings)) {
      state.myRatings.set(Number(mid), { movieId: Number(mid), title: `Movie ${mid}`, rating: val });
    }
    renderMyListBar();
    fetchRecommendations();
  });

  // CSV upload
  document.getElementById("csv-upload").addEventListener("change", async (evt) => {
    const file = evt.target.files[0];
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    const r = await fetch("/api/upload-csv", { method: "POST", body: form });
    const res = await r.json();
    if (!r.ok) return alert(res.detail || "CSV upload failed.");
    state.myRatings.clear();
    state.activeUserId = null;
    for (const item of res.items) {
      state.myRatings.set(item.movieId, item);
    }
    renderMyListBar();
    fetchRecommendations();
  });

  // Live movie search autocomplete
  const searchInput = document.getElementById("movie-search");
  const dropdown = document.getElementById("search-results");
  let searchTimer = null;
  searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    const q = searchInput.value.trim();
    if (!q) {
      dropdown.classList.add("hidden");
      return;
    }
    searchTimer = setTimeout(async () => {
      const r = await fetch(`/api/movies/search?q=${encodeURIComponent(q)}&limit=12`);
      const data = await r.json();
      if (!data.movies.length) {
        dropdown.classList.add("hidden");
        return;
      }
      dropdown.innerHTML = data.movies
        .map((m) => `<div class="search-item" data-id="${m.movieId}" data-title="${escapeHtml(m.title)}">${escapeHtml(m.title)} <span style="color:#888;">(${m.rating_count} ratings)</span></div>`)
        .join("");
      dropdown.classList.remove("hidden");
    }, 180);
  });

  dropdown.addEventListener("click", (evt) => {
    const item = evt.target.closest(".search-item");
    if (!item) return;
    const star = Number(document.getElementById("add-star").value);
    addRating(Number(item.dataset.id), item.dataset.title, star);
    searchInput.value = "";
    dropdown.classList.add("hidden");
  });

  // 4. Start with Sci-Fi & Action preset
  setPreset("scifi");
}

window.addEventListener("DOMContentLoaded", initApp);
