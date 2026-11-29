(function () {
  var NUM_POINTS = 300;
  var PLAY_INTERVAL_MS = 2000;
  var TAU = 30;

  var $vis = document.getElementById("kmeans-vis");
  var $btnPrev = document.getElementById("btn-prev");
  var $btnNext = document.getElementById("btn-next");
  var $btnPlay = document.getElementById("btn-play");
  var $status = document.getElementById("status-text");
  var $numClusters = document.getElementById("num-clusters");
  var $numCentroids = document.getElementById("num-centroids");
  var $newPoints = document.getElementById("new-points");
  var $newCentroids = document.getElementById("new-centroids");

  var size = Math.min($vis.clientWidth, $vis.clientHeight) || 540;
  var width = size;
  var height = size;

  var svg = d3
    .select("#kmeans-vis")
    .append("svg")
    .attr("width", width)
    .attr("height", height);
  var pointsGroup = svg.append("g").attr("id", "points");
  var trailsGroup = svg.append("g").attr("id", "trails");
  var centroidsGroup = svg.append("g").attr("id", "centroids");
  var prevCentroids = null; // where the trucks stood before the latest move

  var PALETTE = ["#674ea7", "#1f8a80", "#d55e00", "#3d85c6", "#a31f34", "#6aa84f", "#8a4e3d", "#8a8b8c"];
  var colors = function (i) { return PALETTE[i % PALETTE.length]; };
  var TRUCK_PATH = "M69.939,56.47c4.37,0,7.913,3.543,7.913,7.913s-3.543,7.913-7.913,7.913s-7.913-3.543-7.913-7.913 S65.569,56.47,69.939,56.47z M57.089,98.403V86.128c0-0.609,0.372-0.981,0.981-0.981c0.609,0,0.981,0.372,0.981,0.981v12.275h21.778 V86.128c0-0.609,0.372-0.981,0.981-0.981c0.609,0,0.981,0.372,0.981,0.981v12.275h6.932V84.132c0-5.444-4.464-9.874-9.874-9.874 H60.065c-5.444,0-9.874,4.464-9.874,9.874v14.271H57.089z M69.973,158.1c-12.409,0-22.45,10.041-22.45,22.45 c0,12.409,10.041,22.45,22.45,22.45c12.409,0,22.45-10.041,22.45-22.45C92.423,168.141,82.382,158.1,69.973,158.1z M69.973,189.149 c-4.714,0-8.599-3.885-8.599-8.599c0-4.714,3.886-8.599,8.599-8.599c4.714,0,8.599,3.886,8.599,8.599 C78.572,185.263,74.687,189.149,69.973,189.149z M211.304,157.144c-12.409,0-22.45,10.041-22.45,22.45 c0,12.409,10.041,22.45,22.45,22.45c12.409,0,22.45-10.041,22.45-22.45C233.754,167.185,223.713,157.144,211.304,157.144z M211.304,188.193c-4.714,0-8.599-3.885-8.599-8.599c0-4.714,3.886-8.599,8.599-8.599c4.714,0,8.599,3.886,8.599,8.599 C219.903,184.307,216.017,188.193,211.304,188.193z M252.057,159.596h-4.857v-21.369c0-7.184-5.361-12.627-12.627-12.627h-23.312 c-0.49,0-1.068-0.26-1.394-0.587l-36.328-35.361c-1.633-1.633-3.619-2.823-5.986-2.905h-26.226v89.361h38.853 c0.898,0,1.779-1.126,1.943-1.943c2.449-14.042,14.405-24.696,29.181-24.696c14.776,0,27.022,10.694,29.471,24.736 c0.163,0.898,1.643,1.903,2.541,1.903h1.943c4.653,0,8.742-4.189,8.742-8.76v-6.041C254,160.409,253.037,159.596,252.057,159.596z M192.807,125.6h-39.824c-0.98,0-1.943-0.963-1.943-1.943V98.58c0-0.98,0.963-2.12,1.943-2.12h12.627c0.49,0,1.48,0.539,1.888,0.865 l26.28,25.36C194.758,123.911,194.358,125.6,192.807,125.6z M2,33.833c0,8.025,5.497,14.676,12.916,16.599v51.062H9.229v66.3 c0,4.353,3.418,8.314,7.771,8.314h21.369c0.898,0,1.779-1.127,1.943-1.943c2.449-14.042,14.886-23.74,29.662-23.74 s27.022,9.738,29.471,23.78c0.163,0.898,1.162,1.902,2.06,1.903h32.053v-74.614h-6.841V50.432 c7.421-1.924,13.151-8.629,13.151-16.655v-4.134H2V33.833z M36.408,33.833c0,3.544,3.694,17.217,17.348,17.217 c11.859,0,17.061-10.731,17.061-17.217c0,6.046,4.052,17.204,17.204,17.204c11.883,0,17.149-11.488,17.149-17.204 c0,8.025,5.497,14.676,12.916,16.599v51.062H23.492V50.432C30.912,48.509,36.408,41.858,36.408,33.833z M122.543,8.64V2.42H19.413 v6.22h-0.18L2,25.873h137.866L122.633,8.64H122.543z";
  var TRUCK_SIZE = 46; // px wide; the path's own box is 256 x 205

  // Mutable state
  var points = [];        // [[x, y], ...]
  var centroids = [];     // [[x, y], ...]
  var assignments = [];   // assignments[i] = centroid index for point i
  var assignmentsOld = null;
  var phase = "init";     // 'init' | 'assign' | 'update' | 'check' | 'done'
  var iter = 0;
  var converged = false;
  var history = [];       // stack of snapshots for Previous
  var playing = false;
  var playTimer = null;

  // ---------- helpers ----------
  function distance(a, b) {
    return Math.sqrt(Math.pow(a[0] - b[0], 2) + Math.pow(a[1] - b[1], 2));
  }
  function clone(arr) {
    return arr.map(function (a) { return a.slice(); });
  }
  function arraysEqual(a, b) {
    if (!a || !b) return false;
    if (a.length !== b.length) return false;
    for (var i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
  }
  function randomCenter(n) { return Math.random() * n; }
  function clamp(val, lo, hi) {
    var x = parseInt(val, 10);
    if (isNaN(x)) return lo;
    return Math.max(lo, Math.min(hi, x));
  }

  // ---------- snapshot / restore ----------
  function snapshot() {
    return {
      centroids: clone(centroids),
      prevCentroids: prevCentroids ? clone(prevCentroids) : null,
      assignments: assignments.slice(),
      assignmentsOld: assignmentsOld ? assignmentsOld.slice() : null,
      phase: phase,
      iter: iter,
      converged: converged,
    };
  }
  function restore(s) {
    centroids = clone(s.centroids);
    prevCentroids = s.prevCentroids ? clone(s.prevCentroids) : null;
    assignments = s.assignments.slice();
    assignmentsOld = s.assignmentsOld ? s.assignmentsOld.slice() : null;
    phase = s.phase;
    iter = s.iter;
    converged = s.converged;
  }

  // ---------- generation ----------
  function generatePoints() {
    var randomness = 30;
    var variance = randomness / 2 + 5;
    var clustered = (100 - 0.8 * randomness) / 100;
    var k = clamp($numClusters.value, 1, 8);
    points = [];
    for (var i = 0; i < k; i++) {
      var cx = randomCenter(width);
      var cy = randomCenter(height);
      var xN = d3.random.normal(cx, variance);
      var yN = d3.random.normal(cy, variance);
      var perCluster = Math.floor((clustered * NUM_POINTS) / k);
      for (var j = 0; j < perCluster; j++) {
        points.push([bounded(xN), bounded(yN)]);
      }
    }
    while (points.length < NUM_POINTS) {
      points.push([randomCenter(width), randomCenter(height)]);
    }
  }
  function bounded(fn) {
    var v = fn();
    while (v < 5 || v > width - 5) v = fn();
    return v;
  }
  function generateCentroids() {
    var k = clamp($numCentroids.value, 1, 8);
    centroids = [];
    for (var i = 0; i < k; i++) {
      centroids.push([randomCenter(width), randomCenter(height)]);
    }
  }

  // ---------- algorithm phases ----------
  function doAssign() {
    prevCentroids = null;
    assignmentsOld = assignments.length ? assignments.slice() : null;
    var next = new Array(points.length);
    for (var i = 0; i < points.length; i++) {
      var minD = Infinity, minJ = 0;
      for (var j = 0; j < centroids.length; j++) {
        var d = distance(points[i], centroids[j]);
        if (d < minD) { minD = d; minJ = j; }
      }
      next[i] = minJ;
    }
    assignments = next;
  }
  function doUpdate() {
    prevCentroids = clone(centroids);
    var sums = centroids.map(function () { return [0, 0, 0]; }); // sx, sy, n
    for (var i = 0; i < points.length; i++) {
      var j = assignments[i];
      sums[j][0] += points[i][0];
      sums[j][1] += points[i][1];
      sums[j][2] += 1;
    }
    for (var j = 0; j < centroids.length; j++) {
      if (sums[j][2] > 0) {
        centroids[j] = [sums[j][0] / sums[j][2], sums[j][1] / sums[j][2]];
      }
    }
  }
  function doCheck() {
    converged = arraysEqual(assignments, assignmentsOld);
  }

  // ---------- step machine ----------
  function nextPhase() {
    // From the current phase, compute the next.
    if (phase === "init") return "assign";
    if (phase === "assign") return "update";
    if (phase === "update") return "check";
    if (phase === "check") return converged || iter >= TAU ? "done" : "assign";
    return "done";
  }

  function step() {
    if (phase === "done") return;
    history.push(snapshot());

    var next = nextPhase();
    if (next === "assign") {
      // entering a new iteration
      iter += 1;
      doAssign();
    } else if (next === "update") {
      doUpdate();
    } else if (next === "check") {
      doCheck();
    }
    phase = next;
    render();
  }

  function previous() {
    if (history.length === 0) return;
    var s = history.pop();
    restore(s);
    render();
  }

  function reset(opts) {
    stopPlay();
    if (opts && opts.points) generatePoints();
    if (opts && opts.centroids) generateCentroids();
    // Line 1: random assignment as part of initialization
    var k = centroids.length;
    assignments = points.map(function () { return Math.floor(Math.random() * k); });
    assignmentsOld = null;
    prevCentroids = null;
    phase = "init";
    iter = 0;
    converged = false;
    history = [];
    render();
  }

  // ---------- rendering ----------
  function render() {
    renderPoints();
    renderTrails();
    renderCentroids();
    renderAlgo();
    renderStatus();
    renderButtons();
  }

  function renderPoints() {
    var sel = pointsGroup.selectAll("circle").data(points);
    sel.enter().append("circle").attr("r", Math.max(3.5, width / 155)).attr("opacity", 0.9);
    sel
      .attr("cx", function (d) { return d[0]; })
      .attr("cy", function (d) { return d[1]; })
      .attr("fill", function (d, i) {
        if (assignments.length === 0) return "#777";
        return colors(assignments[i]);
      });
    sel.exit().remove();
  }

  function truckTransform(d) {
    var s = TRUCK_SIZE / 256;
    return "translate(" + (d[0] - TRUCK_SIZE / 2) + "," + (d[1] - TRUCK_SIZE * 205 / 512) + ") scale(" + s + ")";
  }

  // Faint ghost truck and dashed line from each truck's previous spot.
  function renderTrails() {
    var data = prevCentroids ? prevCentroids.map(function (p, i) { return { from: p, to: centroids[i], i: i }; }) : [];
    var lines = trailsGroup.selectAll("line").data(data);
    lines.enter().append("line").attr("stroke-width", 2).attr("stroke-dasharray", "5,5").attr("opacity", 0.55);
    lines
      .attr("stroke", function (d) { return colors(d.i); })
      .attr("x1", function (d) { return d.from[0]; }).attr("y1", function (d) { return d.from[1]; })
      .attr("x2", function (d) { return d.to[0]; }).attr("y2", function (d) { return d.to[1]; });
    lines.exit().remove();
    var ghosts = trailsGroup.selectAll("path").data(data);
    ghosts.enter().append("path").attr("d", TRUCK_PATH).attr("opacity", 0.25);
    ghosts
      .attr("fill", function (d) { return colors(d.i); })
      .attr("transform", function (d) { return truckTransform(d.from); });
    ghosts.exit().remove();
  }

  function renderCentroids() {
    var s = TRUCK_SIZE / 256;
    var sel = centroidsGroup.selectAll("path").data(centroids);
    sel.enter()
      .append("path")
      .attr("d", TRUCK_PATH)
      .attr("fill", function (d, i) { return colors(i); })
      .attr("stroke", "#fff")
      .attr("stroke-width", 14)
      .attr("stroke-linejoin", "round")
      .style("paint-order", "stroke")
      .attr("transform", truckTransform); // placed at once, so a new truck never flashes at full size
    sel
      .transition()
      .duration(300)
      .attr("transform", function (d) {
        return "translate(" + (d[0] - TRUCK_SIZE / 2) + "," + (d[1] - TRUCK_SIZE * 205 / 512) + ") scale(" + s + ")";
      });
    sel.exit().remove();
  }

  // Lines highlighted per phase
  var LINE_HIGHLIGHTS = {
    init: [1],
    assign: [3, 4, 5],
    update: [6, 7],
    check: [8, 9],
    done: [10],
  };
  function renderAlgo() {
    var lines = LINE_HIGHLIGHTS[phase] || [];
    document.querySelectorAll(".algo-line").forEach(function (el) {
      var n = parseInt(el.getAttribute("data-line"), 10);
      el.classList.toggle("active", lines.indexOf(n) !== -1);
    });
  }

  function renderStatus() {
    var msg;
    if (phase === "init") {
      msg = "Ready. Iteration 0 / " + TAU + ".";
    } else if (phase === "assign") {
      msg = "Iteration " + iter + ": assigning each point to nearest centroid.";
    } else if (phase === "update") {
      msg = "Iteration " + iter + ": moving each centroid to the mean of its points.";
    } else if (phase === "check") {
      msg = "Iteration " + iter + ": checking convergence — " +
        (converged ? "no change, will break." : "assignments changed, continuing.");
    } else if (phase === "done") {
      msg = "Done after " + iter + " iteration" + (iter === 1 ? "" : "s") +
        (converged ? " (converged)." : " (max τ reached).");
    }
    $status.textContent = msg;
  }

  function renderButtons() {
    $btnPrev.disabled = history.length === 0;
    $btnNext.disabled = phase === "done";
    if (phase === "done" && playing) stopPlay();
    $btnPlay.textContent = playing ? "❚❚ Pause" : "▶▶ Play";
    $btnPlay.disabled = phase === "done";
  }

  // ---------- play ----------
  function startPlay() {
    if (phase === "done") return;
    playing = true;
    renderButtons();
    playTimer = setInterval(function () {
      if (phase === "done") { stopPlay(); return; }
      step();
    }, PLAY_INTERVAL_MS);
  }
  function stopPlay() {
    playing = false;
    if (playTimer) clearInterval(playTimer);
    playTimer = null;
    renderButtons();
  }

  // ---------- wire up ----------
  $btnNext.addEventListener("click", function () { stopPlay(); step(); });
  $btnPrev.addEventListener("click", function () { stopPlay(); previous(); });
  $btnPlay.addEventListener("click", function () {
    if (playing) stopPlay(); else startPlay();
  });
  $newPoints.addEventListener("click", function () { reset({ points: true }); });
  $newCentroids.addEventListener("click", function () { reset({ centroids: true }); });
  $numClusters.addEventListener("change", function () { reset({ points: true }); });
  $numCentroids.addEventListener("change", function () { reset({ centroids: true }); });

  // ---------- init ----------
  generatePoints();
  generateCentroids();
  reset({});
})();
