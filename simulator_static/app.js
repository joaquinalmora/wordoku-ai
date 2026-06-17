const data = window.WORDOKU_SIMULATOR_DATA || { puzzles: [], runs: [] };

const state = {
  puzzleId: data.puzzles[0]?.id || "",
  leftRunId: "",
  rightRunId: "",
  step: 0,
  timer: null,
};

const els = {
  puzzle: document.querySelector("#puzzle-select"),
  left: document.querySelector("#left-select"),
  right: document.querySelector("#right-select"),
  reset: document.querySelector("#reset-button"),
  play: document.querySelector("#play-button"),
  speed: document.querySelector("#speed-input"),
  step: document.querySelector("#step-input"),
  stepLabel: document.querySelector("#step-label"),
  statusLabel: document.querySelector("#status-label"),
  meta: document.querySelector("#run-meta"),
  leftLane: document.querySelector("#left-lane"),
  rightLane: document.querySelector("#right-lane"),
};

function init() {
  renderPuzzleOptions();
  setDefaultRuns();
  bindEvents();
  render();
}

function bindEvents() {
  els.puzzle.addEventListener("change", () => {
    state.puzzleId = els.puzzle.value;
    state.step = 0;
    setDefaultRuns();
    render();
  });
  els.left.addEventListener("change", () => {
    state.leftRunId = els.left.value;
    state.step = Math.min(state.step, maxStep());
    render();
  });
  els.right.addEventListener("change", () => {
    state.rightRunId = els.right.value;
    state.step = Math.min(state.step, maxStep());
    render();
  });
  els.step.addEventListener("input", () => {
    state.step = Number(els.step.value);
    render();
  });
  els.reset.addEventListener("click", () => {
    stop();
    state.step = 0;
    render();
  });
  els.play.addEventListener("click", () => {
    if (state.timer) {
      stop();
    } else {
      play();
    }
  });
}

function renderPuzzleOptions() {
  els.puzzle.innerHTML = data.puzzles
    .map((puzzle) => {
      const label = `${puzzle.difficulty.toUpperCase()} · ${puzzle.display_word} · ${puzzle.blank_count} blanks`;
      return `<option value="${escapeHtml(puzzle.id)}">${escapeHtml(label)}</option>`;
    })
    .join("");
  els.puzzle.value = state.puzzleId;
}

function setDefaultRuns() {
  const runs = runsForPuzzle();
  state.leftRunId = runs[0]?.id || "";
  const champion = runs.find((run) => run.model.id.includes("h256"));
  state.rightRunId = champion?.id || runs[1]?.id || runs[0]?.id || "";
}

function renderRunOptions() {
  const runs = runsForPuzzle();
  const options = runs
    .map((run) => {
      const trace = run.trace;
      const suffix =
        trace.strategy === "beam"
          ? ` · beam ${trace.beam_width}`
          : " · greedy";
      return `<option value="${escapeHtml(run.id)}">${escapeHtml(run.model.label + suffix)}</option>`;
    })
    .join("");
  els.left.innerHTML = options;
  els.right.innerHTML = options;
  els.left.value = state.leftRunId;
  els.right.value = state.rightRunId;
}

function render() {
  if (!data.puzzles.length || !data.runs.length) {
    els.leftLane.innerHTML = `<div class="empty-state">No simulator traces found.</div>`;
    els.rightLane.innerHTML = "";
    return;
  }

  renderRunOptions();
  const max = maxStep();
  state.step = Math.min(state.step, max);
  els.step.max = String(max);
  els.step.value = String(state.step);
  els.stepLabel.textContent = `Step ${state.step} / ${max}`;
  els.statusLabel.textContent = statusLine();
  els.meta.innerHTML = metaPills();
  const leftRun = getRun(state.leftRunId);
  const rightRun = getRun(state.rightRunId);
  const diff = diffBoards(
    boardForRun(leftRun, state.step),
    boardForRun(rightRun, state.step),
  );
  els.leftLane.innerHTML = renderLane(leftRun, "Left", diff);
  els.rightLane.innerHTML = renderLane(rightRun, "Right", diff);
}

function renderLane(run, label, diff) {
  if (!run) {
    return `<div class="empty-state">${label} lane unavailable.</div>`;
  }
  const trace = run.trace;
  const event = eventAt(trace, state.step);
  const puzzle = trace.puzzle;
  const board = boardForRun(run, state.step);
  const solvedClass = trace.summary.solved ? "solved" : "failed";
  const strategy =
    trace.strategy === "beam"
      ? `beam ${trace.beam_width} · ${trace.max_nodes} nodes`
      : "greedy";

  return `
    <div class="lane-head">
      <div>
        <h2 class="model-title">${escapeHtml(run.model.label)}</h2>
        <p class="model-subtitle">${escapeHtml(strategy)} · temp ${formatNumber(trace.temperature, 2)}</p>
      </div>
      <span class="status-chip ${solvedClass}">${escapeHtml(trace.summary.status)}</span>
    </div>
    <div class="lane-body">
      <div class="board-wrap">
        ${renderBoard(puzzle, board, event, diff)}
        <div class="board-caption">
          <span>${escapeHtml(puzzle.display_word)}</span>
          <span>${puzzle.given_count} givens · ${puzzle.blank_count} blanks</span>
        </div>
      </div>
      <aside>
        ${renderMetrics(trace)}
        ${renderDecision(event)}
      </aside>
    </div>
  `;
}

function renderBoard(puzzle, board, event, diff) {
  const selected = event?.cell_index;
  const wrong = event && !event.chosen.is_correct ? event.cell_index : -1;
  const cells = board
    .map((value, index) => {
      const classes = ["cell"];
      if (puzzle.givens_mask[index] === 1) classes.push("given");
      if (value === -1) classes.push("blank");
      if (value !== -1 && puzzle.givens_mask[index] !== 1) classes.push("filled");
      if (diff && diff.has(index) && puzzle.givens_mask[index] !== 1) classes.push("diverge");
      if (index === selected) classes.push("selected");
      if (index === wrong) classes.push("wrong");
      const text = value === -1 ? "·" : puzzle.alphabet[value] || String(value + 1);
      return `<div class="${classes.join(" ")}">${escapeHtml(text)}</div>`;
    })
    .join("");
  return `<div class="board" role="grid" aria-label="Wordoku board">${cells}</div>`;
}

function renderMetrics(trace) {
  const summary = trace.summary;
  return `
    <div class="metrics">
      <div class="metric"><span>Filled</span><strong>${summary.filled_count}/${trace.puzzle.blank_count}</strong></div>
      <div class="metric"><span>Nodes</span><strong>${summary.nodes_expanded}</strong></div>
      <div class="metric"><span>Calls</span><strong>${summary.model_calls}</strong></div>
      <div class="metric"><span>Seconds</span><strong>${formatNumber(summary.solve_seconds, 3)}</strong></div>
    </div>
  `;
}

function renderDecision(event) {
  if (!event) {
    return `
      <div class="decision">
        <span class="decision-title">Model decision</span>
        <div class="decision-head"><span>Initial board</span><span class="muted">press play to step through</span></div>
      </div>
    `;
  }
  const rows = event.rankings
    .slice(0, 6)
    .map((item) => {
      const classes = ["rank-row"];
      if (item.is_correct) classes.push("correct");
      if (item.value === event.chosen.value) classes.push("chosen");
      const width = `${Math.max(2, Math.min(100, item.probability * 100))}%`;
      return `
        <div class="${classes.join(" ")}">
          <span>#${item.rank}</span>
          <strong>${escapeHtml(item.letter)}</strong>
          <span class="bar" aria-hidden="true"><span style="--w:${width}"></span></span>
          <span>${formatPercent(item.probability)}</span>
        </div>
      `;
    })
    .join("");
  return `
    <div class="decision">
      <span class="decision-title">Model decision</span>
      <div class="decision-head">
        <span>r${event.row + 1} c${event.col + 1}</span>
        <span class="muted">picked ${escapeHtml(event.chosen.letter)} · correct ${escapeHtml(event.correct_letter)}</span>
      </div>
      <div class="rankings">${rows}</div>
    </div>
  `;
}

function boardForRun(run, step) {
  if (!run) return null;
  const trace = run.trace;
  if (step <= 0) return trace.puzzle.initial_board;
  const event = eventAt(trace, step);
  return event?.board_after || trace.summary.final_board;
}

function diffBoards(a, b) {
  const set = new Set();
  if (!a || !b) return set;
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i += 1) {
    if (a[i] !== b[i]) set.add(i);
  }
  return set;
}

function play() {
  if (state.step >= maxStep()) {
    state.step = 0;
  }
  els.play.textContent = "Ⅱ";
  els.play.setAttribute("aria-label", "Pause replay");
  // Slider is labelled "Speed", so invert: sliding right (higher) = faster (shorter delay).
  const speed = els.speed;
  const delay = Number(speed.min) + Number(speed.max) - Number(speed.value);
  state.timer = window.setInterval(() => {
    if (state.step >= maxStep()) {
      stop();
      return;
    }
    state.step += 1;
    render();
  }, delay);
}

function stop() {
  if (state.timer) {
    window.clearInterval(state.timer);
    state.timer = null;
  }
  els.play.textContent = "▶";
  els.play.setAttribute("aria-label", "Play replay");
}

function runsForPuzzle() {
  return data.runs.filter((run) => run.puzzle_id === state.puzzleId);
}

function getRun(id) {
  return data.runs.find((run) => run.id === id);
}

function maxStep() {
  const left = getRun(state.leftRunId)?.trace.events.length || 0;
  const right = getRun(state.rightRunId)?.trace.events.length || 0;
  return Math.max(left, right);
}

function eventAt(trace, step) {
  if (step <= 0) return null;
  return trace.events[Math.min(step, trace.events.length) - 1] || null;
}

function statusLine() {
  const left = getRun(state.leftRunId)?.trace.summary.status || "n/a";
  const right = getRun(state.rightRunId)?.trace.summary.status || "n/a";
  return `${left} · ${right}`;
}

function metaPills() {
  const puzzle = data.puzzles.find((item) => item.id === state.puzzleId);
  if (!puzzle) return "";
  return [
    puzzle.difficulty,
    `${puzzle.given_count} givens`,
    `${puzzle.blank_count} blanks`,
    `${data.runs.length} traces`,
  ]
    .map((item) => `<span class="pill">${escapeHtml(String(item))}</span>`)
    .join("");
}

function formatNumber(value, digits) {
  if (!Number.isFinite(value)) return "0";
  return Number(value).toFixed(digits);
}

function formatPercent(value) {
  if (!Number.isFinite(value)) return "0%";
  return `${Math.round(value * 100)}%`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

init();
