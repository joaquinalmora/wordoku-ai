"use strict";
const $ = id => document.getElementById(id);
const data = window.WORDOKU_SIMULATOR_DATA;
const lanes = [$("left"), $("right")];
const fragment = new URLSearchParams(location.hash.slice(1));
let timer;
let step = 0;

function element(tag, text, className = "") {
  const el = document.createElement(tag);
  el.className = className;
  el.textContent = text;
  return el;
}
function options(select, entries, initial) {
  select.replaceChildren(...entries.map(([key, text]) => new Option(text, key)));
  if (entries.some(([key]) => key === initial)) select.value = initial;
}
function selectedRuns() {
  return lanes.map(select => data.runs.find(run => run.id === select.value));
}
function frames(run) {
  return run.trace[$("view").value];
}
function last() {
  return Math.max(...selectedRuns().map(run => frames(run).length));
}
// Index milestones once so jumping and playing long retries stay responsive.
const milestones = new Map();
function nextEvent(kind) {
  let next = Infinity;
  for (const run of selectedRuns()) {
    const list = frames(run);
    if (!milestones.has(list)) {
      const marks = {jump: [], cut: [], retry: []};
      list.forEach((frame, i) => {
        if ((frame.rankings || frame.top_candidates).length > 1) marks.jump.push(i + 1);
        if (frame.dropped > 0) marks.cut.push(i + 1);
        if (i && frame.attempt > list[i - 1].attempt) marks.retry.push(i + 1);
      });
      milestones.set(list, marks);
    }
    const position = milestones.get(list)[kind].find(n => n > step);
    if (position) next = Math.min(next, position);
  }
  return next === Infinity ? null : next;
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "Play";
}
function puzzleChanged(initial = false) {
  const runs = data.runs.filter(run => run.puzzle_id === $("puzzle").value);
  if (!runs.length) throw Error("This puzzle has no recorded runs.");
  const items = runs.map(({ id, model, trace }) => {
    const mode = trace.strategy === "adaptive_beam" ? "adaptive" :
      trace.strategy === "beam" ? "beam " + trace.beam_width : trace.strategy;
    return [id, model.label + " (" + mode + ")"];
  });
  lanes.forEach((select, i) => options(select, items,
    initial && fragment.has(select.id) ? fragment.get(select.id) : runs[i % runs.length].id));
  $("right").closest("article").hidden = runs.length === 1;
  seek(initial ? Number(fragment.get("step") || 1) : 1);
}
function renderLane(run, host) {
  const { puzzle, summary } = run.trace;
  const list = frames(run);
  const search = $("view").value === "search_events";
  const frame = list[Math.min(step, list.length) - 1];
  const board = frame ? (search ? frame.board : frame.board_after) : puzzle.initial_board;
  const index = frame?.cell_index;
  const prune = frame?.type === "prune";
  const ranks = frame ? (search ? frame.top_candidates : frame.rankings) : [];
  const decision = element("div", "", "decision");
  const state = !frame ? "Starting grid" : prune ? "Dead end" :
    search ? (ranks.length === 1 ? "Forced move" : "Branch") : "Placed " + frame.chosen.letter;
  const location = frame ? " at R" + (frame.row + 1) + " C" + (frame.col + 1) : "";
  const width = search && frame && summary.adaptive_attempts
    ? summary.adaptive_attempts[frame.attempt - 1].beam_width : run.trace.beam_width;
  const detail = !frame ? puzzle.blank_count + " blanks" : search ?
    (width ? "Beam " + width + " · " : "") + "Board " + frame.node_id : frame.remaining_blanks + " blanks";
  decision.append(element("strong", state + location, prune ? "dead" : ""), element("span", detail));
  const ranking = element("div", "", "ranks");
  if (prune) ranking.textContent = "No legal letter remains. Discard this board.";
  if (!frame) ranking.textContent = "Choose a blank with the fewest legal letters.";
  ranks.forEach((item, i) => {
    const rejected = search && frame.rejected.includes(frame.children[i]);
    const cut = !rejected && frame.kept && !frame.kept.includes(frame.children[i]);
    const label = item.letter + " " + (item.probability * 100).toFixed(1) + "%";
    const rank = element("span", rejected ? label + " ×" : label,
      "rank" + (rejected ? " rejected" : cut ? " cut" : ""));
    if (rejected) rank.setAttribute("aria-label", label + ", contradiction");
    if (cut) rank.setAttribute("aria-label", label + ", dropped");
    ranking.append(rank);
  });
  if (frame?.kept) ranking.append(element("span", frame.kept.length + " kept" + (frame.dropped ? ", " + frame.dropped + " cut" : "")));
  const grid = element("div", "", "grid");
  grid.setAttribute("role", "img");
  grid.setAttribute("aria-label", run.model.label + ". " + state + location + ". " +
    board.map(v => v < 0 ? "blank" : puzzle.alphabet[v]).join(" "));
  board.forEach((v, i) => {
    const r = Math.floor(i / 9), c = i % 9;
    const current = i === index;
    const peer = frame && (r === frame.row || c === frame.col ||
      (Math.floor(r / 3) === Math.floor(frame.row / 3) && Math.floor(c / 3) === Math.floor(frame.col / 3)));
    const cell = element("span", v < 0 ? (current ? (prune ? "×" : "?") : "") : puzzle.alphabet[v], "cell");
    if (!puzzle.givens_mask[i]) cell.classList.add("placed");
    if (peer) cell.classList.add("peer");
    if (current) cell.classList.add("current");
    if (current && prune) cell.classList.add("invalid");
    grid.append(cell);
  });
  const metrics = element("div", "", "metrics");
  metrics.append(element("strong", summary.solved ? "Solved" : "Unsolved"),
    element("span", summary.nodes_expanded + " expansions"),
    element("span", summary.model_calls + " model calls"),
    element("span", summary.contradictions + " pruned"));
  host.replaceChildren(decision, ranking, grid, metrics);
  if (step >= list.length) {
    const truncated = search ? summary.search_events_truncated : summary.path_truncated;
    host.append(element("p", truncated ? "Trace limit reached. Totals cover the full search." :
      search ? "Search ended. Choose Final path to see the resulting grid." : "End of path."));
  }
}
function render() {
  const max = last();
  const search = $("view").value === "search_events";
  $("step").max = max;
  $("step").value = step;
  $("position").textContent = (search ? "Event " : "Move ") + step + " / " + max;
  $("guide").textContent = search ?
    "A red × marks a contradiction. Crossed-out letters missed the beam cut. A retry restarts with a wider beam." :
    "Follow the returned path one placement at a time. Blue letters are the solver’s moves.";
  $("prev").disabled = $("reset").disabled = !step;
  $("end").disabled = $("next").disabled = step >= max;
  for (const key of ["jump", "cut", "retry"]) {
    $(key).hidden = !search && key !== "jump";
    $(key).disabled = nextEvent(key) === null;
  }
  $("play").disabled = !max;
  selectedRuns().forEach((run, i) => renderLane(run, $(i ? "b" : "a")));
  const params = new URLSearchParams(["puzzle","left","right","view","step"].map(k => [k,$(k).value]));
  history.replaceState(null, "", "#" + params);
}
function seek(n) {
  stop();
  step = Math.min(last(), Math.max(0, Number.isInteger(n) ? n : 1));
  render();
}
function play() {
  if (timer) return stop();
  if (step >= last()) seek(0);
  $("play").textContent = "Pause";
  timer = setInterval(() => {
    step++;
    if (step >= last()) stop();
    render();
  }, Number($("speed").value));
}
function init() {
  if (!data?.puzzles?.length || !data.runs.length) throw Error("No puzzle traces found. Generate a replay to begin.");
  options($("puzzle"), data.puzzles.map(p => [p.id, p.display_word + " / " + p.given_count + " clues / " + p.id.split("-").pop()]), fragment.get("puzzle"));
  if (fragment.get("view") === "events") $("view").value = "events";
  $("puzzle").onchange = () => puzzleChanged();
  lanes.forEach(select => select.onchange = () => seek(1));
  $("view").onchange = () => seek(1);
  $("step").oninput = e => seek(Number(e.target.value));
  $("speed").onchange = () => { if (timer) { stop(); play(); } };
  $("play").onclick = play;
  $("prev").onclick = () => seek(step - 1);
  $("next").onclick = () => seek(step + 1);
  for (const key of ["jump", "cut", "retry"]) $(key).onclick = () => seek(nextEvent(key));
  $("reset").onclick = () => seek(0);
  $("end").onclick = () => seek(last());
  document.addEventListener("keydown", e => {
    if (e.target.matches("input, select") || e.altKey || e.metaKey || e.ctrlKey) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      seek(step + (e.key === "ArrowRight" ? 1 : -1));
    }
  });
  document.addEventListener("visibilitychange", stop);
  puzzleChanged(true);
  $("notice").hidden = true;
  $("player").hidden = false;
}
try { init(); } catch (error) {
  console.error(error);
  $("notice").textContent = "Replay unavailable. " + error.message;
}
