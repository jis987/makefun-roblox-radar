// Undervisited Radar — Roblox breakout forecaster.
// Ranks the eligible games (< 25,000 visits) likeliest to pass 100,000
// visits within the 30 days after the snapshot, likeliest first.
//
// Method (fitted on the 12 public practice snapshots, leave-one-week-out
// validated): three small models vote on every eligible game and their
// probabilities are averaged —
//   1. a logistic regression on breakout (yes/no);
//   2. a ridge regression on log(30-day visits), turned into a probability
//      of crossing the 100k bar with its residual spread;
//   3. a ridge regression on the game's implied future daily growth rate,
//      projected forward 30 days from its recent level, again turned into
//      a crossing probability.
// Features are computed from the 14 daily counts after despiking (any day
// over 3x the game's median day is replaced by the median — one-day spikes
// fade within days and must not inflate the level), plus favorites ratio,
// session length, age, and the snapshot's platform drift. Two fading-spike
// signals matter most for the tail of a spike: the peak-to-last-day ratio
// and the days since the peak day in the last week (a game whose peak was
// today is still rising; one whose peak was six days ago is dead). The
// drift (whole platform's last-half vs first-half daily visits) also gates
// the empty list: below 1.075 the week looks like a no-breakout week and
// we answer [], because any pick on such a week scores 0 while [] scores 1.
// How many games to list grows with drift: quiet weeks hold 2-4 breakouts,
// viral weeks 11-18, so the list length is k = 4 + 12*(drift-1), clamped
// to [3, 10], and only games with probability >= 0.08 are listed.
//
// Self-contained TypeScript (erasable syntax only), Node 22 stdlib only,
// no network, no clock reads, deterministic: the same input always writes
// the same bytes. Reads $MAKEFUN_INPUT_DIR/<id>.in (else /input/<id>.in),
// writes $MAKEFUN_OUTPUT_DIR/<id>.out (else /output/<id>.out).

import * as fs from "node:fs";
import * as path from "node:path";

// --- fitted constants (from the 12 practice snapshots) -------------------
// Feature order (30, index 0 is the intercept):
//  1 log(l3+1)  2 log(l7+1)  3 log(med7+1)  4 slope  5 slope7
//  6 max(0,slope-0.08)  7 max(0,slope7-0.08)  8 log(l3/need+0.01)
//  9 log(age)  10 young(age<=4)  11 fav*10  12 sess/10
//  13 young*fav*10  14 young*sess/10  15 log(visits+1)  16 drift
//  17 last/(med7+1)  18 consistency  19 tot14/visits  20 log(l3/l7)
//  21 slope*log(l3+1)  22 l3 percentile in snapshot  23 monotonicity
//  24 log(last/first) for young launches  25 drift*slope
//  26 log(peak/last-day)  27 days-since-peak/6
//  28 young*log(l3+1)  29 young*slope
const MU = [4.603202, 4.610016, 4.579788, 0.005158, 0.003124, 0.009552, 0.009081, -2.983465, 3.572775, 0.127312, 0.524672, 1.389871, 0.066152, 0.170039, 8.060291, 1.236141, 1.004237, 0.998055, 0.547756, -0.006824, 0.031037, 0.500615, 0.480645, 0.001443, 0.010871, 0.3025, 0.444516, 0.740831, 0.002535];
const SD = [1.465453, 1.467653, 1.468595, 0.081312, 0.084012, 0.036083, 0.035863, 1.037102, 1.581743, 0.333322, 0.29847, 0.774814, 0.205984, 0.522828, 1.31499, 0.212167, 0.287706, 0.018671, 0.369869, 0.138089, 0.456382, 0.288057, 0.222365, 0.110682, 0.104677, 0.288147, 0.358684, 1.973978, 0.054711];
const W_LOGREG = [-3.934049, 0.133427, 0.151628, 0.127926, 0.206933, -0.218572, 0.201377, -0.177828, 0.249751, -0.006991, 0.000185, 0.283407, 0.135794, 0.054647, 0.10924, 0.003248, 0.285714, 0.062141, -0.014235, -0.018813, -0.202039, 0.451116, 0.177355, 0.248729, -0.025527, 0.294528, 0.048398, -0.018147, 0.050816, -0.357249];
const W_RIDGE = [8.00947, 0.800173, 0.651347, 0.410142, 0.314393, -0.26132, 0.191842, -0.224464, -0.420668, -0.094042, 0.129838, 0.054661, 0.046698, 0.057556, 0.097447, -0.017922, 0.068776, -0.005596, 0.018314, -0.087224, 0.03227, 0.090509, 0.073867, 0.067289, 0.0849, 0.449139, -0.089958, -0.004546, -0.274939, -0.34449];
const W_GROWTH = [0.005014, -0.009014, -0.008687, 0.020679, 0.018505, -0.019792, 0.009215, -0.009535, -0.006456, -0.000163, -0.000692, 0.004101, 0.003299, 0.003094, 0.005801, -0.007999, 0.005388, -0.001522, 0.000902, -0.005166, -0.00125, 0.000151, 0.007431, 0.004963, 0.003837, 0.028194, -0.006774, -0.001808, -0.008473, -0.016403];
const SIGMA_RIDGE = 0.61801;
const SIGMA_LOG = 0.9;
const DRIFT_GATE = 1.075;
const T_PICK = 0.08;

// --- small numeric helpers ------------------------------------------------
function median(a: number[]): number {
  if (a.length === 0) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = s.length;
  return m % 2 === 1 ? s[(m - 1) / 2] : (s[m / 2 - 1] + s[m / 2]) / 2;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

// Log-linear slope of log(daily+1) over the window, clamped.
function slopeOf(w: number[]): number {
  const n = w.length;
  if (n < 2) return 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += i;
    my += Math.log(w[i] + 1);
  }
  mx /= n;
  my /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = i - mx;
    num += dx * (Math.log(w[i] + 1) - my);
    den += dx * dx;
  }
  if (den === 0) return 0;
  return clamp(num / den, -0.2, 0.45);
}

// Despike: days after release only; any day over 3x the median day is
// replaced by the median (one-day spikes fade within days).
function cleanSeries(daily: number[], age: number): number[] {
  const n = daily.length;
  const start = age < n ? Math.max(0, n - age) : 0;
  const vals = daily.slice(start);
  if (vals.length === 0) return [0];
  const med = median(vals);
  if (med <= 0) return vals;
  return vals.map((v) => (v > 3 * med ? med : v));
}

function sigmoid(z: number): number {
  if (z > 30) return 1;
  if (z < -30) return 0;
  return 1 / (1 + Math.exp(-z));
}

// Normal CDF via Abramowitz-Stegun erf (accurate to ~1e-7, deterministic).
function erf(x: number): number {
  const s = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-ax * ax);
  return s * y;
}
function phi(z: number): number {
  return 0.5 * (1 + erf(z / Math.SQRT2));
}

function dot(w: number[], z: number[]): number {
  let s = w[0];
  for (let i = 0; i < z.length; i++) s += w[i + 1] * z[i];
  return s;
}

// --- per-game features ----------------------------------------------------
interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function features(g: Game, drift: number, l3pct: number): { x: number[]; l3: number; need: number } {
  const d = g.daily_visits;
  const age = g.days_since_release;
  const c = cleanSeries(d, age);
  const n = c.length;
  const sum3 = c.slice(-3).reduce((a, b) => a + b, 0);
  const sum7 = c.slice(-7).reduce((a, b) => a + b, 0);
  const l3 = sum3 / Math.min(3, n);
  const l7 = sum7 / Math.min(7, n);
  const med7 = median(c.slice(-7));
  const sl = slopeOf(c.slice(-14));
  const sl7 = slopeOf(c.slice(-7));
  const need = (100000 - g.visits) / 30;
  const ratio = need > 0 ? l3 / need : 9;
  const fav = g.favorites / Math.max(1, g.visits);
  const sess = g.avg_session_min;
  const last = c[n - 1];
  let cons = 0;
  if (med7 > 0) {
    const w7 = c.slice(-7);
    let cnt = 0;
    for (const v of w7) if (v >= 0.5 * med7) cnt++;
    cons = cnt / Math.min(7, n);
  }
  const tot14 = d.reduce((a, b) => a + b, 0);
  const totr = tot14 / Math.max(1, g.visits);
  const young = age <= 4 ? 1 : 0;
  let mono = 0;
  for (let i = Math.max(0, n - 7); i < n - 1; i++) if (c[i + 1] >= c[i]) mono++;
  mono /= 6;
  const lf = young === 1 && c[0] > 0 ? c[n - 1] / c[0] : 1;
  // Fading-spike signals from the cleaned last 7 days: how far the peak
  // sits above the last day, and how many days ago the peak was.
  const w7 = c.slice(-7);
  const mx7 = Math.max(...w7);
  const fade = last > 0 ? mx7 / last : 9;
  let idxMax = w7.length - 1;
  for (let i = w7.length - 1; i >= 0; i--) {
    if (w7[i] === mx7) { idxMax = i; break; }
  }
  const dsp = (w7.length - 1 - idxMax) / 6;
  const logl3 = Math.log(l3 + 1);
  const x = [
    1,
    logl3,
    Math.log(l7 + 1),
    Math.log(med7 + 1),
    sl,
    sl7,
    Math.max(0, sl - 0.08),
    Math.max(0, sl7 - 0.08),
    Math.log(ratio + 0.01),
    Math.log(age),
    young,
    fav * 10,
    sess / 10,
    young * fav * 10,
    young * sess / 10,
    Math.log(g.visits + 1),
    drift,
    last / (med7 + 1),
    cons,
    totr,
    l7 > 0 ? Math.log(l3 / l7) : 0,
    sl * logl3,
    l3pct,
    mono,
    Math.log(lf),
    drift * sl,
    Math.log(fade),
    dsp,
    young * logl3,
    young * sl,
  ];
  return { x, l3, need };
}

function breakoutProbability(g: Game, drift: number, l3pct: number): number {
  const { x, l3, need } = features(g, drift, l3pct);
  const z: number[] = [];
  for (let i = 0; i < MU.length; i++) z.push((x[i + 1] - MU[i]) / SD[i]);
  // Model 1: logistic regression on breakout.
  const p1 = sigmoid(dot(W_LOGREG, z));
  // Model 2: ridge on log(30-day visits) -> crossing probability.
  const predLog = dot(W_RIDGE, z);
  const p2 = phi((predLog - Math.log(need * 30 + 1)) / SIGMA_RIDGE);
  // Model 3: ridge on implied future daily growth -> 30-day projection.
  const gpred = clamp(dot(W_GROWTH, z), -0.02, 0.3);
  let predOut = 0;
  let cur = l3;
  for (let t = 0; t < 30; t++) {
    predOut += cur;
    cur *= 1 + gpred;
  }
  const p3 = phi((Math.log(Math.max(1, predOut)) - Math.log(Math.max(1, need * 30))) / SIGMA_LOG);
  return (p1 + p2 + p3) / 3;
}

// --- main -----------------------------------------------------------------
function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  const files = fs.readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort();
  fs.mkdirSync(outputDir, { recursive: true });
  for (const file of files) {
    const id = file.slice(0, -3);
    const snap = JSON.parse(fs.readFileSync(path.join(inputDir, file), "utf8"));
    const games: Game[] = snap.games || [];
    // Platform drift: whole snapshot's last-half vs first-half daily visits.
    const minLen = games.reduce((m, g) => Math.min(m, g.daily_visits.length), 1 << 30);
    const h = Math.max(1, Math.floor(minLen / 2));
    let lastSum = 0;
    let firstSum = 0;
    for (const g of games) {
      const d = g.daily_visits;
      for (const v of d.slice(-h)) lastSum += v;
      for (const v of d.slice(0, h)) firstSum += v;
    }
    const drift = firstSum > 0 ? lastSum / firstSum : 1;
    // Eligible games and their cleaned last-3-day level (for percentiles).
    const elig = games.filter((g) => g.visits < 25000);
    const l3s = elig.map((g) => {
      const c = cleanSeries(g.daily_visits, g.days_since_release);
      return c.slice(-3).reduce((a, b) => a + b, 0) / Math.min(3, c.length);
    });
    const sortedL3 = [...l3s].sort((a, b) => a - b);
    const scored = elig.map((g, i) => {
      const rank = sortedL3.filter((v) => v <= l3s[i]).length;
      const l3pct = (rank - 0.5) / Math.max(1, sortedL3.length);
      return { id: g.id, p: breakoutProbability(g, drift, l3pct) };
    });
    scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    let ranked: string[] = [];
    if (drift >= DRIFT_GATE) {
      const k = clamp(Math.round(4 + 12 * (drift - 1)), 3, 10);
      for (const s of scored) {
        if (ranked.length >= k) break;
        if (s.p >= T_PICK) ranked.push(s.id);
      }
    }
    fs.writeFileSync(path.join(outputDir, id + ".out"), JSON.stringify({ ranked }) + "\n", "utf8");
  }
}

main();
