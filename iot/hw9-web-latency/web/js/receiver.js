const POLL_MS = 10;
const consoleEl = document.getElementById('console');
const samples = [];  // [ts, receivedAt, latencyMs]
window.samples = samples;

function log(text) {
  consoleEl.textContent += text + '\n';
  consoleEl.scrollTop = consoleEl.scrollHeight;
}

function updateStats() {
  const ms = samples.map(s => s[2]);
  const mean = ms.reduce((a, b) => a + b, 0) / ms.length;
  const std = Math.sqrt(ms.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(ms.length - 1, 1));
  document.getElementById('stats').textContent =
    `n = ${ms.length}   mean = ${mean.toFixed(1)} ms   std = ${std.toFixed(1)} ms   ` +
    `min = ${Math.min(...ms).toFixed(1)} ms   max = ${Math.max(...ms).toFixed(1)} ms`;
}

function readData() {
  let got = false;
  fetch('/get_ts', { method: 'GET', cache: 'no-store' })
    .then(response => response.json())
    .then(ts => {
      if (ts === null) return;
      got = true;
      const receivedAt = performance.timeOrigin + performance.now();
      const latency = receivedAt - ts;
      samples.push([ts, receivedAt, latency]);
      log(`#${String(samples.length).padStart(3)}  ts = ${ts.toFixed(3)}  latency = ${latency.toFixed(1)} ms`);
      updateStats();
    })
    .catch(err => log(`GET failed: ${err}`))
    .finally(() => setTimeout(readData, got ? 0 : POLL_MS));  // drain a backlog right away
}

function downloadCSV() {
  const rows = samples.map((s, i) => [i + 1, s[0].toFixed(3), s[1].toFixed(3), s[2].toFixed(3)].join(','));
  const blob = new Blob([['index,ts_ms,received_ms,latency_ms', ...rows].join('\n') + '\n'], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'latency.csv';
  a.click();
}

readData();
