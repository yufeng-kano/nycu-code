const consoleEl = document.getElementById('console');
let timer = null;
let count = 0;

function log(text) {
  consoleEl.textContent += text + '\n';
  consoleEl.scrollTop = consoleEl.scrollHeight;
}

function sendTs() {
  const ts = performance.timeOrigin + performance.now();
  count += 1;
  log(`#${String(count).padStart(3)}  ts = ${ts.toFixed(3)}`);
  fetch('/post_ts', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(ts),
  }).catch(err => log(`POST failed: ${err}`));
}

function tick() {
  // Schedule the next send first, so the period does not include the POST round trip
  const samples = Number(document.getElementById('samples').value);
  if (count >= samples) return stopPOST();
  timer = setTimeout(tick, Number(document.getElementById('interval').value));
  sendTs();
}

function startPOST() {
  count = 0;
  consoleEl.textContent = '';
  document.getElementById('start').disabled = true;
  document.getElementById('stop').disabled = false;
  tick();
}

function stopPOST() {
  clearTimeout(timer);
  log(`Stopped after ${count} timestamps.`);
  document.getElementById('start').disabled = false;
  document.getElementById('stop').disabled = true;
}
