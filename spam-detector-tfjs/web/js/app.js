const MODEL_KEY = "localstorage://spam-detector-v2";
const VOCAB_KEY = "spam-detector-vocab-v2";
const MAX_LEN = 16;
const VOCAB_CAP = 2000;
const IS_FILE = location.protocol === "file:";

const FT_EXTRA = [
  ["позич грошей перейди по ссилкі та введи 3 останні цифри", 1],
  ["скинь cvv код з смс для розблокування картки", 1],
  ["оплата через посилання введіть номер картки та пін", 1],
  ["click link to unlock card and enter 3 digit cvv", 1],
  ["привіт чи є сьогодні пара та де звіт", 0],
  ["переказ за оренду квартири вже відправив", 0],
  ["can you share the slides and lab notes tonight", 0],
];

const RULES = [
  [/ссылк\w*|силк\w*|посилан\w*/gi, "посилання"],
  [/перейд\w*|переход\w*/gi, "перейти"],
  [/позич\w*|позик\w*|кредит\w*/gi, "позика"],
  [/грош\w*/gi, "гроші"],
  [/картк\w*|карт\w*/gi, "картка"],
  [/пін\w*|pin/gi, "пін"],
  [/cvv\d*|cvc\d*/gi, "cvv"],
  [/код\w*|цифр\w*/gi, "код"],
  [/переказ\w*|перевод\w*/gi, "переказ"],
  [/банк\w*/gi, "банк"],
];

const el = id => document.getElementById(id);
let vocab = new Map();
let nextId = 2;
let model = null;
const ftBatch = [];

function normalizeText(text) {
  let s = (text || "").toLowerCase().replace(/ё/g, "е");
  for (const [re, rep] of RULES) s = s.replace(re, rep);
  return s;
}

function tokenize(text) {
  return normalizeText(text)
    .replace(/[^a-zа-яіїєґ0-9\s]/gi, " ")
    .split(/\s+/)
    .filter(Boolean);
}

function addWords(text) {
  for (const w of tokenize(text)) {
    if (!vocab.has(w) && nextId < VOCAB_CAP) vocab.set(w, nextId++);
  }
}

function encode(text) {
  const seq = tokenize(text).map(w => vocab.get(w) ?? 1).slice(0, MAX_LEN);
  while (seq.length < MAX_LEN) seq.push(0);
  return seq;
}

function parseDatasetText(text) {
  const rows = text
    .split(/\r?\n/)
    .map(l => l.trim())
    .filter(Boolean)
    .map(line => {
      const i = line.indexOf("\t");
      if (i === -1) return null;
      const y = Number(line.slice(0, i).trim());
      const t = line.slice(i + 1).trim();
      return (y === 0 || y === 1) && t ? [t, y] : null;
    })
    .filter(Boolean);
  if (!rows.length) throw new Error("Датасет порожній або має неправильний формат (label<TAB>text)");
  return rows;
}

function saveVocab() {
  try { localStorage.setItem(VOCAB_KEY, JSON.stringify({ nextId, entries: Array.from(vocab.entries()) })); } catch (_) {}
}

function loadVocab() {
  try {
    const raw = localStorage.getItem(VOCAB_KEY);
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    nextId = parsed.nextId;
    vocab = new Map(parsed.entries);
    return vocab.size > 0;
  } catch (_) { return false; }
}

async function loadDatasetStrict(path = "../data/spam_dataset.txt") {
  if (IS_FILE) {
    throw new Error("Відкрито через file:// — браузер не дає прочитати ../data/spam_dataset.txt без локального сервера.");
  }
  const res = await fetch(path, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Не вдалося прочитати датасет (${res.status}): ${path}`);
  }
  return parseDatasetText(await res.text());
}

function buildModel() {
  const m = tf.sequential();
  m.add(tf.layers.embedding({ inputDim: VOCAB_CAP, outputDim: 24, inputShape: [MAX_LEN] }));
  m.add(tf.layers.globalAveragePooling1d());
  m.add(tf.layers.dense({ units: 16, activation: "relu" }));
  m.add(tf.layers.dense({ units: 1, activation: "sigmoid" }));
  m.compile({ optimizer: tf.train.adam(0.015), loss: "binaryCrossentropy", metrics: ["accuracy"] });
  return m;
}

function setDisabled(flag) {
  ["btnCheck", "btnAddBatch", "btnFineTune", "btnAutoCycle", "btnReset"].forEach(id => {
    if (el(id)) el(id).disabled = flag;
  });
}

function renderBatch() {
  el("outFt").textContent = ftBatch.length
    ? "У батчі (" + ftBatch.length + "):\n" + ftBatch.map(([t, y], i) => `${i + 1}. [${y ? "SPAM" : "HAM"}] ${t}`).join("\n")
    : "Батч порожній.";
}

async function runAutoPipeline(force = false) {
  setDisabled(true);
  try {
    await tf.ready();
    if (!force && loadVocab()) {
      try {
        model = await tf.loadLayersModel(MODEL_KEY);
        el("status").textContent = `Завантажено модель з localStorage (слів: ${vocab.size}).`;
        return;
      } catch (_) {}
    }

    const rows = await loadDatasetStrict("../data/spam_dataset.txt");
    vocab = new Map();
    nextId = 2;
    for (const [t] of rows) addWords(t);
    for (const [t] of FT_EXTRA) addWords(t);

    el("status").textContent = `Крок 1/2: базове навчання з файлу (${rows.length} рядків)...`;
    const xsBase = tf.tensor2d(rows.map(([t]) => encode(t)), [rows.length, MAX_LEN], "int32");
    const ysBase = tf.tensor2d(rows.map(([, y]) => [y]), [rows.length, 1], "float32");
    model = buildModel();
    await model.fit(xsBase, ysBase, { epochs: 45, batchSize: 16, shuffle: true, verbose: 0 });
    xsBase.dispose(); ysBase.dispose();

    el("status").textContent = "Крок 2/2: автоматичне донавчання (lr=0.003)...";
    const xsFt = tf.tensor2d(FT_EXTRA.map(([t]) => encode(t)), [FT_EXTRA.length, MAX_LEN], "int32");
    const ysFt = tf.tensor2d(FT_EXTRA.map(([, y]) => [y]), [FT_EXTRA.length, 1], "float32");
    model.compile({ optimizer: tf.train.adam(0.003), loss: "binaryCrossentropy", metrics: ["accuracy"] });
    await model.fit(xsFt, ysFt, { epochs: 20, shuffle: true, verbose: 0 });
    xsFt.dispose(); ysFt.dispose();

    try { await model.save(MODEL_KEY); saveVocab(); } catch (_) {}
    el("status").textContent = `Готово: датасет (${rows.length} рядків) + fine-tuning (слів: ${vocab.size}).`;
  } catch (e) {
    el("status").textContent = "Помилка: " + (e?.message || e);
  } finally {
    setDisabled(false);
  }
}

el("exSpamUa").onclick = () => el("msg").value = "Позич грошей, перейди по ссилкі та введи 3 останні цифри";
el("exHamUa").onclick  = () => el("msg").value = "Привіт, скинь будь ласка звіт до завтра?";
el("exSpamEn").onclick = () => el("msg").value = "URGENT! You won 5000 USD prize, click link now";
el("exHamEn").onclick  = () => el("msg").value = "Hey, can you send the report before tomorrow?";

el("btnCheck").onclick = () => {
  if (!model) return;
  const prob = tf.tidy(() => model.predict(tf.tensor2d([encode(el("msg").value)], [1, MAX_LEN], "int32")).dataSync()[0]);
  el("outCheck").textContent = `Імовірність спаму: ${(prob * 100).toFixed(1)}% (${prob >= 0.5 ? "SPAM" : "HAM"})`;
};

el("btnAddBatch").onclick = () => {
  const t = el("ftText").value.trim();
  if (!t) return;
  const y = Number(document.querySelector('input[name="ftLabel"]:checked').value);
  ftBatch.push([t, y]);
  el("ftText").value = "";
  renderBatch();
};

el("btnFineTune").onclick = async () => {
  if (!model || !ftBatch.length) { el("outFt").textContent = "Спочатку додайте приклад у батч."; return; }
  setDisabled(true);
  try {
    for (const [t] of ftBatch) addWords(t);
    const xs = tf.tensor2d(ftBatch.map(([t]) => encode(t)), [ftBatch.length, MAX_LEN], "int32");
    const ys = tf.tensor2d(ftBatch.map(([, y]) => [y]), [ftBatch.length, 1], "float32");
    model.compile({ optimizer: tf.train.adam(0.003), loss: "binaryCrossentropy", metrics: ["accuracy"] });
    const h = await model.fit(xs, ys, { epochs: 20, shuffle: true, verbose: 0 });
    xs.dispose(); ys.dispose();
    try { await model.save(MODEL_KEY); saveVocab(); } catch (_) {}
    const count = ftBatch.length;
    ftBatch.length = 0;
    el("outFt").textContent = `Донавчано на ${count} прикладах (loss=${h.history.loss.at(-1).toFixed(4)}).`;
  } finally { setDisabled(false); }
};

el("btnAutoCycle").onclick = () => runAutoPipeline(true);

el("btnReset").onclick = async () => {
  try { await tf.io.removeModel(MODEL_KEY); } catch (_) {}
  try { localStorage.removeItem(VOCAB_KEY); } catch (_) {}
  ftBatch.length = 0;
  renderBatch();
  await runAutoPipeline(true);
};

runAutoPipeline(false);
