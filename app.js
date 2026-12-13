import { createBench } from "./bench.js";
import { mean, std, softmax, loss, argmax, total } from "./core";
import study from "./study.json";
const $ = (id) => document.getElementById(id);
const names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"];
const ramp = ["#C9DDE0", "#8FBFC4", "#4F97A6", "#2F6389", "#2B2F6B"];
const titles = {
  teacher: "MaxViT teacher",
  ce: "CE only",
  kd: "Standard KD",
  ordinal: "KD + ordinal",
};
const keys = Object.keys(titles);
const pct = (n) => (100 * n).toFixed(1) + "%";
const fmt = (n) => n.toFixed(4);
const grade = (i) => i + " · " + names[i];
const metric = (value, label) =>
  '<div class="metric"><b>' + value + "</b>" + label + "</div>";
const strip = (...items) => '<div class="strip">' + items.join("") + "</div>";
const table = (cols, rows) =>
  '<div class="scroll"><table><thead><tr>' +
  cols.map((c) => "<th>" + c + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows
    .map((r) => "<tr>" + r.map((v) => "<td>" + v + "</td>").join("") + "</tr>")
    .join("") +
  "</tbody></table></div>";
function rail(scores, ref) {
  const g = scores ? argmax(scores) : -1;
  let bracket = "";
  if (ref !== undefined && ref !== g)
    bracket =
      '<li aria-hidden="true" class="bracket ' +
      (Math.abs(g - ref) > 1 ? "large" : "") +
      '" style="left:' +
      (10 + 20 * Math.min(g, ref)) +
      "%;width:" +
      20 * Math.abs(g - ref) +
      '%"></li>';
  return (
    '<ol class="rail" aria-label="Grade scores">' +
    names
      .map(
        (name, i) =>
          '<li class="' +
          (g === i ? "pred" : "") +
          '" style="--tone:' +
          ramp[i] +
          '" ' +
          (g === i ? 'aria-current="true"' : "") +
          "><b>" +
          (scores ? pct(scores[i]) : "—") +
          "</b><i>" +
          i +
          "</i><span>" +
          name +
          "</span></li>",
      )
      .join("") +
    bracket +
    "</ol>"
  );
}
function tabs(id, labels, index, change) {
  const root = $(id);
  root.className = "controls";
  root.replaceChildren();
  labels.forEach((label, i) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.onclick = () => {
      for (const el of root.children) {
        el.classList.toggle("active", el === b);
        el.setAttribute("aria-pressed", el === b);
      }
      change(i);
    };
    root.append(b);
  });
  root.children[index].click();
}
const truth = study.truth,
  N = truth.length;
const models = study.models;
const predicted = (k) => models[k].scores.map(argmax);
const distance = (s) => total(s.map((p, i) => p * Math.abs(i - argmax(s))));
const pred = predicted("ordinal"),
  kd = predicted("kd");
const count = (fn) => truth.filter(fn).length;
let active,
  items = [],
  worker,
  busy = false;
function imageCanvas(bytes, w = 224, h = 224) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d"),
    im = ctx.createImageData(w, h);
  for (let j = 0; j < w * h; j++) {
    im.data[j * 4] = bytes[j * 3];
    im.data[j * 4 + 1] = bytes[j * 3 + 1];
    im.data[j * 4 + 2] = bytes[j * 3 + 2];
    im.data[j * 4 + 3] = 255;
  }
  ctx.putImageData(im, 0, 0);
  return c;
}
const bench = createBench({ imageCanvas, names, grade, distance, pct, argmax });
function show(item) {
  active = item;
  bench.render(item, items);
  if (SHOW_SAMPLES) gallery(!item);
  pipeline();
}
bench.select((item) => {
  if (!item) {
    items = [];
    retry = null;
    $("status").textContent = "";
  }
  show(item);
});
const progress = document.querySelector("progress");
function request(file) {
  return new Promise((resolve, reject) => {
    worker ??= new Worker("worker.js");
    worker.onerror = () =>
      reject(
        Error(
          "The model worker stopped. Retry with a smaller image or a current browser.",
        ),
      );
    worker.onmessage = ({ data }) => {
      if (data.status) $("status").textContent = data.status;
      progress.hidden = data.progress === undefined;
      if (!progress.hidden) progress.value = data.progress;
      if (data.ready || data.result) resolve(data.result);
      if (data.error) reject(Error(data.error));
    };
    worker.postMessage({ file });
  });
}
let retry,
  adding = false;
async function run(files = []) {
  if (busy) return;
  if (files.some((f) => !["image/jpeg", "image/png"].includes(f.type))) {
    $("status").textContent = "Choose a JPEG or PNG photo.";
    return;
  }
  if (
    files.length + (adding ? items.length : 0) > 8 ||
    files.some((f) => f.size > 16 * 1024 * 1024)
  ) {
    $("status").textContent =
      "Keep up to eight scans at a time, each up to 16 MiB.";
    return;
  }
  busy = true;
  bench.pending(true);
  retry = null;
  $("load").disabled = true;
  document.querySelectorAll(".choose, #sampleGrid button, #browse").forEach((b) => (b.disabled = true));
  try {
    $("status").textContent = "Preparing local model…";
    if (!files.length) await request();
    else {
      const next = [];
      for (const f of files) {
        const result = await request(f);
        result.name = f.name;
        next.push(result);
      }
      items = adding ? [...items, ...next] : next;
      show(bench.first(next));
    }
    $("load").textContent = "Model ready";
    $("status").textContent = "";
  } catch (e) {
    worker?.terminate();
    worker = null;
    retry = files;
    $("load").hidden = false;
    $("status").textContent = navigator.onLine
      ? e.message
      : "Offline. Reconnect and retry.";
    $("load").textContent = "Retry";
    $("load").disabled = false;
  } finally {
    progress.hidden = true;
    busy = false;
    bench.pending(false);
    document.querySelectorAll(".choose, #sampleGrid button, #browse").forEach((b) => (b.disabled = false));
  }
}
$("load").onclick = () => run(retry || []);
for (const b of document.querySelectorAll(".choose"))
  b.onclick = () => {
    adding = b.classList.contains("add");
    $("files").click();
  };
$("files").onchange = (e) => {
  if (e.target.files.length) run([...e.target.files]);
  e.target.value = "";
};
$("viewer").ondragover = (e) => {
  e.preventDefault();
  $("viewer").classList.add("drag");
};
$("viewer").ondragleave = () => $("viewer").classList.remove("drag");
$("viewer").ondrop = (e) => {
  e.preventDefault();
  $("viewer").classList.remove("drag");
  adding = true;
  if (e.dataTransfer.files.length) run([...e.dataTransfer.files]);
};
function gallery(open) {
  $("samples").hidden = !open;
  $("browse").hidden = !active;
  $("browse").textContent = open ? "Back to results" : "Browse samples";
  $("load").hidden = open && !retry;
  document.querySelector(".instrument").hidden = open;
  $("collection").hidden = open || !active;
}
if (SHOW_SAMPLES) {
  $("browse").onclick = () => gallery($("samples").hidden);
  for (let i = 0; i < 12; i++) {
    const button = document.createElement("button");
    const src = i === 8 ? "8.png" : i + ".jpg";
    const name = "Sample " + String(i + 1).padStart(2, "0");
    button.innerHTML = `<img alt="" src="${src}"><span>${name}</span><b aria-hidden="true">↗</b>`;
    button.onclick = async () => {
      if (busy) return;
      const grid = $("sampleGrid");
      grid.inert = true;
      button.setAttribute("aria-current", "true");
      $("status").textContent = "Opening " + name + "…";
      $("bench").scrollIntoView({block: "start"});
      try {
        const response = await fetch(src);
        if (!response.ok) throw Error("Photo unavailable");
        const blob = await response.blob();
        adding = false;
        await run([new File([blob], name + src.slice(-4), { type: blob.type })]);
        if (!retry) $("bench").focus({preventScroll: true});
      } catch {
        $("status").textContent = "Could not open this photo. Try again or choose another.";
      } finally {
        grid.inert = false;
        button.removeAttribute("aria-current");
      }
    };
    $("sampleGrid").append(button);
  }
}
function histogram(rgb, label) {
  const bins = Array.from({ length: 3 }, () => Array(64).fill(0));
  rgb.forEach((v, i) => bins[i % 3][v >> 2]++);
  const max = Math.max(...bins.flat());
  return (
    "<h3>" +
    label +
    '</h3><svg role="img" aria-label="' +
    label +
    " RGB distribution. Peak bins start at " +
    bins.map((a) => argmax(a) * 4).join(", ") +
    ' respectively." viewBox="0 0 320 110">' +
    bins
      .map(
        (a, i) =>
          '<polyline fill="none" stroke="' +
          ["#953f62", "#16785c", "#295591"][i] +
          '" stroke-width="2" points="' +
          a.map((v, j) => j * 5 + "," + (105 - (100 * v) / max)).join(" ") +
          '"/>',
      )
      .join("") +
    "</svg>"
  );
}
function pipeline() {
  const root = $("pipeline");
  root.innerHTML = "<h1>From pixels to grade</h1>";
  if (!active) {
    root.innerHTML +=
      '<article><h2>Start with a photograph</h2><p>Grade an image to inspect its pixel values, histogram and model outputs here.</p><a href="#bench">Open grading bench →</a></article>';
    return;
  }
  root.innerHTML +=
    '<div id="steps"></div><div class="stack"><article id="step"></article><article id="inspect"></article></div><div class="stack"><article>' +
    histogram(active.original, "Before CLAHE") +
    "</article><article>" +
    histogram(active.enhanced, "After CLAHE") +
    "</article></div><p>RGB counts per four intensity levels, independently scaled. Red, green and blue are shown in that order.</p>";
  tabs(
    "steps",
    ["Decode", "Resize", "CLAHE", "Normalize", "Logits", "Softmax"],
    0,
    (i) => {
      const item = active,
        desc = [
          "RGB · " +
            item.width +
            " × " +
            item.height +
            " pixels. Alpha is discarded and EXIF rotation is ignored.",
          "224 × 224 × 3 · Bilinear resizing with a wider filter for reductions.",
          "224 × 224 × 3 · Local contrast enhancement on LAB luminance, 8 × 8 tiles, clip limit 2.",
          "1 × 3 × 224 × 224 · RGB channels use ImageNet means and standard deviations.",
          "1 × 5 · Raw output of the classifier.",
          "1 × 5 · Exponentiate after subtracting the largest logit, then divide by the sum.",
        ];
      $("step").innerHTML = "<p>" + desc[i] + "</p>";
      const pic = imageCanvas(i < 2 ? item.original : item.enhanced);
      pic.className = "pixel";
      pic.tabIndex = 0;
      pic.setAttribute(
        "aria-label",
        "Model pixel inspector. Arrow keys move the cursor.",
      );
      $("step").append(pic);
      if (i === 0)
        $("step").insertAdjacentHTML(
          "beforeend",
          "<small>Preview at model resolution</small>",
        );
      if (i >= 4) {
        $("inspect").innerHTML =
          table(
            ["Grade", "Logit", "Score"],
            names.map((n, k) => [
              grade(k),
              fmt(item.logits[k]),
              pct(item.scores[k]),
            ]),
          ) + rail(item.scores);
        return;
      }
      let x = 112,
        y = 112;
      function pixel() {
        const pos = (y * 224 + x) * 3;
        $("inspect").innerHTML =
          "<h2>Pixel (" +
          x +
          ", " +
          y +
          ")</h2><p>Hover over the preview or focus it and use arrow keys.</p>" +
          table(
            ["Channel", "Resized", "Enhanced"],
            ["Red", "Green", "Blue"].map((n, j) => [
              n,
              item.original[pos + j],
              item.enhanced[pos + j],
            ]),
          ) +
          "<h3>Normalized channel values</h3>" +
          mean
            .map(
              (m, j) =>
                "<p>(" +
                item.enhanced[pos + j] +
                " / 255 − " +
                m +
                ") / " +
                std[j] +
                " = " +
                fmt((item.enhanced[pos + j] / 255 - m) / std[j]) +
                "</p>",
            )
            .join("");
      }
      pixel();
      pic.onpointermove = (e) => {
        x = Math.min(223, Math.floor((e.offsetX * 224) / pic.clientWidth));
        y = Math.min(223, Math.floor((e.offsetY * 224) / pic.clientHeight));
        pixel();
      };
      pic.onkeydown = (e) => {
        if (!e.key.startsWith("Arrow")) return;
        e.preventDefault();
        x = Math.max(
          0,
          Math.min(223, x + (e.key === "ArrowRight") - (e.key === "ArrowLeft")),
        );
        y = Math.max(
          0,
          Math.min(223, y + (e.key === "ArrowDown") - (e.key === "ArrowUp")),
        );
        pixel();
      };
    },
  );
}

function results() {
  $("results").innerHTML =
    '<h1>Held-out results</h1><p>Standard distillation achieved the highest test QWK. Adding the ordinal term left the count of large errors unchanged.</p><div id="model"></div><div id="stats"></div><div class="stack"><article><h2>Confusion matrix</h2><p>Rows are reference grades. Columns are predictions. Select a cell to inspect both.</p><div id="matrix"></div></article><article id="cell"></article></div><article><h2>Compression and agreement</h2>' +
    table(
      ["Run", "Accuracy", "QWK", "Parameters", "Checkpoint", "CPU median"],
      keys.map((k) => [
        titles[k],
        pct(count((v, i) => argmax(models[k].scores[i]) === v) / N),
        fmt(models[k].qwk),
        (models[k].params / 1e6).toFixed(2) + " M",
        models[k].size.toFixed(1) + " MiB",
        study.times[k] ? study.times[k].toFixed(2) + " ms" : "Unmeasured",
      ]),
    ) +
    "<p>PyTorch FP32 forward pass, one CPU thread, batch one, five warm-ups and 30 timed runs. Browser times include different operations.</p></article>";
  tabs("model", Object.values(titles), 3, (index) => {
    const k = keys[index],
      p = predicted(k),
      m = names.map((_, r) =>
        names.map((_, c) => count((v, i) => v === r && p[i] === c)),
      );
    const off = (n) => count((v, i) => Math.abs(v - p[i]) === n);
    $("stats").innerHTML = strip(
      metric(
        ((100 * off(0)) / N).toFixed(2) + "%",
        "Accuracy · " + off(0) + " / " + N,
      ),
      metric(fmt(models[k].qwk), "Quadratic weighted κ"),
      metric(off(1), "Off by one"),
      metric(N - off(0) - off(1), "Off by two or more"),
      metric(
        count((v, i) => v > p[i]),
        "All undergrades",
      ),
      metric(
        count((v, i) => v - p[i] >= 2),
        "Under by two or more",
      ),
    );
    $("matrix").innerHTML =
      '<table class="matrix"><thead><tr><th>Ref</th>' +
      names.map((n, i) => '<th scope="col">' + i + "</th>").join("") +
      "</tr></thead><tbody>" +
      m
        .map(
          (row, r) =>
            '<tr><th scope="row">' +
            r +
            "</th>" +
            row
              .map(
                (v, c) =>
                  '<td><button aria-label="Reference ' +
                  grade(r) +
                  ", predicted " +
                  grade(c) +
                  ", " +
                  v +
                  ' scans" class="' +
                  (v && Math.abs(r - c) > 1 ? "large" : "") +
                  '" style="background:rgba(79,151,166,' +
                  (0.06 + 0.66 * Math.sqrt(v / 180)) +
                  ')">' +
                  v +
                  "</button></td>",
              )
              .join("") +
            "</tr>",
        )
        .join("") +
      "</tbody></table>";
    const buttons = $("matrix").querySelectorAll("button");
    buttons.forEach(
      (b, j) =>
        (b.onclick = () => {
          buttons.forEach((btn) => btn.classList.toggle("active", btn === b));
          const r = Math.floor(j / 5),
            c = j % 5,
            idx = truth.findIndex((v, i) => r === v && p[i] === c);
          $("cell").innerHTML =
            "<h2>" +
            grade(r) +
            " → " +
            grade(c) +
            "</h2><p>" +
            m[r][c] +
            " scans with this reference and prediction.</p>" +
            (idx >= 0
              ? "<p>First matching example · anonymous row " +
                (idx + 1) +
                "</p>" +
                rail(models[k].scores[idx], r)
              : "") +
            "<h3>Reference grade " +
            r +
            " recall</h3><p>" +
            m[r][r] +
            " correct out of " +
            total(m[r]) +
            " reference scans · " +
            pct(m[r][r] / total(m[r])) +
            "</p><h3>Predicted grade " +
            c +
            " precision</h3><p>" +
            m[c][c] +
            " correct out of " +
            total(m.map((row) => row[c])) +
            " predicted · " +
            pct(m[c][c] / total(m.map((row) => row[c]))) +
            "</p>";
        }),
    );
    buttons[22].click();
  });
}
function errors() {
  const ids = truth.map((_, i) => i),
    changed = ids.filter((i) => pred[i] !== kd[i]);
  const large = (i) => Math.abs(pred[i] - truth[i]) >= 2;
  const severe = count((v) => v === 3),
    hit = count((v, i) => v === 3 && pred[i] === 3);
  $("errors").innerHTML =
    "<h1>" +
    pct(hit / severe) +
    " recall for severe DR</h1><p>The ordinal student identified " +
    hit +
    " of " +
    severe +
    " grade-3 scans correctly. Of the grade-4 scans, " +
    count((v, i) => v === 4 && pred[i] === 2) +
    " were assigned grade 2.</p><article><h2>" +
    changed.length +
    ' disagreements between students</h2><p>Select an anonymous test row. The bracket spans the distance to its reference grade.</p><div id="diff"></div><div class="stack" id="pair"></div></article><article><h2>Review budget</h2><p>Rank by the lowest top score or by the sum of each score times its distance from the predicted grade. Ties follow row order. Budgets round down.</p><div id="budget"></div><div id="review"></div></article><article><h2>Top score and observed accuracy</h2><p>Exploratory bins on the inspected test set. Scores are uncalibrated. No decision threshold was chosen.</p>' +
    table(
      ["Top score", "Scans", "Correct", "Correct rate", "Large errors"],
      [0.2, 0.4, 0.6, 0.8].map((lo, j) => {
        const a = ids.filter((i) => {
          const v = Math.max(...models.ordinal.scores[i]);
          return v >= lo && v < [0.4, 0.6, 0.8, 1.01][j];
        });
        const n = a.filter((i) => pred[i] === truth[i]).length;
        return [
          pct(lo) + " – " + (j === 3 ? "100%" : "<" + pct(lo + 0.2)),
          a.length,
          n,
          a.length ? pct(n / a.length) : "—",
          a.filter(large).length,
        ];
      }),
    ) +
    "</article>";
  tabs(
    "diff",
    changed.map((i) => "Row " + (i + 1)),
    0,
    (j) => {
      const i = changed[j];
      $("pair").innerHTML = ["kd", "ordinal"]
        .map(
          (k) =>
            "<div><h3>" +
            titles[k] +
            "</h3><p>Reference " +
            grade(truth[i]) +
            " · Predicted " +
            grade(argmax(models[k].scores[i])) +
            "</p>" +
            rail(models[k].scores[i], truth[i]) +
            "</div>",
        )
        .join("");
    },
  );
  tabs("budget", ["10%", "20%", "30%"], 0, (j) => {
    const n = Math.floor((N * (j + 1)) / 10),
      all = ids.filter(large).length;
    const measures = [(s) => 1 - Math.max(...s), distance];
    $("review").innerHTML =
      "<p>Inspect " +
      n +
      " scans. Random review would capture " +
      ((n * all) / N).toFixed(2) +
      " large errors on average.</p>" +
      table(
        [
          "Ranking",
          "Captured",
          "Large undergrades found",
          "Large errors outside queue",
        ],
        measures.map((fn, i) => {
          const scores = models.ordinal.scores.map(fn),
            chosen = ids
              .slice()
              .sort((a, b) => scores[b] - scores[a])
              .slice(0, n),
            caught = chosen.filter(large).length;
          return [
            ["Low top score", "Grade distance"][i],
            caught + " / " + all,
            chosen.filter((t) => truth[t] - pred[t] >= 2).length,
            all - caught,
          ];
        }),
      ) +
      "<small>Retrospective simulation. A review flag does not correct a grade.</small>";
  });
}
function lossLab() {
  $("loss").innerHTML =
    '<h1>Build the distillation loss</h1><p>Change a logit and inspect how the same prediction contributes to three training signals.</p><div class="controls"><label>Reference grade <select id="reference">' +
    names
      .map((_, i) => '<option value="' + i + '">' + grade(i) + "</option>")
      .join("") +
    '</select></label><button id="restore">Reset example</button></div><div id="values"></div><div class="stack">' +
    ["Student", "Teacher"]
      .map(
        (name, i) =>
          '<article class="sliders"><h2>' +
          name +
          " logits</h2>" +
          names
            .map(
              (_, j) =>
                "<label>" +
                grade(j) +
                '<input type="range" min="-5" max="5" step=".1" id="l' +
                i +
                j +
                '"><output></output></label>',
            )
            .join("") +
          '<div id="rail' +
          i +
          '"></div></article>',
      )
      .join("") +
    "</div><p>Cross-entropy rewards the reference grade. KL compares student to teacher at temperature 4 and scales by 16. The ordinal term averages squared cumulative score differences across five grades.</p><p>Total = 0.4 × CE + 0.3 × KL + 0.3 × ordinal.</p>";
  function update(reset = false) {
    const ref = $("reference");
    if (reset) ref.value = 2;
    const values = [
      [0, 1, 2, 0, -1],
      [0, 1, 3, 1, -2],
    ].map((row, i) => {
      const v = row.map((initial, j) => {
        const el = $("l" + i + j);
        if (reset) el.value = initial;
        el.nextElementSibling.value = el.value;
        return Number(el.value);
      });
      $("rail" + i).innerHTML = rail(softmax(v), Number(ref.value));
      return v;
    });
    const l = loss(...values, Number(ref.value));
    $("values").innerHTML = strip(
      metric(l.total.toFixed(5), "Total loss"),
      metric(fmt(l.ce), "CE"),
      metric(fmt(l.kd), "Scaled KL"),
      metric(fmt(l.ordinal), "Ordinal"),
    );
  }
  $("loss").oninput = () => update();
  $("restore").onclick = () => update(true);
  update(true);
}
function training() {
  $("training").innerHTML =
    '<h1>Training history</h1><p>The teacher stopped after nine of 20 scheduled epochs. Each run retained the checkpoint with the highest observed validation QWK.</p><div id="runs"></div><article id="chart"></article>';
  tabs("runs", Object.values(titles), 3, (i) => {
    const h = models[keys[i]].history,
      best = argmax(h.map((r) => r.val_qwk));
    const a = Math.min(...h.map((r) => r.val_qwk)) - 0.01,
      b = Math.max(...h.map((r) => r.val_qwk)) + 0.01;
    const x = (j) => 55 + (800 * j) / (h.length - 1),
      y = (r) => 210 - (180 * (r.val_qwk - a)) / (b - a);
    $("chart").innerHTML =
      '<h2>Validation QWK by epoch</h2><svg viewBox="0 0 920 255" role="img" aria-label="Validation kappa over ' +
      h.length +
      " epochs, highest at epoch " +
      (best + 1) +
      '"><polyline stroke="#0f6e73" stroke-width="3" fill="none" points="' +
      h.map((r, j) => x(j) + "," + y(r)).join(" ") +
      '"/>' +
      h
        .map(
          (r, j) =>
            '<circle cx="' +
            x(j) +
            '" cy="' +
            y(r) +
            '" r="' +
            (j === best ? 10 : 4) +
            '" fill="' +
            (j === best ? "#2b2f6b" : "#0f6e73") +
            '"/><text x="' +
            x(j) +
            '" y="242" text-anchor="middle">' +
            r.epoch +
            "</text>",
        )
        .join("") +
      '<circle id="cursor" fill="none" stroke="#10242b" stroke-width="2" r="14"/></svg><label>Inspect epoch <input type="range" id="epoch" min="1" max="' +
      h.length +
      '" value="' +
      (best + 1) +
      '"></label><div id="readout"></div><p>Selected epoch ' +
      (best + 1) +
      " · validation QWK " +
      fmt(h[best].val_qwk) +
      "</p><details><summary>All epoch values</summary>" +
      table(
        ["Epoch", "Loss", "QWK", "Learning rate"],
        h.map((r) => [
          r.epoch,
          fmt(r.train_loss),
          fmt(r.val_qwk),
          r.lr.toExponential(2),
        ]),
      ) +
      "</details>";
    $("epoch").oninput = () => {
      const j = Number($("epoch").value) - 1,
        r = h[j];
      $("cursor").setAttribute("cx", x(j));
      $("cursor").setAttribute("cy", y(r));
      $("readout").innerHTML = strip(
        metric(r.epoch, "Epoch"),
        metric(fmt(r.val_qwk), "Validation QWK"),
        metric(fmt(r.train_loss), "Training loss"),
        metric(r.lr.toExponential(2), "Learning rate"),
      );
    };
    $("epoch").oninput();
  });
}
function method() {
  const { train, val, test } = study.counts;
  $("method").innerHTML =
    "<h1>Method and limitations</h1><article><h2>What was measured?</h2><p>APTOS 2019 contains " +
    (train + val + test).toLocaleString("en-US") +
    " labelled retinal photographs. The study used " +
    train +
    " training, " +
    val +
    " validation and " +
    test +
    " held-out images. Exact pixel duplicates stayed together. Patient IDs were unavailable, so patient-level separation is unknown.</p><h2>What runs in your browser?</h2><p>A MaxViT-Tiny teacher provided soft targets for a ConvNeXt-Nano student. The grading bench runs the FP32 ordinal student selected at epoch " +
    study.epoch +
    " with validation QWK " +
    fmt(study.validation) +
    '. The standard KD run had higher test QWK. The ordinal penalty did not reduce errors of two or more grades.</p><p>Quadratic weighted kappa measures agreement beyond chance and weights errors by squared grade distance. Compare per-grade recall and raw counts before interpreting the overall score.</p><h2>How should I read Grad-CAM?</h2><p>Aqua-to-white shading highlights positive contributions to the chosen logit. The 7 × 7 feature grid is weighted by the analytic gradient through global pooling, LayerNorm and the classifier. An overlay cannot establish lesion locations or explain causality.</p><h2>Use and privacy</h2><p>Research demonstration only. One split and one training seed. No external clinical validation, calibration or ungradable-image detector. Unsuitable inputs can receive high scores. Seek professional eye care for medical advice.</p><p>The browser processes images locally in memory. Only model assets are cached by the application. Clear images or reload the page to clear the current session.</p><a href="https://www.kaggle.com/competitions/aptos2019-blindness-detection">APTOS 2019 ↗</a> · <a href="ort-license.txt">ONNX Runtime</a> · <a href="opencv-license.txt">OpenCV</a> · <a href="credits.txt">Software and image credits</a></article>';
}
function toggleMenu(open) {
  $("menu").setAttribute("aria-expanded", String(open));
  $("menu").textContent = open ? "Close ×" : "Menu +";
  $("navigation").classList.toggle("open", open);
}
$("menu").onclick = () =>
  toggleMenu($("menu").getAttribute("aria-expanded") !== "true");
$("navigation").onclick = () => toggleMenu(false);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && $("navigation").classList.contains("open")) {
    toggleMenu(false);
    $("menu").focus();
  }
});
document.addEventListener("click", (e) => {
  if (!e.target.closest("header") && $("navigation").classList.contains("open"))
    toggleMenu(false);
});
function navigate() {
  toggleMenu(false);
  const links = [...document.querySelectorAll("nav a")];
  const page = links.find((a) => a.hash === location.hash) || links[0];
  document.body.classList.toggle("darkroom", page.hash === "#bench");
  for (const a of links) {
    const on = a === page;
    $(a.hash.slice(1)).hidden = !on;
    a.classList.toggle("active", on);
    if (on) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  scrollTo(0, 0);
}
results();
errors();
lossLab();
training();
method();
show(null);
navigate();
window.onhashchange = navigate;
