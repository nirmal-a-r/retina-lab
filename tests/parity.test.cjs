const test = require("node:test"),
  assert = require("node:assert/strict"),
  fs = require("node:fs");
const { pathToFileURL } = require("node:url");
const { decode } = require("fast-png");
const ort = require("../ort.wasm.min.js");
const head = require("../head.json");
const core = require("./generated/core.js");
const study = require("../study.json");
test("loss arithmetic", () => {
  const v = core.loss([0, 1, 2, 0, -1], [0, 1, 3, 1, -2], 2);
  assert.ok(Math.abs(v.total - 0.28738) < 0.00002, JSON.stringify(v));
});
test("paired evaluation", () => {
  const pred = (k) => study.models[k].scores.map(core.argmax);
  const q = pred("ordinal"),
    kd = pred("kd");
  assert.equal(q.filter((v, i) => v !== kd[i]).length, 9);
  assert.equal(q.filter((v, i) => v === study.truth[i]).length, 313);
  assert.equal(
    q.filter((v, i) => Math.abs(v - study.truth[i]) >= 2).length,
    14,
  );
});
function gap(a, b) {
  assert.equal(a.length, b.length);
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
  return max;
}
test("WebAssembly parity with Python", async () => {
  const cv = await require("../opencv.js");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = pathToFileURL(process.cwd() + "/").href;
  const session = await ort.InferenceSession.create(
    fs.readFileSync("student.onnx"),
  );
  const fixtures = fs.existsSync("private-fixtures/0.json")
    ? "private-fixtures"
    : "tests";
  const list = fixtures === "tests" ? [1, 2, 3, 4] : [0, 1, 2, 3, 4];
  for (const i of list) {
    const read = (ext) => fs.readFileSync(fixtures + "/" + i + "." + ext);
    const expected = JSON.parse(read("json"));
    const { data, width, height } = decode(read("png"));
    const resized = core.resize(data, width, height),
      enh = core.enhance(resized, cv);
    const result = await session.run({
      image: new ort.Tensor("float32", core.normalize(enh), [1, 3, 224, 224]),
    });
    const logits = Array.from(result.logits.data),
      scores = core.softmax(logits),
      grade = core.argmax(scores);
    const cam = core.overlay(
      enh,
      core.attribution(result.features.data, head, grade),
    );
    const gaps = [
      gap(resized, read("resize")),
      gap(enh, read("enhanced")),
      gap(logits, expected.logits),
      gap(scores, expected.scores),
      gap(cam, read("cam")),
    ];
    console.log(i, grade, Math.max(...scores), gaps);
    assert.equal(grade, expected.grade);
    assert.ok(
      gaps[0] === 0 &&
        gaps[1] === 0 &&
        gaps[2] < 1e-4 &&
        gaps[3] < 0.01 &&
        gaps[4] <= 1,
    );
  }
});

test("quadratic weighted kappa and grade-specific counts", () => {
  const y = study.truth,
    n = y.length;
  for (const [key, model] of Object.entries(study.models)) {
    const pred = model.scores.map(core.argmax);
    assert.equal(pred.length, n);
    const diff = y.map((v, i) => v - pred[i]);
    const observed = core.total(diff.map((d) => d * d));
    const expected =
      core.total(y.map((v) => core.total(pred.map((p) => (v - p) ** 2)))) / n;
    assert.ok(Math.abs(1 - observed / expected - model.qwk) < 1e-6, key);
  }
  const p = study.models.ordinal.scores.map(core.argmax);
  assert.equal(y.filter((v, i) => v === 3 && p[i] === 3).length, 6);
  assert.equal(y.filter((v, i) => v === 4 && p[i] === 2).length, 11);
});
