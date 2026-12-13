const fs = require("node:fs"),
  crypto = require("node:crypto"),
  esbuild = require("esbuild");
const path = require("node:path");
const out = "dist";
fs.mkdirSync(out, { recursive: true });
// The three release chunks fit GitHub's browser upload limit.
// A local research export takes precedence over the bundled checkpoint.
if (!fs.existsSync("student.onnx")) {
  const chunks = [1, 2, 3].map(i => fs.readFileSync("model/student.part" + i));
  const assembled = Buffer.concat(chunks);
  const expected = "88c69845ebf0b244edd212a3fed04ed33a29f55a48d614adefad94710f2db3ce";
  if (crypto.createHash("sha256").update(assembled).digest("hex") !== expected)
    throw new Error("Model checksum mismatch. Restore all three parts in model/.");
  fs.writeFileSync("student.onnx", assembled);
}
const file = "student.onnx",
  bytes = fs.readFileSync(file),
  digest = crypto.createHash("sha256").update(bytes).digest("hex");
const model = "student-" + digest.slice(0, 12) + ".onnx";
const samples = (process.env.SHOW_SAMPLES ?? (process.env.VERCEL === "1" ? "true" : "false")) === "true";
for (const name of fs.readdirSync(out)) {
  if (/^student-[a-f0-9]{12}\.onnx$/.test(name) && name !== model)
    fs.unlinkSync(path.join(out, name));
  if (!samples && /^[0-3]\.jpg$/.test(name))
    fs.unlinkSync(path.join(out, name));
}
function copy(name, to = path.basename(name)) {
  fs.copyFileSync(name, path.join(out, to));
}
copy(file, model);
for (const f of [
  "index.html",
  "style.css",
  "aperture.css",
  "mark.svg",
  "404.html",
  "preview.png",
  "credits.txt",
  "ort.wasm.min.js",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
  "opencv.js",
  "ort-license.txt",
  "opencv-license.txt",
])
  copy(f);
if (samples) for (let i = 0; i < 4; i++) copy(i + ".jpg");
for (const f of [
  "source-sans-3",
  "schibsted-grotesk",
  "bricolage-grotesque",
  "instrument-sans",
]) {
  const root = "node_modules/@fontsource-variable/" + f;
  copy(root + "/files/" + f + "-latin-wght-normal.woff2", f + ".woff2");
  copy(root + "/LICENSE", f + "-license.txt");
}
copy("node_modules/@jsquash/jpeg/codec/dec/mozjpeg_dec.wasm");
copy("node_modules/fast-png/LICENSE", "png-license.txt");
copy("node_modules/@jsquash/jpeg/LICENSE", "jpeg-license.txt");
const options = {
  bundle: true,
  minify: true,
  target: "es2022",
  format: "iife",
};
esbuild.buildSync({
  ...options,
  entryPoints: ["app.js"],
  outfile: "dist/app.js",
  define: { SHOW_SAMPLES: JSON.stringify(samples) },
});
esbuild.buildSync({
  ...options,
  entryPoints: ["worker.ts"],
  outfile: "dist/worker.js",
  define: {
    MODEL: JSON.stringify(model),
    DIGEST: JSON.stringify(digest),
    MODEL_BYTES: String(bytes.length),
  },
});
esbuild.buildSync({
  entryPoints: ["core.ts"],
  format: "cjs",
  outfile: "tests/generated/core.js",
});
console.log(
  "Static bundle",
  model,
  bytes.length,
  "bytes. Samples enabled:",
  samples,
);
