const http = require("node:http"),
  fs = require("node:fs"),
  path = require("node:path");
const mime = {
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".html": "text/html",
  ".wasm": "application/wasm",
  ".woff2": "font/woff2",
  ".jpg": "image/jpeg",
  ".png": "image/png",
  ".svg": "image/svg+xml",
};
const port = Number(process.env.PORT || 4173);
module.exports = http
  .createServer((req, res) => {
    const url = new URL(req.url, "http://localhost").pathname;
    const file = url === "/" ? "index.html" : url.slice(1);
    const valid =
      /^[a-zA-Z0-9._-]+$/.test(file) &&
      fs.existsSync("dist/" + file) &&
      fs.statSync("dist/" + file).isFile();
    const name = valid ? file : "404.html";
    res.writeHead(valid ? 200 : 404, {
      "Content-Type": mime[path.extname(name)] || "application/octet-stream",
      "Content-Length": fs.statSync("dist/" + name).size,
    });
    fs.createReadStream("dist/" + name).pipe(res);
  })
  .listen(port, "127.0.0.1", () => console.log("http://127.0.0.1:" + port));
