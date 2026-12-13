const fs = require("fs");
const executablePath =
  process.env.CHROME_PATH ||
  "C:/Program Files/Google/Chrome/Application/chrome.exe";
module.exports = {
  testMatch: "**/bench.spec.cjs",
  timeout: 120000,
  workers: 1,
  use: {
    baseURL: "http://127.0.0.1:4174",
    launchOptions: fs.existsSync(executablePath) ? { executablePath } : {},
  },
};
