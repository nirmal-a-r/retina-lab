const { test, expect } = require("@playwright/test");
const fs = require("node:fs");
let server;
test.beforeAll(() => {
  process.env.PORT = "4174";
  server = require("../scripts/preview.cjs");
});
test.afterAll(() => {
  server.closeAllConnections();
  server.close();
});
test("production bench and study tools", async ({ page }) => {
  const errors = [];
  page.on("pageerror", (e) => {
    console.log("page error", e.message);
    errors.push(e.message);
  });
  page.on("console", (m) => {
    if (m.type() === "error") {
      console.log(m.text());
      errors.push(m.text());
    }
  });
  const external = [];
  page.on("request", (r) => {
    if (r.method() !== "GET" || !r.url().startsWith("http://127.0.0.1:4174/"))
      external.push(r.url());
  });
  await page.setViewportSize({ width: 1440, height: 1000 });
  await page.goto("/");
  await expect(page.locator("#grade")).toHaveText("Awaiting a scan");
  await page.screenshot({ path: "test-results/empty.png" });
  await page
    .locator("#files")
    .setInputFiles({
      name: "bad.jpg",
      mimeType: "image/jpeg",
      buffer: Buffer.from("invalid"),
    });
  await expect(page.locator("#status")).toContainText("incomplete");
  const privateRun = fs.existsSync("private-fixtures/0.png");
  const fixtures = privateRun ? ["private-fixtures/0.png"] : [];
  for (const f of [...fixtures, "0.jpg", "1.jpg", "2.jpg", "3.jpg"]) {
    await page.locator("#files").setInputFiles(f);
    await expect(page.locator("#timing")).toContainText("ms locally", {
      timeout: 45000,
    });
    await expect(page.locator("#status")).toBeEmpty({ timeout: 45000 });
    console.log(
      f,
      await page.locator("#status").innerText(),
      await page.locator("#grade").innerText(),
    );
    await expect(page.locator("#load")).toHaveText("Model ready");
    const expected = JSON.parse(
      fs.readFileSync(
        f.endsWith("png")
          ? "private-fixtures/0.json"
          : "tests/" + (Number(f[0]) + 1) + ".json",
      ),
    );
    const scores = (await page.locator("#out .rail b").allTextContents()).map(
      (v) => parseFloat(v) / 100,
    );
    const delta = Math.max(
      ...scores.map((v, i) => Math.abs(v - expected.scores[i])),
    );
    console.log("displayed score delta", delta);
    expect(delta).toBeLessThan(0.01);
    await expect(page.locator("#grade")).toContainText(String(expected.grade));
  }
  await page.locator("#files").setInputFiles(["0.jpg", "1.jpg"]);
  await expect(page.locator("#queue button")).toHaveCount(3);
  await page.getByRole("button", { name: "Grad-CAM" }).click();
  await expect(page.locator("#opacity")).toBeVisible();
  await page.screenshot({ path: "test-results/desktop.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "test-results/mobile.png", fullPage: true });
  for (const width of [360, 390, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    for (const id of [
      "pipeline",
      "results",
      "errors",
      "loss",
      "training",
      "method",
      "bench",
    ]) {
      if (width < 700) await page.locator("#menu").click();
      await page.locator('nav a[href="#' + id + '"]').click();
      await expect(page.locator("#" + id)).toBeVisible();
      expect(
        await page.evaluate(() => document.documentElement.scrollWidth),
      ).toBeLessThanOrEqual(width);
      if (id === "results" && width === 1440)
        await page.screenshot({
          path: "test-results/results.png",
          fullPage: true,
        });
    }
  }
  await page.locator('nav a[href="#loss"]').click();
  await expect(page.locator("#values")).toContainText("0.28738");
  await page.locator("#l02").fill("3");
  await expect(page.locator("#values")).not.toContainText("0.28738");
  await page.locator('nav a[href="#training"]').click();
  await page.locator("#epoch").fill("2");
  await expect(page.locator("#readout b").first()).toHaveText("2");
  await page.locator('nav a[href="#pipeline"]').click();
  await page.locator("#steps button").nth(2).click();
  await expect(page.locator("#inspect")).toContainText("Pixel");
  await page.locator('nav a[href="#errors"]').click();
  await expect(page.locator("#errors h1")).toContainText("30.0%");
  await page.locator('nav a[href="#bench"]').click();
  const models = [];
  page.on("request", (r) => {
    if (r.url().endsWith(".onnx")) models.push(r.url());
  });
  await page.reload();
  const samples = page.locator("#sampleGrid button");
  if (await page.locator("#samples").isVisible()) {
    await expect(samples).toHaveCount(12);
    await expect(page.locator(".instrument")).toBeHidden();
    await page.setViewportSize({ width: 375, height: 810 });
    await page.screenshot({ path: "test-results/gallery-mobile.png" });
    for (let i = 0; i < 12; i++) {
      await samples.nth(i).click();
      await expect(page.locator("#samples")).toBeHidden({ timeout: 30000 });
      await expect(page.locator("#timing")).toContainText("ms locally");
      await expect(page.locator("#queue button[aria-pressed=true]")).toHaveAttribute("title",
        "Sample " + String(i + 1).padStart(2, "0") + (i === 8 ? ".png" : ".jpg"),
      );
      if (i < 11) await page.locator("#browse").click();
    }
  } else {
    await page.locator("#load").click();
  }
  await expect(page.locator("#load")).toHaveText("Model ready", {
    timeout: 30000,
  });
  expect(models).toEqual([]);
  expect(errors).toEqual([]);
  expect(external).toEqual([]);
});
