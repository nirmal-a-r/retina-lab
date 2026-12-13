const $ = (id) => document.getElementById(id);
const clamp = (v, min = 0, max = 1) => Math.max(min, Math.min(max, v));

// This drawing is separate from both the file input and model worker.
function illustration() {
  const ctx = $("art").getContext("2d");
  const glow = ctx.createRadialGradient(665, 425, 8, 460, 450, 468);
  for (const [at, color] of [
    [0, "#ffdda1"],
    [0.095, "#b46843"],
    [0.38, "#873c29"],
    [0.83, "#55201f"],
    [1, "#180f16"],
  ])
    glow.addColorStop(at, color);
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, 900, 900);
  let seed = 7;
  const noise = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  function vessel(x, y, angle, width, n, bend) {
    if (width < 0.6 || n === 0) return;
    const length = 23 + noise() * 20,
      dir = angle + bend + (noise() - 0.5) * 0.38;
    const endX = x + Math.cos(dir) * length,
      endY = y + Math.sin(dir) * length;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.quadraticCurveTo(
      x + (Math.cos(angle) * length) / 2,
      y + (Math.sin(angle) * length) / 2,
      endX,
      endY,
    );
    ctx.lineWidth = width;
    ctx.lineCap = "round";
    ctx.stroke();
    if (noise() > 0.7)
      vessel(
        endX,
        endY,
        dir + (noise() > 0.5 ? 1 : -1) * 0.75,
        width * 0.56,
        n - 1,
        0,
      );
    vessel(endX, endY, dir, width * 0.92, n - 1, bend * 0.89);
  }
  for (const sign of [-1, 1])
    for (let i = 0; i < 5; i++) {
      ctx.strokeStyle = i % 2 ? "#ffbe8566" : "#25091699";
      vessel(
        665,
        425,
        sign * (0.35 + i * 0.37),
        i < 2 ? 5 : 10,
        22,
        i < 2 ? 0 : sign * 0.18,
      );
    }
}
function graticule() {
  let ticks = "";
  for (let a = 0; a < 360; a += 2)
    ticks +=
      '<path transform="rotate(' +
      a +
      ')" d="M0 -297v' +
      (a % 30 === 0 ? 16 : a % 10 === 0 ? 10 : 4) +
      '"/>';
  $("bezel").innerHTML =
    '<g fill="none" stroke="#50717a"><circle r="306" stroke-opacity=".42"/><circle r="275"/><circle r="268" stroke-width="3"/>' +
    ticks +
    "</g>";
}

// Map attribution to display pixels only. Keep the underlying CAM intact.
function attention(item, alpha, imageCanvas) {
  const { cam, enhanced } = item,
    pixels = new Uint8ClampedArray(enhanced.length);
  for (let i = 0; i < cam.length; i++) {
    const t = clamp(cam[i]);

    const amount = clamp((t - 0.1) * 1.95),
      white = clamp((t - 0.58) / 0.42);
    for (let j = 0; j < 3; j++) {
      const base = enhanced[i * 3 + j],
        aqua = [47, 243, 224][j];
      const heat =
        base * 0.44 * (1 - amount) + (aqua + (255 - aqua) * white) * amount;
      pixels[3 * i + j] = base + (heat - base) * alpha;
    }
  }
  return imageCanvas(pixels);
}
export function createBench({
  imageCanvas,
  names,
  grade,
  distance,
  pct,
  argmax,
}) {
  const canvas = $("photo"),
    stage = $("stage"),
    ctx = canvas.getContext("2d");
  const modes = [...$("modes").children],
    slider = $("opacity").querySelector("input");
  let item,
    items,
    source,
    layer,
    select,
    mode = 0,
    compare = "",
    zoom = 1,
    px = 0,
    py = 0,
    x = 0.6,
    y = 0.44,
    full = false,
    drag,
    frame;
  illustration();
  graticule();
  function draw() {
    frame = null;
    if (!item || !stage.clientWidth) return;
    const side = Math.round(
      stage.clientWidth *
        Math.min(devicePixelRatio, innerWidth < 768 ? 1.5 : 2),
    );
    if (canvas.width !== side) canvas.width = canvas.height = side;
    ctx.setTransform(side, 0, 0, side, 0, 0);
    ctx.clearRect(0, 0, 1, 1);
    const ratio =
      zoom /
      (full
        ? Math.max(item.width, item.height)
        : Math.min(item.width, item.height));
    const w = item.width * ratio,
      h = item.height * ratio;
    px = clamp(px, -Math.max(0, (w - 1) / 2), Math.max(0, (w - 1) / 2));
    py = clamp(py, -Math.max(0, (h - 1) / 2), Math.max(0, (h - 1) / 2));
    const paint = (img) =>
      ctx.drawImage(img, (1 - w) / 2 + px, (1 - h) / 2 + py, w, h);
    paint(compare ? source : layer);
    if (!compare) return;
    const loupe = compare === "loupe";
    if (!loupe)
      document
        .querySelector(".sides")
        .classList.toggle("edge", x < 0.32 || x > 0.68);
    ctx.save();
    ctx.beginPath();
    if (loupe) ctx.arc(x, y, 0.205, 0, Math.PI * 2);
    else ctx.rect(x, 0, 1, 1);
    ctx.clip();
    if (loupe) {
      ctx.translate(x, y);
      ctx.scale(1.6, 1.6);
      ctx.translate(-x, -y);
    }
    paint(layer);
    ctx.restore();
    ctx.lineWidth = 2 / stage.clientWidth;
    ctx.strokeStyle = "#efffff";
    ctx.shadowColor = "#041218";
    ctx.shadowBlur = 8;
    ctx.stroke();
    if (!loupe) {
      ctx.beginPath();
      ctx.arc(x, 0.5, 19 / stage.clientWidth, 0, Math.PI * 2);
      ctx.fillStyle = "#0d232b";
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.font = "bold " + 14 / stage.clientWidth + "px sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("‹  ›", x, 0.5);
    }
  }
  function schedule() {
    if (!frame) frame = requestAnimationFrame(draw);
  }
  new ResizeObserver(schedule).observe(stage);
  function update() {
    $("zoomLevel").textContent = Math.round(100 * zoom) + "%";
    $("pan").hidden = !item || zoom === 1;
    $("minus").disabled = !item || zoom <= 1;
    $("plus").disabled = !item || zoom >= 4;
    $("reset").disabled =
      $("frame").disabled =
      $("toolsToggle").disabled =
        !item;
    $("frame").setAttribute("aria-pressed", full);
    $("viewer").classList.toggle("square", full);
    stage.classList.toggle("move", !!compare || zoom > 1);
    schedule();
  }
  function reset() {
    zoom = 1;
    px = py = 0;
    x = compare === "divider" ? 0.5 : 0.6;
    y = 0.44;
    update();
  }
  function refresh() {
    if (item)
      layer =
        mode === 0
          ? source
          : mode === 1
            ? imageCanvas(item.enhanced)
            : attention(item, +slider.value / 100, imageCanvas);
    modes.forEach((b, i) => {
      b.disabled = !item;
      b.setAttribute("aria-pressed", i === mode);
    });
    for (const id of ["loupe", "divider"])
      $(id).setAttribute("aria-pressed", id === compare);
    $("compare").hidden = !mode;
    $("opacity").hidden = $("legend").hidden = mode !== 2;
    $("enhanceInfo").hidden = mode !== 1;
    $("side").textContent = modes[mode].textContent;
    document.querySelector(".sides").hidden = compare !== "divider";
    canvas.setAttribute(
      "aria-label",
      modes[mode].textContent +
        (compare ? " over original, " + compare : "") +
        " retinal photo",
    );
    schedule();
  }
  modes.forEach(
    (b, i) =>
      (b.onclick = () => {
        mode = i;
        compare = "";
        refresh();
        update();
      }),
  );
  slider.oninput = () => {
    $("opacity").querySelector("output").value = slider.value + "%";
    refresh();
  };
  for (const id of ["loupe", "divider"])
    $(id).onclick = () => {
      compare = compare === id ? "" : id;
      x = id === "divider" ? 0.5 : 0.6;
      refresh();
      update();
    };
  $("frame").onclick = () => {
    full = !full;
    reset();
  };
  $("reset").onclick = reset;
  function magnify(delta) {
    zoom = clamp(zoom + delta, 1, 4);
    update();
  }
  $("plus").onclick = () => magnify(0.25);
  $("minus").onclick = () => magnify(-0.25);
  function move(dx, dy, pan) {
    if (pan) {
      px += dx;
      py += dy;
    } else {
      x = clamp(x + dx, 0.08, 0.92);
      y = clamp(y + dy, 0.08, 0.92);
    }
    schedule();
  }
  for (const b of $("pan").children)
    b.onclick = () => move(+b.dataset.x, +b.dataset.y, true);
  stage.onkeydown = (e) => {
    if (!item) return;
    const step = {
      ArrowLeft: [-0.03, 0],
      ArrowRight: [0.03, 0],
      ArrowUp: [0, -0.03],
      ArrowDown: [0, 0.03],
    }[e.key];
    if (step) move(...step, e.shiftKey || !compare);
    else if (e.key === "0") reset();
    else if (["+", "=", "-"].includes(e.key))
      magnify(e.key === "-" ? -0.25 : 0.25);
    else return;
    e.preventDefault();
  };
  canvas.onpointerdown = (e) => {
    if (!e.isPrimary) return;
    const r = canvas.getBoundingClientRect(),
      u = (e.clientX - r.left) / r.width,
      v = (e.clientY - r.top) / r.height;
    const pan =
      !compare ||
      e.shiftKey ||
      (zoom > 1 &&
        (compare === "loupe"
          ? Math.hypot(u - x, v - y) > 0.205
          : Math.abs(u - x) > 0.06));
    drag = { u, v, r, pan };
    canvas.setPointerCapture(e.pointerId);
    if (!pan) move(u - x, v - y, false);
  };
  canvas.onpointermove = (e) => {
    if (!drag || !canvas.hasPointerCapture(e.pointerId)) return;
    const { r } = drag,
      u = (e.clientX - r.left) / r.width,
      v = (e.clientY - r.top) / r.height;
    move(u - drag.u, v - drag.v, drag.pan);
    drag.u = u;
    drag.v = v;
  };
  canvas.onlostpointercapture = () => (drag = null);
  const sorted = (rows) =>
    $("order").selectedIndex
      ? [...rows]
      : [...rows].sort((a, b) => distance(b.scores) - distance(a.scores));
  function strip() {
    $("collection").hidden = !items.length;
    $("count").textContent = items.length;
    const q = $("queue"),
      left = q.scrollLeft;
    q.replaceChildren();
    if (!items.length) return;
    sorted(items).forEach((row) => {
      const b = document.createElement("button"),
        thumb = document.createElement("canvas"),
        g = argmax(row.scores);
      thumb.width = thumb.height = 128;
      const ratio = 128 / Math.min(row.width, row.height),
        w = row.width * ratio,
        h = row.height * ratio;
      thumb
        .getContext("2d")
        .drawImage(
          imageCanvas(row.original),
          (128 - w) / 2,
          (128 - h) / 2,
          w,
          h,
        );
      b.style.setProperty("--tone", "var(--g" + g + ")");
      b.setAttribute("aria-pressed", row === item);
      b.setAttribute(
        "aria-label",
        row.name +
          ", " +
          grade(g) +
          ", spread " +
          distance(row.scores).toFixed(2),
      );
      b.title = row.name;
      b.append(thumb, document.createTextNode(grade(g)));
      const small = document.createElement("small");
      small.textContent = distance(row.scores).toFixed(2);
      b.append(small);
      b.onclick = () => {
        select(row);
        q.querySelector("[aria-pressed=true]").focus({ preventScroll: true });
      };
      q.append(b);
    });
    const clear = document.createElement("button");
    clear.textContent = "Clear scans";
    clear.onclick = () => {
      select(null);
      document.querySelector(".choose").focus();
    };
    q.append(clear);
    q.scrollLeft = left;
  }
  $("order").onchange = strip;
  function tip(open) {
    $("tip").hidden = !open;
    $("help").setAttribute("aria-expanded", open);
  }
  $("help").onclick = () => tip($("tip").hidden);
  document.addEventListener("click", (e) => {
    if (e.target !== $("help")) tip(false);
  });
  function sheet(open) {
    $("actions").classList.toggle("open", open);
    $("toolsToggle").setAttribute("aria-expanded", open);
    if (open) $("closeTools").focus();
    else $("toolsToggle").focus();
  }
  $("toolsToggle").onclick = () => sheet(true);
  $("closeTools").onclick = () => sheet(false);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      tip(false);
      if ($("actions").classList.contains("open")) sheet(false);
    }
  });
  function render(current, all) {
    item = current;
    items = all;
    mode = 0;
    compare = "";
    full = false;
    $("art").hidden = $("empty").hidden = !!item;
    canvas.hidden = !item;
    source = item
      ? item.preview.length === item.width * item.height * 3
        ? imageCanvas(item.preview, item.width, item.height)
        : imageCanvas(item.preview)
      : null;
    if (!item) {
      layer = null;
      canvas.width = 1;
      $("actions").classList.remove("open");
      $("toolsToggle").setAttribute("aria-expanded", false);
    }
    const s = item?.scores,
      g = item ? argmax(s) : -1,
      runner = item
        ? [0, 1, 2, 3, 4].filter((i) => i !== g).sort((a, b) => s[b] - s[a])[0]
        : null;
    $("out").innerHTML =
      '<small class="kicker">Model grade</small><h2 id="grade">' +
      (item
        ? '<em style="color:var(--g' + g + ')">' + g + "</em>" + names[g]
        : "Awaiting a scan") +
      "</h2>" +
      (item
        ? '<p class="score"><strong>' +
          pct(s[g]) +
          "</strong> model score</p><p>Next highest · " +
          grade(runner) +
          " · " +
          pct(s[runner]) +
          "</p>"
        : "<p>Choose a fundus photo to see how the model scores each of the five grades.</p>") +
      '<ol class="rail" aria-label="Model scores">' +
      names
        .map(
          (name, i) =>
            "<li " +
            (i === g ? 'aria-current="true"' : "") +
            ' style="--tone:var(--g' +
            i +
            ");--score:" +
            (s ? s[i] : 0) +
            '"><span>' +
            i +
            " &nbsp; " +
            name +
            "</span><i></i><b>" +
            (s ? pct(s[i]) : "—") +
            "</b></li>",
        )
        .join("") +
      "</ol>";
    $("timing").textContent = item
      ? "Graded in " + Math.round(item.ms) + " ms locally in this browser."
      : "Photos are processed in this browser.";
    strip();
    refresh();
    reset();
  }
  return {
    render,
    select: (fn) => (select = fn),
    first: (rows) => sorted(rows)[0],
    pending: (on) => {
      $("viewer").setAttribute("aria-busy", on);
      $("queue").inert = on;
      $("order").disabled = on;
    },
  };
}
