export type Head = { gamma: number[]; W: number[][]; eps: number };
export const mean = [0.485, 0.456, 0.406],
  std = [0.229, 0.224, 0.225];
export const total = (a: number[]) => a.reduce((s, v) => s + v, 0);
export const argmax = (a: number[]) => a.indexOf(Math.max(...a));
export function softmax(x: number[]) {
  const m = Math.max(...x),
    e = x.map((v) => Math.exp(v - m)),
    sum = total(e);
  return e.map((v) => v / sum);
}
export function loss(s: number[], t: number[], grade: number) {
  const p = softmax(s),
    a = softmax(s.map((v) => v / 4)),
    b = softmax(t.map((v) => v / 4));
  const ce = -Math.log(p[grade]),
    kd = 16 * total(a.map((v, i) => v * Math.log(v / b[i])));
  let cdf = 0;
  const ordinal =
    total(
      p.map((v, i) => {
        cdf += v;
        return (cdf - Number(i >= grade)) ** 2;
      }),
    ) / 5;
  return { ce, kd, ordinal, total: 0.4 * ce + 0.3 * kd + 0.3 * ordinal };
}
// Pillow's 8-bit bilinear filter widens when reducing. Round each pass at 22 bits.
function taps(length: number) {
  const ratio = length / 224,
    radius = Math.max(1, ratio);
  return Array.from({ length: 224 }, (_, i) => {
    const center = (i + 0.5) * ratio;
    const start = Math.max(0, Math.trunc(center - radius + 0.5));
    const end = Math.min(length, Math.trunc(center + radius + 0.5));
    const weights = Array.from({ length: end - start }, (_, j) =>
      Math.max(0, 1 - Math.abs((start + j + 0.5 - center) / radius)),
    );
    const sum = total(weights);
    return {
      start,
      weights: weights.map((v) => Math.round((v / sum) * 4194304)),
    };
  });
}
export function resize(rgb: Uint8Array, width: number, height: number) {
  if (width === 224 && height === 224) return rgb.slice();
  const horizontal = taps(width),
    vertical = taps(height);
  const temp = new Uint8Array(224 * height * 3),
    out = new Uint8Array(224 * 224 * 3);
  function filter(
    src: Uint8Array,
    dst: Uint8Array,
    base: number,
    pos: number,
    stride: number,
    weights: number[],
  ) {
    let r = 2097152,
      g = r,
      b = r;
    for (let k = 0; k < weights.length; k++) {
      const w = weights[k],
        j = base + k * stride;
      r += src[j] * w;
      g += src[j + 1] * w;
      b += src[j + 2] * w;
    }
    dst[pos] = r >>> 22;
    dst[pos + 1] = g >>> 22;
    dst[pos + 2] = b >>> 22;
  }
  for (let y = 0; y < height; y++)
    for (let x = 0; x < 224; x++) {
      const row = horizontal[x];
      filter(
        rgb,
        temp,
        3 * (width * y + row.start),
        3 * (224 * y + x),
        3,
        row.weights,
      );
    }
  for (let y = 0; y < 224; y++)
    for (let x = 0; x < 224; x++) {
      const row = vertical[y];
      filter(
        temp,
        out,
        3 * (224 * row.start + x),
        3 * (224 * y + x),
        672,
        row.weights,
      );
    }
  return out;
}
export function enhance(rgb: Uint8Array, cv: any) {
  const input = cv.matFromArray(224, 224, cv.CV_8UC3, rgb),
    lab = new cv.Mat(),
    plane = new cv.Mat(224, 224, cv.CV_8UC1),
    equal = new cv.Mat();
  const clahe = new cv.CLAHE(2, new cv.Size(8, 8));
  try {
    cv.cvtColor(input, lab, cv.COLOR_RGB2Lab);
    const l = plane.data,
      bytes = lab.data;
    for (let i = 0; i < 50176; i++) l[i] = bytes[3 * i];
    clahe.apply(plane, equal);
    const result = equal.data;
    for (let i = 0; i < 50176; i++) bytes[3 * i] = result[i];
    cv.cvtColor(lab, input, cv.COLOR_Lab2RGB);
    return new Uint8Array(input.data);
  } finally {
    for (const v of [input, lab, plane, equal, clahe]) v.delete();
  }
}
export function normalize(rgb: Uint8Array) {
  const x = new Float32Array(3 * 50176);
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < 50176; i++)
      x[c * 50176 + i] = Math.fround(
        Math.fround(Math.fround(rgb[3 * i + c] / 255) - Math.fround(mean[c])) /
          Math.fround(std[c]),
      );
  return x;
}
export function attribution(grid: Float32Array, head: Head, grade: number) {
  const pooled = head.gamma.map((_, k) => {
    let v = 0;
    for (let j = 0; j < 49; j++) v += grid[k * 49 + j];
    return v / 49;
  });
  const mu = total(pooled) / 640;
  const scale = Math.sqrt(
    total(pooled.map((v) => (v - mu) ** 2)) / 640 + head.eps,
  );
  const y = pooled.map((v) => (v - mu) / scale),
    u = head.gamma.map((v, k) => v * head.W[grade][k]);
  const avg = total(u) / 640,
    correction = total(u.map((v, k) => v * y[k])) / 640;
  const map = new Float64Array(49);
  for (let k = 0; k < 640; k++) {
    const alpha = (u[k] - avg - y[k] * correction) / (scale * 49);
    for (let j = 0; j < 49; j++) map[j] += alpha * grid[k * 49 + j];
  }
  let top = 1e-10;
  const cam = new Float32Array(50176);
  for (let i = 0; i < cam.length; i++) {
    const x = Math.max(0, Math.min(6, ((i % 224) + 0.5) / 32 - 0.5)),
      z = Math.max(0, Math.min(6, (Math.floor(i / 224) + 0.5) / 32 - 0.5));
    const a = Math.floor(x),
      b = Math.floor(z),
      dx = x - a,
      dy = z - b;
    const interp = (row: number) =>
      (1 - dx) * Math.max(0, map[row * 7 + a]) +
      dx * Math.max(0, map[row * 7 + Math.min(a + 1, 6)]);
    cam[i] = (1 - dy) * interp(b) + dy * interp(Math.min(b + 1, 6));
    top = Math.max(top, cam[i]);
  }
  return cam.map((v) => v / top);
}
export function overlay(rgb: Uint8Array, cam: Float32Array, opacity = 0.65) {
  const out = new Uint8Array(rgb.length),
    orange = [255, 85, 0];
  for (let i = 0; i < rgb.length; i++) {
    const a = opacity * cam[Math.floor(i / 3)];
    out[i] = (1 - a) * rgb[i] + a * orange[i % 3];
  }
  return out;
}
