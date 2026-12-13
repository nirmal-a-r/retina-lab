import { decode, convertIndexedToRgb } from "fast-png";
import jpeg, { init } from "@jsquash/jpeg/decode.js";
import {
  argmax,
  attribution,
  enhance,
  normalize,
  resize,
  softmax,
} from "./core";
import head from "./head.json";
declare const ort: any,
  cv: any,
  MODEL: string,
  MODEL_BYTES: number,
  DIGEST: string;
declare function importScripts(...urls: string[]): void;
const send = (data: object) => self.postMessage(data);
let session: any, vision: any;
const limit = 32000000;
function check(w: number, h: number) {
  if (!w || !h) throw Error("Invalid image dimensions.");
  if (w * h > limit || w > 65535 || h > 65535)
    throw Error(
      "Use an image up to 32 million pixels with sides under 65,536 pixels.",
    );
}
async function decodeFile(file: File) {
  if (file.size > 16 * 1024 * 1024) throw Error("Choose a file up to 16 MiB.");
  const buffer = await file.arrayBuffer(),
    view = new DataView(buffer);
  if (buffer.byteLength < 24)
    throw Error("The file appears incomplete. Select a JPEG or PNG.");
  let data: Uint8Array | Uint8ClampedArray | Uint16Array,
    width: number,
    height: number,
    channels: number;
  if (view.getUint32(0) === 0x89504e47) {
    check(view.getUint32(16), view.getUint32(20));
    const png = decode(buffer);
    width = png.width;
    height = png.height;
    data = png.palette ? convertIndexedToRgb(png) : png.data;
    channels = data.length / (width * height);
    if (
      !Number.isInteger(channels) ||
      channels < 1 ||
      channels > 4 ||
      (!png.palette && png.depth < 8)
    )
      throw Error("Convert this PNG to 8-bit RGB before grading.");
  } else if (view.getUint16(0) === 0xffd8) {
    let pos = 2;
    while (pos + 9 < buffer.byteLength) {
      if (view.getUint8(pos++) !== 255) throw Error("Unreadable JPEG header.");
      while (view.getUint8(pos) === 255) pos++;
      const mark = view.getUint8(pos++);
      if ([192, 193, 194].includes(mark)) break;
      if (mark === 218 || view.getUint16(pos) < 2)
        throw Error("Unsupported JPEG encoding.");
      pos += view.getUint16(pos);
    }
    check(view.getUint16(pos + 5), view.getUint16(pos + 3));
    if (view.getUint8(pos + 7) === 4)
      throw Error("Convert CMYK JPEG to RGB first.");
    await init({
      locateFile: () => new URL("mozjpeg_dec.wasm", self.location.href).href,
    });
    const decoded = await jpeg(buffer, { preserveOrientation: false });
    data = decoded.data;
    width = decoded.width;
    height = decoded.height;
    channels = 4;
  } else throw Error("Unsupported format. Select a JPEG or PNG.");
  check(width, height);
  const rgb = new Uint8Array(width * height * 3);
  for (let i = 0; i < width * height; i++)
    for (let c = 0; c < 3; c++) {
      const value = data[i * channels + (channels < 3 ? 0 : c)];
      rgb[3 * i + c] =
        data instanceof Uint16Array
          ? channels === 1
            ? Math.min(value, 255)
            : value >>> 8
          : value;
    }
  return { width, height, rgb };
}
async function load() {
  if (session) return;
  if (typeof WebAssembly === "undefined")
    throw Error(
      "WebAssembly is unavailable. Use a current browser with WebAssembly enabled.",
    );
  send({ status: "Loading local image tools…" });
  importScripts("ort.wasm.min.js", "opencv.js");
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL(".", self.location.href).href;
  vision = await cv;
  const cache = await self.caches
    ?.open("retina-" + DIGEST.slice(0, 12))
    .catch(() => undefined);
  const saved = await cache?.match(MODEL).catch(() => undefined);
  const response = saved || (await fetch(MODEL));
  if (!response.ok || !response.body)
    throw Error("Model unavailable. Check your connection and retry.");
  const reader = response.body.getReader(),
    bytes = new Uint8Array(MODEL_BYTES);
  let offset = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    bytes.set(value, offset);
    offset += value.length;
    send({
      status:
        (saved ? "Reading cache" : "Downloading model") +
        " · " +
        (offset / 1e6).toFixed(1) +
        " / " +
        (MODEL_BYTES / 1e6).toFixed(1) +
        " MB",
      progress: offset / MODEL_BYTES,
    });
  }
  if (
    offset !== MODEL_BYTES ||
    (self.crypto.subtle &&
      Array.from(
        new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
        (v) => v.toString(16).padStart(2, "0"),
      ).join("") !== DIGEST)
  ) {
    await cache?.delete(MODEL);
    throw Error("Incomplete model download. Retry to load a fresh copy.");
  }
  if (!saved)
    await cache?.put(MODEL, new Response(bytes)).catch(() => undefined);
  send({ status: "Preparing ConvNeXt-Nano…" });
  session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
  });
}
self.onmessage = async ({ data }) => {
  try {
    const start = performance.now();
    const image = data.file ? await decodeFile(data.file) : null;
    const decoded = performance.now();
    await load();
    if (!image) {
      send({ ready: true });
      return;
    }
    send({ status: "Grading on this device…" });
    const begin = performance.now();
    const original = resize(image.rgb, image.width, image.height);
    const enhanced = enhance(original, vision);
    const result = await session.run({
      image: new ort.Tensor("float32", normalize(enhanced), [1, 3, 224, 224]),
    });
    const logits = Array.from(result.logits.data) as number[],
      scores = softmax(logits);
    const cam = attribution(result.features.data, head, argmax(scores));
    const ms = performance.now() - begin + decoded - start;
    const preview = image.width * image.height < 4000000 ? image.rgb : original;
    send({
      result: {
        original,
        enhanced,
        cam,
        scores,
        logits,
        ms,
        preview,
        width: image.width,
        height: image.height,
      },
    });
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    send({
      error: !navigator.onLine
        ? "Offline. Reconnect to load the model and retry."
        : /memory|allocat/i.test(message)
          ? "Insufficient memory. Close other tabs or choose a smaller scan."
          : /decode|bounds|offset|signature|corrupt|crc/i.test(message)
            ? "Unable to decode the image. Select an intact JPEG or PNG."
            : message,
    });
  }
};
