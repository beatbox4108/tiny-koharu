/**
 * tiny-koharu.mjs - Zero-dependency ESM wrapper for tiny-koharu Wasm models.
 *
 * Works in Browsers, Node.js, Deno, Bun, and Cloudflare Workers.
 *
 * Example (Browser):
 *   import { loadTinyKoharu } from "./tiny-koharu.mjs";
 *   const scorer = await loadTinyKoharu("./wasm/tiny-koharu-30k.wasm", { imgSize: 256 });
 *   const score = scorer.scoreImage(imgElement); // 0.0 .. 1.0
 *
 * Example (Node.js / Workers with raw RGB uint8 buffer):
 *   const bytes = await fs.promises.readFile("./wasm/tiny-koharu-e2k.wasm");
 *   const scorer = await loadTinyKoharu(bytes, { imgSize: 128 });
 *   const score = scorer.scoreRgb(rgbUint8Array);
 */

/**
 * @param {string | URL | ArrayBuffer | ArrayBufferView | Response} wasmSource
 * @param {{ imgSize?: number }} [options]
 */
export async function loadTinyKoharu(wasmSource, options = {}) {
  const imgSize = options.imgSize ?? 128;

  let instance;
  if (typeof wasmSource === "string" || wasmSource instanceof URL) {
    const resp = await fetch(wasmSource);
    if (!resp.ok) throw new Error(`Failed to fetch Wasm (${resp.status}): ${wasmSource}`);
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        ({ instance } = await WebAssembly.instantiateStreaming(resp.clone()));
      } catch {
        ({ instance } = await WebAssembly.instantiate(await resp.arrayBuffer()));
      }
    } else {
      ({ instance } = await WebAssembly.instantiate(await resp.arrayBuffer()));
    }
  } else if (typeof Response !== "undefined" && wasmSource instanceof Response) {
    ({ instance } = await WebAssembly.instantiate(await wasmSource.arrayBuffer()));
  } else {
    ({ instance } = await WebAssembly.instantiate(wasmSource));
  }

  const ex = instance.exports;
  const inputPtr = ex.tkh_get_input_buffer();
  const modelSize = typeof ex.tkh_get_model_size === "function" ? ex.tkh_get_model_size() : 0;

  let canvas = null;
  let ctx = null;

  function ensureCanvas(size) {
    if (canvas && canvas.width === size && canvas.height === size) return ctx;
    if (typeof OffscreenCanvas !== "undefined") {
      canvas = new OffscreenCanvas(size, size);
    } else if (typeof document !== "undefined") {
      canvas = document.createElement("canvas");
      canvas.width = size;
      canvas.height = size;
    } else {
      throw new Error("Canvas API is not available in this environment; use scoreRgb(rgbU8) instead.");
    }
    ctx = canvas.getContext("2d", { willReadFrequently: true });
    return ctx;
  }

  /**
   * Score a packed RGB Uint8Array of length (size * size * 3).
   * @param {Uint8Array} rgbU8
   * @param {number} [size]
   * @returns {number}
   */
  function scoreRgb(rgbU8, size = imgSize) {
    const expected = size * size * 3;
    if (rgbU8.length !== expected) {
      throw new Error(`Expected RGB buffer of length ${expected}, got ${rgbU8.length}`);
    }
    new Uint8Array(ex.memory.buffer, inputPtr, expected).set(rgbU8);
    return ex.tkh_score(size);
  }

  /**
   * Score a packed RGBA Uint8ClampedArray / Uint8Array of length (size * size * 4)
   * composited onto a white background if alpha < 255.
   * @param {Uint8Array | Uint8ClampedArray} rgba
   * @param {number} [size]
   * @returns {number}
   */
  function scoreRgba(rgba, size = imgSize) {
    const n = size * size;
    if (rgba.length !== n * 4) {
      throw new Error(`Expected RGBA buffer of length ${n * 4}, got ${rgba.length}`);
    }
    const dst = new Uint8Array(ex.memory.buffer, inputPtr, n * 3);
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 4, d += 3) {
      dst[d] = rgba[s];
      dst[d + 1] = rgba[s + 1];
      dst[d + 2] = rgba[s + 2];
    }
    return ex.tkh_score(size);
  }

  /**
   * Resize and score any CanvasImageSource (HTMLImageElement, HTMLVideoElement,
   * HTMLCanvasElement, ImageBitmap, OffscreenCanvas) on a white background.
   * @param {CanvasImageSource} source
   * @param {number} [size]
   * @returns {number}
   */
  function scoreImage(source, size = imgSize) {
    const c = ensureCanvas(size);
    c.fillStyle = "#ffffff";
    c.fillRect(0, 0, size, size);
    c.drawImage(source, 0, 0, size, size);
    const { data } = c.getImageData(0, 0, size, size);
    return scoreRgba(data, size);
  }

  return {
    imgSize,
    modelSize,
    scoreRgb,
    scoreRgba,
    scoreImage,
    exports: ex,
  };
}
