// Minimal TIFF reader for microscope images: first page, strips (not tiles),
// 8/16/32-bit unsigned or 32-bit float, grey or RGB, uncompressed, LZW or
// Deflate, with or without horizontal predictor. Returns grey [0, 1] like
// phaseqc.io.to_gray01: integers divided by their type maximum, RGB averaged.

const TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8 };

export async function decodeTiff(buffer) {
  const view = new DataView(buffer);
  const order = view.getUint16(0);
  if (order !== 0x4949 && order !== 0x4d4d) throw new Error("not a TIFF file");
  const le = order === 0x4949;
  if (view.getUint16(2, le) !== 42) throw new Error("BigTIFF and other variants are not supported");
  const ifd = view.getUint32(4, le);
  const n = view.getUint16(ifd, le);
  const tags = {};
  for (let i = 0; i < n; i++) {
    const e = ifd + 2 + i * 12;
    const tag = view.getUint16(e, le);
    const type = view.getUint16(e + 2, le);
    const count = view.getUint32(e + 4, le);
    const size = (TYPE_SIZE[type] || 1) * count;
    const at = size <= 4 ? e + 8 : view.getUint32(e + 8, le);
    const vals = [];
    for (let k = 0; k < Math.min(count, 1 << 16); k++) {
      const o = at + k * (TYPE_SIZE[type] || 1);
      vals.push(type === 3 ? view.getUint16(o, le) : type === 4 ? view.getUint32(o, le) : view.getUint8(o));
    }
    tags[tag] = vals;
  }
  const w = tags[256][0];
  const h = tags[257][0];
  const bits = (tags[258] || [1])[0];
  const compression = (tags[259] || [1])[0];
  const spp = (tags[277] || [1])[0];
  const predictor = (tags[317] || [1])[0];
  const sampleFormat = (tags[339] || [1])[0];
  const photometric = (tags[262] || [1])[0];
  if (tags[322]) throw new Error("tiled TIFFs are not supported; save as a strip TIFF or PNG");
  if ((tags[284] || [1])[0] !== 1) throw new Error("planar TIFF layout is not supported");
  if (![8, 16, 32].includes(bits)) throw new Error(`${bits}-bit TIFF is not supported`);
  const offsets = tags[273];
  const counts = tags[279];
  const bytesPerSample = bits / 8;
  const rowBytes = w * spp * bytesPerSample;
  const raw = new Uint8Array(rowBytes * h);
  let pos = 0;
  for (let s = 0; s < offsets.length; s++) {
    let chunk = new Uint8Array(buffer, offsets[s], counts[s]);
    if (compression === 5) chunk = lzwDecode(chunk);
    else if (compression === 8 || compression === 32946) chunk = await inflate(chunk);
    else if (compression !== 1) throw new Error(`TIFF compression ${compression} is not supported`);
    raw.set(chunk.subarray(0, Math.min(chunk.length, raw.length - pos)), pos);
    pos += chunk.length;
  }
  if (predictor === 2) {
    if (bits !== 8 && bits !== 16) throw new Error("predictor with this bit depth is not supported");
    const rv = new DataView(raw.buffer);
    for (let y = 0; y < h; y++)
      for (let x = spp; x < w * spp; x++) {
        if (bits === 8) raw[y * rowBytes + x] = (raw[y * rowBytes + x] + raw[y * rowBytes + x - spp]) & 255;
        else {
          const o = y * rowBytes + x * 2;
          rv.setUint16(o, (rv.getUint16(o, le) + rv.getUint16(o - 2 * spp, le)) & 65535, le);
        }
      }
  }
  const rv = new DataView(raw.buffer);
  const out = new Float64Array(w * h);
  const max = sampleFormat === 3 ? 1 : 2 ** bits - 1;
  const channels = Math.min(spp, 3);
  for (let i = 0; i < w * h; i++) {
    let s = 0;
    for (let c = 0; c < channels; c++) {
      const o = (i * spp + c) * bytesPerSample;
      s +=
        bits === 8 ? raw[o] : bits === 16 ? rv.getUint16(o, le) : sampleFormat === 3 ? rv.getFloat32(o, le) : rv.getUint32(o, le);
    }
    out[i] = s / channels / max;
  }
  if (photometric === 0) for (let i = 0; i < out.length; i++) out[i] = 1 - out[i]; // white is zero
  if (sampleFormat === 3) {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of out) (lo = Math.min(lo, v)), (hi = Math.max(hi, v));
    if (lo < 0 || hi > 1) for (let i = 0; i < out.length; i++) out[i] = hi > lo ? (out[i] - lo) / (hi - lo) : 0;
  }
  return { w, h, data: out };
}

function lzwDecode(input) {
  const out = [];
  let dict = [];
  const reset = () => {
    dict = [];
    for (let i = 0; i < 256; i++) dict.push([i]);
    dict.push(null, null); // 256 clear, 257 end of information
  };
  reset();
  let width = 9;
  let bitPos = 0;
  let prev = null;
  const total = input.length * 8;
  while (bitPos + width <= total) {
    let code = 0;
    for (let b = 0; b < width; b++) {
      const byte = input[(bitPos + b) >> 3];
      code = (code << 1) | ((byte >> (7 - ((bitPos + b) & 7))) & 1);
    }
    bitPos += width;
    if (code === 256) {
      reset();
      width = 9;
      prev = null;
      continue;
    }
    if (code === 257) break;
    let entry;
    if (code < dict.length && dict[code]) entry = dict[code];
    else if (prev) entry = prev.concat(prev[0]);
    else throw new Error("corrupt LZW data");
    for (const v of entry) out.push(v);
    if (prev) dict.push(prev.concat(entry[0]));
    prev = entry;
    if (dict.length + 1 >= 1 << width && width < 12) width++; // TIFF "early change"
  }
  return Uint8Array.from(out);
}

async function inflate(data) {
  const ds = new DecompressionStream("deflate");
  const stream = new Blob([data]).stream().pipeThrough(ds);
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
