// 网页版本地扫描 1/2（v1.6.31，3/4已删）：
// 1 PaddleOCR / 2 RapidOCR = PP-OCR det+rec ONNX，浏览器里跑
// 模型都在本站 ocr-models/ 下，照片不发出去；第一次点某个引擎
// 要下载它的模型（浏览器会缓存），运行库从 CDN 加载一次。
(function () {
  'use strict';
  var ORT_CDN = 'https://sr.local/ort/';
  var sessions = {};
  var dicts = {};
  var scriptCache = {};

  function base() { return new URL('ocr-models/', document.baseURI).href; }
  function loadScript(src) {
    if (!scriptCache[src]) {
      scriptCache[src] = new Promise(function (res, rej) {
        var s = document.createElement('script');
        s.src = src; s.onload = res;
        s.onerror = function () { rej(new Error('ORT运行库加载失败：' + src)); };
        document.head.appendChild(s);
      });
    }
    return scriptCache[src];
  }
  async function ensureOrt() {
    if (!window.ort) {
      await loadScript(ORT_CDN + 'ort.min.js');
      window.ort.env.wasm.wasmPaths = ORT_CDN;
      window.ort.env.wasm.numThreads = 1;
    }
    return window.ort;
  }
  async function session(engine, name) {
    var key = engine + '/' + name;
    if (!sessions[key]) {
      var ort = await ensureOrt();
      try {
        sessions[key] = await ort.InferenceSession.create(base() + key + '.onnx', {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
      } catch (e) {
        // 部分手机浏览器对图优化/算子融合不稳，关掉优化再建一次，
        // 不然引擎会直接「没跑通」。
        try {
          sessions[key] = await ort.InferenceSession.create(base() + key + '.onnx', {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'disabled',
          });
        } catch (e2) {
          throw new Error('模型加载失败：' + key + '.onnx（' + String(e2 && e2.message || e2) + '）');
        }
      }
    }
    return sessions[key];
  }
  async function dict(engine) {
    if (!dicts[engine]) {
      var r = await fetch(base() + engine + '/dict.txt');
      if (!r.ok) throw new Error('模型文件读不到：' + engine + '/dict.txt（' + r.status + '）');
      dicts[engine] = (await r.text()).split(/\r?\n/);
      // 文件尾换行会多一个空行，字典本身没有空字
      while (dicts[engine].length && dicts[engine][dicts[engine].length - 1] === '') dicts[engine].pop();
    }
    return dicts[engine];
  }
  function loadImage(base64) {
    return new Promise(function (res, rej) {
      var img = new Image();
      img.onload = function () { res(img); };
      img.onerror = function () { rej(new Error('照片读不了')); };
      img.src = 'data:image/jpeg;base64,' + base64;
    });
  }
  function imageData(img, w, h) {
    var c = document.createElement('canvas'); c.width = w; c.height = h;
    var ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    return ctx.getImageData(0, 0, w, h);
  }
  // ImageData -> NCHW float tensor（mean/std 归一）
  function tensor(ort, data, w, h, mean, std) {
    var out = new Float32Array(3 * w * h);
    var px = data.data;
    for (var i = 0; i < w * h; i++) {
      for (var ch = 0; ch < 3; ch++) {
        out[ch * w * h + i] = (px[i * 4 + ch] / 255 - mean[ch]) / std[ch];
      }
    }
    return new ort.Tensor('float32', out, [1, 3, h, w]);
  }
  // 概率图 -> 连通块（8 邻域）
  function components(prob, w, h, thresh, meanThresh) {
    var seen = new Uint8Array(w * h);
    var out = [];
    for (var start = 0; start < w * h; start++) {
      if (seen[start] || prob[start] <= thresh) continue;
      var stack = [start]; seen[start] = 1;
      var pts = []; var sum = 0;
      while (stack.length) {
        var cur = stack.pop();
        var cy = (cur / w) | 0, cx = cur % w;
        pts.push([cx, cy]); sum += prob[cur];
        for (var dy = -1; dy <= 1; dy++) for (var dx = -1; dx <= 1; dx++) {
          var ny = cy + dy, nx = cx + dx;
          if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
          var ni = ny * w + nx;
          if (!seen[ni] && prob[ni] > thresh) { seen[ni] = 1; stack.push(ni); }
        }
      }
      if (pts.length >= 10 && sum / pts.length > 0.5) out.push(pts);
    }
    return out;
  }
  function hull(pts) {
    pts = pts.slice().sort(function (a, b) { return a[0] - b[0] || a[1] - b[1]; });
    var uniq = [];
    for (var i = 0; i < pts.length; i++) {
      if (!uniq.length || uniq[uniq.length - 1][0] !== pts[i][0] || uniq[uniq.length - 1][1] !== pts[i][1]) uniq.push(pts[i]);
    }
    if (uniq.length <= 1) return uniq;
    function cross(o, a, b) { return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); }
    var lower = [], upper = [], p;
    for (var j = 0; j < uniq.length; j++) {
      p = uniq[j];
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    for (var k = uniq.length - 1; k >= 0; k--) {
      p = uniq[k];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    return lower.slice(0, -1).concat(upper.slice(0, -1));
  }
  // 连通块 -> 最小旋转矩形（倾斜的单也能框正一行）
  function minRect(pts) {
    var h = hull(pts), best = null;
    for (var i = 0; i < h.length; i++) {
      var a = h[i], b = h[(i + 1) % h.length];
      var ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
      var c = Math.cos(-ang), s = Math.sin(-ang);
      var minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
      for (var j = 0; j < h.length; j++) {
        var rx = h[j][0] * c - h[j][1] * s, ry = h[j][0] * s + h[j][1] * c;
        if (rx < minX) minX = rx; if (rx > maxX) maxX = rx;
        if (ry < minY) minY = ry; if (ry > maxY) maxY = ry;
      }
      var area = (maxX - minX) * (maxY - minY);
      if (!best || area < best.area) best = { area: area, ang: ang, rw: maxX - minX, rh: maxY - minY };
    }
    return best;
  }
  // 框 -> 展开后的四角（unclip），长边当宽、方向朝右
  function rectCorners(pts) {
    var step = Math.max(1, Math.floor(pts.length / 2000));
    var sub = [];
    for (var i = 0; i < pts.length; i += step) sub.push(pts[i]);
    var r = minRect(sub);
    if (!r || r.rw < 8 || r.rh < 6) return null;
    var cx = 0, cy = 0;
    sub.forEach(function (p) { cx += p[0]; cy += p[1]; });
    cx /= sub.length; cy /= sub.length;
    // 中心用框中心更稳：用全部点的均值会偏向字密处，改用 hull 均值近似
    var dist = r.rw * r.rh * 1.4 / (2 * (r.rw + r.rh));
    var ux = Math.cos(r.ang), uy = Math.sin(r.ang), vx = -uy, vy = ux;
    var hw = r.rw / 2 + dist, hh = r.rh / 2 + dist;
    if (hh > hw) { var t = [ux, uy]; ux = vx; uy = vy; vx = -t[0]; vy = -t[1]; var tw = hw; hw = hh; hh = tw; }
    if (ux < 0) { ux = -ux; uy = -uy; vx = -vx; vy = -vy; }
    // 中心校正：投影全部点到两轴取中点
    var minU = 1e9, maxU = -1e9, minV = 1e9, maxV = -1e9;
    sub.forEach(function (p) {
      var du = p[0] * ux + p[1] * uy, dv = p[0] * vx + p[1] * vy;
      if (du < minU) minU = du; if (du > maxU) maxU = du;
      if (dv < minV) minV = dv; if (dv > maxV) maxV = dv;
    });
    var cu = (minU + maxU) / 2, cv = (minV + maxV) / 2;
    cx = cu * ux + cv * vx; cy = cu * uy + cv * vy;
    hw = (maxU - minU) / 2 + dist; hh = (maxV - minV) / 2 + dist;
    return {
      cx: cx, cy: cy, hw: hw, hh: hh,
      corners: [
        [cx - ux * hw - vx * hh, cy - uy * hw - vy * hh],
        [cx + ux * hw - vx * hh, cy + uy * hw - vy * hh],
        [cx + ux * hw + vx * hh, cy + uy * hw + vy * hh],
        [cx - ux * hw + vx * hh, cy - uy * hw + vy * hh],
      ],
    };
  }
  // 按四角把一行字拉正采样成 outW x outH
  function warp(src, corners, outW, outH) {
    var W = src.width, H = src.height, px = src.data;
    var out = new ImageData(outW, outH);
    var tl = corners[0], tr = corners[1], br = corners[2], bl = corners[3];
    for (var j = 0; j < outH; j++) {
      var v = outH <= 1 ? 0 : j / (outH - 1);
      var lx = tl[0] + (bl[0] - tl[0]) * v, ly = tl[1] + (bl[1] - tl[1]) * v;
      var rx = tr[0] + (br[0] - tr[0]) * v, ry = tr[1] + (br[1] - tr[1]) * v;
      for (var i = 0; i < outW; i++) {
        var u = outW <= 1 ? 0 : i / (outW - 1);
        var x = lx + (rx - lx) * u, y = ly + (ry - ly) * u;
        var x0 = Math.floor(x), y0 = Math.floor(y);
        var o = (j * outW + i) * 4;
        if (x0 < 0 || y0 < 0 || x0 >= W - 1 || y0 >= H - 1) {
          out.data[o] = out.data[o + 1] = out.data[o + 2] = 255; out.data[o + 3] = 255;
          continue;
        }
        var fx = x - x0, fy = y - y0;
        for (var ch = 0; ch < 3; ch++) {
          out.data[o + ch] =
            px[(y0 * W + x0) * 4 + ch] * (1 - fx) * (1 - fy) +
            px[(y0 * W + x0 + 1) * 4 + ch] * fx * (1 - fy) +
            px[((y0 + 1) * W + x0) * 4 + ch] * (1 - fx) * fy +
            px[((y0 + 1) * W + x0 + 1) * 4 + ch] * fx * fy;
        }
        out.data[o + 3] = 255;
      }
    }
    return out;
  }
  function sortRects(rects) {
    rects.sort(function (a, b) {
      var ra = Math.floor(a.cy / 14), rb = Math.floor(b.cy / 14);
      return ra !== rb ? ra - rb : a.cx - b.cx;
    });
    return rects.slice(0, 160);
  }
  function ctcDecode(out, dims, chars, blankIndex) {
    var steps = dims[1], classes = dims[2], txt = '', prev = -1, confSum = 0, confN = 0;
    for (var t = 0; t < steps; t++) {
      var best = 0, bestV = -Infinity;
      for (var c = 0; c < classes; c++) {
        var v = out[t * classes + c];
        if (v > bestV) { bestV = v; best = c; }
      }
      if (best !== blankIndex && best !== prev && best < chars.length && chars[best]) {
        txt += chars[best]; confSum += bestV; confN++;
      }
      prev = best;
    }
    return { text: txt.trim(), conf: confN ? confSum / confN : 0 };
  }
  async function runPp(engine, img) {
    var ort = await ensureOrt();
    var det = await session(engine, 'det');
    var rec = await session(engine, 'rec');
    var dic = await dict(engine);
    var chars = [''].concat(dic, [' ']);
    var W = img.naturalWidth || img.width, H = img.naturalHeight || img.height;
    var scale = Math.min(1, 1280 / Math.max(W, H));
    var dw = Math.max(32, Math.round(W * scale / 32) * 32);
    var dh = Math.max(32, Math.round(H * scale / 32) * 32);
    var small = imageData(img, dw, dh);
    var input = tensor(ort, small, dw, dh, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
    var detIn = {}; detIn[det.inputNames[0]] = input; var detOut = await det.run(detIn);
    var prob = detOut[det.outputNames[0]];
    var rects = [];
    components(prob.data, dw, dh, 0.3).forEach(function (pts) {
      var mapped = pts.map(function (p) { return [p[0] / dw * W, p[1] / dh * H]; });
      var r = rectCorners(mapped);
      if (r) rects.push(r);
    });
    rects = sortRects(rects);
    var src = imageData(img, W, H);
    var lines = [];
    for (var i = 0; i < rects.length; i++) {
      var r = rects[i];
      var outW = Math.max(16, Math.min(640, Math.round(r.hw / r.hh * 48 / 8) * 8));
      var crop = warp(src, r.corners, outW, 48);
      var recIn = tensor(ort, crop, outW, 48, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
      var recInObj = {}; recInObj[rec.inputNames[0]] = recIn; var recOut = await rec.run(recInObj);
      var o = recOut[rec.outputNames[0]];
      var d = ctcDecode(o.data, o.dims, chars, 0);
      if (d.text && d.conf > 0.3) lines.push(d.text);
    }
    return lines.join('\n');
  }

  window.srLocalOcr = async function (engine, base64) {
    var img = await loadImage(base64);
    if (engine !== 'paddle' && engine !== 'rapid') throw new Error('这个引擎没有');
    // v1.6.31 曾调用未定义的 cropReceipt，网页 1/2 直接没跑通；
    // 恢复原图直扫（v1.6.30 能用）。选的引擎报错/空结果时，
    // 自动换另一个引擎（1<->2）再扫同一张，不直接报没跑通。
    var other = engine === 'paddle' ? 'rapid' : 'paddle';
    var firstError = null;
    try {
      var text = await runPp(engine, img);
      if (text && text.trim()) return text;
    } catch (e) { firstError = e; }
    try {
      var text2 = await runPp(other, img);
      if (text2 && text2.trim()) return text2;
    } catch (e) { if (!firstError) firstError = e; }
    if (firstError) throw firstError;
    return '';
  };
})();
