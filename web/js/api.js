// لایهٔ ارتباط با بک‌اند (web_server.py).
//
// ورودی  : items = [{ id, name, file }]   (file از نوع File مرورگر)
// خروجی  : { variant: { label, model, clustering, ..., groups: [ { id, images: [ { id, score, recommended, metrics } ] } ] }, warnings }
//
// روند حالت واقعی:
//   POST /api/session                 -> {id}
//   POST /api/session/<id>/upload     -> چند دسته (فیلد files + indices)
//   POST /api/session/<id>/analyze    -> شروع تحلیل در پس‌زمینه
//   GET  /api/session/<id>/status     -> {state, progress, label, result}
//
// قالب result.variant.groups (index = ترتیب فایل در UI، از صفر):
// [ { "id": 1, "images": [
//     { "index": 0, "name": "IMG_001.jpg", "score": 0.82, "recommended": true,
//       "metrics": { "sharpness": 0.9, "exposure": 0.7, "face": 1, "eyes": 0.8 } } ] } ]

(function () {
  "use strict";
  const cfg = window.APP_CONFIG;

  // توکن دسترسی (وقتی سرور روی کگل با BESTSHOT_TOKEN اجرا شده): از ?token=... در آدرس خوانده
  // و در sessionStorage نگه داشته می‌شود.
  const TOKEN = (function () {
    try {
      const q = new URLSearchParams(location.search).get("token");
      if (q) sessionStorage.setItem("bs_token", q);
      return q || sessionStorage.getItem("bs_token") || "";
    } catch (e) { return ""; }
  })();

  const base = () => String(cfg.API_BASE || "/api").replace(/\/$/, "");
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const NET_MSG = "ارتباط با سرور قطع شد. اگر روی کگل هستید، سلول آخر نوت‌بوک باید هنوز در حال اجرا باشد " +
    "(اگر آدرس تونل عوض شده، آدرس جدید را باز کنید). اگر VPN دارید، یک‌بار آن را قطع و وصل کنید و دوباره تلاش کنید.";
  // خطاهای گذرای دروازه/تونل (Cloudflare 52x) که با تلاش مجدد معمولاً رفع می‌شوند
  const TRANSIENT = new Set([408, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 527, 530]);

  // یک درخواست؛ در خطای شبکه یا خطای گذرای تونل چند بار با فاصلهٔ فزاینده دوباره تلاش می‌شود.
  // opts: { retries, timeout, onRetry(attempt, err) } + گزینه‌های معمولی fetch
  async function call(path, opts) {
    opts = Object.assign({}, opts || {});
    const retries = opts.retries != null ? opts.retries : (cfg.RETRIES | 0);
    const timeout = opts.timeout != null ? opts.timeout : cfg.REQUEST_TIMEOUT_MS;
    const onRetry = opts.onRetry;
    delete opts.retries; delete opts.timeout; delete opts.onRetry;

    const headers = Object.assign({}, opts.headers || {});
    if (TOKEN) headers["X-Token"] = TOKEN;

    for (let attempt = 0; ; attempt++) {
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(), timeout);
      let err = null, data = null, res = null;
      try {
        res = await fetch(base() + path, Object.assign({}, opts, { headers, signal: ctl.signal, cache: "no-store" }));
        try { data = await res.json(); } catch (e) {
          if (!(e instanceof SyntaxError)) throw e;   // بدنهٔ ناقص (قطع وسط پاسخ) = خطای شبکه؛ بدنهٔ غیر JSON = عادی
        }
      } catch (e) {
        err = new Error(NET_MSG);
        err.network = true;
      } finally {
        clearTimeout(timer);
      }

      if (!err && !res.ok) {
        err = new Error((data && data.error) || "خطای سرور (" + res.status + ")");
        err.status = res.status;
        err.transient = TRANSIENT.has(res.status);
      }
      if (!err) return data;

      if ((err.network || err.transient) && attempt < retries) {
        if (onRetry) onRetry(attempt + 1, err);
        await sleep(Math.min(8000, 700 * Math.pow(1.8, attempt)));
        continue;
      }
      throw err;
    }
  }

  function analyze(items, onProgress, opts) {
    opts = opts || {};
    return cfg.USE_MOCK ? mock(items, onProgress, opts) : real(items, onProgress, opts);
  }

  function health() { return call("/health"); }

  /* ---------------- حالت واقعی ---------------- */

  // کوچک‌سازی قبل از آپلود (مدل خودش تصویر را 224 پیکسل می‌کند؛ وضوح 1600 برای سنجش کیفیت کافی است)
  async function prepare(item) {
    const max = cfg.UPLOAD_MAX_SIDE | 0;
    const original = { blob: item.file, name: item.name };
    if (!max) return original;
    try {
      const bmp = await createImageBitmap(item.file);
      const k = Math.min(1, max / Math.max(bmp.width, bmp.height));
      if (k >= 1 && /\.jpe?g$/i.test(item.name)) { if (bmp.close) bmp.close(); return original; }
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(bmp.width * k));
      c.height = Math.max(1, Math.round(bmp.height * k));
      c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
      if (bmp.close) bmp.close();
      const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", 0.92));
      if (!blob) return original;
      return { blob, name: item.name.replace(/\.[^.]+$/, "") + ".jpg" };
    } catch (e) {
      return original;
    }
  }

  // خواندن زمان عکس‌برداری (EXIF) از JPEG در مرورگر. چون عکس‌های بزرگ قبل از آپلود کوچک می‌شوند و
  // کوچک‌سازی بلوک EXIF را حذف می‌کند، زمان را همین‌جا می‌خوانیم و جداگانه به سرور می‌فرستیم.
  // خروجی: "YYYY:MM:DD HH:MM:SS" (و در صورت وجود ".زیرثانیه") یا null اگر زمانی در فایل نبود.
  async function readExifTime(file) {
    try {
      if (!/\.jpe?g$/i.test(file.name) && file.type !== "image/jpeg") return null;
      const v = new DataView(await file.slice(0, 262144).arrayBuffer());
      if (v.getUint16(0) !== 0xffd8) return null;
      let off = 2;
      while (off + 4 < v.byteLength) {
        if (v.getUint8(off) !== 0xff) return null;
        const marker = v.getUint8(off + 1);
        if (marker === 0xda) return null;                                  // شروع داده‌های تصویر؛ دیگر EXIF نیست
        const len = v.getUint16(off + 2);
        if (marker === 0xe1 && v.getUint32(off + 4) === 0x45786966 && v.getUint16(off + 8) === 0) {
          return parseTiffTime(v, off + 10);
        }
        off += 2 + len;
      }
    } catch (e) { /* فایل ناقص یا بدون EXIF */ }
    return null;
  }

  function parseTiffTime(v, start) {
    const le = v.getUint16(start) === 0x4949;
    const u16 = (o) => v.getUint16(o, le), u32 = (o) => v.getUint32(o, le);
    if (u16(start + 2) !== 0x002a) return null;
    const readIfd = (rel) => {
      const out = {}, n = u16(start + rel);
      for (let i = 0; i < n; i++) {
        const e = start + rel + 2 + i * 12, count = u32(e + 4);
        out[u16(e)] = { count, pos: count > 4 ? start + u32(e + 8) : e + 8, val: u32(e + 8) };
      }
      return out;
    };
    const ascii = (ent) => {
      let t = "";
      for (let i = 0; i < ent.count; i++) { const c = v.getUint8(ent.pos + i); if (!c) break; t += String.fromCharCode(c); }
      return t.trim();
    };
    const ifd0 = readIfd(u32(start + 4));
    const exif = ifd0[0x8769] ? readIfd(ifd0[0x8769].val) : {};
    const ent = exif[0x9003] || exif[0x9004] || ifd0[0x0132];            // اصلی، دیجیتالی، عمومی
    if (!ent) return null;
    const dt = ascii(ent);
    if (!/^\d{4}:\d{2}:\d{2} \d{2}:\d{2}:\d{2}$/.test(dt)) return null;
    const sub = exif[0x9291] ? ascii(exif[0x9291]) : "";
    return /^\d{1,6}$/.test(sub) ? dt + "." + sub : dt;
  }

  async function real(items, onProgress, opts) {
    // وقتی درخواستی دوباره تلاش می‌شود، به کاربر نشان می‌دهیم که برنامه قفل نکرده است
    let frac = 0.01;
    const report = (f, label) => { frac = f; onProgress(f, label); };
    const retryNote = (attempt) => onProgress(frac, "اتصال موقتاً قطع شد؛ تلاش مجدد (" + attempt + ")…");

    report(0.01, "ایجاد نشست…");
    const { id } = await call("/session", { method: "POST", onRetry: retryNote });

    // --- آپلود دسته‌ای (ارسال دوبارهٔ یک دسته بی‌خطر است: فایل‌ها با شمارهٔ تصویر ذخیره می‌شوند) ---
    let batch = [], bytes = 0, sent = 0;
    const flush = async () => {
      if (!batch.length) return;
      const fd = new FormData();
      fd.append("indices", JSON.stringify(batch.map((b) => b.index)));
      fd.append("times", JSON.stringify(batch.map((b) => b.time)));
      batch.forEach((b) => fd.append("files", b.blob, b.name));
      await call("/session/" + id + "/upload", { method: "POST", body: fd, timeout: cfg.UPLOAD_TIMEOUT_MS, onRetry: retryNote });
      sent += batch.length;
      batch = []; bytes = 0;
      report(0.02 + 0.55 * (sent / items.length), "در حال ارسال تصاویر… (" + sent + " از " + items.length + ")");
    };
    for (let i = 0; i < items.length; i++) {
      const p = await prepare(items[i]);
      if (items[i].time === undefined) items[i].time = await readExifTime(items[i].file);
      batch.push({ index: i, blob: p.blob, name: p.name, time: items[i].time });
      bytes += p.blob.size;
      if (batch.length >= cfg.UPLOAD_BATCH_FILES || bytes >= cfg.UPLOAD_BATCH_BYTES) await flush();
    }
    await flush();

    // --- شروع تحلیل ---
    const fd = new FormData();
    if (opts.threshold != null) fd.append("threshold", String(opts.threshold));
    try {
      await call("/session/" + id + "/analyze", { method: "POST", body: fd, onRetry: retryNote });
    } catch (e) {
      // اگر پاسخ اولین تلاش گم شده باشد، تلاش دوم «در حال اجراست» (409) می‌گیرد؛ یعنی تحلیل شروع شده است
      if (e.status !== 409) throw e;
    }

    // --- پیگیری پیشرفت: تحلیل در سرور ادامه دارد، پس قطع‌های کوتاه ارتباط را تحمل می‌کنیم ---
    let downSince = null;
    for (;;) {
      await sleep(1000);
      let st;
      try {
        st = await call("/session/" + id + "/status", { retries: 0, timeout: 20000 });
        downSince = null;
      } catch (e) {
        if (e.status === 404 || e.status === 401) throw e;   // نشست گم شده یا توکن نادرست: ادامه بی‌فایده است
        if (downSince === null) downSince = Date.now();
        if ((Date.now() - downSince) / 1000 > cfg.POLL_GIVE_UP_SECONDS) throw e;
        onProgress(frac, "اتصال موقتاً قطع شد؛ تحلیل در سرور ادامه دارد، در حال تلاش مجدد…");
        await sleep(2000);
        continue;
      }
      report(0.6 + 0.4 * (st.progress || 0), st.label || "در حال تحلیل…");
      if (st.state === "error") throw new Error(st.error || "تحلیل ناموفق بود");
      if (st.state === "done") return normalize(st.result, items);
    }
  }

  function normGroups(rawGroups, items) {
    return (rawGroups || [])
      .map((g, gi) => {
        const images = (g.images || [])
          .map((im) => {
            const item = Number.isInteger(im.index) ? items[im.index] : null;
            if (!item) return null;
            return { id: item.id, score: im.score ?? null, recommended: !!im.recommended, metrics: im.metrics || {} };
          })
          .filter(Boolean);
        if (!images.length) return null;

        if (!images.some((i) => i.recommended)) {
          const best = images.reduce((a, b) => ((b.score ?? -1) > (a.score ?? -1) ? b : a));
          best.recommended = true;
        }
        return { id: g.id ?? gi + 1, images };
      })
      .filter(Boolean);
  }

  // قواعد امتیازدهی (همان مقادیر quality_adapter.py). سرور همین را در result.scoring می‌فرستد و آن اولویت دارد؛
  // این نسخه فقط برای حالت دمو و سرورهای قدیمی است. وزن پیش‌فرض: هر پنج معیار برابر (۲۰٪).
  const DEFAULT_SCORING = {
    criteria: ["sharpness", "exposure", "face", "eyes", "expression"],
    default_weights: { sharpness: 0.2, exposure: 0.2, face: 0.2, eyes: 0.2, expression: 0.2 },
    min_coverage: 0.5, neutral: 0.5, eyes_closed_threshold: 0.3, closed_factor: 0.3,
  };

  // خروجی: { variant: { label, model, clustering, linkage, absorb, absorb_threshold, groups }, warnings, ... }
  function normalize(data, items) {
    const v = data.variant || {};
    const variant = {
      label: v.label, model: v.model, clustering: v.clustering, linkage: v.linkage,
      absorb: !!v.absorb, absorb_threshold: v.absorb_threshold,
      groups: normGroups(v.groups, items),
    };
    return { variant, warnings: data.warnings || [], threshold: data.threshold, time: data.time || null,
             scoring: data.scoring || DEFAULT_SCORING };
  }

  /* ---------------- حالت دمو ---------------- */
  function hash(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
    return h >>> 0;
  }
  function rng(seed) { // mulberry32
    return function () {
      seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  async function mock(items, onProgress, opts) {
    const steps = ["استخراج ویژگی‌ها…", "محاسبهٔ شباهت…", "گروه‌بندی…", "محاسبهٔ امتیاز کیفیت…"];
    for (let i = 0; i < steps.length; i++) {
      onProgress((i + 1) / (steps.length + 1), steps[i]);
      await sleep(450);
    }

    const maxSize = 4;
    const groups = [];
    let i = 0, gid = 1;
    while (i < items.length) {
      const rand = rng(hash(items[i].name));
      const size = Math.min(items.length - i, 2 + Math.floor(rand() * maxSize));
      const chunk = items.slice(i, i + size);
      i += size;
      const images = chunk.map((it) => {
        const r = rng(hash(it.name + it.file.size));
        const metrics = {
          sharpness: +(0.35 + r() * 0.65).toFixed(2),
          exposure: +(0.4 + r() * 0.6).toFixed(2),
          face: r() > 0.25 ? 1 : null,
          eyes: null,
          expression: null,
        };
        if (metrics.face !== null) {
          metrics.eyes = +(r() > 0.3 ? 0.7 + r() * 0.3 : r() * 0.4).toFixed(2);
          metrics.expression = +r().toFixed(2);
        }
        // امتیاز اولیه با وزن‌های برابر؛ صفحهٔ نتایج بعد از هر تغییر وزن دوباره حسابش می‌کند
        const have = Object.keys(metrics).filter((k) => metrics[k] != null);
        const sum = have.reduce((a, k) => a + metrics[k], 0);
        return { id: it.id, score: +(sum / have.length).toFixed(3), recommended: false, metrics };
      });
      images.reduce((a, b) => (b.score > a.score ? b : a)).recommended = true;
      groups.push({ id: gid++, images });
    }
    const variant = {
      label: "دسته‌بندی",
      model: "microsoft/beit-large-patch16-224", clustering: "agglomerative",
      linkage: "average", absorb: true, absorb_threshold: 0.74, groups,
    };

    onProgress(1, "تمام شد");
    await sleep(200);
    return { variant, warnings: [], scoring: DEFAULT_SCORING };
  }

  window.API = { analyze, health };
})();
