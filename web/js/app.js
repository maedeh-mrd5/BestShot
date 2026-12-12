// منطق رابط کاربری: آپلود، مسیریابی، نمایش گروه‌ها، نمای بزرگ و انتخاب کاربر.
(function () {
  "use strict";

  const cfg = window.APP_CONFIG;
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const fa = (n) => Number(n).toLocaleString("fa-IR");
  const pct = (v) => (v == null ? null : Math.round(v * 100));

  const METRICS = [
    { key: "sharpness", label: "وضوح", short: "وضوح" },
    { key: "exposure", label: "تعادل نوردهی", short: "نوردهی" },
    { key: "face", label: "تشخیص چهره", short: "چهره" },
    { key: "eyes", label: "باز بودن چشم‌ها", short: "چشم‌ها" },
    { key: "expression", label: "حالت چهره (لبخند)", short: "لبخند" },
  ];
  const W = window.Weights;
  // سهم هر معیار در انتخاب عکس نهایی (درصد). پیش‌فرض: همه برابر. بین چند تحلیل پشت‌سرهم حفظ می‌شود.
  const weights = W.create(METRICS.map((m) => m.key));
  const fa1 = (n) => Number(n).toLocaleString("fa-IR", { maximumFractionDigits: 1 });

  const state = {
    items: [],            // { id, name, file, thumb, full }
    byId: new Map(),
    result: null,         // خروجی API
    picks: new Set(),     // id تصاویر انتخاب‌شدهٔ کاربر
    filter: "all",
    sort: "shot",
    lb: null,             // { gi, ii }
  };
  let nextId = 1;

  /* ================= عناصر ================= */
  const el = {
    viewHome: $("#viewHome"), viewResults: $("#viewResults"),
    dropzone: $("#dropzone"), fileInput: $("#fileInput"), folderInput: $("#folderInput"),
    thumbs: $("#thumbs"), hint: $("#uploadHint"), foot: $("#uploadFoot"), count: $("#countLabel"),
    btnAnalyze: $("#btnAnalyze"), btnClear: $("#btnClear"), btnFolder: $("#btnFolder"),
    threshold: $("#threshold"), thresholdVal: $("#thresholdVal"), thrBox: $("#thrBox"),
    stats: $("#stats"), groups: $("#groups"), sort: $("#sortSelect"), btnExport: $("#btnExport"),
    navResults: $("#navResults"), modeChip: $("#modeChip"),
    methodNote: $("#methodNote"), timeNote: $("#timeNote"),
    lb: $("#lightbox"), lbImg: $("#lbImg"), lbName: $("#lbName"), lbScore: $("#lbScore"),
    lbReason: $("#lbReason"), lbMetrics: $("#lbMetrics"), lbCounter: $("#lbCounter"), lbPick: $("#lbPick"),
    busy: $("#busy"), busyBar: $("#busyBar"), busyLabel: $("#busyLabel"), toast: $("#toast"),
    wPanel: $("#weightsPanel"), wState: $("#weightsState"), wBar: $("#weightsBar"), wRows: $("#weightsRows"),
    wMsg: $("#weightsMsg"), wReset: $("#weightsReset"),
  };

  el.modeChip.textContent = cfg.USE_MOCK ? "حالت دمو" : "در حال اتصال…";
  if (!cfg.USE_MOCK) {
    // نمایش دستگاه اجرای مدل (GPU/CPU) تا مطمئن شوید روی کگل GPU فعال است
    window.API.health()
      .then((h) => {
        el.modeChip.textContent = h.device === "cuda" ? "GPU · " + h.name : "CPU";
        el.modeChip.title = "دستگاه اجرای مدل روی سرور";
        // آستانهٔ پیش‌فرض را از سرور (configs/default.yaml) می‌گیریم تا همیشه با روش نهایی یکی باشد
        if (typeof h.default_threshold === "number" && !thresholdTouched) {
          el.threshold.value = h.default_threshold;
          showThreshold();
        }
            })
      .catch((e) => {
        el.modeChip.textContent = "سرور در دسترس نیست";
        el.modeChip.title = e.message;
      });
  }

  // اسلایدر آستانهٔ گروه‌بندی (Agglomerative)؛ مرحلهٔ Absorb آستانهٔ ثابت خودش را دارد.
  let thresholdTouched = false;
  el.threshold.value = cfg.DEFAULT_THRESHOLD ?? 0.4;
  const showThreshold = () => (el.thresholdVal.textContent = Number(el.threshold.value).toLocaleString("fa-IR"));
  el.threshold.addEventListener("input", () => { thresholdTouched = true; showThreshold(); });
  showThreshold();

  /* ================= ابزارها ================= */
  let toastTimer;
  function toast(msg, ms = 2600) {
    el.toast.textContent = msg;
    el.toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.remove("show"), ms);
  }

  // ساخت تصویر کوچک برای سبک ماندن صفحه با عکس‌های حجیم
  async function makeThumb(file, max = 420) {
    try {
      const bmp = await createImageBitmap(file);
      const k = Math.min(1, max / Math.max(bmp.width, bmp.height));
      const c = document.createElement("canvas");
      c.width = Math.max(1, Math.round(bmp.width * k));
      c.height = Math.max(1, Math.round(bmp.height * k));
      c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
      if (bmp.close) bmp.close();
      const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.82));
      return blob ? URL.createObjectURL(blob) : URL.createObjectURL(file);
    } catch (e) {
      return URL.createObjectURL(file);
    }
  }

  const thumbQueue = [];
  let thumbWorkers = 0;
  function queueThumb(item) {
    thumbQueue.push(item);
    while (thumbWorkers < 3 && thumbQueue.length) runThumbWorker();
  }
  async function runThumbWorker() {
    thumbWorkers++;
    while (thumbQueue.length) {
      const item = thumbQueue.shift();
      if (!state.byId.has(item.id)) continue; // در این فاصله حذف شده
      item.thumb = await makeThumb(item.file);
      $$(`img[data-tid="${item.id}"]`).forEach((img) => (img.src = item.thumb));
    }
    thumbWorkers--;
  }

  const fullUrl = (item) => item.full || (item.full = URL.createObjectURL(item.file));

  /* ================= منوی موبایل ================= */
  const navEl = $("#nav"), menuBtn = $("#menuBtn");
  function setMenu(open) {
    navEl.classList.toggle("open", open);
    menuBtn.setAttribute("aria-expanded", String(open));
  }
  menuBtn.addEventListener("click", () => setMenu(!navEl.classList.contains("open")));
  $("#navLinks").addEventListener("click", (e) => { if (e.target.closest("a")) setMenu(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setMenu(false); });

  /* ================= مسیریابی (hash) ================= */
  let lastView = "home";
  function route() {
    const toResults = location.hash === "#/results";
    if (toResults && !state.result) { location.hash = "#/"; return; }
    if (lastView === "results" && !toResults) {
      if (state.lb) closeLightbox();
      clearAll();
    }
    lastView = toResults ? "results" : "home";
    el.viewHome.hidden = toResults;
    el.viewResults.hidden = !toResults;
    $$("[data-nav]").forEach((a) => a.classList.toggle("is-active", a.dataset.nav === (toResults ? "results" : "home")));
    el.navResults.classList.toggle("is-disabled", !state.result);
    if (toResults) {
      window.scrollTo({ top: 0, behavior: "instant" });
      requestAnimationFrame(() => window.scrollTo({ top: 0, behavior: "instant" }));   // بعد از چیدمان نتایج هم بالای صفحه بمانیم
    }
  }
  window.addEventListener("hashchange", route);

  /* ================= آپلود ================= */
  const IMAGE_EXT = /\.(jpe?g|jpe|jfif|png|webp|bmp|tiff?)$/i;
  const isImageFile = (f) => f.type.startsWith("image/") || IMAGE_EXT.test(f.name);

  function addFiles(fileList) {
    const files = Array.from(fileList).filter(isImageFile);
    if (!files.length) { toast("فایل تصویری پیدا نشد"); return; }

    const seen = new Set(state.items.map((i) => i.name + "|" + i.file.size + "|" + i.file.lastModified));
    let added = 0, skipped = 0;
    for (const f of files) {
      const sig = f.name + "|" + f.size + "|" + f.lastModified;
      if (seen.has(sig)) { skipped++; continue; }
      if (state.items.length >= cfg.MAX_FILES) { toast("حداکثر " + fa(cfg.MAX_FILES) + " تصویر مجاز است"); break; }
      const item = { id: nextId++, name: f.name, file: f, thumb: "", full: "" };
      seen.add(sig);
      state.items.push(item);
      state.byId.set(item.id, item);
      queueThumb(item);
      added++;
    }
    if (skipped) toast(fa(skipped) + " تصویر تکراری نادیده گرفته شد");
    renderUpload();
  }

  function removeItem(id) {
    const item = state.byId.get(id);
    if (!item) return;
    revoke(item);
    state.byId.delete(id);
    state.items = state.items.filter((i) => i.id !== id);
    invalidateResult();
    renderUpload();
  }

  function clearAll() {
    state.items.forEach(revoke);
    state.items = [];
    state.byId.clear();
    invalidateResult();
    renderUpload();
  }

  function revoke(item) {
    if (item.thumb) URL.revokeObjectURL(item.thumb);
    if (item.full) URL.revokeObjectURL(item.full);
  }

  function invalidateResult() {
    state.result = null;
    state.picks.clear();
    el.navResults.classList.add("is-disabled");
  }

  function renderUpload() {
    const n = state.items.length;
    el.thumbs.innerHTML = "";
    const frag = document.createDocumentFragment();
    state.items.forEach((it) => {
      const d = document.createElement("div");
      d.className = "thumb";
      d.innerHTML =
        `<img data-tid="${it.id}" alt="" ${it.thumb ? `src="${it.thumb}"` : ""}>` +
        `<button class="x" type="button" aria-label="حذف" data-del="${it.id}">✕</button>` +
        `<span class="tn"></span>`;
      d.querySelector(".tn").textContent = it.name;
      frag.appendChild(d);
    });
    el.thumbs.appendChild(frag);

    el.hint.textContent = n ? fa(n) + " تصویر انتخاب شده است." : "هنوز عکسی انتخاب نشده است.";
    el.count.textContent = n < 2 ? "حداقل دو تصویر لازم است." : fa(n) + " تصویر آمادهٔ تحلیل";
    el.foot.hidden = n === 0;
    el.btnClear.hidden = n === 0;
    el.btnAnalyze.disabled = n < 2;
  }

  el.thumbs.addEventListener("click", (e) => {
    const b = e.target.closest("[data-del]");
    if (b) removeItem(Number(b.dataset.del));
  });

  el.dropzone.addEventListener("click", () => el.fileInput.click());
  el.dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); el.fileInput.click(); }
  });
  el.btnFolder.addEventListener("click", () => el.folderInput.click());
  el.btnClear.addEventListener("click", clearAll);
  [el.fileInput, el.folderInput].forEach((inp) =>
    inp.addEventListener("change", () => { addFiles(inp.files); inp.value = ""; })
  );

  ["dragenter", "dragover"].forEach((ev) =>
    el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.add("is-over"); })
  );
  ["dragleave", "drop"].forEach((ev) =>
    el.dropzone.addEventListener(ev, (e) => { e.preventDefault(); el.dropzone.classList.remove("is-over"); })
  );
  el.dropzone.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
  // جلوگیری از باز شدن عکس در تب، اگر کاربر خارج از کادر رها کند
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  /* ================= تحلیل ================= */
  function setBusy(show, frac = 0, label = "") {
    el.busy.hidden = !show;
    el.busyBar.style.width = Math.round(frac * 100) + "%";
    if (label) el.busyLabel.textContent = label;
  }

  el.btnAnalyze.addEventListener("click", async () => {
    if (state.items.length < 2) return;
    setBusy(true, 0.02, "در حال آماده‌سازی…");
    try {
      const threshold = parseFloat(el.threshold.value);
      const result = await window.API.analyze(state.items, (f, label) => setBusy(true, f, label), { threshold });
      state.result = result;
      state.picks.clear();
      prepareScoring();
      if (result.warnings && result.warnings.length) toast(result.warnings[0], 9000);
      renderResults();
      location.hash = "#/results";
      route();
    } catch (err) {
      console.error(err);
      toast(err.message || "تحلیل ناموفق بود", 9000);
    } finally {
      setBusy(false);
    }
  });

  /* ================= نتایج ================= */
  const sortedImages = (g) => {
    const list = g.images.slice();
    if (state.sort === "score") list.sort((a, b) => (b.score ?? -1) - (a.score ?? -1));
    return list;
  };

  const variant = () => state.result.variant;
  const SHORT_MODEL = { "microsoft/beit-large-patch16-224": "BEiT-L", "facebook/dinov2-small": "DINOv2-small" };
  const cap = (t) => String(t || "").replace(/^./, (c) => c.toUpperCase());
  const methodText = (v) =>
    (SHORT_MODEL[v.model] || String(v.model || "").split("/").pop()) + " · " +
    "Agglomerative (" + cap(v.linkage || "average") + ")" +
    (v.absorb ? " + Absorb" : "");

  function buildGroups() {
    const v = variant();
    const frag = document.createDocumentFragment();

    v.groups.forEach((g, gi) => {
      const sec = document.createElement("section");
      sec.className = "group";
      sec.innerHTML =
        `<div class="group-head"><h3>گروه ${fa(g.id)}</h3><span class="muted">${fa(g.images.length)} تصویر</span></div>` +
        `<div class="shots"></div>`;
      const shots = sec.querySelector(".shots");

      sortedImages(g).forEach((im) => {
        const item = state.byId.get(im.id);
        if (!item) return;
        const ii = g.images.indexOf(im);
        const card = document.createElement("article");
        card.className = "shot" + (im.recommended ? " is-best" : "") + (state.picks.has(im.id) ? " is-picked" : "");
        card.tabIndex = 0;
        card.dataset.gi = gi;
        card.dataset.ii = ii;
        card.dataset.id = im.id;
        card.innerHTML =
          `<div class="ph"><img loading="lazy" data-tid="${item.id}" alt="" ${item.thumb ? `src="${item.thumb}"` : ""}></div>` +
          (im.recommended ? `<span class="badge">پیشنهاد</span>` : "") +
          `<button class="pick" type="button" data-pick="${im.id}" aria-label="انتخاب این تصویر" aria-pressed="${state.picks.has(im.id)}">✓</button>` +
          `<div class="shot-foot"><span class="name"></span><span class="chip" title="${metricsTitle(im)}">${im.score == null ? "—" : fa(pct(im.score))}</span></div>`;
        card.querySelector(".name").textContent = item.name;
        shots.appendChild(card);
      });
      frag.appendChild(sec);
    });
    return frag;
  }

  function renderResults() {
    const v = variant();
    const total = v.groups.reduce((s, g) => s + g.images.length, 0);

    // ---- آمار ----
    const stat = [
      [total, "تصویر تحلیل‌شده"],
      [v.groups.length, "گروه"],
      [v.groups.length, "تصویر پیشنهادی"],
    ];
    stat.push(['<span id="statPicks">' + fa(state.picks.size) + "</span>", "انتخاب شما"]);
    el.stats.innerHTML = stat.map(([val, l]) => `<div class="stat"><b>${typeof val === "number" ? fa(val) : val}</b><span>${l}</span></div>`).join("");

    // ---- روش گروه‌بندی ----
    el.methodNote.innerHTML = `روش گروه‌بندی: <bdi dir="ltr">${methodText(v)}</bdi>` +
      (state.result.threshold != null ? ` · آستانه: <bdi dir="ltr">${fa(state.result.threshold)}</bdi>` : "");
    el.methodNote.hidden = false;

    // ---- توضیح دربارهٔ پنجرهٔ زمانی ----
    const t = state.result.time;
    if (t) {
      let msg;
      if (t.used) {
        msg = "زمان عکس‌برداری در عکس‌ها پیدا شد؛ عکس‌هایی که فاصلهٔ زمانی‌شان بیشتر از " + fa(t.gap_seconds) +
          " ثانیه نبود در یک پنجره قرار گرفتند (" + fa(t.windows) + " پنجره) و خوشه‌بندی داخل هر پنجره انجام شد." +
          (t.with_time < t.total ? " " + fa(t.total - t.with_time) + " عکس بدون زمان، در یک پنجرهٔ جدا فقط بر اساس شباهت ظاهری گروه‌بندی شد." : "");
      } else if (t.with_time === 0) {
        msg = "در این عکس‌ها زمان عکس‌برداری (EXIF) پیدا نشد؛ خوشه‌بندی بین همهٔ عکس‌ها انجام شد.";
      } else {
        msg = "فقط " + fa(t.with_time) + " عکس از " + fa(t.total) + " عکس زمان عکس‌برداری دارند؛ پنجرهٔ زمانی استفاده نشد و خوشه‌بندی بین همهٔ عکس‌ها انجام شد.";
      }
      el.timeNote.textContent = msg;
    }
    el.timeNote.hidden = !t;

    // ---- گروه‌ها ----
    el.groups.classList.toggle("only-best", state.filter === "best");
    el.groups.innerHTML = "";
    el.groups.appendChild(buildGroups());
    paintWeights();
    paintWeightsMessage();
  }

  function metricsTitle(im) {
    return METRICS.map((m) => m.label + ": " + (im.metrics[m.key] == null ? "—" : pct(im.metrics[m.key]))).join(" | ");
  }

  function togglePick(id) {
    state.picks.has(id) ? state.picks.delete(id) : state.picks.add(id);
    $$(`.shot[data-id="${id}"]`).forEach((card) => {
      card.classList.toggle("is-picked", state.picks.has(id));
      card.querySelector(".pick").setAttribute("aria-pressed", state.picks.has(id));
    });
    const sp = $("#statPicks");
    if (sp) sp.textContent = fa(state.picks.size);
    if (state.lb) paintLightbox();
  }

  const openCard = (card) => openLightbox(Number(card.dataset.gi), Number(card.dataset.ii));
  el.groups.addEventListener("click", (e) => {
    const p = e.target.closest("[data-pick]");
    if (p) { e.stopPropagation(); togglePick(Number(p.dataset.pick)); return; }
    const card = e.target.closest(".shot");
    if (card) openCard(card);
  });
  el.groups.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.target.closest("[data-pick]")) return;
    const card = e.target.closest(".shot");
    if (card) openCard(card);
  });

  $$(".seg-btn[data-filter]").forEach((b) =>
    b.addEventListener("click", () => {
      state.filter = b.dataset.filter;
      $$(".seg-btn[data-filter]").forEach((x) => x.classList.toggle("is-on", x === b));
      el.groups.classList.toggle("only-best", state.filter === "best");
    })
  );
  el.sort.addEventListener("change", () => {
    state.sort = el.sort.value;
    if (state.result) renderResults();
  });

  /* ================= وزن معیارها ================= */
  const SEG_COLORS = ["#c99498", "#a06468", "#b78a7e", "#8c7b76", "#d3a29d"];
  el.wBar.innerHTML = METRICS.map((m, i) => `<span class="wseg" data-i="${i}" data-key="${m.key}"></span>`).join("");
  el.wRows.innerHTML = METRICS.map((m, i) =>
    `<div class="wrow" data-key="${m.key}">` +
      `<label class="wname" for="w-${m.key}"><span class="wdot" style="background:${SEG_COLORS[i]}"></span>${m.label}</label>` +
      `<input type="range" id="w-${m.key}" data-wkey="${m.key}" min="0" max="100" step="1" aria-describedby="weightsMsg">` +
      `<output class="wval" for="w-${m.key}"></output>` +
      `<span class="wtag"></span>` +
      `<button class="wreset" type="button" data-wreset="${m.key}" title="برگرداندن به حالت خودکار" aria-label="برگرداندن «${m.label}» به حالت خودکار">↺</button>` +
    `</div>`).join("");

  const anyManual = () => METRICS.some((m) => weights.manual[m.key]);

  // سهم‌ها را روی اسلایدرها، نوار رنگی و برچسب‌ها نشان می‌دهد
  function paintWeights() {
    METRICS.forEach((m) => {
      const v = weights.values[m.key], manual = !!weights.manual[m.key];
      const row = el.wRows.querySelector(`[data-key="${m.key}"]`);
      const slider = row.querySelector("input");
      slider.value = v;
      slider.setAttribute("aria-valuetext", fa1(v) + " درصد");
      row.classList.toggle("is-manual", manual);
      row.querySelector(".wval").textContent = fa1(v) + "٪";
      row.querySelector(".wtag").textContent = manual ? "دستی" : "خودکار";
      const seg = el.wBar.querySelector(`[data-key="${m.key}"]`);
      seg.style.flex = v + " 1 0%";
      seg.textContent = v >= 9 ? m.short : "";
      seg.title = m.label + ": " + fa1(v) + "٪";
    });
    const custom = anyManual() && !W.isEqual(weights);
    el.wPanel.classList.toggle("is-custom", custom);
    el.wState.textContent = custom ? "وزن‌های دلخواه" : "همه برابر";
    el.wReset.disabled = !anyManual();
  }

  // پیام زیر پنل: پیشنهاد چند گروه نسبت به وزن‌های برابر عوض شده است
  function paintWeightsMessage() {
    if (!state.result) { el.wMsg.textContent = ""; return; }
    if (!anyManual() || W.isEqual(weights)) {
      el.wMsg.textContent = "همهٔ معیارها سهم برابر دارند؛ پیشنهادها نتیجهٔ پیش‌فرض‌اند.";
      return;
    }
    const groups = variant().groups;
    const n = groups.filter((g) => g.images.some((im) => im.recommended && !im.defaultRecommended)).length;
    el.wMsg.textContent = n
      ? "با این وزن‌ها، تصویر پیشنهادیِ " + fa(n) + " گروه از " + fa(groups.length) + " گروه نسبت به وزن‌های برابر عوض شد."
      : "با این وزن‌ها، تصویر پیشنهادیِ هیچ گروهی نسبت به وزن‌های برابر عوض نشد.";
  }

  // بعد از هر تحلیل: پیشنهاد «وزن برابر» را برای مقایسه نگه می‌داریم و سپس وزن‌های فعلی کاربر را اعمال می‌کنیم
  function prepareScoring() {
    const groups = variant().groups, sc = state.result.scoring;
    W.rescoreGroups(groups, W.fractions(W.create(METRICS.map((m) => m.key))), sc);
    groups.forEach((g) => g.images.forEach((im) => { im.defaultRecommended = im.recommended; }));
    if (anyManual() && !W.isEqual(weights)) W.rescoreGroups(groups, W.fractions(weights), sc);
  }

  // امتیاز و نشان «پیشنهاد» را روی کارت‌های موجود به‌روز می‌کند (بدون ساخت دوبارهٔ صفحه، تا عکس‌ها نپرند)
  function refreshScores() {
    const byId = new Map();
    variant().groups.forEach((g) => g.images.forEach((im) => byId.set(im.id, im)));
    $$(".shot", el.groups).forEach((card) => {
      const im = byId.get(Number(card.dataset.id));
      if (!im) return;
      card.classList.toggle("is-best", im.recommended);
      let badge = card.querySelector(".badge");
      if (im.recommended && !badge) {
        badge = document.createElement("span");
        badge.className = "badge";
        badge.textContent = "پیشنهاد";
        card.insertBefore(badge, card.querySelector(".pick"));
      } else if (!im.recommended && badge) {
        badge.remove();
      }
      card.querySelector(".chip").textContent = im.score == null ? "—" : fa(pct(im.score));
    });
  }

  let rescoreRaf = 0;
  function scheduleRescore() {
    if (rescoreRaf) return;
    rescoreRaf = requestAnimationFrame(() => {
      rescoreRaf = 0;
      if (!state.result) return;
      W.rescoreGroups(variant().groups, W.fractions(weights), state.result.scoring);
      if (state.sort === "score") renderResults();      // ترتیب کارت‌ها به امتیاز بستگی دارد
      else { refreshScores(); paintWeightsMessage(); }
      if (state.lb) paintLightbox();
    });
  }

  el.wRows.addEventListener("input", (e) => {
    const key = e.target.dataset && e.target.dataset.wkey;
    if (!key) return;
    W.setWeight(weights, key, Number(e.target.value));
    paintWeights();
    scheduleRescore();
  });
  el.wRows.addEventListener("click", (e) => {
    const b = e.target.closest("[data-wreset]");
    if (!b) return;
    W.resetWeight(weights, b.dataset.wreset);
    paintWeights();
    scheduleRescore();
  });
  el.wReset.addEventListener("click", () => {
    W.resetAll(weights);
    paintWeights();
    scheduleRescore();
    toast("همهٔ معیارها دوباره سهم برابر گرفتند");
  });
  paintWeights();

  // ساخت فایل ZIP بدون کتابخانهٔ خارجی (فایل‌ها بدون فشرده‌سازی ذخیره می‌شوند؛ JPEG از قبل فشرده است)
  const CRC_TABLE = (() => {
    const t = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      t[n] = c >>> 0;
    }
    return t;
  })();
  function crc32(buf) {
    let c = 0xffffffff;
    for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  }

  async function buildZip(entries, onProgress) {
    const enc = new TextEncoder();
    const parts = [];
    const central = [];
    const now = new Date();
    const dosTime = (now.getHours() << 11) | (now.getMinutes() << 5) | (now.getSeconds() >> 1);
    const dosDate = ((now.getFullYear() - 1980) << 9) | ((now.getMonth() + 1) << 5) | now.getDate();
    let offset = 0;

    for (let i = 0; i < entries.length; i++) {
      const { name, file } = entries[i];
      const crc = crc32(new Uint8Array(await file.arrayBuffer()));
      const nameBytes = enc.encode(name);
      const size = file.size;

      const lh = new DataView(new ArrayBuffer(30));
      lh.setUint32(0, 0x04034b50, true);
      lh.setUint16(4, 20, true);
      lh.setUint16(6, 0x0800, true);          // نام فایل UTF-8
      lh.setUint16(8, 0, true);               // بدون فشرده‌سازی
      lh.setUint16(10, dosTime, true);
      lh.setUint16(12, dosDate, true);
      lh.setUint32(14, crc, true);
      lh.setUint32(18, size, true);
      lh.setUint32(22, size, true);
      lh.setUint16(26, nameBytes.length, true);
      lh.setUint16(28, 0, true);
      parts.push(lh.buffer, nameBytes, file);

      const ch = new DataView(new ArrayBuffer(46));
      ch.setUint32(0, 0x02014b50, true);
      ch.setUint16(4, 20, true);
      ch.setUint16(6, 20, true);
      ch.setUint16(8, 0x0800, true);
      ch.setUint16(10, 0, true);
      ch.setUint16(12, dosTime, true);
      ch.setUint16(14, dosDate, true);
      ch.setUint32(16, crc, true);
      ch.setUint32(20, size, true);
      ch.setUint32(24, size, true);
      ch.setUint16(28, nameBytes.length, true);
      ch.setUint32(42, offset, true);
      central.push(ch.buffer, nameBytes);

      offset += 30 + nameBytes.length + size;
      if (onProgress) onProgress((i + 1) / entries.length);
    }

    const cdSize = central.reduce((sum, p) => sum + p.byteLength, 0);
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true);
    end.setUint16(8, entries.length, true);
    end.setUint16(10, entries.length, true);
    end.setUint32(12, cdSize, true);
    end.setUint32(16, offset, true);
    return new Blob([...parts, ...central, end.buffer], { type: "application/zip" });
  }

  // عکس‌های نهایی هر گروه: انتخاب‌های خود کاربر؛ اگر در گروهی چیزی انتخاب نکرده، عکس پیشنهادی سیستم
  function finalEntries() {
    const entries = [];
    const used = new Set();
    variant().groups.forEach((g) => {
      let chosen = g.images.filter((i) => state.picks.has(i.id));
      if (!chosen.length) chosen = g.images.filter((i) => i.recommended).slice(0, 1);
      chosen.forEach((im) => {
        const item = state.byId.get(im.id);
        if (!item) return;
        const base = "group" + String(g.id).padStart(2, "0") + "_" + item.name.replace(/[\\/:*?"<>|]/g, "_");
        let name = base, k = 2;
        while (used.has(name)) name = base.replace(/(\.[^.]*)?$/, "_" + k++ + "$1");
        used.add(name);
        entries.push({ name, file: item.file });
      });
    });
    return entries;
  }

  el.btnExport.addEventListener("click", async () => {
    if (!state.result || el.btnExport.disabled) return;
    const entries = finalEntries();
    if (!entries.length) { toast("عکسی برای دانلود پیدا نشد"); return; }
    el.btnExport.disabled = true;
    setBusy(true, 0, "در حال آماده‌سازی فایل ZIP…");
    try {
      const blob = await buildZip(entries, (f) => setBusy(true, f, "در حال آماده‌سازی فایل ZIP…"));
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "final-photos.zip";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 60000);
      toast(fa(entries.length) + " عکس نهایی دانلود شد");
    } catch (err) {
      console.error(err);
      toast("ساخت فایل ZIP ناموفق بود");
    } finally {
      setBusy(false);
      el.btnExport.disabled = false;
    }
  });

  /* ================= نمای بزرگ ================= */
  const lbGroups = () => variant().groups;

  function openLightbox(gi, ii) {
    state.lb = { gi, ii };
    paintLightbox();
    el.lb.hidden = false;
    document.body.classList.add("no-scroll");
    $("#lbClose").focus();
  }
  function closeLightbox() {
    state.lb = null;
    el.lb.hidden = true;
    el.lbImg.removeAttribute("src");
    document.body.classList.remove("no-scroll");
  }
  function stepLightbox(d) {
    if (!state.lb) return;
    const g = lbGroups()[state.lb.gi];
    state.lb.ii = (state.lb.ii + d + g.images.length) % g.images.length;
    paintLightbox();
  }

  function paintLightbox() {
    const { gi, ii } = state.lb;
    const g = variant().groups[gi];
    const im = g.images[ii];
    const item = state.byId.get(im.id);
    const best = g.images.find((i) => i.recommended);

    el.lbImg.src = fullUrl(item);
    el.lbImg.alt = item.name;
    el.lbName.textContent = item.name;
    el.lbCounter.textContent = `گروه ${fa(g.id)} · تصویر ${fa(ii + 1)} از ${fa(g.images.length)}`;
    el.lbScore.textContent = im.score == null ? "—" : fa(pct(im.score));

    // متن دلیل پیشنهاد
    if (im.recommended) {
      const strong = METRICS.filter((m) => im.metrics[m.key] != null && im.metrics[m.key] >= 0.7).map((m) => m.label);
      el.lbReason.textContent = "پیشنهاد سیستم برای این گروه." + (strong.length ? " نقاط قوت: " + strong.join("، ") + "." : "");
    } else if (best && best.score != null && im.score != null) {
      el.lbReason.textContent = `${fa(pct(best.score - im.score))} امتیاز کمتر از تصویر پیشنهادی گروه.`;
    } else {
      el.lbReason.textContent = "";
    }

    el.lbMetrics.innerHTML = METRICS.map((m) => {
      const v = im.metrics[m.key];
      const na = v == null;
      return `<div class="metric${na ? " is-na" : ""}">
        <div class="metric-top"><span>${m.label} <small class="mw">· وزن ${fa1(weights.values[m.key])}٪</small></span><span>${na ? (state.result && state.result.warnings && state.result.warnings.length ? "غیرفعال" : "یافت نشد") : fa(pct(v))}</span></div>
        <div class="bar"><span style="width:${na ? 0 : pct(v)}%"></span></div>
      </div>`;
    }).join("");

    const picked = state.picks.has(im.id);
    el.lbPick.textContent = picked ? "✓ انتخاب شد (لغو)" : "انتخاب این تصویر";
    $("#lbPrev").hidden = $("#lbNext").hidden = g.images.length < 2;
  }

  $("#lbClose").addEventListener("click", closeLightbox);
  $("#lbPrev").addEventListener("click", () => stepLightbox(-1));
  $("#lbNext").addEventListener("click", () => stepLightbox(1));
  el.lbPick.addEventListener("click", () => {
    const { gi, ii } = state.lb;
    togglePick(lbGroups()[gi].images[ii].id);
  });
  el.lb.addEventListener("click", (e) => { if (e.target === el.lb) closeLightbox(); });
  document.addEventListener("keydown", (e) => {
    if (!state.lb) return;
    if (e.key === "Escape") closeLightbox();
    else if (e.key === "ArrowLeft") stepLightbox(1);   // در چیدمان راست‌به‌چپ، چپ = بعدی
    else if (e.key === "ArrowRight") stepLightbox(-1);
  });

  /* ================= شروع ================= */
  renderUpload();
  route();
})();
