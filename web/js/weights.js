// منطق وزن معیارها (بدون وابستگی به صفحه؛ در Node هم قابل تست است).
//
// ۱) سهم هر معیار (درصد، مجموع همیشه ۱۰۰):
//    - پیش‌فرض: همهٔ معیارها برابرند.
//    - کاربر سهم یک معیار را عوض می‌کند → آن معیار «دستی» می‌شود و مقدارش ثابت می‌ماند؛
//      باقی‌ماندهٔ ۱۰۰٪ بین معیارهای «خودکار» (آن‌هایی که کاربر دست نزده) به‌طور مساوی تقسیم می‌شود.
//    - کاربر می‌تواند چند معیار را دستی کند؛ سقف هر معیار = ۱۰۰ منهای مجموع معیارهای دستیِ دیگر.
//    - اگر همهٔ معیارهای دیگر دستی باشند، آن‌ها به نسبت کوچک/بزرگ می‌شوند تا مجموع ۱۰۰ بماند.
//
// ۲) امتیاز کل هر عکس (combineGroup): همان منطق combine_group در quality_adapter.py
//    (معیاری که کمتر از نصف عکس‌های گروه دارند کنار گذاشته می‌شود و سهمش بین بقیه پخش می‌شود،
//     مقدار نداشتن = ۰٫۵، چشم بسته = ضرب در ۰٫۳ مگر همهٔ عکس‌های گروه چشم بسته باشند).
(function (root) {
  "use strict";

  const EPS = 1e-9;
  const FALLBACK = {
    min_coverage: 0.5, neutral: 0.5, eyes_closed_threshold: 0.3, closed_factor: 0.3,
  };

  /* ---------------- سهم معیارها ---------------- */

  function create(criteria) {
    const model = { criteria: criteria.slice(), values: {}, manual: {} };
    resetAll(model);
    return model;
  }

  function resetAll(model) {
    const share = 100 / model.criteria.length;
    model.criteria.forEach((k) => { model.values[k] = share; model.manual[k] = false; });
    return model;
  }

  // مقدار معیارهای خودکار = باقی‌ماندهٔ ۱۰۰ بین آن‌ها به‌طور مساوی
  function rebalance(model) {
    const autos = model.criteria.filter((k) => !model.manual[k]);
    if (!autos.length) return model;
    const manualSum = model.criteria.filter((k) => model.manual[k]).reduce((s, k) => s + model.values[k], 0);
    const share = Math.max(0, 100 - manualSum) / autos.length;
    autos.forEach((k) => { model.values[k] = share; });
    return model;
  }

  function setWeight(model, key, percent) {
    if (!(key in model.values)) return model;
    let v = Number(percent);
    if (!isFinite(v)) return model;
    v = Math.min(100, Math.max(0, Math.round(v)));

    const others = model.criteria.filter((k) => k !== key);
    const manualOthers = others.filter((k) => model.manual[k]);
    const autoOthers = others.filter((k) => !model.manual[k]);
    const manualSum = manualOthers.reduce((s, k) => s + model.values[k], 0);

    model.values[key] = v;
    model.manual[key] = true;

    if (autoOthers.length && v <= 100 - manualSum + EPS) {
      // حالت عادی: معیارهای دستیِ دیگر ثابت می‌مانند و باقی‌ماندهٔ ۱۰۰ بین معیارهای خودکار مساوی تقسیم می‌شود
      rebalance(model);
    } else {
      // جا برای این مقدار نیست (یا همهٔ معیارهای دیگر دستی‌اند): معیارهای دستیِ دیگر به نسبت کم/زیاد می‌شوند
      // تا مجموع دقیقاً ۱۰۰ بماند؛ معیارهای خودکار (اگر باشند) در این حالت صفر می‌شوند.
      const rest = 100 - v;
      manualOthers.forEach((k) => {
        model.values[k] = manualSum > EPS ? model.values[k] * rest / manualSum : rest / manualOthers.length;
        // اگر کل جا را این معیار گرفت (۱۰۰٪)، بقیه «کنار رفته‌اند» نه «دستی»؛ با کم‌شدنِ آن دوباره سهم می‌گیرند
        if (rest <= EPS) model.manual[k] = false;
      });
      rebalance(model);
    }
    return model;
  }

  // برگرداندن یک معیار به حالت خودکار
  function resetWeight(model, key) {
    if (!(key in model.values)) return model;
    model.manual[key] = false;
    // اگر هیچ معیار خودکاری نبوده، حالا همین یکی خودکار است و باقی‌ماندهٔ ۱۰۰ را می‌گیرد
    rebalance(model);
    return model;
  }

  function isEqual(model) {
    const share = 100 / model.criteria.length;
    return model.criteria.every((k) => Math.abs(model.values[k] - share) < 1e-6);
  }

  // وزن‌ها به‌صورت کسر (مجموع ۱)
  function fractions(model) {
    const out = {};
    model.criteria.forEach((k) => { out[k] = model.values[k] / 100; });
    return out;
  }

  /* ---------------- امتیاز کل ---------------- */

  function normalizeWeights(weights, criteria) {
    const out = {};
    let total = 0;
    criteria.forEach((k) => {
      const x = Number(weights && weights[k]);
      out[k] = isFinite(x) && x > 0 ? x : 0;
      total += out[k];
    });
    if (total <= 0) { criteria.forEach((k) => { out[k] = 1 / criteria.length; }); return out; }
    criteria.forEach((k) => { out[k] /= total; });
    return out;
  }

  const round4 = (x) => Math.round((x + Number.EPSILON) * 1e4) / 1e4;

  // مثل combine_group در quality_adapter.py. metricsList = [{sharpness, exposure, ...}, ...]
  function combineGroup(metricsList, weights, scoring) {
    const cfg = Object.assign({}, FALLBACK, scoring || {});
    const criteria = (scoring && scoring.criteria) || ["sharpness", "exposure", "face", "eyes", "expression"];
    const n = metricsList.length;
    let w = normalizeWeights(weights, criteria);

    const active = [];
    criteria.forEach((k) => {
      const have = metricsList.filter((m) => m[k] != null).length;
      if (have && have / n >= cfg.min_coverage) active.push(k);
    });

    let wsum = active.reduce((s, k) => s + w[k], 0);
    if (wsum <= 0) {                       // همهٔ معیارهای فعال وزن صفر دارند → برابر حساب می‌شوند
      w = {}; active.forEach((k) => { w[k] = 1; });
      wsum = active.length || 1;
    }
    const scores = metricsList.map((m) =>
      active.reduce((s, k) => s + w[k] * (m[k] == null ? cfg.neutral : m[k]), 0) / wsum);

    // چشم بسته جریمه می‌شود، مگر کاربر وزن چشم را صفر کرده باشد (یعنی «برایم مهم نیست»)
    if ((w.eyes || 0) > 0) {
      const has = metricsList.map((m) => m.eyes != null);
      const closed = metricsList.map((m) => m.eyes != null && m.eyes < cfg.eyes_closed_threshold);
      const anyHas = has.some(Boolean);
      const allClosed = anyHas && closed.every((c, i) => c || !has[i]);
      closed.forEach((c, i) => { if (c && !allClosed) scores[i] *= cfg.closed_factor; });
    }
    return scores.map(round4);
  }

  // امتیاز و پیشنهاد همهٔ گروه‌ها را دوباره می‌سازد (درجا). برمی‌گرداند: تعداد گروه‌هایی که پیشنهادشان تغییر کرد.
  function rescoreGroups(groups, weights, scoring) {
    let changed = 0;
    groups.forEach((g) => {
      const scores = combineGroup(g.images.map((im) => im.metrics || {}), weights, scoring);
      let best = 0;
      scores.forEach((s, i) => { if (s > scores[best]) best = i; });   // اولین بیشینه، مثل max() در پایتون
      const before = g.images.findIndex((im) => im.recommended);
      g.images.forEach((im, i) => { im.score = scores[i]; im.recommended = i === best; });
      if (before !== best) changed++;
    });
    return changed;
  }

  const api = { create, resetAll, rebalance, setWeight, resetWeight, isEqual, fractions, normalizeWeights, combineGroup, rescoreGroups };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.Weights = api;
})(typeof window !== "undefined" ? window : globalThis);
