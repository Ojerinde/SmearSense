// Language switch and the evidence table, read from results.json (written by tools/build_app.py
// from the score files, so no number on the page is typed by hand).
(function () {
  const root = document.documentElement;
  let lang = localStorage.getItem("smearsense-lang") || (navigator.language.startsWith("zh") ? "zh" : "en");
  const btn = document.getElementById("lang");
  function set(l) {
    lang = l;
    root.dataset.lang = l;
    root.lang = l === "zh" ? "zh-CN" : "en";
    btn.textContent = l === "zh" ? "English" : "中文";
    localStorage.setItem("smearsense-lang", l);
    draw();
  }
  btn.onclick = () => set(lang === "zh" ? "en" : "zh");

  let data = null;
  const pct = (v) => (v == null ? "–" : `${Math.round(100 * v[0])}%`);
  const ci = (v) => (v == null ? "" : `<span class="ci">${Math.round(100 * v[1])}–${Math.round(100 * v[2])}</span>`);
  const num = (v) => (v == null ? "–" : v[0].toFixed(2));
  function draw() {
    const box = document.getElementById("results");
    if (!data) return;
    const zh = lang === "zh";
    const head = zh
      ? ["测试集", "阴性/阳性单位", "方法", "灵敏度", "特异度", "AUC"]
      : ["Test set", "Uninfected / infected units", "Method", "Sensitivity", "Specificity", "AUC"];
    const rows = [];
    for (const s of data.sets) {
      s.rows.forEach((r, i) => {
        rows.push(`<tr>${i === 0 ? `<td rowspan="${s.rows.length}">${zh ? s.name_zh : s.name}</td><td rowspan="${s.rows.length}" class="num">${s.negatives} / ${s.positives}</td>` : ""}
          <td>${zh ? r.arm_zh : r.arm}</td><td class="num">${pct(r.sensitivity)} ${ci(r.sensitivity)}</td>
          <td class="num">${pct(r.specificity)} ${ci(r.specificity)}</td><td class="num">${num(r.auc)}</td></tr>`);
      });
    }
    box.innerHTML = `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
    document.getElementById("resultsNote").textContent = zh ? data.note_zh : data.note;
    document.getElementById("checks").innerHTML = (data.checks || []).map((c) => `<li>${zh ? c.zh : c.en}</li>`).join("");
  }
  fetch("results.json").then((r) => (r.ok ? r.json() : null)).then((d) => { data = d; draw(); }).catch(() => {});
  set(lang);
})();
