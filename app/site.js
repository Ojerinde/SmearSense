(function () {
  const root = document.documentElement;
  const langButton = document.getElementById("lang");
  let lang = localStorage.getItem("smearsense-lang") || (navigator.language.startsWith("zh") ? "zh" : "en");
  let results = null;

  const pct = (v) => (v ? `${Math.round(100 * v[0])}%` : "–");
  const interval = (v) => (v ? `<span class="ci">${Math.round(100 * v[1])}–${Math.round(100 * v[2])}</span>` : "");
  const auc = (v) => (v ? v[0].toFixed(2) : "–");

  function setLang(next) {
    lang = next;
    root.dataset.lang = lang;
    root.lang = lang === "zh" ? "zh-CN" : "en";
    langButton.textContent = lang === "zh" ? "English" : "中文";
    localStorage.setItem("smearsense-lang", lang);
    draw();
  }

  function draw() {
    if (!results) return;
    const zh = lang === "zh";
    const head = zh
      ? ["测试集", "阴性 / 阳性", "方法", "灵敏度", "特异度", "AUC"]
      : ["Test set", "Uninfected / infected", "Method", "Sensitivity", "Specificity", "AUC"];
    const rows = results.sets.flatMap((set) => set.rows.map((row, i) => {
      const lead = i === 0
        ? `<td rowspan="${set.rows.length}">${zh ? set.name_zh : set.name}</td>
           <td rowspan="${set.rows.length}" class="num">${set.negatives} / ${set.positives}</td>`
        : "";
      return `<tr>${lead}<td>${zh ? row.arm_zh : row.arm}</td>
        <td class="num">${pct(row.sensitivity)}${interval(row.sensitivity)}</td>
        <td class="num">${pct(row.specificity)}${interval(row.specificity)}</td>
        <td class="num">${auc(row.auc)}</td></tr>`;
    }));
    document.getElementById("results").innerHTML =
      `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table>`;
    document.getElementById("checks").innerHTML =
      (results.checks || []).map((c) => `<li>${zh ? c.zh : c.en}</li>`).join("");
  }

  langButton.onclick = () => setLang(lang === "zh" ? "en" : "zh");
  fetch("results.json").then((r) => (r.ok ? r.json() : null)).then((data) => { results = data; draw(); }).catch(() => {});
  setLang(lang);
})();
