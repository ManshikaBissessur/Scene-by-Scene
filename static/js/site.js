// Theme toggle (remembered per browser) and BibTeX copy.
(() => {
  const root = document.documentElement;
  const KEY = "sbs-theme";
  try { const t = localStorage.getItem(KEY); if (t) root.dataset.theme = t; } catch (e) { /* storage blocked */ }
  const btn = document.querySelector(".theme");
  const isDark = () => root.dataset.theme ? root.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  const label = () => { if (btn) { btn.textContent = isDark() ? "☀" : "☾"; btn.title = isDark() ? "Light theme" : "Dark theme"; btn.setAttribute("aria-label", btn.title); } };
  btn?.addEventListener("click", () => {
    root.dataset.theme = isDark() ? "light" : "dark";
    try { localStorage.setItem(KEY, root.dataset.theme); } catch (e) { /* storage blocked */ }
    label();
  });
  label();

  document.querySelectorAll(".copy").forEach(b => b.addEventListener("click", () => {
    const pre = document.getElementById(b.dataset.target);
    navigator.clipboard?.writeText(pre.textContent).then(() => {
      b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1400);
    });
  }));
})();
