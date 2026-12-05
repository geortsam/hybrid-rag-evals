// Applies a saved light/night choice before the first paint, so the page never flashes
// the wrong theme. Without a saved choice the page follows the system setting.
(function () {
  try {
    var saved = localStorage.getItem("hrag-theme");
    if (saved === "light" || saved === "dark") {
      document.documentElement.setAttribute("data-theme", saved);
    }
  } catch (e) {
    /* storage blocked: follow the system setting */
  }
})();
