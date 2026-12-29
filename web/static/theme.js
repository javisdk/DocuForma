(function () {
  try {
    var t = localStorage.getItem("docuforma.theme");
    if (t === "light" || t === "dark") {
      document.documentElement.dataset.theme = t;
      var meta = document.getElementById("meta-theme-color");
      if (meta) meta.content = t === "light" ? "#f3f5fa" : "#0e1422";
    }
  } catch {
    document.documentElement.dataset.theme = "light";
  }
})();
