// Label Verifier — small progressive enhancements. Every page works without this file.
(function () {
  "use strict";

  // Theme toggle: flips light/dark and remembers the choice; follows the system until one is made.
  var root = document.documentElement;
  var syncToggles = function () {
    var dark = root.getAttribute("data-theme") === "dark";
    document.querySelectorAll("[data-theme-toggle]").forEach(function (b) {
      b.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
      b.title = b.getAttribute("aria-label");
    });
  };
  document.querySelectorAll("[data-theme-toggle]").forEach(function (b) {
    b.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      // swap every colour at once instead of letting each element's own transition stagger it
      root.classList.add("theme-switching");
      root.setAttribute("data-theme", next);
      requestAnimationFrame(function () { requestAnimationFrame(function () { root.classList.remove("theme-switching"); }); });
      try { localStorage.setItem("lv-theme", next); } catch (e) {}
      syncToggles();
    });
  });
  var mq = window.matchMedia("(prefers-color-scheme: dark)");
  var onSystem = function (e) {
    var saved = null;
    try { saved = localStorage.getItem("lv-theme"); } catch (err) {}
    if (!saved) { root.setAttribute("data-theme", e.matches ? "dark" : "light"); syncToggles(); }
  };
  if (mq.addEventListener) mq.addEventListener("change", onSystem);
  syncToggles();

  // Copy buttons: copy the target's text, confirm in place for a moment.
  if (navigator.clipboard) {
    document.querySelectorAll("[data-copy]").forEach(function (b) {
      var target = document.querySelector(b.getAttribute("data-copy"));
      var label = b.querySelector("span");
      if (!target || !label) return;
      b.hidden = false;
      var timer;
      b.addEventListener("click", function () {
        navigator.clipboard.writeText(target.textContent.trim()).then(function () {
          label.textContent = "Copied";
          clearTimeout(timer);
          timer = setTimeout(function () { label.textContent = "Copy"; }, 1600);
        });
      });
    });
  }

  // HTMX: send the CSRF token with every request.
  document.body.addEventListener("htmx:configRequest", function (e) {
    var token = document.querySelector('meta[name="csrf-token"]');
    if (token) e.detail.headers["X-CSRFToken"] = token.content;
  });

  // Upload drop zones: show the chosen file name, highlight on drag.
  document.querySelectorAll(".dropzone").forEach(function (zone) {
    var input = zone.querySelector('input[type="file"]');
    var name = zone.querySelector(".file-name");
    var hint = zone.querySelector(".hint");
    if (!input) return;
    var update = function () {
      var f = input.files && input.files[0];
      zone.classList.toggle("has-file", !!f);
      if (name) name.textContent = f ? f.name : "";
      if (hint) hint.hidden = !!f;
    };
    input.addEventListener("change", update);
    ["dragenter", "dragover"].forEach(function (t) {
      zone.addEventListener(t, function () { zone.classList.add("is-over"); });
    });
    ["dragleave", "drop"].forEach(function (t) {
      zone.addEventListener(t, function () { zone.classList.remove("is-over"); });
    });
    update();
  });

  // Upload form: disable the button while the files go up.
  document.querySelectorAll("form[data-busy]").forEach(function (form) {
    form.addEventListener("submit", function () {
      var btn = form.querySelector("button[type=submit]");
      if (btn) { btn.disabled = true; btn.textContent = btn.dataset.busyText || "Working…"; }
    });
  });

  // New verification: check the OCR service can be reached, then upload with a live progress
  // bar and go to the step-by-step progress page.
  document.querySelectorAll("form[data-upload]").forEach(function (form) {
    var btn = form.querySelector("button[type=submit]");
    var btnHtml = btn ? btn.innerHTML : "";
    var offlineBox = form.querySelector("[data-offline]");
    var offlineText = form.querySelector("[data-offline-text]");
    var retry = form.querySelector("[data-offline-retry]");
    var checkUrl = form.dataset.connectivityUrl;
    var defaultText = offlineText ? offlineText.textContent : "";
    var sending = false;

    var setOffline = function (off, message) {
      if (offlineBox) offlineBox.hidden = !off;
      if (offlineText) offlineText.textContent = (off && message) || defaultText;
      if (btn && !sending) btn.disabled = off;
    };
    // The browser's own flag catches "no network at all"; the server then confirms it can reach
    // OCR.space (Wi-Fi without internet still counts as online to the browser).
    var checkOnline = function () {
      if (navigator.onLine === false) return Promise.resolve({ online: false });
      if (!checkUrl || !window.fetch) return Promise.resolve({ online: true });
      var ctrl = window.AbortController ? new AbortController() : null;
      var timer = ctrl ? setTimeout(function () { ctrl.abort(); }, 8000) : null;
      return fetch(checkUrl, { credentials: "same-origin", cache: "no-store",
                               headers: { Accept: "application/json" }, signal: ctrl ? ctrl.signal : undefined })
        .then(function (r) { return r.ok ? r.json() : { online: true }; }) // the server checks again on upload
        .catch(function () { return { online: false, message: "The server can't be reached. Check the connection and try again." }; })
        .then(function (res) { if (timer) clearTimeout(timer); return res; });
    };
    var recheck = function () { return checkOnline().then(function (res) { setOffline(!res.online, res.message); return res; }); };

    window.addEventListener("offline", function () { setOffline(true); });
    window.addEventListener("online", recheck);
    if (navigator.onLine === false) setOffline(true);
    if (retry) retry.addEventListener("click", function () {
      retry.disabled = true; retry.textContent = "Checking…";
      recheck().then(function () { retry.disabled = false; retry.textContent = "Check again"; });
    });

    var send = function () {
      var box = form.querySelector("[data-upload-progress]");
      var bar = form.querySelector("[data-upload-bar]");
      var pct = form.querySelector("[data-upload-pct]");
      var text = form.querySelector("[data-upload-text]");
      var meter = box && box.querySelector(".meter");
      if (btn) btn.textContent = btn.dataset.busyText || "Uploading…";
      if (box) box.hidden = false;
      var set = function (p) {
        if (bar) bar.style.transform = "scaleX(" + (p / 100) + ")";
        if (pct) pct.textContent = Math.round(p) + "%";
        if (meter) meter.setAttribute("aria-valuenow", Math.round(p));
      };
      var xhr = new XMLHttpRequest();
      xhr.open("POST", form.action || window.location.href);
      xhr.upload.addEventListener("progress", function (ev) {
        if (ev.lengthComputable) set(ev.loaded / ev.total * 100);
      });
      xhr.upload.addEventListener("load", function () {
        set(100);
        if (text) text.textContent = "Uploaded. Starting the check…";
      });
      xhr.addEventListener("load", function () {
        var dest = xhr.responseURL || "";
        var here = window.location.href.split("#")[0];
        if (xhr.status === 200 && dest && dest.split("#")[0] !== here) {
          window.location = dest; // redirected: progress page (or results if already done)
        } else {
          document.open(); document.write(xhr.responseText); document.close(); // show form errors
        }
      });
      xhr.addEventListener("error", function () {
        sending = false;
        if (text) text.textContent = "Upload failed. Check the connection and try again.";
        if (btn) { btn.disabled = false; btn.innerHTML = btnHtml; }
      });
      xhr.send(new FormData(form));
    };

    form.addEventListener("submit", function (e) {
      if (!window.XMLHttpRequest || !window.FormData) return; // plain submit still works (server checks too)
      e.preventDefault();
      if (sending) return;
      sending = true;
      if (btn) { btn.disabled = true; btn.textContent = "Checking connection…"; }
      checkOnline().then(function (res) {
        if (res.online) { setOffline(false); send(); return; }
        sending = false;
        if (btn) btn.innerHTML = btnHtml;
        setOffline(true, res.message);
      });
    });
  });

  // Care symbols: comparison table or the two documents side by side (remembered per browser).
  var care = document.querySelector("[data-care]");
  if (care) {
    var careBtns = care.querySelectorAll("[data-care-view-btn]");
    var showCare = function (view) {
      careBtns.forEach(function (b) { b.setAttribute("aria-selected", b.dataset.careViewBtn === view ? "true" : "false"); });
      care.querySelectorAll("[data-care-pane]").forEach(function (p) { p.hidden = p.dataset.carePane !== view; });
      try { localStorage.setItem("lv-care-view", view); } catch (e) {}
    };
    careBtns.forEach(function (b) { b.addEventListener("click", function () { showCare(b.dataset.careViewBtn); }); });
    var savedCare = null;
    try { savedCare = localStorage.getItem("lv-care-view"); } catch (e) {}
    if (savedCare === "visual") showCare("visual");
  }

  // Results: size tabs pick the label; view tabs pick "Compliance analysis" or "Extracted data".
  // Both are kept in the address (#size=…&view=…) so a link opens the same view.
  var tabs = document.querySelectorAll("[data-size-tab]");
  var viewTabs = document.querySelectorAll("[data-view-tab]");
  var hashValue = function (name) {
    return decodeURIComponent((location.hash.match(new RegExp(name + "=([^&]+)")) || [])[1] || "");
  };
  var state = { size: hashValue("size"), view: hashValue("view") || "compliance" };
  var saveHash = function () {
    var parts = [];
    if (state.size) parts.push("size=" + encodeURIComponent(state.size));
    if (state.view && state.view !== "compliance") parts.push("view=" + state.view);
    try { history.replaceState(null, "", parts.length ? "#" + parts.join("&") : location.pathname + location.search); } catch (e) {}
  };
  // "__all" shows every size, one after another; printing follows whatever is shown.
  var printScope = document.querySelector("[data-print-scope]");
  var printBtn = document.querySelector("[data-print-btn]");
  var syncPrintScope = function () {
    var all = state.size === "__all";
    var sizeTab = Array.prototype.find.call(tabs, function (t) { return t.dataset.sizeTab === state.size; });
    var sizeText = !tabs.length ? "" : all ? "All sizes" : (sizeTab ? sizeTab.textContent.replace(/\s+·\s+\d+\s*$/, "").trim() : "");
    var viewText = state.view === "extracted" ? "Extracted data" : "Compliance analysis";
    if (printScope) printScope.textContent = viewText + (sizeText ? " · " + sizeText : "");
    if (printBtn) printBtn.title = "Print " + (sizeText ? sizeText.toLowerCase() === "all sizes" ? "all sizes" : "size " + sizeText : "this result");
  };
  var showSize = function (key) {
    state.size = key;
    var all = key === "__all";
    tabs.forEach(function (t) { t.setAttribute("aria-selected", t.dataset.sizeTab === key ? "true" : "false"); });
    document.querySelectorAll("[data-size-panel]").forEach(function (p) { p.hidden = !all && p.dataset.sizePanel !== key; });
    // the care symbols card has one version per size, plus "__all"
    document.querySelectorAll("[data-care-size]").forEach(function (p) { p.hidden = p.dataset.careSize !== (all ? "__all" : key); });
    document.body.classList.toggle("showing-all-sizes", all);
    syncPrintScope();
    saveHash();
  };
  var showView = function (view) {
    state.view = view;
    viewTabs.forEach(function (t) { t.setAttribute("aria-selected", t.dataset.viewTab === view ? "true" : "false"); });
    document.querySelectorAll("[data-view-panel]").forEach(function (p) { p.hidden = p.dataset.viewPanel !== view; });
    syncPrintScope();
    saveHash();
  };
  tabs.forEach(function (t) { t.addEventListener("click", function () { showSize(t.dataset.sizeTab); }); });
  viewTabs.forEach(function (t) { t.addEventListener("click", function () { showView(t.dataset.viewTab); }); });
  if (tabs.length) {
    var start = Array.prototype.find.call(tabs, function (t) { return t.dataset.sizeTab === state.size; })
      || Array.prototype.find.call(tabs, function (t) { return t.dataset.sizeTab !== "__all"; }) || tabs[0];
    showSize(start.dataset.sizeTab);
  }
  if (viewTabs.length) showView(state.view === "extracted" ? "extracted" : "compliance");

  // Results: hovering a row highlights its mark on the label, and the reverse.
  var link = function (id, on) {
    document.querySelectorAll('[data-result="' + id + '"]').forEach(function (el) {
      el.classList.toggle("is-active", on);
    });
  };
  document.querySelectorAll("[data-result]").forEach(function (el) {
    el.addEventListener("mouseenter", function () { link(el.dataset.result, true); });
    el.addEventListener("mouseleave", function () { link(el.dataset.result, false); });
    el.addEventListener("focusin", function () { link(el.dataset.result, true); });
    el.addEventListener("focusout", function () { link(el.dataset.result, false); });
  });

  // Table rows with data-href open their record (delegated, so HTMX-swapped rows work too).
  document.addEventListener("click", function (e) {
    var row = e.target.closest("tr[data-href]");
    if (!row || e.target.closest("a, button, input, select, textarea")) return;
    window.location = row.dataset.href;
  });
})();
