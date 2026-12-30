/* 通用代码框复制按钮：给所有 .code 组件的 .code-head 自动加「复制」按钮。
   课程页面只需引入本脚本，无需在每个代码块里手写按钮。 */
(function () {
  "use strict";

  var ICON_COPY =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<rect x="8" y="8" width="12" height="12" rx="2"></rect>' +
    '<path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"></path>' +
    "</svg>";
  var ICON_CHECK =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M20 6 9 17l-5-5"></path>' +
    "</svg>";

  function copyWithFallback(text) {
    var textarea = document.createElement("textarea");
    textarea.value = text;
    textarea.setAttribute("readonly", "");
    textarea.style.position = "fixed";
    textarea.style.top = "-9999px";
    textarea.style.left = "-9999px";
    textarea.style.opacity = "0";
    document.body.appendChild(textarea);

    var previousFocus = document.activeElement;
    textarea.focus();
    textarea.select();
    textarea.setSelectionRange(0, textarea.value.length);

    var ok = false;
    try {
      ok = document.execCommand("copy");
    } catch (error) {
      ok = false;
    }

    document.body.removeChild(textarea);
    if (previousFocus && typeof previousFocus.focus === "function") previousFocus.focus();
    return ok;
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).then(
        function () { return true; },
        function () { return copyWithFallback(text); }
      );
    }
    return Promise.resolve(copyWithFallback(text));
  }

  function setupCodeBlock(block) {
    var pre = block.querySelector("pre");
    var head = block.querySelector(".code-head");
    if (!pre || !head) return;

    var source = pre.querySelector("code") || pre;
    var button = head.querySelector(".copy-btn");
    if (button) return; // 已经手写过按钮的代码块不重复添加

    button = document.createElement("button");
    button.type = "button";
    button.className = "copy-btn";
    button.title = "复制代码";
    button.setAttribute("aria-label", "复制代码");
    button.innerHTML = ICON_COPY + '<span class="copy-label">复制</span>';
    head.appendChild(button);

    var label = button.querySelector(".copy-label");
    var timer = null;

    function reset() {
      button.classList.remove("copied", "failed");
      button.innerHTML = ICON_COPY + '<span class="copy-label">复制</span>';
      label = button.querySelector(".copy-label");
      button.setAttribute("aria-label", "复制代码");
    }

    button.addEventListener("click", function () {
      var text = source.textContent;
      copyText(text).then(function (ok) {
        window.clearTimeout(timer);
        if (ok) {
          button.classList.remove("failed");
          button.classList.add("copied");
          button.innerHTML = ICON_CHECK + '<span class="copy-label">已复制</span>';
          button.setAttribute("aria-label", "代码已复制");
        } else {
          button.classList.remove("copied");
          button.classList.add("failed");
          button.innerHTML = ICON_COPY + '<span class="copy-label">复制失败</span>';
          button.setAttribute("aria-label", "复制失败，请手动选择代码");
        }
        label = button.querySelector(".copy-label");
        timer = window.setTimeout(reset, ok ? 1600 : 2200);
      });
    });
  }

  function init() {
    document.querySelectorAll(".code").forEach(setupCodeBlock);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
