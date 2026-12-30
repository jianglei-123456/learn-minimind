/* 通用检索小测：任何页面都可以用 .quiz 结构复用。无需构建工具，file:// 直接可用。 */
(function () {
  "use strict";

  function setupQuiz(quiz) {
    var questions = Array.prototype.slice.call(quiz.querySelectorAll(".quiz-question"));
    var scoreEl = quiz.querySelector(".quiz-score");
    var resultEl = quiz.querySelector(".quiz-result");
    var resetBtn = quiz.querySelector(".quiz-reset");
    if (!questions.length || !scoreEl) return;

    var total = questions.length;
    var answered = 0;
    var correct = 0;
    var perfectText = quiz.getAttribute("data-perfect") || "全部答对。把结论用自己的话说一遍，再继续。";
    var retryText = quiz.getAttribute("data-retry") || "回到上面的步骤核对一下，再点「重做」试试。";

    function renderScore() {
      scoreEl.textContent = "答对 " + correct + " / " + total;
      if (answered === total) {
        resultEl.textContent = correct === total ? perfectText : retryText;
        quiz.classList.add("is-complete");
      } else {
        resultEl.textContent = "";
        quiz.classList.remove("is-complete");
      }
    }

    questions.forEach(function (question) {
      var answer = question.getAttribute("data-correct");
      var options = Array.prototype.slice.call(question.querySelectorAll(".quiz-option"));
      var explain = question.querySelector(".quiz-explain");

      options.forEach(function (option) {
        option.type = "button";
        option.addEventListener("click", function () {
          if (question.classList.contains("is-answered")) return;
          question.classList.add("is-answered");
          answered += 1;

          var chosen = option.getAttribute("data-choice");
          var isRight = chosen === answer;

          options.forEach(function (other) {
            other.disabled = true;
            var otherChoice = other.getAttribute("data-choice");
            if (otherChoice === answer) {
              other.classList.add("is-correct");
            } else if (other === option) {
              other.classList.add("is-wrong");
            } else {
              other.classList.add("is-dim");
            }
          });

          if (isRight) {
            correct += 1;
            option.classList.remove("is-wrong");
            option.classList.add("is-correct");
          }
          if (explain) explain.hidden = false;
          renderScore();
        });
      });
    });

    if (resetBtn) {
      resetBtn.addEventListener("click", function () {
        answered = 0;
        correct = 0;
        questions.forEach(function (question) {
          question.classList.remove("is-answered");
          question.querySelectorAll(".quiz-option").forEach(function (option) {
            option.disabled = false;
            option.classList.remove("is-correct", "is-wrong", "is-dim");
          });
          var explain = question.querySelector(".quiz-explain");
          if (explain) explain.hidden = true;
        });
        renderScore();
      });
    }

    renderScore();
  }

  function init() {
    document.querySelectorAll(".quiz").forEach(setupQuiz);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
