(function () {
  "use strict";

  var widget = document.querySelector(".blog-like");
  if (!widget) return;

  var button = widget.querySelector(".blog-like__button");
  var icon = widget.querySelector(".blog-like__button i");
  var countElement = widget.querySelector("[data-like-count]");
  var supabaseUrl = (widget.dataset.supabaseUrl || "").replace(/\/+$/, "");
  var supabaseKey = widget.dataset.supabaseKey || "";
  var pageKey = widget.dataset.pageKey || "homepage";
  var storageKey = "blog-liked:" + pageKey;
  var liked = false;

  try {
    liked = window.localStorage.getItem(storageKey) === "1";
  } catch (error) {
    liked = false;
  }

  function headers(includeContentType) {
    var result = {
      apikey: supabaseKey,
      Authorization: "Bearer " + supabaseKey
    };

    if (includeContentType) {
      result["Content-Type"] = "application/json";
    }

    return result;
  }

  function normalizeCount(value) {
    var count = Number(value);
    return Number.isFinite(count) && count >= 0 ? count : 0;
  }

  function setCount(value) {
    countElement.textContent = normalizeCount(value).toLocaleString();
  }

  function renderLikedState() {
    button.classList.toggle("is-liked", liked);
    button.setAttribute("aria-pressed", liked ? "true" : "false");
    icon.classList.toggle("fa-heart", liked);
    icon.classList.toggle("fa-heart-o", !liked);
    button.setAttribute("aria-label", liked ? "已点赞" : "点赞");
    button.title = liked ? "取消点赞" : "点赞";
  }

  async function loadCount() {
    var query = "select=like_count&page_key=eq." + encodeURIComponent(pageKey) + "&limit=1";
    var response = await fetch(supabaseUrl + "/rest/v1/site_likes?" + query, {
      headers: headers(false),
      cache: "no-store"
    });

    if (!response.ok) {
      throw new Error("Unable to load like count");
    }

    var rows = await response.json();
    setCount(rows.length ? rows[0].like_count : 0);
  }

  async function addLike() {
    var response = await fetch(supabaseUrl + "/rest/v1/rpc/increment_site_like", {
      method: "POST",
      headers: headers(true),
      body: JSON.stringify({ p_page_key: pageKey })
    });

    if (!response.ok) {
      throw new Error("Unable to add like");
    }

    return response.json();
  }

  async function removeLike() {
    var response = await fetch(supabaseUrl + "/rest/v1/rpc/decrement_site_like", {
      method: "POST",
      headers: headers(true),
      body: JSON.stringify({ p_page_key: pageKey })
    });

    if (!response.ok) {
      throw new Error("Unable to remove like");
    }

    return response.json();
  }

  button.addEventListener("click", async function () {
    if (button.disabled) return;

    button.disabled = true;
    var nextLiked = !liked;

    try {
      var count = nextLiked ? await addLike() : await removeLike();
      setCount(count);
      liked = nextLiked;

      try {
        if (liked) {
          window.localStorage.setItem(storageKey, "1");
        } else {
          window.localStorage.removeItem(storageKey);
        }
      } catch (error) {
        // The count still succeeds when storage is unavailable.
      }

      renderLikedState();
    } catch (error) {
      countElement.textContent = "--";
      button.title = "点赞服务暂时不可用，请稍后重试";
    } finally {
      button.disabled = false;
    }
  });

  renderLikedState();

  loadCount().catch(function () {
    countElement.textContent = "--";
    button.title = "点赞服务暂时不可用，请稍后重试";
  });
})();
