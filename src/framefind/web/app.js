"use strict";

const $ = (selector) => document.querySelector(selector);
const page = document.body;
const query = $("#query");
const list = $("#results");
const player = $("#player");
const video = $("#player video");
const fallback = $("#fallback");
const timeline = $("#timeline");
const NARROW = window.matchMedia("(max-width: 959px)");
const CAN_PREVIEW = window.matchMedia("(hover: hover) and (prefers-reduced-motion: no-preference)");

let answer = null; // the search on screen: {results, timelines, low, high}
let current = null; // the moment being played
let request = null; // the search in progress
let library = null; // the indexed videos
const photos = new Map(); // photos searched for since the page was opened

/* Small helpers */

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.textContent = text;
  return node;
}

function image(url, className, eager) {
  const node = element("img", className);
  node.alt = "";
  node.loading = eager ? "eager" : "lazy";
  node.addEventListener("error", () => node.classList.add("broken"));
  node.src = url;
  return node;
}

/** 75 -> "1:15", 3675 -> "1:01:15" */
function clock(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  const parts = [Math.floor(whole / 60) % 60, whole % 60];
  if (whole >= 3600) parts.unshift(Math.floor(whole / 3600));
  return parts.map((part, i) => (i ? String(part).padStart(2, "0") : part)).join(":");
}

function count(number, noun) {
  return `${number.toLocaleString("en")} ${noun}${number === 1 ? "" : "s"}`;
}

async function load(url, options) {
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(typeof data.detail === "string" ? data.detail : "Something went wrong.");
    error.status = response.status;
    throw error;
  }
  return data;
}

function showStatus(text, isError = false) {
  $("#status").textContent = text;
  $("#status").classList.toggle("error", isError);
}

function explain(error) {
  return error instanceof TypeError
    ? "The framefind server is not running. Start it and try again."
    : error.message;
}

/* Timelines */

/**
 * Draws the scores of a video as bars. All videos of one search share a scale, so a
 * video without a good match looks flat next to one that has it.
 */
function curve({ scores }) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${scores.length} 100`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const range = answer.high - answer.low || 1;
  const bars = scores.map((score, i) => {
    const match = Math.min(Math.max((score - answer.low) / range, 0), 1);
    const height = 3 + 97 * match ** 1.6; // the exponent sets good matches apart
    return `M${i} 100v${-height.toFixed(1)}h.78v${height.toFixed(1)}z`;
  });
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", bars.join(""));
  svg.append(path);
  return svg;
}

function percent(seconds, length) {
  return `${Math.min(Math.max((seconds / length) * 100, 0), 100)}%`;
}

function strip(moment) {
  const node = element("span", "strip");
  const whole = answer.timelines[moment.video];
  if (!whole?.length) return node;
  const mark = element("i");
  mark.style.left = percent(moment.timestamp, whole.length);
  node.append(curve(whole), mark);
  return node;
}

function videoLength() {
  if (Number.isFinite(video.duration) && video.duration > 0) return video.duration;
  return answer?.timelines[current?.video]?.length ?? 0;
}

function drawTimeline() {
  const whole = answer?.timelines[current.video];
  timeline.replaceChildren();
  timeline.classList.toggle("plain", !whole?.length);
  if (!whole?.length) return;
  timeline.append(curve(whole), element("span", "head"));
  for (const moment of answer.results.filter((other) => other.video === current.video)) {
    const marker = element("button", "moment");
    marker.type = "button";
    marker.tabIndex = -1; // the list of moments does the same for the keyboard
    marker.title = `Moment at ${clock(moment.timestamp)}`;
    marker.style.left = percent(moment.timestamp, whole.length);
    marker.classList.toggle("current", moment === current);
    marker.addEventListener("click", (event) => {
      event.stopPropagation();
      play(moment);
    });
    timeline.append(marker);
  }
  movePlayhead();
}

function movePlayhead() {
  const head = timeline.querySelector(".head");
  if (head) head.style.left = percent(video.currentTime, videoLength() || 1);
}

function timeAt(event) {
  const box = timeline.getBoundingClientRect();
  return Math.min(Math.max((event.clientX - box.left) / box.width, 0), 1) * videoLength();
}

timeline.addEventListener("pointermove", (event) => {
  let hint = timeline.querySelector(".hint");
  if (!hint) timeline.append((hint = element("span", "hint")));
  hint.textContent = clock(timeAt(event));
  const { left, width } = timeline.getBoundingClientRect();
  hint.style.left = `${Math.min(Math.max(event.clientX - left, 30), width - 30)}px`;
  if (event.buttons & 1) video.currentTime = timeAt(event);
});
timeline.addEventListener("pointerleave", () => timeline.querySelector(".hint")?.remove());
timeline.addEventListener("click", (event) => {
  video.currentTime = timeAt(event);
  video.play().catch(() => {});
});

/* Cards */

/** Plays a few silent seconds in the card while the pointer rests on it. */
function previewOnHover(card, frame, url, timestamp) {
  let timer = 0;
  let clip = null;
  const stop = () => {
    clearTimeout(timer);
    if (!clip) return;
    clip.removeAttribute("src");
    clip.load(); // stops the download
    clip.remove();
    clip = null;
  };
  card.addEventListener("pointerenter", () => {
    if (!CAN_PREVIEW.matches || page.classList.contains("playing")) return;
    timer = setTimeout(() => {
      clip = element("video");
      clip.muted = true;
      clip.playsInline = true;
      clip.addEventListener("loadedmetadata", () => { clip.currentTime = timestamp; }, { once: true });
      clip.addEventListener("seeked", () => clip?.classList.add("on"), { once: true });
      clip.addEventListener("error", stop);
      clip.src = url;
      clip.play().catch(() => {});
      frame.querySelector(".time").before(clip);
    }, 350);
  });
  card.addEventListener("pointerleave", stop);
  card.addEventListener("click", stop);
}

function card(item, { label, time, timestamp, eager, onClick }) {
  const button = element("button", "card");
  button.type = "button";
  button.setAttribute("aria-label", label);
  const film = element("span", "film");
  const frame = element("span", "frame");
  frame.append(
    image(item.thumb_url, "backdrop", eager),
    image(item.thumb_url, "", eager),
    element("span", "time", time),
  );
  film.append(frame);
  const name = element("span", "name");
  // Lets long names wrap between words instead of in the middle of one.
  for (const part of item.name.split(/(?<=[_.-])/)) name.append(part, element("wbr"));
  button.append(film, name);
  button.addEventListener("click", onClick);
  previewOnHover(button, frame, item.video_url, timestamp);
  const entry = element("li");
  entry.append(button);
  return entry;
}

function momentCard(moment, position) {
  const entry = card(moment, {
    label: `Play ${moment.name} from ${clock(moment.timestamp)}`,
    time: clock(moment.timestamp),
    timestamp: moment.timestamp,
    eager: position < 12, // about one screen
    onClick: () => play(moment),
  });
  const score = element("span", "score", moment.score.toFixed(2));
  score.title = "Similarity: useful for comparing results, not a percentage";
  entry.querySelector(".frame").append(score);
  entry.querySelector(".film").append(strip(moment));
  return entry;
}

function libraryCard(item, position) {
  return card(item, {
    label: `Open ${item.name}`,
    time: clock(item.length),
    timestamp: item.poster,
    eager: position < 8,
    onClick: () => go({ video: item.video }),
  });
}

/* Player */

function play(moment) {
  const sameVideo = current?.video === moment.video && video.readyState > 0;
  current = moment;
  const position = answer ? answer.results.indexOf(moment) : -1;
  for (const [i, button] of list.querySelectorAll(".card").entries()) {
    if (i === position) {
      button.setAttribute("aria-current", "true");
    } else {
      button.removeAttribute("aria-current");
    }
  }
  const isMoment = moment.timestamp !== undefined;
  $(".now strong").textContent = isMoment
    ? `${moment.name} at ${clock(moment.timestamp)}`
    : moment.name;
  $("#similar").hidden = $("#clip").hidden = $(".keys").hidden = !isMoment;
  $("#inside").hidden = address().video === moment.video;
  player.hidden = false;
  page.classList.add("playing");
  if (!sameVideo) {
    fallback.hidden = true;
    video.hidden = false;
    video.src = moment.video_url;
  }
  drawTimeline();
  if (sameVideo) start();
  query.blur(); // so that the arrow keys move between moments
  if (NARROW.matches) player.scrollIntoView({ block: "start" });
  else list.querySelector("[aria-current]")?.scrollIntoView({ block: "nearest" });
}

function start() {
  if (!current) return;
  if (video.videoWidth === 0) return showFallback(); // only the sound is playable
  movePlayhead();
  if (current.timestamp === undefined) return; // opened from the library: wait for the person
  video.currentTime = current.timestamp;
  video.play().catch(() => {}); // blocked autoplay: the controls are still there
}

function showFallback() {
  if (!current) return;
  video.pause();
  video.hidden = true;
  fallback.hidden = false;
  timeline.classList.add("plain");
  timeline.replaceChildren();
  fallback.querySelector("code").textContent = current.play_command;
  fallback.querySelector("button").textContent = "Copy command";
}

function closePlayer() {
  current = null;
  video.removeAttribute("src");
  video.load();
  player.hidden = true;
  page.classList.remove("playing");
  list.querySelector("[aria-current]")?.removeAttribute("aria-current");
}

function step(direction) {
  const next = answer?.results[answer.results.indexOf(current) + direction];
  if (next) play(next);
}

async function saveClip(button) {
  const moment = current;
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Cutting…";
  try {
    const start = Math.max(moment.timestamp - 2, 0);
    const response = await fetch(`/api/clip/${moment.video}?${new URLSearchParams({ start, seconds: 10 })}`);
    if (!response.ok) throw new Error((await response.json()).detail);
    const link = element("a");
    link.href = URL.createObjectURL(await response.blob());
    const name = moment.name.replace(/\.[^.]+$/, "");
    link.download = `${name} ${moment.clock.replaceAll(":", "-")}.mp4`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
  } catch (error) {
    showStatus(`The clip could not be saved. ${explain(error)}`, true);
  } finally {
    button.disabled = false;
    button.textContent = label;
  }
}

/* Searching. The address holds the state, so back, reload and bookmarks work:
   ?q=words, ?like=video/seconds or ?photo=number, each with an optional &video=. */

function address() {
  return Object.fromEntries(new URLSearchParams(location.search));
}

function go(parameters) {
  const wanted = Object.entries(parameters).filter(([, value]) => value);
  history.pushState(null, "", `/?${new URLSearchParams(wanted)}`);
  openAddress();
}

function searchRequest({ q, like, photo, video: within }) {
  const scope = within ? { video: within } : {};
  if (like) return [`/api/similar/${like}?${new URLSearchParams(scope)}`];
  if (!photo) return [`/api/search?${new URLSearchParams({ q, ...scope })}`];
  const body = photos.get(photo);
  return [
    `/api/search?${new URLSearchParams(scope)}`,
    { method: "POST", body, headers: { "Content-Type": body.type } },
  ];
}

function setScale(data) {
  const all = Object.values(data.timelines).flatMap((entry) => entry.scores).sort((a, b) => a - b);
  data.low = all[Math.floor(all.length / 2)] ?? 0; // half of all frames count as "no match"
  data.high = all.at(-1) ?? 1;
}

async function search(parameters) {
  request?.abort();
  const mine = (request = new AbortController());
  page.classList.add("busy");
  showStatus(parameters.photo ? "Looking at your photo…" : "Searching…");
  try {
    const [url, options] = searchRequest(parameters);
    const data = await load(url, { ...options, signal: mine.signal });
    closePlayer();
    setScale(data);
    answer = data;
    list.replaceChildren(...data.results.map(momentCard));
    page.classList.remove("home");
    page.classList.toggle("listed", data.results.length > 0);
    $("#library").hidden = $("#empty").hidden = true;
    window.scrollTo(0, 0);
    const found = count(data.results.length, "closest moment");
    showStatus(
      data.results.length === 0
        ? "There is nothing to search here."
        : `${found} in ${Math.round(data.ms)} ms. The closest are always shown, ` +
            (parameters.q
              ? "even if your videos don't contain what you searched for."
              : "even if nothing really looks like it."),
    );
  } catch (error) {
    if (error.name === "AbortError") return;
    clearResults();
    page.classList.remove("home");
    showStatus(explain(error), true);
  } finally {
    if (request === mine) page.classList.remove("busy");
  }
}

function clearResults() {
  closePlayer();
  answer = null;
  list.replaceChildren();
  page.classList.remove("listed");
}

function describeSearch({ like, photo, video: within }) {
  const scope = library?.videos.find((item) => item.video === within);
  $("#scope").hidden = !within;
  $("#scope span").textContent = scope ? `in ${scope.name}` : "in one video";
  $("#example").hidden = !like && !photo;
  if (like) {
    $("#example img").src = `/api/thumb/${like}.jpg`;
    $("#example span").textContent = "Like this frame";
  } else if (photo) {
    const picture = $("#example img");
    picture.onload = () => URL.revokeObjectURL(picture.src);
    picture.src = URL.createObjectURL(photos.get(photo));
    $("#example span").textContent = "Like your photo";
  }
  query.placeholder = like || photo ? "or describe a moment" : "A yellow parasail over the sea";
}

async function openAddress() {
  const state = address();
  if (state.photo && !photos.has(state.photo)) delete state.photo; // the page was reloaded
  state.q = state.q?.trim();
  query.value = state.q ?? "";
  document.title = state.q ? `${state.q} · framefind` : "framefind";
  if (state.video && !library) await refreshLibrary();
  describeSearch(state);
  if (state.q || state.like || state.photo) return search(state);
  request?.abort();
  page.classList.remove("busy");
  showStatus("");
  clearResults();
  const opened = library?.videos.find((item) => item.video === state.video);
  if (opened) {
    page.classList.remove("home");
    $("#library").hidden = true;
    play({ ...opened, timestamp: undefined });
    query.focus();
    query.placeholder = "What are you looking for in this video?";
    window.scrollTo(0, 0);
  } else {
    page.classList.add("home");
    showLibrary();
    refreshLibrary();
    showSuggestions();
  }
}

/* Start page */

function showLibrary() {
  const isHome = page.classList.contains("home");
  $("#library").hidden = !isHome || !library?.videos.length;
  $("#empty").hidden = !isHome || library === null || library.videos.length > 0;
}

async function refreshLibrary() {
  let fresh;
  try {
    fresh = await load("/api/library");
  } catch (error) {
    if (error.status !== 503 || !error.message.startsWith("no index yet")) {
      showStatus(explain(error), true);
      return;
    }
    fresh = { videos: [], seconds: 0 };
  }
  if (JSON.stringify(fresh) !== JSON.stringify(library)) {
    library = fresh;
    $("#library .sheet").replaceChildren(...fresh.videos.map(libraryCard));
    $("#library .heading p").textContent =
      `${count(fresh.videos.length, "video")}, ${clock(fresh.seconds)} in total`;
  }
  showLibrary();
}

async function showSuggestions(attempt = 0) {
  if (!page.classList.contains("home")) return;
  const data = await load("/api/suggestions").catch(() => null);
  if (!data) return;
  // The server works them out in the background when it runs for the first time.
  if (!data.ready && attempt < 30) return void setTimeout(showSuggestions, 2000, attempt + 1);
  $("#suggestions").replaceChildren(
    ...data.suggestions.map(({ text, language }) => {
      const button = element("button", "", text);
      button.type = "button";
      button.lang = language;
      button.addEventListener("click", () => go({ q: text }));
      return button;
    }),
  );
}

// New videos show up while an indexing run is going on.
setInterval(() => {
  if (page.classList.contains("home") && !document.hidden) refreshLibrary();
}, 10000);

/* Photos */

/** Shrinks a photo in the browser, which also turns it upright and saves a large upload. */
async function shrink(file) {
  try {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, 1024 / Math.max(bitmap.width, bitmap.height));
    const canvas = element("canvas");
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext("2d");
    context.fillStyle = "#fff"; // behind transparent pictures
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
  } catch {
    return null;
  }
}

async function searchPhoto(file) {
  const photo = await shrink(file);
  if (!photo) return showStatus("Your browser cannot open this picture. Try a JPEG or PNG.", true);
  const number = String(photos.size + 1);
  photos.set(number, photo);
  go({ photo: number, video: address().video });
}

function pictureIn(transfer) {
  return [...(transfer?.files ?? [])].find((file) => file.type.startsWith("image/"));
}

let dragDepth = 0;
const isFileDrag = (event) => event.dataTransfer?.types.includes("Files");
window.addEventListener("dragenter", (event) => {
  if (isFileDrag(event) && ++dragDepth) $("#drop").hidden = false;
});
window.addEventListener("dragleave", (event) => {
  if (isFileDrag(event) && --dragDepth <= 0) $("#drop").hidden = true;
});
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => {
  event.preventDefault();
  dragDepth = 0;
  $("#drop").hidden = true;
  const picture = pictureIn(event.dataTransfer);
  if (picture) searchPhoto(picture);
  else if (isFileDrag(event)) showStatus("Drop a picture, such as a JPEG or PNG.", true);
});
window.addEventListener("paste", (event) => {
  const picture = pictureIn(event.clipboardData);
  if (picture) searchPhoto(picture);
});
$("#photo").addEventListener("click", () => $("#file").click());
$("#file").addEventListener("change", (event) => {
  const [picture] = event.target.files;
  event.target.value = ""; // so that the same photo can be chosen again
  if (picture) searchPhoto(picture);
});

/* Controls */

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const q = query.value.trim();
  if (!q) return query.focus();
  go({ q, video: address().video });
});
$("#scope button").addEventListener("click", () => go({ ...address(), video: "" }));
$("#example button").addEventListener("click", () => go({ video: address().video }));
$("#similar").addEventListener("click", () => go({ like: `${current.video}/${current.timestamp}` }));
$("#inside").addEventListener("click", () => go({ ...address(), video: current.video }));
$("#clip").addEventListener("click", (event) => saveClip(event.currentTarget));
$("#close").addEventListener("click", () => (answer ? closePlayer() : go({})));
$(".brand").addEventListener("click", (event) => {
  if (event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  go({});
});
fallback.querySelector("button").addEventListener("click", async (event) => {
  await navigator.clipboard.writeText(current.play_command);
  event.target.textContent = "Copied";
});

video.addEventListener("loadedmetadata", start);
video.addEventListener("timeupdate", movePlayhead);
video.addEventListener("seeking", movePlayhead);
video.addEventListener("error", () => { if (video.getAttribute("src")) showFallback(); });

document.addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "Escape" && current) return $("#close").click();
  const isTyping = document.activeElement === query;
  if (event.key === "/" && !isTyping) {
    event.preventDefault();
    query.select();
  }
  // On the player itself the arrows change the volume.
  if (!current || isTyping || document.activeElement === video) return;
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    step(event.key === "ArrowDown" ? 1 : -1);
  }
});
window.addEventListener("popstate", openAddress);
openAddress();
